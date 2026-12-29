#!/usr/bin/env python3
"""Six-depth Beer-Lambert water PBR, 4x4 splash/foam flipbooks & wave mesh generator.

Supports ``--ue5`` to export DirectX normal maps, UE5 ``SingleLayerWater`` absorption
coefficients (1/m and 1/cm), and Z-up centimeter OBJ meshes (Nanite & Niagara ready).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from pipeline.fast_mesh_numpy import displaced_grid_sheet, write_obj
from pipeline.pbr_tiling import height_to_normal_gl, measure_periodic_seam_diff, periodic_fbm
from pipeline.unreal_export import convert_normal_gl_to_dx, export_ue5_obj

SIGMA_CLEAR = (0.45, 0.068, 0.022)
SIGMA_COASTAL = (0.52, 0.145, 0.085)
SIGMA_RIVER = (0.48, 0.18, 0.24)
SIGMA_MUDDY = (1.85, 2.20, 3.10)

WATER_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "rain_puddle_0p08m", "depth_m": 0.08, "sigma": SIGMA_MUDDY, "bed": (0.48, 0.37, 0.24), "deep": (0.16, 0.12, 0.08), "seed": 401, "freq": (4, 8), "chop": 0.08, "n_str": 14.0, "rgh": 0.045, "foam": 0.02, "caustic": 0.16, "rain_rings": True},
    {"name": "shallow_moat_0p15m", "depth_m": 0.15, "sigma": SIGMA_CLEAR, "bed": (0.91, 0.87, 0.74), "deep": (0.12, 0.52, 0.58), "seed": 402, "freq": (5, 11), "chop": 0.18, "n_str": 18.0, "rgh": 0.032, "foam": 0.05, "caustic": 0.92, "rain_rings": False},
    {"name": "turquoise_lagoon_1p0m", "depth_m": 1.0, "sigma": SIGMA_CLEAR, "bed": (0.88, 0.86, 0.78), "deep": (0.04, 0.54, 0.62), "seed": 403, "freq": (6, 13), "chop": 0.26, "n_str": 22.0, "rgh": 0.038, "foam": 0.08, "caustic": 0.86, "rain_rings": False},
    {"name": "river_rapids_2p5m", "depth_m": 2.5, "sigma": SIGMA_RIVER, "bed": (0.36, 0.42, 0.34), "deep": (0.04, 0.26, 0.20), "seed": 404, "freq": (9, 22), "chop": 0.55, "n_str": 36.0, "rgh": 0.075, "foam": 0.48, "caustic": 0.52, "rain_rings": False},
    {"name": "ocean_swell_12m", "depth_m": 12.0, "sigma": SIGMA_COASTAL, "bed": (0.05, 0.18, 0.32), "deep": (0.015, 0.12, 0.28), "seed": 405, "freq": (4, 15), "chop": 0.65, "n_str": 38.0, "rgh": 0.062, "foam": 0.24, "caustic": 0.12, "rain_rings": False},
    {"name": "abyssal_ocean_40m", "depth_m": 40.0, "sigma": SIGMA_CLEAR, "bed": (0.01, 0.04, 0.09), "deep": (0.008, 0.038, 0.095), "seed": 406, "freq": (3, 10), "chop": 0.72, "n_str": 40.0, "rgh": 0.055, "foam": 0.14, "caustic": 0.03, "rain_rings": False},
)


def _gerstner_and_foam(res: int, rng: np.random.Generator, spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    f_lo, f_hi = spec["freq"]
    chop = float(spec["chop"])
    swell = periodic_fbm(res, rng, float(f_lo), float(f_hi), 1.85)
    cap = periodic_fbm(res, rng, float(f_hi) * 1.1, min(140.0, float(f_hi) * 5.0), 1.45)
    y = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)[None, :]
    g_sum = np.zeros((res, res), dtype=np.float32)
    for kx, ky, amp, ph in ((0, f_lo, 0.36, 0.4), (max(1, f_lo // 2), max(1, f_lo - 1), 0.24, 1.7), (-max(1, f_lo // 2), f_lo + 1, 0.18, 3.1)):
        arg = 2.0 * math.pi * (kx * x + ky * y) + ph
        g_sum += amp * (0.5 + 0.5 * np.sin(arg)) ** (1.0 + 0.85 * chop)
    h = np.clip(0.48 * g_sum + 0.34 * swell + 0.18 * cap, 0.0, 1.0)
    if spec.get("rain_rings"):
        rings = np.zeros((res, res), dtype=np.float32)
        for _ in range(8):
            cy, cx = float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))
            dy = np.minimum(np.abs(y - cy), 1.0 - np.abs(y - cy))
            dx = np.minimum(np.abs(x - cx), 1.0 - np.abs(x - cx))
            d = np.sqrt(dx * dx + dy * dy)
            r0 = float(rng.uniform(0.06, 0.18))
            rings += 0.22 * np.exp(-((d - r0 * 0.55) / 0.045) ** 2) * (d < r0) * np.sin(2.0 * math.pi * d * 42.0)
        h = np.clip(0.32 * h + 0.34 + rings, 0.0, 1.0)
    h = (h - float(h.min())) / max(1e-6, float(h.max() - h.min()))

    filaments = periodic_fbm(res, rng, 6.0, 42.0, 1.48)
    eddies = periodic_fbm(res, rng, 2.0, 10.0, 1.85)
    if spec["foam"] > 0.35:
        vein = np.clip((1.0 - np.abs(2.0 * filaments - 1.0)) ** 1.9, 0.0, 1.0)
        foam = np.clip((0.52 * eddies + 0.48 * vein) * 1.1 - 0.16, 0.0, 1.0)
    elif spec["foam"] >= 0.18:
        wind_x = periodic_fbm(res, rng, 10.0, 56.0, 1.50)
        shear = 0.55 * wind_x + 0.45 * np.roll(wind_x, max(1, res // 19), axis=1)
        crest = np.clip((swell * 0.48 + cap * 0.34 + eddies * 0.18 - 0.52) * 3.1, 0.0, 1.0)
        lacy = np.clip((1.0 - np.abs(2.0 * shear - 1.0)) ** 1.65, 0.0, 1.0)
        foam = np.clip(crest * (0.28 + 0.92 * lacy), 0.0, 1.0)
    else:
        foam = np.clip((eddies - 0.72) * float(spec["foam"]) * 2.5, 0.0, 1.0)
    return h.astype(np.float32), foam.astype(np.float32)


def _crown_splash(rings: int = 24, segs: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vs, uvs, ts = [], [], []
    for ir in range(rings + 1):
        v = ir / float(rings)
        for isg in range(segs):
            u = isg / float(segs)
            ang = 2.0 * math.pi * u
            spikes = (0.5 + 0.5 * math.cos(10.0 * ang)) ** 3.2
            r = 0.34 + 0.42 * (v ** 1.15)
            vs.append([r * math.cos(ang), v * (0.62 + 0.78 * spikes), r * math.sin(ang)])
            uvs.append([u, v])
    n_out = len(vs)
    for ox, oy, oz in list(vs):
        rn = max(1e-5, math.hypot(ox, oz))
        sc = max(0.2, (rn - 0.045) / rn)
        vs.append([ox * sc, oy, oz * sc])
    uvs.extend(list(uvs))
    for ir in range(rings):
        for isg in range(segs):
            jn = (isg + 1) % segs
            a, b, c, d = ir * segs + isg, ir * segs + jn, (ir + 1) * segs + jn, (ir + 1) * segs + isg
            ts.extend([[a, b, c], [a, c, d], [n_out + a, n_out + c, n_out + b], [n_out + a, n_out + d, n_out + c]])
    pos = np.asarray(vs, dtype=np.float32)
    pos[:, 1] -= float(pos[:, 1].min())
    return pos, np.asarray(ts, dtype=np.int32), np.asarray(uvs, dtype=np.float32)


def _teardrop(rings: int = 24, segs: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vs, uvs, ts = [[0.0, 0.0, 0.0]], [[0.5, 0.0]], []
    for ir in range(1, rings):
        v = ir / float(rings)
        r = 0.16 * math.sin(v * math.pi) * (1.18 - 0.62 * (v ** 1.15))
        for isg in range(segs):
            ang = 2.0 * math.pi * isg / float(segs)
            vs.append([r * math.cos(ang), v * 0.42, r * math.sin(ang)])
            uvs.append([isg / float(segs), v])
    top = len(vs)
    vs.append([0.0, 0.42, 0.0])
    uvs.append([0.5, 1.0])
    for isg in range(segs):
        jn = (isg + 1) % segs
        ts.append([0, 1 + jn, 1 + isg])
        ts.append([1 + (rings - 2) * segs + isg, 1 + (rings - 2) * segs + jn, top])
    for ir in range(rings - 2):
        r0, r1 = 1 + ir * segs, 1 + (ir + 1) * segs
        for isg in range(segs):
            jn = (isg + 1) % segs
            ts.extend([[r0 + isg, r0 + jn, r1 + jn], [r0 + isg, r1 + jn, r1 + isg]])
    return np.asarray(vs, dtype=np.float32), np.asarray(ts, dtype=np.int32), np.asarray(uvs, dtype=np.float32)


def _build_flipbooks(flip_dir: Path, *, cell: int = 256, grid: int = 4, ue5: bool = False) -> list[str]:
    flip_dir.mkdir(parents=True, exist_ok=True)
    size = cell * grid
    yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32)
    ny, nx = (yy / cell) * 2.0 - 1.0, (xx / cell) * 2.0 - 1.0
    rad = np.sqrt(nx * nx + ny * ny)
    lace = periodic_fbm(cell, np.random.default_rng(420), 5.0, 32.0, 1.45)
    written: list[str] = []
    for name, is_foam in (("water_splash_4x4", False), ("water_foam_4x4", True)):
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        nrm_gl = np.full((size, size, 3), [128, 128, 255], dtype=np.uint8)
        for idx in range(grid * grid):
            t = idx / float(grid * grid - 1)
            fade = (1.0 - t ** 1.55) * min(1.0, 0.5 + t * 3.5)
            if is_foam:
                env = np.clip(1.0 - rad / (0.35 + 0.55 * (t ** 0.65)), 0.0, 1.0)
                fl = np.roll(lace, int(t * 24), axis=0)
                a = np.clip(env * (0.4 + 0.9 * (1.0 - np.abs(2.0 * fl - 1.0)) ** 1.4) * (1.0 - 0.85 * t), 0.0, 1.0)
            else:
                a = np.clip(1.0 - rad / (0.22 + 0.58 * t), 0.0, 1.0) ** 1.7 * fade
            r, c = divmod(idx, grid)
            y0, x0 = r * cell, c * cell
            tint = np.array([232, 245, 252], dtype=np.float32)
            rgba[y0 : y0 + cell, x0 : x0 + cell, :3] = np.clip(tint[None, None, :] * (0.85 + 0.15 * a[..., None]), 0, 255).astype(np.uint8)
            rgba[y0 : y0 + cell, x0 : x0 + cell, 3] = np.clip(a * 255.0, 0, 255).astype(np.uint8)
            nrm_gl[y0 : y0 + cell, x0 : x0 + cell] = height_to_normal_gl(a, 7.0)
        Image.fromarray(rgba).save(flip_dir / f"{name}_rgba.png")
        Image.fromarray(nrm_gl).save(flip_dir / f"{name}_normal_gl.png")
        written.extend([f"{name}_rgba.png", f"{name}_normal_gl.png"])
        if ue5:
            Image.fromarray(convert_normal_gl_to_dx(nrm_gl)).save(flip_dir / f"{name}_normal_dx.png")
            written.append(f"{name}_normal_dx.png")
    return written


def generate_water_kit(out_dir: Path, *, res: int = 2048, grid_n: int = 128, ue5: bool = False, flip_cell: int = 256) -> dict[str, Any]:
    out_dir = Path(out_dir)
    waters_dir = out_dir / "waters"
    mesh_dir = out_dir / "meshes"
    waters_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    sheet_tiles: list[tuple[str, Image.Image]] = []
    for spec in WATER_SPECS:
        rng = np.random.default_rng(int(spec["seed"]))
        h, foam = _gerstner_and_foam(res, rng, spec)
        p1 = periodic_fbm(res, rng, 5.0, 26.0, 1.65)
        caust = np.clip((1.0 - np.abs(2.0 * p1 - 1.0)) ** 5.0, 0.0, 1.0)
        sigma = np.array(spec["sigma"], dtype=np.float32)
        d_eff = np.maximum(0.02, float(spec["depth_m"]) * (0.86 + 0.28 * h))
        trans = np.exp(-sigma[None, None, :] * d_eff[..., None])
        bed = np.clip(np.array(spec["bed"], dtype=np.float32)[None, None, :] + float(spec["caustic"]) * 0.35 * caust[..., None], 0.0, 1.0)
        water_col = bed * trans + np.array(spec["deep"], dtype=np.float32)[None, None, :] * (1.0 - trans)
        albedo = np.clip(water_col * (1.0 - 0.85 * foam[..., None]) + np.array([0.92, 0.95, 0.97])[None, None, :] * (0.85 * foam[..., None]), 0.0, 1.0)
        rgh = np.clip(float(spec["rgh"]) + 0.42 * foam + 0.03 * (1.0 - h), 0.02, 0.72)

        alb_u8 = np.clip(albedo * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        nrm_gl = height_to_normal_gl(h, float(spec["n_str"]))
        wdir = waters_dir / spec["name"]
        wdir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(alb_u8).save(wdir / "albedo_beer_lambert.png")
        Image.fromarray(nrm_gl).save(wdir / "normal_gl.png")
        Image.fromarray(np.clip(rgh * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(wdir / "roughness.png")
        Image.fromarray(np.clip(h * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(wdir / "height_gerstner.png")
        Image.fromarray(np.clip(foam * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(wdir / "foam_mask.png")
        Image.fromarray(np.clip(caust * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(wdir / "caustics.png")
        if ue5:
            Image.fromarray(convert_normal_gl_to_dx(nrm_gl)).save(wdir / "normal_dx.png")

        lum = float((0.2126 * albedo[..., 0] + 0.7152 * albedo[..., 1] + 0.0722 * albedo[..., 2]).mean())
        sx, sy = measure_periodic_seam_diff(alb_u8)
        records.append({
            "name": spec["name"],
            "depth_m": float(spec["depth_m"]),
            "sigma_rgb_per_m": list(spec["sigma"]),
            "ue5_sigma_rgb_per_cm": [round(x * 0.01, 6) for x in spec["sigma"]],
            "mean_luminance": round(lum, 4),
            "normal_mean_z": round(float(nrm_gl[..., 2].mean()), 2),
            "seam_diff_x": sx,
            "seam_diff_y": sy,
        })
        im_h = Image.fromarray(alb_u8).resize((128, 128), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (256, 256))
        for yy in (0, 128):
            for xx in (0, 128):
                tile.paste(im_h, (xx, yy))
        sheet_tiles.append((spec["name"], tile))

    cols, rows = 3, math.ceil(len(sheet_tiles) / 3)
    sheet = Image.new("RGB", (cols * 266 + 10, rows * 280 + 10), (14, 18, 24))
    dr = ImageDraw.Draw(sheet)
    for i, (nm, tile) in enumerate(sheet_tiles):
        r, c = divmod(i, cols)
        x0, y0 = 10 + c * 266, 24 + r * 280
        sheet.paste(tile, (x0, y0))
        dr.text((x0 + 2, y0 - 15), f"{nm} (2x2)", fill=(230, 242, 255))
    sheet_path = out_dir / "water_2d_qa_sheet.png"
    sheet.save(sheet_path)

    meshes: list[dict[str, Any]] = []
    for name, fn, low_fn in (
        ("gerstner_swell", lambda: displaced_grid_sheet(grid_n, grid_n, 16.0, 16.0, "gerstner"), None),
        ("rapids_cascade", lambda: displaced_grid_sheet(grid_n, grid_n, 14.0, 14.0, "rapids"), None),
        ("breaking_wave", lambda: displaced_grid_sheet(grid_n, grid_n, 16.0, 10.0, "breaking_wave"), None),
        ("crown_splash", lambda: _crown_splash(24, 64), lambda: _crown_splash(1, 5)),
        ("droplet", lambda: _teardrop(24, 32), lambda: _teardrop(4, 5)),
    ):
        pos, tris, uvs = fn()
        write_obj(mesh_dir / f"{name}.obj", pos, tris, uvs)
        if ue5:
            export_ue5_obj(mesh_dir / f"{name}_ue5.obj", pos, tris, uvs)
        low_tris = 0
        if low_fn is not None:
            lp, lt, lu = low_fn()
            write_obj(mesh_dir / f"{name}_low.obj", lp, lt, lu)
            if ue5:
                export_ue5_obj(mesh_dir / f"{name}_low_ue5.obj", lp, lt, lu)
            low_tris = int(len(lt))
        meshes.append({"name": name, "triangles": int(len(tris)), "low_tris": low_tris, "min_y_m": round(float(pos[:, 1].min()), 6)})

    flipbooks = _build_flipbooks(out_dir / "flipbooks", cell=flip_cell, ue5=ue5)
    manifest = {
        "water_count": len(records),
        "mesh_count": len(meshes),
        "total_mesh_tris": sum(m["triangles"] for m in meshes),
        "ue5_exports": bool(ue5),
        "qa_sheet": str(sheet_path),
        "flipbooks": flipbooks,
        "waters": records,
        "meshes": meshes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate 6-depth Beer-Lambert water PBR, flipbooks, and wave meshes.")
    ap.add_argument("--out-dir", type=Path, default=Path("output/water"))
    ap.add_argument("--res", type=int, default=2048)
    ap.add_argument("--grid-n", type=int, default=128)
    ap.add_argument("--ue5", action="store_true", help="Also emit DirectX normal_dx.png and UE5 Z-up cm OBJ meshes.")
    args = ap.parse_args(argv)
    print(json.dumps(generate_water_kit(args.out_dir, res=args.res, grid_n=args.grid_n, ue5=args.ue5), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
