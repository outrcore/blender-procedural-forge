#!/usr/bin/env python3
"""Six-variety seamless PBR sand generator (Blender OpenGL & Unreal Engine 5 DirectX/ORM).

Uses strictly periodic FFT fBM, asymmetric Bagnold aeolian wind ripples with
domain-warped bifurcations, Lekner-Dorf wet darkening, and sparse quartz glints.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from pipeline.pbr_tiling import height_to_normal_gl, measure_periodic_seam_diff, periodic_fbm
from pipeline.unreal_export import convert_normal_gl_to_dx, pack_orm_texture

SAND_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "play_sand_dry", "base": (0.83, 0.75, 0.59), "trough": (0.70, 0.61, 0.46), "rgh": (0.76, 0.89), "ripples": 0, "n_str": 10.0, "glint": 0.012, "seed": 101},
    {"name": "play_sand_damp", "base": (0.56, 0.46, 0.32), "trough": (0.41, 0.32, 0.21), "rgh": (0.36, 0.53), "ripples": 0, "n_str": 12.0, "glint": 0.008, "seed": 102},
    {"name": "desert_wind_ripples", "base": (0.84, 0.69, 0.47), "trough": (0.68, 0.51, 0.31), "rgh": (0.74, 0.86), "ripples": 11, "n_str": 18.0, "glint": 0.015, "seed": 103},
    {"name": "wet_beach_sand", "base": (0.51, 0.44, 0.34), "trough": (0.35, 0.29, 0.22), "rgh": (0.14, 0.26), "ripples": 6, "n_str": 9.0, "glint": 0.025, "seed": 104},
    {"name": "river_gravel_sand", "base": (0.58, 0.54, 0.46), "trough": (0.38, 0.35, 0.30), "rgh": (0.58, 0.89), "ripples": 0, "n_str": 22.0, "glint": 0.016, "seed": 105},
    {"name": "red_iron_sand", "base": (0.68, 0.35, 0.22), "trough": (0.46, 0.20, 0.12), "rgh": (0.78, 0.88), "ripples": 9, "n_str": 17.0, "glint": 0.013, "seed": 106},
)


def _bagnold_ripples(res: int, rng: np.random.Generator, freq_y: int, skew: float = 0.38) -> np.ndarray:
    y = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)[:, None]
    warp = periodic_fbm(res, rng, 1.0, 6.0, 2.0) - 0.5
    bifur = periodic_fbm(res, rng, 1.0, 4.0, 1.7) - 0.5
    p_mod = np.mod(freq_y * y + 0.42 * warp + 0.25 * bifur, 1.0)
    stoss = np.clip(p_mod / max(0.05, 1.0 - skew), 0.0, 1.0)
    lee = np.clip((1.0 - p_mod) / max(0.05, skew), 0.0, 1.0)
    wave = np.where(p_mod < (1.0 - skew), stoss ** 0.78, lee ** 1.35)
    env = 0.55 + 0.45 * periodic_fbm(res, rng, 1.0, 5.0, 1.9)
    return (wave * env).astype(np.float32)


def generate_sand_pbr_pack(out_dir: Path, *, res: int = 2048, ue5: bool = False) -> dict[str, Any]:
    out_dir = Path(out_dir)
    sands_root = out_dir / "sands"
    sands_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    sheet_tiles: list[tuple[str, Image.Image]] = []

    for spec in SAND_SPECS:
        rng = np.random.default_rng(int(spec["seed"]))
        fine = periodic_fbm(res, rng, max(8.0, res / 18.0), max(24.0, res / 3.0), 1.05)
        med = periodic_fbm(res, rng, 4.0, max(12.0, res / 16.0), 1.55)
        if spec["ripples"] > 0:
            rip = _bagnold_ripples(res, rng, int(spec["ripples"]))
            height = np.clip(0.58 * rip + 0.26 * med + 0.16 * fine, 0.0, 1.0)
        else:
            height = np.clip(0.45 * med + 0.55 * fine, 0.0, 1.0)

        base_c = np.array(spec["base"], dtype=np.float32)[None, None, :]
        trough_c = np.array(spec["trough"], dtype=np.float32)[None, None, :]
        albedo = np.clip(trough_c + (base_c - trough_c) * (0.35 + 0.65 * height[..., None]) + (fine[..., None] - 0.5) * 0.06, 0.0, 1.0)
        r_lo, r_hi = spec["rgh"]
        rough = np.clip(r_lo + (r_hi - r_lo) * (1.0 - 0.55 * height + 0.35 * (fine - 0.5)), r_lo, r_hi)
        ao = np.clip(0.62 + 0.38 * height, 0.45, 1.0)
        glint_raw = rng.random((res, res), dtype=np.float32)
        glint = (glint_raw > (1.0 - float(spec["glint"]))).astype(np.float32) * (0.5 + 0.5 * fine)

        alb_u8 = np.clip(albedo * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        nrm_gl = height_to_normal_gl(height, float(spec["n_str"]))
        rgh_u8 = np.clip(rough * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        h_u8 = np.clip(height * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        ao_u8 = np.clip(ao * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        glint_u8 = np.clip(glint * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

        sdir = sands_root / spec["name"]
        sdir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(alb_u8).save(sdir / "albedo.png")
        Image.fromarray(nrm_gl).save(sdir / "normal_gl.png")
        Image.fromarray(rgh_u8).save(sdir / "roughness.png")
        Image.fromarray(h_u8).save(sdir / "height.png")
        Image.fromarray(ao_u8).save(sdir / "ao.png")
        Image.fromarray(glint_u8).save(sdir / "glint_mask.png")
        if ue5:
            Image.fromarray(convert_normal_gl_to_dx(nrm_gl)).save(sdir / "normal_dx.png")
            Image.fromarray(pack_orm_texture(ao_u8, rgh_u8, 0.0)).save(sdir / "orm.png")

        seam_x, seam_y = measure_periodic_seam_diff(alb_u8)
        records.append({
            "name": spec["name"],
            "resolution": [res, res],
            "roughness_mean": round(float(rough.mean()), 4),
            "normal_mean_z": round(float(nrm_gl[..., 2].mean()), 2),
            "glint_frac": round(float((glint > 0.1).mean()), 4),
            "seam_diff_x": seam_x,
            "seam_diff_y": seam_y,
            "ue5_maps": bool(ue5),
        })
        im_half = Image.fromarray(alb_u8).resize((128, 128), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (256, 256))
        for yy in (0, 128):
            for xx in (0, 128):
                tile.paste(im_half, (xx, yy))
        sheet_tiles.append((spec["name"], tile))

    # 3x2 tiled 2D QA contact sheet
    cols, rows = 3, math.ceil(len(sheet_tiles) / 3)
    sheet = Image.new("RGB", (cols * 266 + 10, rows * 280 + 10), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (name, tile) in enumerate(sheet_tiles):
        r, c = divmod(i, cols)
        x0, y0 = 10 + c * 266, 24 + r * 280
        sheet.paste(tile, (x0, y0))
        draw.text((x0 + 2, y0 - 15), f"{name} (2x2)", fill=(235, 240, 248))
    sheet_path = out_dir / "sands_2d_qa_sheet.png"
    sheet.save(sheet_path)

    manifest = {
        "resolution": [res, res],
        "sand_count": len(records),
        "ue5_exports": bool(ue5),
        "qa_sheet": str(sheet_path),
        "sands": records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate 6 seamless PBR sand texture sets.")
    ap.add_argument("--out-dir", type=Path, default=Path("output/sands"))
    ap.add_argument("--res", type=int, default=2048)
    ap.add_argument("--ue5", action="store_true", help="Also emit DirectX normal_dx.png and packed orm.png.")
    args = ap.parse_args(argv)
    m = generate_sand_pbr_pack(args.out_dir, res=args.res, ue5=args.ue5)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
