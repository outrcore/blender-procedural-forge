#!/usr/bin/env python3
"""Dual-tier sand particle & clump demo (Nanite heroes + 20-44 tri Niagara proxies + 4x4 SubUV)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pipeline.fast_mesh_numpy import merge_meshes, write_obj
from pipeline.pbr_tiling import height_to_normal_gl, periodic_fbm
from pipeline.unreal_export import convert_normal_gl_to_dx, export_ue5_obj


def _icosphere(subdiv: int, radius: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + math.sqrt(5.0)) * 0.5
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    tris = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    v = [np.array(p, dtype=np.float32) / math.sqrt(sum(c * c for c in p)) for p in verts]
    cache: dict[tuple[int, int], int] = {}

    def _mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            m = 0.5 * (v[a] + v[b])
            m /= max(1e-8, float(np.linalg.norm(m)))
            cache[key] = len(v)
            v.append(m)
        return cache[key]

    for _ in range(subdiv):
        nxt = []
        for a, b, c in tris:
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            nxt.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        tris = nxt
    pos = np.asarray(v, dtype=np.float32) * float(radius)
    return pos, np.asarray(tris, dtype=np.int32)


def _deform_grain(pos: np.ndarray, seed: int, aniso: tuple[float, float, float], sharp: float = 0.14) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = pos * np.array(aniso, dtype=np.float32)[None, :]
    n = p / np.maximum(1e-6, np.linalg.norm(p, axis=1, keepdims=True))
    disp = np.ones(len(p), dtype=np.float32)
    for _ in range(6):
        axis = rng.normal(size=3).astype(np.float32)
        axis /= max(1e-6, float(np.linalg.norm(axis)))
        freq = float(rng.uniform(2.0, 5.5))
        disp += sharp * np.cos(n @ axis * freq + float(rng.uniform(0.0, 6.28))) * 0.35
    p *= disp[:, None]
    p[:, 1] -= float(p[:, 1].min())
    return p


def _build_clump(seed: int, *, hero: bool) -> tuple[np.ndarray, np.ndarray]:
    if not hero:
        bp, bt = _icosphere(0, 0.48)
        return _deform_grain(bp, seed, (1.15, 0.85, 1.05), 0.22), bt
    rng = np.random.default_rng(seed)
    core_p, core_t = _icosphere(2, 0.42)
    core_p = _deform_grain(core_p, seed, (1.12, 0.86, 1.04), 0.20)
    center_y = float(core_p[:, 1].mean())
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = [(core_p, core_t, None)]
    for i in range(42):
        d = rng.normal(size=3).astype(np.float32)
        d /= max(1e-6, float(np.linalg.norm(d)))
        gp, gt = _icosphere(1, float(rng.uniform(0.055, 0.11)))
        gp = gp + np.array([d[0] * 0.38, center_y + d[1] * 0.30, d[2] * 0.36], dtype=np.float32)[None, :]
        parts.append((gp, gt, None))
    mp, mt, _ = merge_meshes(parts)
    mp[:, 1] -= float(mp[:, 1].min())
    return mp, mt


def _build_flipbooks(flip_dir: Path, *, cell: int = 256, grid: int = 4, ue5: bool = False) -> list[str]:
    flip_dir.mkdir(parents=True, exist_ok=True)
    size = cell * grid
    yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32)
    ny, nx = (yy / cell) * 2.0 - 1.0, (xx / cell) * 2.0 - 1.0
    rad = np.sqrt(nx * nx + ny * ny)
    rng = np.random.default_rng(707)
    noise = periodic_fbm(cell, rng, 3.0, 24.0, 1.55)
    written: list[str] = []

    for name, color, spray in (
        ("dust_puff_4x4", np.array([218, 192, 148], dtype=np.float32), False),
        ("spray_cluster_4x4", np.array([204, 174, 126], dtype=np.float32), True),
    ):
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        nrm_gl = np.full((size, size, 3), [128, 128, 255], dtype=np.uint8)
        for idx in range(grid * grid):
            t = idx / float(grid * grid - 1)
            fade = (1.0 - t ** 1.45) * min(1.0, 0.4 + t * 3.5)
            if spray:
                a = np.zeros((cell, cell), dtype=np.float32)
                sub_rng = np.random.default_rng(808)
                for _ in range(72):
                    ang = float(sub_rng.uniform(0.0, 2.0 * math.pi))
                    spd = float(sub_rng.uniform(0.18, 0.85))
                    gx = cell * 0.5 + math.cos(ang) * spd * t * cell * 0.40
                    gy = cell * 0.56 + math.sin(ang) * spd * t * cell * 0.30 + t * t * cell * 0.14
                    rg = float(sub_rng.uniform(2.0, 4.8))
                    x0, x1 = max(0, int(gx - rg - 1)), min(cell, int(gx + rg + 2))
                    y0, y1 = max(0, int(gy - rg - 1)), min(cell, int(gy + rg + 2))
                    if x0 < x1 and y0 < y1:
                        d2 = ((xx[y0:y1, x0:x1] - gx) ** 2 + (yy[y0:y1, x0:x1] - gy) ** 2) / max(0.5, rg * rg)
                        a[y0:y1, x0:x1] = np.maximum(a[y0:y1, x0:x1], np.clip(1.0 - d2, 0.0, 1.0) * fade)
            else:
                env = np.clip(1.0 - rad / (0.28 + 0.62 * (t ** 0.7)), 0.0, 1.0) ** 1.6
                a = np.clip(env * (0.45 + 0.75 * np.roll(noise, int(t * 20), axis=0)) * fade, 0.0, 1.0)
            r, c = divmod(idx, grid)
            y0, x0 = r * cell, c * cell
            rgba[y0 : y0 + cell, x0 : x0 + cell, :3] = np.clip(color[None, None, :] * (0.78 + 0.22 * a[..., None]), 0, 255).astype(np.uint8)
            rgba[y0 : y0 + cell, x0 : x0 + cell, 3] = np.clip(a * 255.0, 0, 255).astype(np.uint8)
            nrm_gl[y0 : y0 + cell, x0 : x0 + cell] = height_to_normal_gl(a, 7.0)

        p_rgba = flip_dir / f"{name}_rgba.png"
        p_gl = flip_dir / f"{name}_normal_gl.png"
        Image.fromarray(rgba).save(p_rgba)
        Image.fromarray(nrm_gl).save(p_gl)
        written.extend([p_rgba.name, p_gl.name])
        if ue5:
            p_dx = flip_dir / f"{name}_normal_dx.png"
            Image.fromarray(convert_normal_gl_to_dx(nrm_gl)).save(p_dx)
            written.append(p_dx.name)
    return written


def generate_sand_particles_pack(out_dir: Path, *, ue5: bool = False, flip_cell: int = 256) -> dict[str, Any]:
    out_dir = Path(out_dir)
    hero_dir = out_dir / "hero"
    low_dir = out_dir / "instanced_low"
    flip_dir = out_dir / "flipbooks"
    specs = (
        ("grain_quartz_hero", "grain", 2, (1.15, 0.92, 0.85), 301),
        ("grain_feldspar_angular", "grain", 2, (1.28, 0.78, 0.90), 302),
        ("grain_amber_iron", "grain", 2, (1.02, 0.95, 1.08), 303),
        ("clump_damp_a", "clump", 0, (1.1, 0.88, 1.0), 304),
        ("clump_damp_b", "clump", 0, (1.0, 0.92, 1.15), 305),
        ("pebble_river_granite", "grain", 2, (1.35, 0.65, 1.05), 306),
    )
    items: list[dict[str, Any]] = []
    for name, kind, sub, aniso, seed in specs:
        if kind == "clump":
            hp, ht = _build_clump(seed, hero=True)
            lp, lt = _build_clump(seed, hero=False)
        else:
            bp, ht = _icosphere(sub, 0.5)
            hp = _deform_grain(bp, seed, aniso)
            sp, lt = _icosphere(0, 0.48)
            lp = _deform_grain(sp, seed, aniso)
        write_obj(hero_dir / f"{name}.obj", hp, ht)
        write_obj(low_dir / f"{name}_low.obj", lp, lt)
        ue_hero = str(export_ue5_obj(hero_dir / f"{name}_ue5.obj", hp, ht)) if ue5 else None
        ue_low = str(export_ue5_obj(low_dir / f"{name}_low_ue5.obj", lp, lt)) if ue5 else None
        items.append({
            "name": name,
            "hero_tris": int(len(ht)),
            "instanced_low_tris": int(len(lt)),
            "min_y_m": round(float(hp[:, 1].min()), 6),
            "ue5_hero_obj": ue_hero,
            "ue5_low_obj": ue_low,
        })
    flipbooks = _build_flipbooks(flip_dir, cell=flip_cell, ue5=ue5)
    manifest = {
        "particle_count": len(items),
        "max_instanced_low_tris": max(i["instanced_low_tris"] for i in items),
        "flipbooks": flipbooks,
        "ue5_exports": bool(ue5),
        "particles": items,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate dual-tier sand particles and 4x4 SubUV flipbooks.")
    ap.add_argument("--out-dir", type=Path, default=Path("output/sand_particles"))
    ap.add_argument("--ue5", action="store_true", help="Also emit UE5 Z-up cm OBJ and DirectX flipbook normals.")
    args = ap.parse_args(argv)
    print(json.dumps(generate_sand_particles_pack(args.out_dir, ue5=args.ue5), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
