#!/usr/bin/env python3
"""Procedural allometric conifer demo (pure NumPy, Blender & UE5 ready).

Implements:
  - 5-lobe fluted root buttress flare near ground level
  - Da Vinci pipe-model branch tapering (parent radius^2 ~ sum child radius^2)
  - 137.5077 deg golden-angle phyllotaxis branch whorls
  - Drooping compound needle fronds grounded at minY = 0.0
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.fast_mesh_numpy import merge_meshes, write_obj
from pipeline.scale_standards import validate_mesh_bounds
from pipeline.unreal_export import export_ue5_obj

GOLDEN_ANGLE_RAD = math.radians(137.5077)


def _tube_mesh(
    pts: np.ndarray,
    radii: np.ndarray,
    segs: int = 10,
    *,
    flute_amp: float = 0.0,
    flute_count: int = 5,
    flute_falloff_y: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vs, uvs, ts = [], [], []
    n_rings = len(pts)
    for ir in range(n_rings):
        if ir == 0:
            tang = pts[1] - pts[0]
        elif ir == n_rings - 1:
            tang = pts[-1] - pts[-2]
        else:
            tang = pts[ir + 1] - pts[ir - 1]
        tang = tang / max(1e-6, float(np.linalg.norm(tang)))
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(tang[0])) < 0.85 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        u_ax = np.cross(tang, ref)
        u_ax /= max(1e-6, float(np.linalg.norm(u_ax)))
        v_ax = np.cross(tang, u_ax)
        y = float(pts[ir, 1])
        flare = 1.0 + flute_amp * math.exp(-max(0.0, y) / max(0.2, flute_falloff_y))
        for isg in range(segs):
            ang = 2.0 * math.pi * isg / float(segs)
            flute = 1.0 + (0.34 * flute_amp * math.exp(-max(0.0, y) / max(0.2, flute_falloff_y)) * math.cos(flute_count * ang))
            r = float(radii[ir]) * flare * flute
            p = pts[ir] + (u_ax * math.cos(ang) + v_ax * math.sin(ang)) * r
            vs.append(p)
            uvs.append([isg / float(segs), ir / max(1.0, float(n_rings - 1))])
    for ir in range(n_rings - 1):
        r0, r1 = ir * segs, (ir + 1) * segs
        for isg in range(segs):
            jn = (isg + 1) % segs
            ts.append([r0 + isg, r0 + jn, r1 + jn])
            ts.append([r0 + isg, r1 + jn, r1 + isg])
    return np.asarray(vs, dtype=np.float32), np.asarray(ts, dtype=np.int32), np.asarray(uvs, dtype=np.float32)


def _frond_card(origin: np.ndarray, dir_vec: np.ndarray, length: float, width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = dir_vec / max(1e-6, float(np.linalg.norm(dir_vec)))
    side = np.cross(d, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    if float(np.linalg.norm(side)) < 1e-4:
        side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        side /= float(np.linalg.norm(side))
    up = np.cross(side, d)
    segs = 4
    vs, uvs, ts = [], [], []
    for i in range(segs + 1):
        t = i / float(segs)
        droop = -0.22 * length * (t * t)
        w = width * math.sin(max(0.05, t) * math.pi * 0.92)
        c = origin + d * (t * length) + up * droop
        vs.extend([c - side * w, c + up * (0.08 * w), c + side * w])
        uvs.extend([[0.0, t], [0.5, t], [1.0, t]])
    for i in range(segs):
        a, b = i * 3, (i + 1) * 3
        ts.extend([[a, a + 1, b + 1], [a, b + 1, b], [a + 1, a + 2, b + 2], [a + 1, b + 2, b + 1]])
    return np.asarray(vs, dtype=np.float32), np.asarray(ts, dtype=np.int32), np.asarray(uvs, dtype=np.float32)


def generate_allometric_conifer(
    out_dir: Path,
    *,
    height_m: float = 24.0,
    whorl_tiers: int = 16,
    seed: int = 101,
    ue5: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []

    trunk_steps = 28
    t_vals = np.linspace(0.0, 1.0, trunk_steps, dtype=np.float32)
    trunk_pts = np.stack([
        0.18 * np.sin(t_vals * math.pi * 1.4),
        t_vals * height_m,
        0.14 * np.cos(t_vals * math.pi * 1.1) - 0.14,
    ], axis=-1)
    trunk_rad = (0.58 * ((1.0 - 0.88 * t_vals) ** 1.15)).astype(np.float32)
    parts.append(_tube_mesh(trunk_pts, trunk_rad, segs=16, flute_amp=0.58, flute_count=5, flute_falloff_y=1.9))

    branch_count = 0
    frond_count = 0
    angle_acc = 0.0
    for tier in range(whorl_tiers):
        u = (tier + 1) / float(whorl_tiers + 1)
        y_base = height_m * (0.20 + 0.74 * u)
        envelope = (1.0 - u) ** 0.78
        n_limbs = max(3, int(round(6 - 2.5 * u)))
        b_len = height_m * (0.09 + 0.24 * envelope)
        idx = int(min(trunk_steps - 1, max(0, round(u * (trunk_steps - 1)))))
        origin = trunk_pts[idx].copy()
        origin[1] = y_base
        # Da Vinci pipe-model scaling across whorl children
        r_parent = float(trunk_rad[idx])
        r_limb0 = max(0.035, r_parent / math.sqrt(float(n_limbs) * 2.1))
        for k in range(n_limbs):
            angle_acc += GOLDEN_ANGLE_RAD + float(rng.uniform(-0.08, 0.08))
            ca, sa = math.cos(angle_acc), math.sin(angle_acc)
            pitch = -0.20 + 0.42 * u
            pts = np.array([
                origin + np.array([ca * b_len * s, b_len * (pitch * s - 0.28 * s * s * envelope), sa * b_len * s], dtype=np.float32)
                for s in np.linspace(0.0, 1.0, 6, dtype=np.float32)
            ], dtype=np.float32)
            rads = np.linspace(r_limb0, max(0.012, r_limb0 * 0.16), 6, dtype=np.float32)
            parts.append(_tube_mesh(pts, rads, segs=6))
            branch_count += 1
            for fi in range(1, 6):
                p0 = pts[fi]
                tang = pts[fi] - pts[fi - 1]
                for side_sgn in (-1.0, 1.0):
                    perp = np.array([-sa * side_sgn, 0.18, ca * side_sgn], dtype=np.float32)
                    fdir = 0.55 * (tang / max(1e-5, float(np.linalg.norm(tang)))) + 0.45 * perp
                    fl = (0.65 + 0.55 * envelope) * float(rng.uniform(0.82, 1.18))
                    parts.append(_frond_card(p0, fdir, length=fl, width=0.34 * fl))
                    frond_count += 1

    pos, tris, uvs = merge_meshes(parts)
    pos[:, 1] -= float(pos[:, 1].min())
    bounds = validate_mesh_bounds(pos)

    out_dir = Path(out_dir)
    obj_path = write_obj(out_dir / "allometric_conifer.obj", pos, tris, uvs)
    ue5_path = None
    if ue5:
        ue5_path = str(export_ue5_obj(out_dir / "allometric_conifer_ue5.obj", pos, tris, uvs))

    meta = {
        "name": "allometric_conifer",
        "height_m": round(float(height_m), 3),
        "vertices": int(len(pos)),
        "triangles": int(len(tris)),
        "branches": branch_count,
        "fronds": frond_count,
        "phyllotaxis_deg": 137.5077,
        "obj_path": str(obj_path),
        "ue5_obj_path": ue5_path,
        "bounds": bounds,
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a procedural allometric conifer mesh.")
    ap.add_argument("--out-dir", type=Path, default=Path("output/conifer"))
    ap.add_argument("--height", type=float, default=24.0)
    ap.add_argument("--tiers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--ue5", action="store_true", help="Also emit Unreal Engine 5 Z-up cm OBJ.")
    args = ap.parse_args(argv)
    meta = generate_allometric_conifer(args.out_dir, height_m=args.height, whorl_tiers=args.tiers, seed=args.seed, ue5=args.ue5)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
