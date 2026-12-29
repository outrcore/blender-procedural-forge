#!/usr/bin/env python3
"""Post-bevel micro-detail demo: chamfered utility rover & modular crenellated wall.

Demonstrates layering crisp small hardware details (louvers, tow hooks, light bars,
merlon coping caps, arrow-slit frames) *after* the global chamfer pass, using
vectorized NumPy geometry grounded at ``minY = 0.0``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.fast_mesh_numpy import chamfered_box_batch, merge_meshes, write_obj
from pipeline.material_optics import MEASURED_PBR_CATALOG
from pipeline.scale_standards import validate_mesh_bounds
from pipeline.unreal_export import export_ue5_obj


def build_utility_rover() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 1:1 metric utility rover with post-bevel louvers, rack & bumper details."""
    centers = [
        [0.0, 0.72, 0.0],    # chassis hull
        [0.0, 1.32, -0.35],  # cab
        [0.0, 0.45, 1.35],   # front bumper
        [0.0, 0.45, -1.35],  # rear bumper
    ]
    sizes = [
        [1.75, 0.62, 2.65],
        [1.56, 0.68, 1.35],
        [1.82, 0.24, 0.28],
        [1.82, 0.24, 0.28],
    ]
    parts = [chamfered_box_batch(np.array(centers), np.array(sizes), bevel=0.05)]

    # 4 wheel arches/blocks grounded to minY = 0.0
    w_centers = [[-0.86, 0.36, 0.85], [0.86, 0.36, 0.85], [-0.86, 0.36, -0.85], [0.86, 0.36, -0.85]]
    w_sizes = [[0.34, 0.72, 0.72]] * 4
    parts.append(chamfered_box_batch(np.array(w_centers), np.array(w_sizes), bevel=0.08))

    # Post-bevel micro-details: hood cooling louvers, roof light bar, tow shackles
    detail_c = [[0.0, 1.06, 0.62 + i * 0.12] for i in range(5)]
    detail_s = [[0.92, 0.04, 0.06]] * 5
    detail_c += [[0.0, 1.72, 0.22], [-0.52, 0.44, 1.52], [0.52, 0.44, 1.52]]
    detail_s += [[1.18, 0.10, 0.14], [0.10, 0.14, 0.12], [0.10, 0.14, 0.12]]
    parts.append(chamfered_box_batch(np.array(detail_c), np.array(detail_s), bevel=0.01))

    pos, tris, uvs = merge_meshes(parts)
    pos[:, 1] -= float(pos[:, 1].min())
    return pos, tris, uvs


def build_crenellated_wall_module() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 4 m modular crenellated fortification wall with staggered masonry & coping caps."""
    centers = [[0.0, 1.4, 0.0]]
    sizes = [[4.0, 2.8, 0.9]]
    # Merlons + coping caps
    for i in range(4):
        x = -1.5 + i * 1.0
        centers.extend([[x, 3.15, 0.0], [x, 3.53, 0.0]])
        sizes.extend([[0.58, 0.70, 0.92], [0.66, 0.08, 1.02]])
    # Post-bevel staggered masonry relief courses
    for row in range(5):
        y = 0.32 + row * 0.50
        off = 0.28 if row % 2 else -0.28
        for col in range(4):
            x = -1.35 + col * 0.90 + off * 0.5
            centers.append([x, y, 0.47])
            sizes.append([0.62, 0.36, 0.07])
    pos, tris, uvs = chamfered_box_batch(np.array(centers), np.array(sizes), bevel=0.025)
    pos[:, 1] -= float(pos[:, 1].min())
    return pos, tris, uvs


def generate_modular_props(out_dir: Path, *, ue5: bool = False) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets: list[dict[str, Any]] = []
    for name, fn, mat_key in (
        ("utility_rover", build_utility_rover, "molded_hdpe_plastic"),
        ("crenellated_wall_4m", build_crenellated_wall_module, "weathered_concrete"),
    ):
        pos, tris, uvs = fn()
        obj_p = write_obj(out_dir / f"{name}.obj", pos, tris, uvs)
        ue5_p = str(export_ue5_obj(out_dir / f"{name}_ue5.obj", pos, tris, uvs)) if ue5 else None
        assets.append({
            "name": name,
            "vertices": int(len(pos)),
            "triangles": int(len(tris)),
            "material_preset": mat_key,
            "material_params": MEASURED_PBR_CATALOG[mat_key],
            "obj_path": str(obj_p),
            "ue5_obj_path": ue5_p,
            "bounds": validate_mesh_bounds(pos),
        })
    manifest = {"prop_count": len(assets), "ue5_exports": bool(ue5), "props": assets}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate post-bevel modular prop demos.")
    ap.add_argument("--out-dir", type=Path, default=Path("output/modular_props"))
    ap.add_argument("--ue5", action="store_true", help="Also emit UE5 Z-up cm OBJ files.")
    args = ap.parse_args(argv)
    print(json.dumps(generate_modular_props(args.out_dir, ue5=args.ue5), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
