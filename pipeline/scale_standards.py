"""Canonical 1:1 metric scale anchors and Y-up mesh bounds validator.

Authoring convention:
  - Right-handed Y-up coordinate space, ``1.0 Blender unit = 1.0 meter``.
  - Every grounded asset rests flush on ``minY = 0.0``.
  - Unreal Engine 5 uses ``1.0 meter = 100.0 cm`` (Z-up).
"""

from __future__ import annotations

from typing import Any

import numpy as np

BLENDER_UNIT_TO_METERS: float = 1.0
UE5_UNITS_PER_METER: float = 100.0

HUMAN_HEIGHT_M: float = 1.80
DOOR_HEIGHT_M: float = 2.20
HANDRAIL_HEIGHT_M: float = 1.10
STAIR_RISER_M: float = 0.18
STORY_HEIGHT_M: float = 4.0
ROAD_WIDTH_M: float = 8.0
MODULAR_FOOTPRINTS_M: tuple[float, float, float] = (16.0, 32.0, 64.0)

INSTANCE_SCALE_MIN: float = 0.8
INSTANCE_SCALE_MAX: float = 1.4


def validate_mesh_bounds(
    positions: np.ndarray,
    *,
    ground_tol_m: float = 1e-3,
    max_extent_m: float | None = None,
) -> dict[str, Any]:
    """Validate finite coordinates, Y-up grounding (``minY = 0``), and bounding size."""
    arr = np.asarray(positions, dtype=np.float32)
    errors: list[str] = []
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        return {"valid": False, "errors": [f"Expected (N, 3) positions array, got {arr.shape}"]}
    if not bool(np.all(np.isfinite(arr))):
        return {"valid": False, "errors": ["Mesh contains NaN or Inf vertex coordinates"]}

    bmin = arr.min(axis=0)
    bmax = arr.max(axis=0)
    size = bmax - bmin
    grounded = abs(float(bmin[1])) <= float(ground_tol_m)
    if not grounded:
        errors.append(f"Asset not grounded: minY={float(bmin[1]):.5f} m (tolerance +/-{ground_tol_m} m)")
    if float(np.max(size)) <= 1e-6:
        errors.append("Mesh has degenerate zero extent")
    if max_extent_m is not None and float(np.max(size)) > float(max_extent_m):
        errors.append(f"Extent {float(np.max(size)):.3f} m exceeds limit {max_extent_m} m")

    return {
        "valid": len(errors) == 0,
        "grounded": grounded,
        "vertex_count": int(len(arr)),
        "min_xyz_m": [round(float(v), 5) for v in bmin],
        "max_xyz_m": [round(float(v), 5) for v in bmax],
        "size_xyz_m": [round(float(v), 5) for v in size],
        "size_ue5_cm": [round(float(v) * UE5_UNITS_PER_METER, 2) for v in size],
        "errors": errors,
    }
