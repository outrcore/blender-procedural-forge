"""Unreal Engine 5 export conversion helpers.

Provides:
  - OpenGL (+Y up) to DirectX (-Y up) normal map green-channel conversion.
  - Channel-packed ORM mask creation (R=AO, G=Roughness, B=Metallic).
  - Right-handed Y-up (meters) to Unreal Engine 5 Z-up (centimeters) conversion.
  - Direct UE5-scaled OBJ export (import with Uniform Scale = 1.0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeline.scale_standards import UE5_UNITS_PER_METER


def convert_normal_gl_to_dx(normal_gl: np.ndarray) -> np.ndarray:
    """Flip the green channel of an OpenGL uint8 RGB normal map to DirectX format."""
    arr = np.asarray(normal_gl, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3+) normal map, got {arr.shape}")
    out = arr.copy()
    out[..., 1] = (255 - out[..., 1].astype(np.int32)).clip(0, 255).astype(np.uint8)
    return out


def pack_orm_texture(
    ao: np.ndarray,
    roughness: np.ndarray,
    metallic: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Pack linear AO, Roughness, and Metallic into an RGB uint8 ORM texture."""
    ao_arr = np.asarray(ao, dtype=np.float32)
    rgh_arr = np.asarray(roughness, dtype=np.float32)
    if ao_arr.max(initial=0.0) > 1.5:
        ao_arr = ao_arr / 255.0
    if rgh_arr.max(initial=0.0) > 1.5:
        rgh_arr = rgh_arr / 255.0
    if ao_arr.shape != rgh_arr.shape:
        raise ValueError(f"AO shape {ao_arr.shape} != Roughness shape {rgh_arr.shape}")

    if isinstance(metallic, (int, float)):
        met_arr = np.full_like(ao_arr, float(metallic), dtype=np.float32)
    else:
        met_arr = np.asarray(metallic, dtype=np.float32)
        if met_arr.max(initial=0.0) > 1.5:
            met_arr = met_arr / 255.0
    stacked = np.stack([ao_arr, rgh_arr, met_arr], axis=-1)
    return np.clip(stacked * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def convert_yup_meters_to_ue5_zup_cm(positions: np.ndarray) -> np.ndarray:
    """Convert Y-up meter coordinates ``(x, y, z)`` to UE5 Z-up centimeters ``(x, z, y) * 100``."""
    arr = np.asarray(positions, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) positions, got {arr.shape}")
    out = np.empty_like(arr, dtype=np.float32)
    out[:, 0] = arr[:, 0] * UE5_UNITS_PER_METER
    out[:, 1] = arr[:, 2] * UE5_UNITS_PER_METER
    out[:, 2] = arr[:, 1] * UE5_UNITS_PER_METER
    return out


def export_ue5_obj(
    path: Path,
    positions_yup_m: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray | None = None,
    *,
    flip_winding: bool = True,
) -> Path:
    """Write a Z-up centimeter OBJ suitable for direct Unreal Engine 5 import."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pos_ue = convert_yup_meters_to_ue5_zup_cm(positions_yup_m)
    t_arr = np.asarray(tris, dtype=np.int32)
    if flip_winding:
        t_arr = t_arr[:, [0, 2, 1]]

    lines = [
        "# Exported for Unreal Engine 5 (Z-up, 1 unit = 1 cm, Import Uniform Scale = 1.0)",
    ]
    lines.extend(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" for v in pos_ue)
    if uvs is not None:
        uv_arr = np.asarray(uvs, dtype=np.float32)
        lines.extend(f"vt {uv[0]:.5f} {uv[1]:.5f}" for uv in uv_arr)
        lines.extend(
            f"f {t[0] + 1}/{t[0] + 1} {t[1] + 1}/{t[1] + 1} {t[2] + 1}/{t[2] + 1}"
            for t in t_arr
        )
    else:
        lines.extend(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}" for t in t_arr)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p
