"""Vectorized NumPy geometry builders and fast Blender ``foreach_set`` uploader.

Builds chamfered hard-surface blocks, solid boxes, palmate foliage fronds, and
displaced wave sheets in contiguous NumPy arrays for high throughput.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

_SOLID_BOX_CORNERS = np.array(
    [
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
    ],
    dtype=np.float32,
)
_SOLID_BOX_TRIS = np.array(
    [
        [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ],
    dtype=np.int32,
)
_CHAMFER_SIGNS = np.array(
    [[sx, sy, sz] for sz in (-1.0, 1.0) for sy in (-1.0, 1.0) for sx in (-1.0, 1.0)],
    dtype=np.float32,
)
_CHAMFER_QUADS: tuple[tuple[int, int, int, int], ...] = (
    (0, 6, 9, 3), (12, 15, 21, 18), (1, 4, 16, 13), (7, 19, 22, 10), (2, 14, 20, 8), (5, 11, 23, 17),
    (1, 13, 14, 2), (5, 17, 16, 4), (8, 20, 19, 7), (10, 22, 23, 11),
    (0, 2, 8, 6), (5, 3, 9, 11), (14, 12, 18, 20), (15, 17, 23, 21),
    (1, 0, 3, 4), (6, 7, 10, 9), (12, 13, 16, 15), (19, 18, 21, 22),
)
_CHAMFER_TRIS = np.array(
    [t for a, b, c, d in _CHAMFER_QUADS for t in ((a, b, c), (a, c, d))]
    + [
        (3 * q, 3 * q + 1, 3 * q + 2)
        if ((-1 if (q & 1) == 0 else 1) * (-1 if (q & 2) == 0 else 1) * (-1 if (q & 4) == 0 else 1)) < 0
        else (3 * q, 3 * q + 2, 3 * q + 1)
        for q in range(8)
    ],
    dtype=np.int32,
)


def compute_vertex_normals(positions: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals for a triangle mesh."""
    pos = np.asarray(positions, dtype=np.float32)
    tri = np.asarray(tris, dtype=np.int32)
    nrm = np.zeros_like(pos, dtype=np.float32)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    for k in range(3):
        np.add.at(nrm, tri[:, k], fn)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    ok = ln[:, 0] > 1e-8
    nrm[ok] /= ln[ok]
    nrm[~ok] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return nrm


def merge_meshes(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate ``(positions, tris, uvs)`` tuples into a single mesh."""
    ps, ts, us = [], [], []
    offset = 0
    for p, t, u in parts:
        p_arr = np.asarray(p, dtype=np.float32)
        t_arr = np.asarray(t, dtype=np.int32) + offset
        u_arr = np.zeros((len(p_arr), 2), dtype=np.float32) if u is None else np.asarray(u, dtype=np.float32)
        ps.append(p_arr)
        ts.append(t_arr)
        us.append(u_arr)
        offset += len(p_arr)
    return np.concatenate(ps, axis=0), np.concatenate(ts, axis=0), np.concatenate(us, axis=0)


def solid_box_batch(centers: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized creation of ``N`` axis-aligned boxes (8 verts, 12 tris each)."""
    c = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    s = np.asarray(sizes, dtype=np.float32).reshape(-1, 3)
    n = len(c)
    verts = (c[:, None, :] + _SOLID_BOX_CORNERS[None, :, :] * s[:, None, :]).reshape(-1, 3)
    base_idx = (np.arange(n, dtype=np.int32) * 8)[:, None, None]
    tris = (_SOLID_BOX_TRIS[None, :, :] + base_idx).reshape(-1, 3)
    uv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), (n, 1))
    return verts, tris, uv


def chamfered_box_batch(
    centers: np.ndarray,
    sizes: np.ndarray,
    bevel: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized creation of ``N`` chamfered boxes (24 verts, 44 tris each)."""
    c = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    s = np.asarray(sizes, dtype=np.float32).reshape(-1, 3)
    half = 0.5 * s
    b = np.minimum(np.full_like(half, float(bevel)), 0.35 * half.min(axis=1, keepdims=True))
    inner = np.maximum(half - b, 1e-5)

    local = np.zeros((len(c), 8, 3, 3), dtype=np.float32)
    for axis in range(3):
        pt = _CHAMFER_SIGNS[None, :, :] * inner[:, None, :]
        pt[:, :, axis] = _CHAMFER_SIGNS[None, :, axis] * half[:, None, axis]
        local[:, :, axis, :] = pt
    verts = (c[:, None, :] + local.reshape(len(c), 24, 3)).reshape(-1, 3)
    base_idx = (np.arange(len(c), dtype=np.int32) * 24)[:, None, None]
    tris = (_CHAMFER_TRIS[None, :, :] + base_idx).reshape(-1, 3)
    uv = np.zeros((len(verts), 2), dtype=np.float32)
    uv[:, 0] = (verts[:, 0] + verts[:, 2]) * 0.5
    uv[:, 1] = verts[:, 1] * 0.5
    return verts, tris, uv


def displaced_grid_sheet(
    nx: int,
    nz: int,
    size_x: float,
    size_z: float,
    mode: str = "gerstner",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a high-resolution Y-up wave/terrain sheet grounded at ``minY = 0.0``."""
    xs = np.linspace(-size_x * 0.5, size_x * 0.5, nx + 1, dtype=np.float32)
    zs = np.linspace(-size_z * 0.5, size_z * 0.5, nz + 1, dtype=np.float32)
    xx, zz = np.meshgrid(xs, zs, indexing="xy")
    u = (xx / size_x) + 0.5
    v = (zz / size_z) + 0.5
    if mode == "gerstner":
        yy = (
            0.38 * np.sin(2.0 * math.pi * (u * 2.0 + v * 1.0))
            + 0.24 * np.sin(2.0 * math.pi * (u * 3.0 - v * 2.0) + 0.9)
            + 0.14 * np.sin(2.0 * math.pi * (u * 6.0 + v * 4.0) + 2.1)
            + 0.06 * np.cos(2.0 * math.pi * (u * 11.0 - v * 8.0))
        )
        xx = xx - 0.16 * np.cos(2.0 * math.pi * (u * 2.0 + v * 1.0))
        zz = zz - 0.10 * np.cos(2.0 * math.pi * (u * 3.0 - v * 2.0) + 0.9)
    elif mode == "rapids":
        yy = (
            0.45 * (1.0 - v)
            + 0.18 * np.sin(2.0 * math.pi * (u * 4.0 + v * 6.0))
            + 0.14 * np.cos(2.0 * math.pi * (u * 9.0 - v * 8.0) + 0.7)
            + 0.08 * np.sin(2.0 * math.pi * (u * 15.0 + v * 14.0))
        )
    elif mode == "breaking_wave":
        prof = np.exp(-((v - 0.52) / 0.22) ** 2)
        yy = 2.6 * prof * (0.68 + 0.32 * np.sin(2.0 * math.pi * u)) + 0.09 * np.sin(2.0 * math.pi * u * 5.0)
        zz = zz + 1.15 * (prof ** 1.4) * np.sin(np.clip((yy / 2.6) * math.pi * 0.9, 0.0, math.pi))
    else:
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        yy = 0.14 * np.exp(-r * 3.2) * np.cos(2.0 * math.pi * r * 14.0) + 0.04 * np.sin(2.0 * math.pi * (u * 4.0 + v * 3.0))
    yy = (yy - float(yy.min())).astype(np.float32)
    pos = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)
    iy, ix = np.meshgrid(np.arange(nz, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
    stride = nx + 1
    a = (iy * stride + ix).ravel()
    b, c, d = a + 1, a + stride + 1, a + stride
    tris = np.concatenate([np.stack([a, d, b], axis=-1), np.stack([b, d, c], axis=-1)], axis=0).astype(np.int32)
    return pos, tris, uvs


def write_obj(
    path: Path,
    positions: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray | None = None,
    *,
    header: str = "Generated by blender-procedural-forge (Y-up, meters)",
) -> Path:
    """Write a standard Wavefront OBJ file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pos = np.asarray(positions, dtype=np.float32)
    tri = np.asarray(tris, dtype=np.int32)
    lines = [f"# {header}"]
    lines.extend(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in pos)
    if uvs is not None:
        uv = np.asarray(uvs, dtype=np.float32)
        lines.extend(f"vt {t[0]:.5f} {t[1]:.5f}" for t in uv)
        lines.extend(f"f {f[0] + 1}/{f[0] + 1} {f[1] + 1}/{f[1] + 1} {f[2] + 1}/{f[2] + 1}" for f in tri)
    else:
        lines.extend(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}" for f in tri)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def build_blender_mesh_foreach_set(
    name: str,
    positions: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray | None = None,
    *,
    smooth: bool = True,
) -> Any:
    """Push contiguous NumPy mesh buffers directly into Blender via ``foreach_set``."""
    import bpy  # type: ignore

    pos = np.asarray(positions, dtype=np.float32)
    tri = np.asarray(tris, dtype=np.int32)
    n_verts, n_tris = len(pos), len(tri)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n_verts)
    me.vertices.foreach_set("co", pos.reshape(-1))
    me.loops.add(n_tris * 3)
    me.loops.foreach_set("vertex_index", tri.reshape(-1))
    me.polygons.add(n_tris)
    me.polygons.foreach_set("loop_start", np.arange(0, n_tris * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(n_tris, 3, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.full(n_tris, bool(smooth), dtype=np.bool_))
    if uvs is not None:
        uv_arr = np.asarray(uvs, dtype=np.float32)
        uv_layer = me.uv_layers.new(name="UVMap")
        uv_layer.data.foreach_set("uv", uv_arr[tri.reshape(-1)].reshape(-1))
    me.update(calc_edges=True)
    return me
