"""2D FFT seamless texture tiling, periodic fBM, and GL/DX normal map synthesis."""

from __future__ import annotations

import math

import numpy as np

from pipeline.unreal_export import convert_normal_gl_to_dx


def make_periodic_seamless(rgb: np.ndarray, *, blend_px: int = 12) -> np.ndarray:
    """Apply 2D FFT Periodic-Plus-Smooth Poisson solver + soft wrap lock."""
    u = np.asarray(rgb, dtype=np.float32).copy()
    h, w = u.shape[:2]
    v = np.zeros_like(u)
    v[0] += u[-1] - u[0]
    v[-1] += u[0] - u[-1]
    v[:, 0] += u[:, -1] - u[:, 0]
    v[:, -1] += u[:, 0] - u[:, -1]

    yy, xx = np.mgrid[:h, :w]
    denom = 2.0 * np.cos(2.0 * np.pi * xx / w) + 2.0 * np.cos(2.0 * np.pi * yy / h) - 4.0
    denom[0, 0] = 1.0
    for ch in range(u.shape[2]):
        smooth = np.fft.fft2(v[:, :, ch]) / denom
        smooth[0, 0] = 0.0
        u[:, :, ch] -= np.fft.ifft2(smooth).real

    bp = min(int(blend_px), h // 4, w // 4)
    for i in range(bp):
        wt = 0.5 * (1.0 - i / max(1, bp)) ** 2
        ra, rb = u[i].copy(), u[-1 - i].copy()
        u[i] = ra * (1.0 - wt) + rb * wt
        u[-1 - i] = rb * (1.0 - wt) + ra * wt
        ca, cb = u[:, i].copy(), u[:, -1 - i].copy()
        u[:, i] = ca * (1.0 - wt) + cb * wt
        u[:, -1 - i] = cb * (1.0 - wt) + ca * wt
    return u


def periodic_fbm(
    res: int,
    rng: np.random.Generator,
    k_min: float,
    k_max: float,
    beta: float = 1.6,
) -> np.ndarray:
    """Synthesize strictly tileable band-limited 2D fBM in ``[0, 1]`` via ``rfft2``."""
    fy = np.fft.fftfreq(res, d=1.0 / res).astype(np.float32)
    fx = np.fft.rfftfreq(res, d=1.0 / res).astype(np.float32)
    kr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    amp = np.zeros_like(kr, dtype=np.float32)
    mask = (kr >= k_min) & (kr <= k_max)
    amp[mask] = (kr[mask] + 1e-6) ** (-beta)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=kr.shape).astype(np.float32)
    spec = amp * (np.cos(phase) + 1j * np.sin(phase))
    spec[0, 0] = 0.0
    field = np.fft.irfft2(spec, s=(res, res)).astype(np.float32)
    lo, hi = float(field.min()), float(field.max())
    return (field - lo) / max(1e-6, hi - lo)


def height_to_normal_gl(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert periodic height field in ``[0, 1]`` to OpenGL (``+Y up, +Z out``) uint8 RGB."""
    h = np.asarray(height, dtype=np.float32)
    dhdx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * (0.5 * float(strength))
    dhdy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * (0.5 * float(strength))
    nx = -dhdx
    ny = dhdy
    nz = np.ones_like(h, dtype=np.float32)
    inv_len = 1.0 / np.maximum(1e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def height_to_normal_dx(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert periodic height field to Unreal/DirectX (``-Y up, +Z out``) uint8 RGB."""
    return convert_normal_gl_to_dx(height_to_normal_gl(height, strength))


def measure_periodic_seam_diff(image_rgb: np.ndarray) -> tuple[float, float]:
    """Return mean absolute ``(left_right, top_bottom)`` wrap boundary error."""
    arr = np.asarray(image_rgb, dtype=np.float32)
    dx = float(np.mean(np.abs(arr[:, 0, ...] - arr[:, -1, ...])))
    dy = float(np.mean(np.abs(arr[0, :, ...] - arr[-1, :, ...])))
    return (round(dx, 3), round(dy, 3))
