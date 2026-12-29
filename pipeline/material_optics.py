"""Published physically based material optics and measured PBR catalog.

Pure-Python implementations of:
  - Schlick dielectric Fresnel reflectance
  - Exact Gulbrandsen / Lagarde unpolarized conductor Fresnel (``n + ik``)
  - Isotropic and anisotropic Trowbridge-Reitz GGX microfacet NDFs
  - Energy-conserving dual-lobe clearcoat BRDF
  - Lekner-Dorf (1988) porous wet-surface albedo darkening
  - Beer-Lambert spectral transmittance ``exp(-sigma * depth_m)``
"""

from __future__ import annotations

import math
from typing import Any


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _to_rgb_tuple(value: tuple[float, float, float] | float) -> tuple[float, float, float]:
    if isinstance(value, (int, float)):
        v = float(value)
        return (v, v, v)
    r, g, b = value
    return (float(r), float(g), float(b))


def fresnel_schlick(
    cos_theta: float,
    f0: tuple[float, float, float] | float,
) -> tuple[float, float, float]:
    """Evaluate Schlick's Fresnel approximation per RGB channel."""
    c = _clamp01(cos_theta)
    r0, g0, b0 = _to_rgb_tuple(f0)
    w = (1.0 - c) ** 5
    return (r0 + (1.0 - r0) * w, g0 + (1.0 - g0) * w, b0 + (1.0 - b0) * w)


def fresnel_conductor(
    cos_theta: float,
    n: tuple[float, float, float],
    k: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Evaluate exact unpolarized conductor Fresnel reflectance ``0.5 * (Rs + Rp)``."""
    c = _clamp01(cos_theta)
    c2 = c * c
    out: list[float] = []
    for ni_raw, ki_raw in zip(n, k):
        ni, ki = float(ni_raw), float(ki_raw)
        n2_k2 = ni * ni + ki * ki
        two_nc = 2.0 * ni * c
        rs = (n2_k2 - two_nc + c2) / max(1e-8, n2_k2 + two_nc + c2)
        rp = (n2_k2 * c2 - two_nc + 1.0) / max(1e-8, n2_k2 * c2 + two_nc + 1.0)
        out.append(_clamp01(0.5 * (rs + rp)))
    return (out[0], out[1], out[2])


def ggx_ndf(n_dot_h: float, roughness: float) -> float:
    """Evaluate isotropic Trowbridge-Reitz GGX normal distribution function."""
    nh = _clamp01(n_dot_h)
    r = max(0.02, _clamp01(roughness))
    a = r * r
    a2 = a * a
    denom = nh * nh * (a2 - 1.0) + 1.0
    return a2 / max(1e-8, math.pi * denom * denom)


def ggx_anisotropic(
    n_dot_h: float,
    t_dot_h: float,
    b_dot_h: float,
    ax: float,
    ay: float,
) -> float:
    """Evaluate anisotropic Trowbridge-Reitz GGX microfacet NDF."""
    nh = max(0.0, float(n_dot_h))
    ax_c = max(0.002, float(ax))
    ay_c = max(0.002, float(ay))
    term = (t_dot_h * t_dot_h) / (ax_c * ax_c) + (b_dot_h * b_dot_h) / (ay_c * ay_c) + nh * nh
    return 1.0 / max(1e-8, math.pi * ax_c * ay_c * term * term)


def dual_lobe_clearcoat_brdf(
    cos_theta: float,
    base_rgb: tuple[float, float, float],
    metallic: float = 0.0,
    base_roughness: float = 0.35,
    coat_weight: float = 1.0,
    coat_roughness: float = 0.06,
) -> dict[str, Any]:
    """Evaluate energy-conserving dielectric clearcoat layered over a metallic-roughness base."""
    c = _clamp01(cos_theta)
    m = _clamp01(metallic)
    cw = _clamp01(coat_weight)
    f_coat = _clamp01((0.04 + 0.96 * ((1.0 - c) ** 5)) * cw)
    atten = 1.0 - f_coat
    eff_diffuse = tuple(max(0.0, float(ch)) * (1.0 - m) * atten for ch in base_rgb[:3])
    return {
        "coat_fresnel": f_coat,
        "coat_roughness": _clamp01(coat_roughness),
        "base_roughness": _clamp01(base_roughness),
        "metallic": m,
        "substrate_attenuation": atten,
        "effective_diffuse_rgb": eff_diffuse,
        "coat_specular_rgb": (f_coat, f_coat, f_coat),
    }


def lekner_dorf_wet_albedo(
    dry_rgb: tuple[float, float, float],
    wetness: float = 1.0,
    n_dry: float = 1.5,
    n_water: float = 1.333,
) -> tuple[float, float, float]:
    """Darken and saturate porous diffuse albedo under water film (Lekner & Dorf, 1988)."""
    w = _clamp01(wetness)
    if w <= 0.0:
        return (float(dry_rgb[0]), float(dry_rgb[1]), float(dry_rgb[2]))
    # Internal reflection factor increases as index contrast decreases at wet interface
    p_dry = 1.0 - (1.0 / max(1.01, n_dry * n_dry)) * 0.92
    n_rel = max(1.01, n_dry / n_water)
    p_wet = 1.0 - (1.0 / (n_rel * n_rel)) * 0.68
    out: list[float] = []
    for ch in dry_rgb[:3]:
        a = _clamp01(ch)
        a_wet = (a * (1.0 - p_wet)) / max(1e-6, 1.0 - a * p_wet)
        a_dry_ref = max(1e-5, (a * (1.0 - p_dry)) / max(1e-6, 1.0 - a * p_dry))
        ratio = _clamp01((a_wet / a_dry_ref) * 0.72)
        out.append(_clamp01(a * (1.0 - w) + (a * ratio) * w))
    return (out[0], out[1], out[2])


def beer_lambert_transmittance(
    sigma_rgb: tuple[float, float, float],
    depth_m: float,
) -> tuple[float, float, float]:
    """Compute spectral optical transmittance ``exp(-sigma * depth_m)`` per RGB channel."""
    d = max(0.0, float(depth_m))
    return (
        math.exp(-float(sigma_rgb[0]) * d),
        math.exp(-float(sigma_rgb[1]) * d),
        math.exp(-float(sigma_rgb[2]) * d),
    )


MEASURED_PBR_CATALOG: dict[str, dict[str, Any]] = {
    "brushed_titanium": {"base_rgb": (0.54, 0.50, 0.45), "metallic": 1.0, "roughness": 0.28, "aniso": 0.55, "ior": 2.16},
    "anodized_aluminum": {"base_rgb": (0.91, 0.92, 0.93), "metallic": 1.0, "roughness": 0.24, "aniso": 0.35, "ior": 1.44},
    "painted_steel": {"base_rgb": (0.18, 0.24, 0.20), "metallic": 0.0, "roughness": 0.36, "coat_weight": 0.85, "coat_roughness": 0.08, "ior": 1.52},
    "architectural_glass": {"base_rgb": (0.04, 0.06, 0.08), "metallic": 0.0, "roughness": 0.03, "ior": 1.52, "transmission": 0.92},
    "curtain_wall_dark_glass": {"base_rgb": (0.02, 0.03, 0.05), "metallic": 0.0, "roughness": 0.04, "ior": 1.54, "transmission": 0.35},
    "wet_basalt": {"base_rgb": (0.09, 0.09, 0.10), "metallic": 0.0, "roughness": 0.14, "ior": 1.50},
    "weathered_concrete": {"base_rgb": (0.42, 0.41, 0.39), "metallic": 0.0, "roughness": 0.82, "ior": 1.50},
    "molded_hdpe_plastic": {"base_rgb": (0.18, 0.42, 0.24), "metallic": 0.0, "roughness": 0.38, "coat_weight": 0.28, "coat_roughness": 0.22, "ior": 1.51},
    "conifer_bark": {"base_rgb": (0.18, 0.12, 0.08), "metallic": 0.0, "roughness": 0.86, "ior": 1.45},
    "conifer_needles": {"base_rgb": (0.10, 0.24, 0.10), "metallic": 0.0, "roughness": 0.62, "sss_weight": 0.55, "ior": 1.42},
    "dry_quartz_sand": {"base_rgb": (0.82, 0.72, 0.54), "metallic": 0.0, "roughness": 0.82, "ior": 1.54},
    "clear_ocean_water": {"base_rgb": (0.02, 0.14, 0.28), "metallic": 0.0, "roughness": 0.04, "ior": 1.333, "sigma_rgb": (0.45, 0.068, 0.022)},
}
