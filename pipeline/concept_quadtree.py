"""Structure-tensor saliency & adaptive quadtree concept-art detail decomposer.

Splits high-detail regions (edges, silhouettes, hardware clusters) into tight
micro-boxes while keeping flat background or noisy grain regions coarse.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _blur(arr: np.ndarray, radius: float) -> np.ndarray:
    u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    bl = Image.fromarray(u8).filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(bl, dtype=np.float32) / 255.0


def compute_structure_saliency(im_rgb: Image.Image) -> dict[str, Any]:
    """Compute anisotropic structure-tensor saliency rejecting isotropic noise & flat bokeh."""
    arr = np.asarray(im_rgb.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    top_med = np.median(arr[: max(4, h // 10), :, :].reshape(-1, 3), axis=0)
    bot_med = np.median(arr[-max(4, h // 11) :, :, :].reshape(-1, 3), axis=0)
    bg_dist = np.minimum(
        np.linalg.norm(arr - top_med[None, None, :], axis=-1),
        np.linalg.norm(arr - bot_med[None, None, :], axis=-1),
    )
    bg_dist /= max(1e-5, float(np.percentile(bg_dist, 98)))

    g_den = _blur(gray, radius=1.8)
    gx = np.diff(g_den, axis=1, prepend=g_den[:, :1])
    gy = np.diff(g_den, axis=0, prepend=g_den[:1, :])
    jxx = _blur(np.clip(gx * gx * 35.0, 0.0, 1.0), radius=4.0)
    jyy = _blur(np.clip(gy * gy * 35.0, 0.0, 1.0), radius=4.0)
    jxy = _blur(np.clip(np.abs(gx * gy) * 35.0, 0.0, 1.0), radius=4.0)
    trace = jxx + jyy + 1e-5
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / trace
    edge_mag = np.clip(np.sqrt(gx * gx + gy * gy) * 9.0, 0.0, 1.0)

    heatmap = np.clip(0.45 * bg_dist + 0.35 * coherence * trace + 0.20 * edge_mag, 0.0, 1.0)
    thresh = float(np.percentile(heatmap, 55))
    fg_mask = heatmap >= max(0.18, thresh)
    return {
        "heatmap": heatmap.astype(np.float32),
        "fg_mask": fg_mask,
        "foreground_frac": round(float(fg_mask.mean()), 4),
        "width": w,
        "height": h,
    }


def decompose_concept_quadtree(
    im_rgb: Image.Image,
    *,
    target_boxes: int = 48,
    min_box_px: int = 16,
) -> dict[str, Any]:
    """Iteratively subdivide only the highest-detail-energy box until ``target_boxes``."""
    sal = compute_structure_saliency(im_rgb)
    hmap = sal["heatmap"]
    h, w = hmap.shape

    def _score(x0: int, y0: int, x1: int, y1: int) -> float:
        patch = hmap[y0:y1, x0:x1]
        if patch.size == 0:
            return 0.0
        var = float(np.std(patch))
        mean = float(np.mean(patch))
        return (mean + 1.6 * var) * math.sqrt(float(patch.size))

    import math  # local to keep top clean

    heap: list[tuple[float, int, int, int, int]] = [(-_score(0, 0, w, h), 0, 0, w, h)]
    leaves: list[dict[str, Any]] = []
    while heap and (len(heap) + len(leaves)) < max(1, int(target_boxes)):
        neg_s, x0, y0, x1, y1 = heapq.heappop(heap)
        bw, bh = x1 - x0, y1 - y0
        if bw < min_box_px * 2 and bh < min_box_px * 2:
            leaves.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "score": round(-neg_s, 3)})
            continue
        mx, my = (x0 + x1) // 2, (y0 + y1) // 2
        if bw >= min_box_px * 2 and bh >= min_box_px * 2:
            children = ((x0, y0, mx, my), (mx, y0, x1, my), (x0, my, mx, y1), (mx, my, x1, y1))
        elif bw >= min_box_px * 2:
            children = ((x0, y0, mx, y1), (mx, y0, x1, y1))
        else:
            children = ((x0, y0, x1, my), (x0, my, x1, y1))
        for cx0, cy0, cx1, cy1 in children:
            heapq.heappush(heap, (-_score(cx0, cy0, cx1, cy1), cx0, cy0, cx1, cy1))

    for neg_s, x0, y0, x1, y1 in heap:
        leaves.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "score": round(-neg_s, 3)})
    leaves.sort(key=lambda b: b["score"], reverse=True)
    return {
        "width": w,
        "height": h,
        "box_count": len(leaves),
        "foreground_frac": sal["foreground_frac"],
        "boxes": leaves,
        "heatmap": hmap,
    }


def render_quadtree_overlay(im_rgb: Image.Image, result: dict[str, Any]) -> Image.Image:
    """Draw adaptive quadtree boxes onto a copy of ``im_rgb``."""
    out = im_rgb.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for b in result["boxes"]:
        draw.rectangle([b["x0"], b["y0"], b["x1"] - 1, b["y1"] - 1], outline=(0, 235, 195), width=1)
    return out
