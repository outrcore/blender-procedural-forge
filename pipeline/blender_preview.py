"""Headless Blender 5.x 4-angle AgX studio contact-sheet renderer and QA validator."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from pipeline.blender_daemon import find_blender_binary

RENDER_TILE = 512
SHEET_SIZE = 1024


def validate_preview_sheet(png_path: Path) -> dict[str, Any]:
    """Verify a ``1024x1024`` contact sheet exists, is non-blank, and is unclipped."""
    p = Path(png_path)
    if not p.is_file():
        return {"valid": False, "errors": [f"Missing preview PNG: {p}"], "width": 0, "height": 0}
    arr = np.asarray(Image.open(p).convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    std_val = float(np.std(lum))
    clipped = float(np.mean((arr[..., 0] > 250.0) & (arr[..., 1] > 250.0) & (arr[..., 2] > 250.0)))
    errors: list[str] = []
    if (w, h) != (SHEET_SIZE, SHEET_SIZE):
        errors.append(f"Expected {SHEET_SIZE}x{SHEET_SIZE}, got {w}x{h}")
    if std_val < 4.0:
        errors.append(f"Blank/flat preview (luma std={std_val:.2f} < 4.0)")
    if clipped >= 0.25:
        errors.append(f"Overexposed preview (clipped white frac={clipped:.3f} >= 0.25)")
    return {
        "valid": not errors,
        "errors": errors,
        "path": str(p),
        "width": w,
        "height": h,
        "luma_std": round(std_val, 3),
        "clipped_white_frac": round(clipped, 4),
    }


def annotate_contact_sheet(png_path: Path, banner_lines: list[str]) -> Path:
    """Stamp a dark metrics banner onto the top of a contact sheet."""
    p = Path(png_path)
    img = Image.open(p).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    bar_h = 14 + 16 * max(1, len(banner_lines))
    draw.rectangle([(0, 0), (img.width, bar_h)], fill=(12, 16, 24, 218))
    y = 8
    for line in banner_lines:
        draw.text((12, y), str(line), fill=(228, 242, 255, 255))
        y += 16
    img.save(p)
    return p


def render_mesh_preview_sheet(
    mesh_path: Path,
    out_png: Path,
    *,
    blender_bin: str | Path | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Invoke headless Blender to render a 4-angle ``AgX`` studio contact sheet."""
    exe = str(blender_bin) if blender_bin else find_blender_binary()
    if not exe:
        return {"ok": False, "error": "Blender binary not found. Set BLENDER_BIN or install Blender."}
    cmd = [
        exe, "--background", "--factory-startup",
        "--python", str(Path(__file__).resolve()), "--",
        "--mesh", str(mesh_path), "--out", str(out_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        return {"ok": False, "returncode": proc.returncode, "stderr": proc.stderr[-1000:]}
    val = validate_preview_sheet(out_png)
    return {"ok": bool(val["valid"]), "validation": val}


def _apply_foliage_sss_and_wetness(meshes: list[Any]) -> None:
    """Wire vertex-color backlit foliage SSS/CanopyAO and wet darkening if present."""
    seen: set[int] = set()
    for obj in meshes:
        me = getattr(obj, "data", None)
        attrs = getattr(me, "color_attributes", None)
        if not attrs:
            continue
        ca = attrs.get("COLOR_0") or attrs[0]
        if len(ca.data) == 0:
            continue
        step = max(1, len(ca.data) // 512)
        samples = [tuple(float(v) for v in ca.data[i].color) for i in range(0, len(ca.data), step)]
        is_foliage = any(c[1] > c[0] + 0.04 and c[2] > 0.32 for c in samples)
        for mat in me.materials:
            if mat is None or not getattr(mat, "use_nodes", False) or id(mat) in seen:
                continue
            seen.add(id(mat))
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            if is_foliage:
                if (sss := bsdf.inputs.get("Subsurface Weight")) is not None:
                    sss.default_value = 0.45
                if (sss_s := bsdf.inputs.get("Subsurface Scale")) is not None:
                    sss_s.default_value = 0.12
            elif (coat := bsdf.inputs.get("Coat Weight")) is not None and float(coat.default_value) < 0.05:
                coat.default_value = 0.15


def _inside_blender_render(mesh_path: Path, out_png: Path) -> None:
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sfx = mesh_path.suffix.lower()
    if sfx in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(mesh_path))
    elif sfx == ".obj":
        bpy.ops.wm.obj_import(filepath=str(mesh_path))
    else:
        raise ValueError(f"Unsupported mesh format: {sfx}")

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects imported from {mesh_path}")
    _apply_foliage_sss_and_wetness(meshes)

    corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    bmin = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    bmax = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    center = (bmin + bmax) * 0.5
    radius = max(0.5, (bmax - bmin).length * 0.5)

    for nm, eng, rot in (
        ("Key", 4.5, (52, 0, -35)),
        ("Fill", 1.8, (64, 0, 140)),
        ("Rim", 2.6, (38, 0, 210)),
    ):
        ld = bpy.data.lights.new(nm, type="SUN")
        ld.energy = eng
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        bpy.context.collection.objects.link(lo)

    wd = bpy.data.worlds.new("StudioSky")
    wd.use_nodes = True
    bg = wd.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.34, 0.42, 0.56, 1.0)
        bg.inputs[1].default_value = 0.85
    sc = bpy.context.scene
    sc.world = wd
    sc.render.engine = "BLENDER_EEVEE"
    sc.view_settings.view_transform = "AgX"
    sc.render.resolution_x = RENDER_TILE
    sc.render.resolution_y = RENDER_TILE

    cd = bpy.data.cameras.new("Cam")
    cd.lens = 40.0
    co = bpy.data.objects.new("Cam", cd)
    bpy.context.collection.objects.link(co)
    sc.camera = co

    views = (
        ("front_3q", (1.6, -1.8, 0.75)),
        ("rear_3q", (-1.5, 1.9, 0.85)),
        ("side", (2.4, 0.0, 0.45)),
        ("high_overview", (1.4, -1.4, 2.2)),
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (SHEET_SIZE, SHEET_SIZE), (18, 22, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, dvec) in enumerate(views):
        vdir = Vector(dvec).normalized()
        co.location = center + vdir * (radius * 2.55)
        co.rotation_euler = (center - co.location).to_track_quat("-Z", "Y").to_euler()
        tmp_tile = out_png.parent / f".tile_{idx}.png"
        sc.render.filepath = str(tmp_tile)
        bpy.ops.render.render(write_still=True)
        tile = Image.open(tmp_tile).convert("RGB").resize((RENDER_TILE, RENDER_TILE))
        r, c = divmod(idx, 2)
        sheet.paste(tile, (c * RENDER_TILE, r * RENDER_TILE))
        draw.text((c * RENDER_TILE + 10, r * RENDER_TILE + 10), label, fill=(235, 245, 255))
        tmp_tile.unlink(missing_ok=True)
    sheet.save(out_png)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        raw = sys.argv[1:]
        argv = raw[raw.index("--") + 1 :] if "--" in raw else raw
    ap = argparse.ArgumentParser(description="Render a 4-angle AgX studio QA sheet in Blender.")
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        import bpy as _bpy  # type: ignore  # noqa: F401
    except ImportError:
        res = render_mesh_preview_sheet(args.mesh, args.out)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    _inside_blender_render(args.mesh, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
