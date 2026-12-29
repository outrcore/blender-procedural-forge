# Procedural Blender 3D Asset Workflow Guide

This guide explains the end-to-end workflow implemented in `blender-procedural-forge`, from concept art breakdown to verified high-detail 3D meshes and seamless PBR textures.

## 1. Lock Real-World Metric Scale First (`1.0 BU = 1.0 m`)

Every asset is authored at true 1:1 real-world meters before any engine export:

- `HUMAN_HEIGHT_M = 1.80`
- `DOOR_HEIGHT_M = 2.20`
- `HANDRAIL_HEIGHT_M = 1.10`
- `STAIR_RISER_M = 0.18`
- `STORY_HEIGHT_M = 4.0`
- `ROAD_WIDTH_M = 8.0`
- Modular architectural footprint snaps: `16 m`, `32 m`, `64 m`

Every mesh is grounded at `minY = 0.0` (Y-up authoring space) and checked with `pipeline.scale_standards.validate_mesh_bounds()`. For Unreal Engine 5 (`1 m = 100 cm`, Z-up), `pipeline/unreal_export.py` converts coordinates automatically at export time instead of stretching assets inside the engine.

## 2. Decompose Concept Art with an Adaptive Quadtree

Uniformly slicing a concept image wastes resolution on sky/background and blurs high-frequency hero details (rivets, grilles, seams, optics).

`pipeline/concept_quadtree.py` solves this in two stages:

1. **Structure-Tensor Saliency**: Measures anisotropic edge coherence on a lightly denoised image so isotropic noise (like dry sand grains or bokeh blur) gets suppressed while crisp manufactured edges and silhouettes pop out.
2. **Priority-Queue Subdivision**: Repeatedly splits only the highest-detail-energy box until reaching your target box count (e.g., 12 -> 48 -> 200+ boxes), leaving flat regions coarse and putting tiny micro-crops directly on hero hardware.

Use the overlaid crop sheet to drive a coarse-to-fine modeling pass: silhouette first, primary assemblies second, and micro-details last.

## 3. Fast Geometry Generation (NumPy + Persistent Blender Daemon)

Two architectural upgrades remove the biggest bottlenecks in scripted Blender pipelines:

- **Vectorized NumPy Builders (`pipeline/fast_mesh_numpy.py`)**: Build thousands of chamfered boxes, foliage fronds, or displaced wave grids in contiguous `float32`/`uint32` arrays instead of looping `bmesh.ops.create_cube()` in Python. Push arrays into Blender in one shot via `mesh.vertices.foreach_set("co", ...)` and `mesh.polygons.foreach_set(...)`.
- **Persistent TCP Worker Daemon (`pipeline/blender_daemon.py`)**: Launch headless Blender once and send JSON-line commands (`ping`, `exec_snippet`, `shutdown`) over `127.0.0.1` instead of paying cold-start time on every asset.

## 4. Layer Micro-Details *After* Bevels

When building hard-surface props (vehicles, masonry walls, trim):

- Author the clean chamfered shell first.
- Add fasteners, louvers, tow shackles, hatch handles, rivet spines, and coping caps *after* the bevel pass so global bevels never smear tiny silhouettes or blow up triangle budgets.
- See `demos/demo_modular_prop_details.py` for a runnable example (utility rover + modular crenellated turret wall).

## 5. Physically Based Optics & Seamless FFT PBR Textures

Instead of hand-guessing shader numbers, `pipeline/material_optics.py` implements published optical formulas:

- **Fresnel reflectance**: Schlick dielectric (`F0`) and exact Gulbrandsen/Lagarde polarized conductor (`n + ik`).
- **Microfacet specular**: Isotropic & anisotropic Trowbridge-Reitz GGX NDFs.
- **Dual-lobe clearcoat**: Energy-conserving dielectric coat over metallic or painted substrates.
- **Porous wet darkening (Lekner-Dorf 1988)**: Real wet sand/stone darkens and saturates because water reduces index mismatch and traps light via total internal reflection.
- **Beer-Lambert spectral absorption**: `T(d) = exp(-sigma_rgb * d)` absorbs red light fastest, naturally shifting water from shallow sandy yellow -> turquoise -> emerald -> deep indigo.
- **Bagnold aeolian ripples**: Asymmetric windward rise + steeper leeward slip face with domain-warped Y-bifurcations for believable desert dunes.

For seamless tiling, `pipeline/pbr_tiling.py` uses both:
- **Periodic FFT fBM** (integer Fourier modes -> mathematically exact wrap across edges).
- **2D FFT Periodic-Plus-Smooth Poisson solver** for making arbitrary photo/procedural RGB inputs tile cleanly.

Always check edge wrap error with `measure_periodic_seam_diff()` and ensure OpenGL normals average `+Z > 220`.

## 6. Automated 4-Angle `AgX` Studio Visual QA

Never ship procedural assets blindly. `pipeline/blender_preview.py` renders a `1024x1024` 4-tile studio contact sheet using Blender's `AgX` color transform:

- Validates image size (`1024x1024`), non-blank variance (`luma_std >= 4.0`), and clipping (`clipped_white_frac < 0.25`).
- Emulates backlit foliage subsurface translucency (`LeafSSS`) + canopy ambient occlusion (`CanopyAO`) when vertex colors encode foliage masks.
- Applies Lekner-Dorf wet darkening on flagged wet non-foliage surfaces.
- Clamps unlinked emission and configures a subtle `Fog Glow` compositor bloom so emissive trims don't blow out the frame.
- Stamps metrics directly onto a top banner with `annotate_contact_sheet()`.

Iterate by inspecting the rendered sheet visually, fixing silhouette/roughness/seam defects in the builder, and re-rendering until clean.
