# blender-procedural-forge

An open, modular, **Unreal Engine 5-ready** procedural 3D asset pipeline for Blender 5.x and pure Python (`NumPy` + `Pillow`).

Built for fast iteration from concept art to high-detail 3D meshes, seamless 2K PBR texture sets, volumetric `4x4` SubUV flipbooks, and automated 4-angle `AgX` studio visual QA renders.

## Highlights

- **Persistent Blender TCP Worker Daemon** (`pipeline/blender_daemon.py`): Keep Blender warm in the background over localhost JSON-lines RPC so batch scripts skip cold startup overhead.
- **Vectorized NumPy Mesh Builders** (`pipeline/fast_mesh_numpy.py`): Batch-build chamfered hard-surface modules, foliage fronds, and displaced wave sheets in NumPy and push straight into Blender via `foreach_set`.
- **Published Physical Material Optics** (`pipeline/material_optics.py`): Schlick dielectric & exact Gulbrandsen/Lagarde conductor Fresnel, isotropic & anisotropic GGX NDFs, dual-lobe clearcoat, Lekner-Dorf porous wet darkening, Beer-Lambert spectral absorption, and a 12-material measured PBR catalog.
- **2D FFT Seamless PBR & Normal Tools** (`pipeline/pbr_tiling.py`): Periodic-plus-smooth Poisson boundary solver, strictly periodic band-limited fBM, OpenGL (`+Y/+Z`) and DirectX (`-Y/+Z`) normal maps, and quantitative seam checks.
- **Unreal Engine 5 Export Utilities** (`pipeline/unreal_export.py`): Automatic OpenGL-to-DirectX normal flip, `ORM` (`R=AO, G=Roughness, B=Metallic`) channel packing, and `Y-up meters -> Z-up centimeters` (`1 m = 100 cm`) `.obj` export.
- **Concept-to-3D Adaptive Quadtree Decomposer** (`pipeline/concept_quadtree.py`): Structure-tensor saliency with background/grain noise rejection and priority-queue quadtree box subdivision so complex details get tight micro-crops.
- **Automated 4-Angle `AgX` Studio QA** (`pipeline/blender_preview.py`): Headless Blender contact-sheet renderer with backlit foliage `LeafSSS` + `CanopyAO`, wet darkening, clearcoat/anisotropic setup, and bloom clamping.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the test suite (uses fast 256px temp outputs)
python3 -m pytest -v

# Check repo hygiene
python3 tools/repo_hygiene_check.py
```

### Run the Procedural Demos

All demos run with **only `numpy` and `pillow`** (no Blender required to generate meshes and textures) and support `--ue5` for Unreal Engine 5 outputs:

```bash
# 1. Allometric conifer (buttress roots, Da Vinci pipe model, 137.5° phyllotaxis)
python3 -m demos.demo_allometric_conifer --out-dir output/conifer --ue5

# 2. Six seamless 2K sand PBR sets (dry, damp, desert ripples, wet beach, gravel, red iron)
python3 -m demos.demo_sand_pbr --out-dir output/sands --res 2048 --ue5

# 3. Dual-tier sand particles (Nanite heroes + 20-44 tri Niagara proxies + 4x4 SubUV flipbooks)
python3 -m demos.demo_sand_particles --out-dir output/sand_particles --ue5

# 4. Six-depth Beer-Lambert water PBR + 4x4 splash/foam flipbooks + high-tri wave meshes
python3 -m demos.demo_water_kit --out-dir output/water --res 2048 --ue5

# 5. Post-bevel micro-detail utility rover & modular crenellated wall
python3 -m demos.demo_modular_prop_details --out-dir output/modular_props --ue5
```

### Render a 4-Angle `AgX` Contact Sheet in Blender

```bash
# Auto-detects Blender via $BLENDER_BIN or standard OS install paths
python3 -m pipeline.blender_preview \
  --mesh output/conifer/allometric_conifer.obj \
  --out output/conifer/conifer_qa.png
```

### Start the Persistent Blender Worker Daemon

```bash
blender --background --python pipeline/blender_daemon.py -- --port 0 --port-file /tmp/blender_daemon.json
```

## Directory Layout

```text
blender-procedural-forge/
├── docs/
│   ├── WORKFLOW_GUIDE.md       # End-to-end procedural modeling & QA methodology
│   └── UNREAL_ENGINE_GUIDE.md  # UE5 import settings, DirectX/ORM, Nanite, Niagara & Water
├── pipeline/
│   ├── scale_standards.py      # 1:1 metric scale anchors & bounds validator
│   ├── unreal_export.py        # GL->DX normals, ORM packing, Y-up m -> Z-up cm OBJ
│   ├── blender_daemon.py       # Persistent localhost TCP JSON-line Blender worker
│   ├── fast_mesh_numpy.py      # Vectorized NumPy builders + foreach_set uploader
│   ├── material_optics.py      # Fresnel, GGX, clearcoat, wetting, Beer-Lambert, PBR catalog
│   ├── pbr_tiling.py           # 2D FFT periodic tiling, periodic fBM, GL/DX normals
│   ├── blender_preview.py      # 4-angle AgX studio QA renderer & blank/exposure validator
│   └── concept_quadtree.py     # Structure-tensor saliency & adaptive quadtree decomposer
├── demos/
│   ├── demo_allometric_conifer.py
│   ├── demo_sand_pbr.py
│   ├── demo_sand_particles.py
│   ├── demo_water_kit.py
│   └── demo_modular_prop_details.py
├── tools/
│   └── repo_hygiene_check.py   # Checks for hardcoded paths, secrets, and oversized files
└── tests/
    └── test_pipeline.py
```

## Documentation

- [Workflow Guide](docs/WORKFLOW_GUIDE.md) — How we go from concept art to verified 3D assets.
- [Unreal Engine 5 Guide](docs/UNREAL_ENGINE_GUIDE.md) — Drop-in UE5 settings for meshes, textures, foliage, Niagara particles, and `SingleLayerWater`.

## License

MIT — see [LICENSE](LICENSE).
