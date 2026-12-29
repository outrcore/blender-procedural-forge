# Unreal Engine 5 Integration Guide

Every demo in `blender-procedural-forge` includes a `--ue5` flag that outputs Unreal Engine 5-ready textures and meshes directly alongside standard Blender/OpenGL assets.

## 1. Coordinate System & Scale (`1 m = 100 cm`)

| Property | Authoring (Blender / `pipeline/`) | Unreal Engine 5 | Conversion (`pipeline/unreal_export.py`) |
| :--- | :--- | :--- | :--- |
| Up axis | `+Y` (OBJ export) | `+Z` | `(x, y, z) -> (x, z, y) * 100.0` |
| Units | Meters (`1.0 BU = 1.0 m`) | Centimeters (`1 UE unit = 1 cm`) | Multiply by `100.0` |
| Import Scale | `1.0` | `1.0` | Keep `Import Uniform Scale = 1.0` |

When importing a `*_ue5.obj` file into UE5:
- Check **Import Normals** (or **Compute Normals** for displaced wave sheets).
- Enable **Build Nanite** for high-triangle terrain, water tiles, hero conifers, and macro sand/particle close-ups.
- Leave **Build Nanite** OFF for `20–44`-tri Niagara GPU-instanced particle proxies.

## 2. Normal Maps & Packed `ORM` Textures

Unreal Engine 5 expects **DirectX (`-Y` green channel)** normal maps and prefers channel-packed linear masks:

| Texture File | Color Space (`sRGB`) | UE5 Compression | Wiring |
| :--- | :---: | :--- | :--- |
| `albedo.png` / `albedo_beer_lambert.png` | **ON** | `Default (DXT1/BC1)` | `Base Color` |
| `normal_dx.png` | **OFF** | `Normalmap (BC5)` | `Normal` (do NOT enable Flip Green Channel) |
| `orm.png` | **OFF** | `Masks (no sRGB)` | `R -> Ambient Occlusion`, `G -> Roughness`, `B -> Metallic` |
| `height.png` / `height_gerstner.png` | **OFF** | `Grayscale (G8)` | Displacement / Parallax Occlusion / WPO |
| `glint_mask.png` | **OFF** | `Grayscale (G8)` | Multiply into `Specular` or `Coat` sparkle mask |
| `foam_mask.png` / `caustics.png` | **OFF** | `Grayscale (G8)` | Water crest foam blend & shallow bed caustics |

> Note: `normal_gl.png` is also exported for Blender, Unity, Godot, and Metal/WebGL consumers.

## 3. Sand & Water PBR (`demo_sand_pbr` & `demo_water_kit`)

### Sand Materials
- Blend between `play_sand_dry` and `play_sand_damp` by your terrain/excavation moisture weight (`0..1`).
- Multiply `albedo * lerp(1.0, AO, 0.45)` in crevices and add directional micro-specular sparkle using `glint_mask.png` under a `DirectionalLight`.

### UE5 `SingleLayerWater` Absorption Coefficients (`sigma_rgb`)
Plug these physical Beer-Lambert `sigma` values directly into your UE5 `SingleLayerWaterMaterialOutput` node (`Absorption Coefficients`, unit `1/m`; scale by `0.01` if your shader evaluates per-centimeter):

| Water Preset | Depth (m) | `sigma_rgb` (`1/m`) | `sigma_rgb` (`1/cm`) | Roughness Base |
| :--- | :---: | :---: | :---: | :---: |
| `rain_puddle_0p08m` | `0.08` | `(1.85, 2.20, 3.10)` | `(0.0185, 0.0220, 0.0310)` | `0.045` |
| `shallow_moat_0p15m` | `0.15` | `(0.45, 0.068, 0.022)` | `(0.0045, 0.00068, 0.00022)` | `0.032` |
| `turquoise_lagoon_1p0m` | `1.00` | `(0.45, 0.068, 0.022)` | `(0.0045, 0.00068, 0.00022)` | `0.038` |
| `river_rapids_2p5m` | `2.50` | `(0.48, 0.180, 0.240)` | `(0.0048, 0.00180, 0.00240)` | `0.075` |
| `ocean_swell_12m` | `12.0` | `(0.52, 0.145, 0.085)` | `(0.0052, 0.00145, 0.00085)` | `0.062` |
| `abyssal_ocean_40m` | `40.0` | `(0.45, 0.068, 0.022)` | `(0.0045, 0.00068, 0.00022)` | `0.055` |

Combine with `normal_dx.png` scrolling along two opposing UV vectors, `foam_mask.png` on steep crests/shorelines, and `caustics.png` projected onto shallow submerged beds.

## 4. Niagara GPU Particles & `4x4` SubUV Flipbooks

Both `demo_sand_particles` and `demo_water_kit` export:
- **High-tri hero meshes (`*_hero.obj`)**: For hero close-ups, slow-mo impacts, or Nanite scatter.
- **Low-poly Niagara proxies (`*_low.obj`, `20–44` tris)**: For 100k+ GPU-instanced Niagara Mesh Renderers.
- **`4x4` SubUV flipbooks (`1024x1024` RGBA + `normal_dx.png` / `normal_gl.png`)**:
  1. Import `*_4x4_rgba.png` (`sRGB=ON`) and `*_4x4_normal_dx.png` (`Normalmap`, `sRGB=OFF`).
  2. In your Niagara Sprite Material, use a **SubUV Function** node with `Grid Size = (4, 4)`.
  3. Set the Niagara Sprite Renderer's **Sub Image Size** to `(4, 4)` and animate `SubImageIndex` from `0` to `15` over normalized particle age.

## 5. Foliage Vertex Color Masks (`demo_allometric_conifer`)

When importing stylized or procedural foliage with vertex color masks:
- `R`: Subsurface scattering weight (wire into **Subsurface Color** multiplier for sunlit backlit needles)
- `G`: Wind sway flexibility (`0` on trunk/buttress roots, `1` on outer branch tips -> wire into **World Position Offset**)
- `B`: Per-cluster flutter phase offset (prevents synchronized robotic swaying)
- `A`: Canopy ambient occlusion (darker inside crown, bright on outer shell -> wire into **Ambient Occlusion**)
