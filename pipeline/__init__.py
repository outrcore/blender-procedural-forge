"""Clean-room procedural Blender 5.x + Unreal Engine 5 asset pipeline."""

from pipeline.material_optics import (
    MEASURED_PBR_CATALOG,
    beer_lambert_transmittance,
    dual_lobe_clearcoat_brdf,
    fresnel_conductor,
    fresnel_schlick,
    ggx_anisotropic,
    ggx_ndf,
    lekner_dorf_wet_albedo,
)
from pipeline.pbr_tiling import (
    height_to_normal_dx,
    height_to_normal_gl,
    make_periodic_seamless,
    measure_periodic_seam_diff,
    periodic_fbm,
)
from pipeline.scale_standards import validate_mesh_bounds
from pipeline.unreal_export import (
    convert_normal_gl_to_dx,
    convert_yup_meters_to_ue5_zup_cm,
    export_ue5_obj,
    pack_orm_texture,
)

__all__ = [
    "MEASURED_PBR_CATALOG",
    "beer_lambert_transmittance",
    "convert_normal_gl_to_dx",
    "convert_yup_meters_to_ue5_zup_cm",
    "dual_lobe_clearcoat_brdf",
    "export_ue5_obj",
    "fresnel_conductor",
    "fresnel_schlick",
    "ggx_anisotropic",
    "ggx_ndf",
    "height_to_normal_dx",
    "height_to_normal_gl",
    "lekner_dorf_wet_albedo",
    "make_periodic_seamless",
    "measure_periodic_seam_diff",
    "pack_orm_texture",
    "periodic_fbm",
    "validate_mesh_bounds",
]
