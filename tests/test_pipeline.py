"""End-to-end test suite for blender-procedural-forge (no Blender binary required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from demos.demo_allometric_conifer import generate_allometric_conifer
from demos.demo_modular_prop_details import generate_modular_props
from demos.demo_sand_particles import generate_sand_particles_pack
from demos.demo_sand_pbr import generate_sand_pbr_pack
from demos.demo_water_kit import generate_water_kit
from pipeline.blender_daemon import BlenderDaemonClient, BlenderDaemonServer
from pipeline.blender_preview import annotate_contact_sheet, validate_preview_sheet
from pipeline.concept_quadtree import decompose_concept_quadtree, render_quadtree_overlay
from pipeline.fast_mesh_numpy import (
    chamfered_box_batch,
    compute_vertex_normals,
    displaced_grid_sheet,
    solid_box_batch,
)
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
    pack_orm_texture,
)
from tools.repo_hygiene_check import scan_repository


def test_scale_and_unreal_conversions() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]], dtype=np.float32)
    b = validate_mesh_bounds(pts)
    assert b["valid"] is True
    assert b["size_ue5_cm"] == [200.0, 300.0, 400.0]

    ue = convert_yup_meters_to_ue5_zup_cm(pts)
    assert np.allclose(ue[1], [200.0, 400.0, 300.0])

    nrm_gl = np.full((8, 8, 3), [128, 200, 250], dtype=np.uint8)
    nrm_dx = convert_normal_gl_to_dx(nrm_gl)
    assert int(nrm_dx[0, 0, 1]) == 55
    assert int(nrm_dx[0, 0, 2]) == 250

    orm = pack_orm_texture(np.full((8, 8), 0.8), np.full((8, 8), 0.4), 0.2)
    assert orm.shape == (8, 8, 3) and orm.dtype == np.uint8
    assert int(orm[0, 0, 0]) == 204 and int(orm[0, 0, 1]) == 102 and int(orm[0, 0, 2]) == 51


def test_material_optics() -> None:
    assert len(MEASURED_PBR_CATALOG) == 12
    assert fresnel_schlick(0.0, 0.04)[0] > fresnel_schlick(1.0, 0.04)[0]
    fc = fresnel_conductor(1.0, (2.16, 2.0, 1.9), (2.93, 2.7, 2.5))
    assert all(0.0 <= c <= 1.0 for c in fc)
    assert ggx_ndf(1.0, 0.2) > ggx_ndf(0.2, 0.2)
    assert ggx_anisotropic(1.0, 0.0, 0.0, 0.1, 0.4) > 0.0
    cc = dual_lobe_clearcoat_brdf(0.5, (0.5, 0.5, 0.5))
    assert 0.0 < cc["coat_fresnel"] < 1.0
    dry = (0.75, 0.65, 0.50)
    wet = lekner_dorf_wet_albedo(dry, wetness=1.0)
    assert sum(wet) < sum(dry)
    t_shallow = beer_lambert_transmittance((0.45, 0.068, 0.022), 0.5)
    t_deep = beer_lambert_transmittance((0.45, 0.068, 0.022), 10.0)
    assert t_deep[0] < t_deep[2] < t_shallow[2]


def test_pbr_tiling_and_normals() -> None:
    rng = np.random.default_rng(7)
    arr = rng.random((64, 64, 3), dtype=np.float32) * 255.0
    seam = make_periodic_seamless(arr)
    sx, sy = measure_periodic_seam_diff(seam)
    assert sx < 25.0 and sy < 25.0

    f = periodic_fbm(64, rng, 2.0, 16.0)
    n_gl = height_to_normal_gl(f, 8.0)
    n_dx = height_to_normal_dx(f, 8.0)
    assert float(n_gl[..., 2].mean()) > 200.0
    assert np.array_equal(n_dx[..., 1], (255 - n_gl[..., 1].astype(np.int32)).astype(np.uint8))


def test_fast_mesh_numpy_and_daemon() -> None:
    v1, t1, _ = solid_box_batch(np.zeros((2, 3)), np.ones((2, 3)))
    assert len(v1) == 16 and len(t1) == 24
    v2, t2, _ = chamfered_box_batch(np.zeros((3, 3)), np.ones((3, 3)))
    assert len(v2) == 72 and len(t2) == 132
    vg, tg, ug = displaced_grid_sheet(8, 8, 4.0, 4.0, "gerstner")
    assert len(tg) == 128 and len(ug) == len(vg) and abs(float(vg[:, 1].min())) < 1e-5
    nrm = compute_vertex_normals(vg, tg)
    assert nrm.shape == vg.shape

    server = BlenderDaemonServer(host="127.0.0.1", port=0)
    assert server.handle_command({"cmd": "ping"})["ok"] is True
    res = server.handle_command({"cmd": "exec_snippet", "code": "result = params['x'] * 3", "params": {"x": 7}})
    assert res["ok"] is True and res["result"] == 21
    assert server.handle_command({"cmd": "shutdown"})["ok"] is True
    client = BlenderDaemonClient("127.0.0.1", 9999)
    assert client.host == "127.0.0.1" and client.port == 9999


def test_concept_quadtree_and_preview_validator(tmp_path: Path) -> None:
    img_arr = np.full((128, 128, 3), 210, dtype=np.uint8)
    img_arr[36:92, 36:92] = (30, 80, 140)
    img_arr[48:80:4, 48:80] = (240, 220, 60)
    im = Image.fromarray(img_arr)
    res = decompose_concept_quadtree(im, target_boxes=24, min_box_px=8)
    assert res["box_count"] >= 16
    ov = render_quadtree_overlay(im, res)
    assert ov.size == (128, 128)

    sheet = np.tile(np.linspace(0, 200, 1024, dtype=np.uint8)[None, :], (1024, 1))
    p = tmp_path / "qa.png"
    Image.fromarray(np.stack([sheet, sheet, sheet], axis=-1)).save(p)
    annotate_contact_sheet(p, ["demo qa", "status=OK"])
    assert validate_preview_sheet(p)["valid"] is True


def test_all_five_demos_with_ue5(tmp_path: Path) -> None:
    c = generate_allometric_conifer(tmp_path / "conifer", height_m=16.0, whorl_tiers=6, ue5=True)
    assert c["bounds"]["valid"] is True and Path(c["ue5_obj_path"]).is_file()

    s = generate_sand_pbr_pack(tmp_path / "sands", res=128, ue5=True)
    assert s["sand_count"] == 6
    assert (tmp_path / "sands/sands/play_sand_dry/normal_dx.png").is_file()
    assert (tmp_path / "sands/sands/play_sand_dry/orm.png").is_file()

    sp = generate_sand_particles_pack(tmp_path / "sp", ue5=True, flip_cell=64)
    assert sp["particle_count"] == 6 and sp["max_instanced_low_tris"] <= 64
    assert (tmp_path / "sp/flipbooks/dust_puff_4x4_normal_dx.png").is_file()

    w = generate_water_kit(tmp_path / "water", res=128, grid_n=16, ue5=True, flip_cell=64)
    assert w["water_count"] == 6 and w["mesh_count"] == 5
    by_d = {round(x["depth_m"], 2): x["mean_luminance"] for x in w["waters"]}
    assert by_d[0.15] > by_d[1.0] > by_d[2.5] > by_d[12.0] > by_d[40.0]
    assert (tmp_path / "water/waters/ocean_swell_12m/normal_dx.png").is_file()

    mp = generate_modular_props(tmp_path / "props", ue5=True)
    assert mp["prop_count"] == 2 and all(p["bounds"]["valid"] for p in mp["props"])


def test_repo_hygiene_clean() -> None:
    res = scan_repository()
    assert res["passed"] is True, res
