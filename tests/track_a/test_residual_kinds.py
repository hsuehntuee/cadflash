"""Residual kinds (contract K15): constructed parts whose kind is known by construction."""
import math

import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.track_a import residual_kinds as RK
from cadflash.track_a.residual_kinds import KINDS, classify_residual, face_classes, kind_volumes

m3d = pytest.importorskip("manifold3d")

from cadflash.track_a.mesh_kernel import manifold_to_trimesh, program_to_manifold  # noqa: E402


def ext(prof, z0, z1, mode="add", plane="XY"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def rect(cx, cy, w, h):
    return {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h}


BLOCK = [ext(rect(0, 0, 60, 40), 0, 20)]  # x -30..30, y -20..20, z 0..20


def block_solid():
    return program_to_manifold(BLOCK)


def mesh(solid):
    return manifold_to_trimesh(solid)


def only(regions, sign=None):
    rs = [r for r in regions if sign is None or r["sign"] == sign]
    assert rs, regions
    return rs[0]


def test_contract_shape_and_order():
    target = block_solid() - m3d.Manifold.cube((10, 10, 8)).translate((-5, -5, 12))
    regs = classify_residual(BLOCK + [ext(rect(20, 0, 4, 4), 20, 23)], mesh(target), max_regions=8)
    assert len(regs) == 2
    for r in regs:
        assert set(r) == {"kind", "sign", "volume_mm3", "frac", "min", "max"}
        assert r["kind"] in KINDS and r["sign"] in ("missing", "extra")
        assert len(r["min"]) == len(r["max"]) == 3
    assert [r["volume_mm3"] for r in regs] == sorted((r["volume_mm3"] for r in regs), reverse=True)
    assert classify_residual(BLOCK, mesh(target), max_regions=0) == []


def test_missing_pocket_is_prismatic():
    pocket = m3d.Manifold.cube((10, 10, 8)).translate((-5, -5, 12))
    target = block_solid() - pocket  # the target has a pocket the program lacks: extra
    r = only(classify_residual(BLOCK, mesh(target)))
    assert r["kind"] == "prismatic" and r["sign"] == "extra"
    assert r["volume_mm3"] == pytest.approx(800.0, rel=1e-9)
    assert r["frac"] == pytest.approx(800.0 / (48000.0 - 800.0), rel=1e-6)
    assert r["min"] == pytest.approx([-5, -5, 12]) and r["max"] == pytest.approx([5, 5, 20])
    # and the other way: the program has the pocket, the target is solid -> missing, prismatic
    prog = BLOCK + [ext(rect(0, 0, 10, 10), 12, 20, "cut")]
    r = only(classify_residual(prog, mesh(block_solid())))
    assert r["kind"] == "prismatic" and r["sign"] == "missing"


def test_slanted_wall_is_still_prismatic():
    # a wedge cut along Y (a ramp seen from the side): normal has one zero component -> wall face
    wedge = m3d.Manifold.extrude(m3d.CrossSection([np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0]])]), 40.0)
    wedge = wedge.rotate((90, 0, 0)).translate((10, 20, 10))  # in the XZ plane, through Y
    target = block_solid() - wedge
    r = only(classify_residual(BLOCK, mesh(target)))
    assert r["kind"] == "prismatic"


def countersunk_target(r_top=8.0, r_bot=3.0, depth=5.0):
    cone = m3d.Manifold.cylinder(depth, r_bot, r_top, 96).translate((0, 0, 20 - depth))
    return block_solid() - cone


def test_countersink_cone_is_cone():
    # the program drills the straight 3 mm hole; the countersink cone is left over
    prog = BLOCK + [Action("hole", {"plane": "XY", "cx": 0, "cy": 0, "r": 3.0})]
    target = countersunk_target() - m3d.Manifold.cylinder(30, 3.0, 3.0, 96).translate((0, 0, -5))
    r = only(classify_residual(prog, mesh(target)))
    assert r["kind"] == "cone" and r["sign"] == "extra"
    cone_v = math.pi * 5.0 / 3.0 * (64 + 24 + 9) - math.pi * 9 * 5.0
    assert r["volume_mm3"] == pytest.approx(cone_v, rel=0.01)


def test_chamfer_plane_on_a_corner_is_cone():
    # a corner cut by a plane with no zero normal component: constant slope
    n = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    half = block_solid().trim_by_plane(tuple(-n), -float(n @ np.array([25.0, 15.0, 15.0])))
    r = only(classify_residual(BLOCK, mesh(half)))
    assert r["kind"] == "cone" and r["sign"] == "extra"


def test_spherical_dome_is_curved():
    dome = m3d.Manifold.sphere(12.0, 96).translate((0, 0, 20)) ^ m3d.Manifold.cube((40, 40, 20)).translate((-20, -20, 20))
    target = block_solid() + dome
    r = only(classify_residual(BLOCK, mesh(target)))
    assert r["kind"] == "curved" and r["sign"] == "missing"
    assert r["volume_mm3"] == pytest.approx(2.0 / 3.0 * math.pi * 12.0 ** 3, rel=0.01)


def test_disjoint_extra_box_is_extra_body():
    prog = BLOCK + [ext(rect(100, 0, 10, 10), 0, 10)]
    regs = classify_residual(prog, mesh(block_solid()))
    assert len(regs) == 1
    r = regs[0]
    assert r["kind"] == "extra_body" and r["sign"] == "extra"
    assert r["volume_mm3"] == pytest.approx(1000.0, rel=1e-9)
    assert r["min"] == pytest.approx([95, -5, 0]) and r["max"] == pytest.approx([105, 5, 10])


def test_extra_box_touching_the_target_is_not_an_extra_body():
    prog = BLOCK + [ext(rect(35, 0, 10, 10), 0, 10)]  # glued to the block's +x face
    r = only(classify_residual(prog, mesh(block_solid())))
    assert r["kind"] == "prismatic"


def test_thin_sliver_is_small_features_and_a_thin_fin_is_thin_wall():
    # the program stops 0.1 mm below the target's top face: a 60 x 40 x 0.1 sliver (M3 kinds;
    # since M4 the same region is an offset skin, see the tests below)
    prog = [ext(rect(0, 0, 60, 40), 0, 19.9)]
    r = only(classify_residual(prog, mesh(block_solid()), skin=False))
    assert r["kind"] == "small_features" and r["sign"] == "missing"
    # a 1 mm fin of 40 x 15 on top that the program lacks; min_feature 0.5 -> thin wall
    fin = m3d.Manifold.cube((1.0, 40.0, 15.0)).translate((0, -20, 20))
    regs = classify_residual(BLOCK, mesh(block_solid() + fin), hints={"min_feature": 0.5})
    assert only(regs)["kind"] == "thin_wall"
    # with min_feature 2 mm the same fin is below the smallest feature
    assert only(classify_residual(BLOCK, mesh(block_solid() + fin), hints={"min_feature": 2.0}))["kind"] == \
        "small_features"


def test_equal_solids_and_bad_inputs_give_nothing(monkeypatch):
    assert classify_residual(BLOCK, mesh(block_solid())) == []
    assert classify_residual(BLOCK, None) == []
    import trimesh

    open_box = trimesh.creation.box((1, 1, 1))
    open_box = trimesh.Trimesh(open_box.vertices, open_box.faces[:-2], process=False)
    assert classify_residual(BLOCK, open_box) == []
    monkeypatch.setattr("cadflash.track_a.mesh_kernel.HAVE_MANIFOLD", False)
    assert classify_residual(BLOCK, mesh(block_solid() - m3d.Manifold.cube((1, 1, 1)))) == []


def test_missing_manifold3d_returns_empty(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name.endswith("mesh_kernel") or name == "manifold3d":
            raise ImportError("no manifold3d")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert classify_residual(BLOCK, object()) == []


def test_face_classes_and_kind_volumes():
    s = math.sin(math.radians(3.0))
    n = np.array([[0, 0, 1], [s, 0, 1], [1, 1, 0], [1, 2, 3], [s, s, 1]], dtype=float)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    assert face_classes(n).tolist() == [2, 2, 1, 0, 2]
    kv = kind_volumes([{"kind": "cone", "volume_mm3": 2.0}, {"kind": "cone", "volume_mm3": 1.5},
                       {"kind": "prismatic", "volume_mm3": 4.0}])
    assert set(kv) == set(KINDS) and kv["cone"] == 3.5 and kv["prismatic"] == 4.0 and kv["unknown"] == 0.0
    assert RK._kind(1.0, 0.0, np.zeros(3), np.ones(3), np.zeros((0, 3)), np.zeros(0), 0.4) == "unknown"


def test_thin_curved_skin_is_curved_not_small_features():
    # a 0.3 mm high spherical cap (sphere radius 20 mm) on the top face: thinner than
    # min_feature, but its faces are compound, so the kind names the geometry the set lacks
    R = 20.0
    cap = m3d.Manifold.sphere(R, 256).translate((0, 0, 20.3 - R)) ^ m3d.Manifold.cube((40, 40, 5)).translate((-20, -20, 20))
    r = only(classify_residual(BLOCK, mesh(block_solid() + cap), hints={"min_feature": 0.4}))
    assert r["kind"] == "curved" and r["sign"] == "missing"


# ---------------------------------------------------------------- M4: offset_skin (contract K15)

def residual_volume(prog, target_solid) -> float:
    S = program_to_manifold(prog)
    return float((target_solid - S).volume()) + float((S - target_solid).volume())


def test_face_misplaced_by_less_than_min_feature_is_offset_skin():
    # the top face sits 0.1 mm low (missing skin) and the +x face 0.2 mm out (extra skin)
    prog = [ext(rect(0.1, 0, 60.2, 40), 0, 19.9)]
    regs = classify_residual(prog, mesh(block_solid()), hints={"min_feature": 0.5})
    kinds = {(r["sign"], r["kind"]) for r in regs}
    assert ("missing", "offset_skin") in kinds and ("extra", "offset_skin") in kinds, regs
    top = only(regs, "missing")
    assert top["volume_mm3"] == pytest.approx(60 * 40 * 0.1, rel=0.01)
    assert top["min"][2] == pytest.approx(19.9) and top["max"][2] == pytest.approx(20.0)


def test_misplaced_side_face_of_a_slot_is_offset_skin():
    # a 10 mm slot cut 0.3 mm too wide on one side: the skin lies along the slot's wall
    target = block_solid() - m3d.Manifold.cube((10, 40, 10)).translate((-5, -20, 10))
    prog = BLOCK + [ext(rect(-0.15, 0, 10.3, 40), 10, 20, "cut")]
    r = only(classify_residual(prog, mesh(target), hints={"min_feature": 0.5}))
    assert r["kind"] == "offset_skin" and r["sign"] == "missing"


def test_missing_feature_thinner_than_min_feature_is_small_features():
    # a 0.2 mm pad of 10 x 10 on top of the block: thin, along the program's top face, but it
    # does not have that face's outline (a detail, not a misplaced face)
    pad = m3d.Manifold.cube((10, 10, 0.2)).translate((-5, -5, 20))
    r = only(classify_residual(BLOCK, mesh(block_solid() + pad), hints={"min_feature": 0.5}))
    assert r["kind"] == "small_features" and r["sign"] == "missing"
    # a 0.3 mm fin standing free of every program face
    fin = m3d.Manifold.cube((0.3, 20, 10)).translate((0, -10, 20))
    r = only(classify_residual(BLOCK, mesh(block_solid() + fin), hints={"min_feature": 0.5}))
    assert r["kind"] == "small_features"


def test_misplaced_face_thicker_than_min_feature_is_not_offset_skin():
    prog = [ext(rect(0, 0, 60, 40), 0, 19.0)]  # 1 mm low, min_feature 0.5
    r = only(classify_residual(prog, mesh(block_solid()), hints={"min_feature": 0.5}))
    assert r["kind"] != "offset_skin"
    assert r["kind"] == "thin_wall"


def test_kind_volumes_sum_to_the_residual_volume():
    target = block_solid() + m3d.Manifold.cube((10, 10, 0.2)).translate((-5, -5, 20)) \
        - m3d.Manifold.cube((8, 8, 6)).translate((10, 0, 14))
    prog = [ext(rect(0.1, 0, 60.2, 40), 0, 19.9), ext(rect(-25, -15, 4, 4), 19.9, 23)]
    regs = classify_residual(prog, mesh(target), hints={"min_feature": 0.5}, max_regions=100)
    kv = kind_volumes(regs)
    assert "offset_skin" in kv and kv["offset_skin"] > 0
    assert sum(kv.values()) == pytest.approx(residual_volume(prog, target), rel=1e-6)


def test_skin_off_gives_the_m3_kinds_and_legacy_kind_maps_offset_skin():
    prog = [ext(rect(0, 0, 60, 40), 0, 19.9)]
    assert only(classify_residual(prog, mesh(block_solid()), skin=False))["kind"] == "small_features"
    assert RK.legacy_kind("offset_skin") == "small_features"
    assert RK.legacy_kind("cone") == "cone"
