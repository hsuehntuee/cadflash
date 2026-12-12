"""The revolve kind end to end (M4 package V, contract K22): validation, voxels against the exact
kernel, STEP and OpenSCAD against the kernel, JSON, parameters, the clean-up rule and a mesh with a
countersunk hole converted to a program with one revolve."""
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("manifold3d")

from cadflash.core.dsl import Action, program_from_json, program_to_json  # noqa: E402
from cadflash.track_a.executor import VoxelExecutor, grid_frame  # noqa: E402
from cadflash.track_a.generator import program_bounds  # noqa: E402
from cadflash.track_a.mesh_kernel import action_to_manifold, program_to_manifold  # noqa: E402
from cadflash.track_a.ops import REGISTRY, action_label  # noqa: E402


def ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def rect(cx, cy, w, h):
    return {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h}


def circ(cx, cy, r):
    return {"type": "circle", "cx": cx, "cy": cy, "r": r}


def rev(axis, cx, cy, profile, mode):
    return Action("revolve", {"axis": axis, "cx": cx, "cy": cy, "profile": profile, "mode": mode})


def hole(plane, cx, cy, r, z0=None, z1=None):
    p = {"plane": plane, "cx": cx, "cy": cy, "r": r}
    if z0 is not None:
        p["z0"], p["z1"] = z0, z1
    return Action("hole", p)


PLATE = ext("XY", rect(0, 0, 62, 40), 0, 10)  # 62 mm: a 0.5 mm pitch at 128, faces on voxel planes
BLOCK = ext("XY", rect(0, 0, 40, 40), 0, 40)  # x, y in -20..20, z in 0..40 (faces on voxel planes at 128)

# 14 revolve programs: cone, countersink on a hole, conical cap, chamfer on a round boss, V-groove,
# drill tip, turned shaft and a revolve-only body; add and cut; about X, Y and Z
PROGRAMS = {
    "cone_add_Z": [PLATE, rev("Z", 5, 3, [[0, 10], [8, 10], [0, 22]], "add")],
    "countersink_cut_Z": [PLATE, hole("XY", -12, 4, 3), rev("Z", -12, 4, [[0, 3], [8, 11], [0, 11]], "cut")],
    "countersunk_hole_cut_Z": [PLATE, rev("Z", 12, -5, [[0, -1], [3, -1], [3, 6], [7, 10], [7, 11], [0, 11]], "cut")],
    "cap_add_Z": [PLATE, rev("Z", -10, 0, [[0, 10], [9, 10], [4, 17], [0, 17]], "add")],
    "chamfer_boss_cut_Z": [ext("XY", circ(0, 0, 31), 0, 8), ext("XY", circ(0, 0, 15), 8, 20), hole("XY", 0, 0, 7),
                           rev("Z", 0, 0, [[11, 21], [16, 16], [16, 21]], "cut")],
    "groove_cut_Z": [ext("XY", circ(0, 0, 20), 0, 30), rev("Z", 0, 0, [[22, 10], [17, 15], [22, 20]], "cut")],
    "cone_add_X": [BLOCK, rev("X", 0, 20, [[0, 20], [10, 20], [0, 32]], "add")],
    "countersink_cut_X": [BLOCK, hole("YZ", 5, 20, 4), rev("X", 5, 20, [[0, 12], [9, 21], [0, 21]], "cut")],
    "chamfer_boss_cut_X": [BLOCK, ext("YZ", circ(0, 20, 12), 20, 30), rev("X", 0, 20, [[9, 31], [13, 27], [13, 31]], "cut")],
    "cap_add_Y": [BLOCK, rev("Y", 0, 20, [[0, 20], [11, 20], [5, 28], [0, 28]], "add")],
    "countersink_cut_Y": [BLOCK, hole("XZ", -6, 15, 3.5), rev("Y", -6, 15, [[0, -12.5], [8.5, -21], [0, -21]], "cut")],
    "drill_tip_cut_Y": [BLOCK, rev("Y", 5, 25, [[0, 4], [5, 7], [5, 21], [0, 21]], "cut")],
    "shaft_add_X": [BLOCK, rev("X", 0, 20, [[0, 19], [8, 19], [8, 26], [5, 29], [5, 36], [0, 36]], "add")],
    "bottle_add_Z": [rev("Z", 0, 0, [[0, 0], [12, 0], [12, 20], [10, 24], [5, 27], [5, 33], [4, 33], [0, 33]], "add"),
                     hole("XY", 0, 0, 3, 8, 40)],
}


def test_every_program_is_valid_and_has_a_label():
    kinds = {(a.params["axis"], a.params["mode"]) for p in PROGRAMS.values() for a in p if a.op == "revolve"}
    assert {"X", "Y", "Z"} == {ax for ax, _ in kinds} and {"add", "cut"} == {m for _, m in kinds}
    assert len(PROGRAMS) >= 12
    for prog in PROGRAMS.values():
        for a in prog:
            REGISTRY.validate(a)
        lab = action_label(prog[-1] if prog[-1].op == "revolve" else prog[0])
        assert "revolve" in lab and "about" in lab


@pytest.mark.parametrize("profile, why", [
    ([[0, 0], [-1, 0], [0, 3]], "r"),
    ([[0, 0], [2, 0]], "points"),
    ([[0, 0], [1, 0], [2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5], [0, 6]], "points"),
    ([[0, 0], [6, 0], [0, 4], [5, 6]], "cross"),
    ([[0, 0], [1, 0], [2, 0]], "area"),
    ([[0, 0], [1, float("nan")], [0, 2]], "point"),
])
def test_invalid_profiles_are_rejected(profile, why):
    with pytest.raises(ValueError, match=why if why != "points" else "points"):
        REGISTRY.validate(rev("Z", 0, 0, profile, "add"))


def test_bad_axis_and_mode_are_rejected():
    with pytest.raises(ValueError):
        REGISTRY.validate(rev("W", 0, 0, [[0, 0], [1, 0], [0, 1]], "add"))
    with pytest.raises(ValueError):
        REGISTRY.validate(rev("Z", 0, 0, [[0, 0], [1, 0], [0, 1]], "both"))


def test_existing_kinds_and_their_json_do_not_change():
    a = ext("XY", rect(0, 0, 10, 5), 0, 2)
    assert a.key() == ('{"op":"extrude","params":{"mode":"add","plane":"XY","profile":{"cx":0,"cy":0,"h":5,"type":"rect",'
                       '"w":10},"z0":0,"z1":2}}')
    assert REGISTRY.names()[:4] == ["extrude", "hole", "fillet", "stop"]


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_json_round_trip(name):
    prog = PROGRAMS[name]
    back = program_from_json(program_to_json(prog))
    assert [a.key() for a in back] == [a.key() for a in prog]
    assert json.loads(program_to_json(back)) == json.loads(program_to_json(prog))


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_voxel_volume_within_2_percent_at_128(name):
    prog = PROGRAMS[name]
    exact = float(program_to_manifold(prog).volume())
    shape, origin, pitch = grid_frame(*program_bounds(prog), res=128)
    ex = VoxelExecutor(shape, origin, pitch)
    vox = float(np.count_nonzero(ex.execute(prog))) * pitch ** 3
    assert abs(vox - exact) <= 0.02 * exact, (vox, exact)


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_region_and_window_agree_with_execute(name):
    prog = PROGRAMS[name]
    shape, origin, pitch = grid_frame(*program_bounds(prog), res=48)
    ex = VoxelExecutor(shape, origin, pitch)
    full = ex.execute(prog)
    win = (slice(5, 40), slice(3, 30), slice(10, 45))
    assert np.array_equal(ex.execute_window(prog, win), full[win])
    r = ex.region(prog[-1] if prog[-1].op == "revolve" else prog[0])
    assert r is not None and r[1].shape == full[r[0]].shape


def test_revolve_volume_matches_pappus():
    # a cone r = 6, h = 9: V = pi r^2 h / 3, the kernel's 256-gon within 0.02%
    a = rev("Z", 1, 2, [[0, 0], [6, 0], [0, 9]], "add")
    v = float(action_to_manifold(a, segments=256).volume())
    assert abs(v - math.pi * 36 * 9 / 3) <= 2e-4 * v
    b = rev("Y", 1, 2, [[0, 0], [6, 0], [0, 9]], "add")
    assert abs(float(action_to_manifold(b, segments=256).volume()) - v) <= 1e-9 * v


def test_rectangle_revolve_is_the_circle_prism():
    for axis, plane in (("Z", "XY"), ("Y", "XZ"), ("X", "YZ")):
        a = rev(axis, 3, -2, [[0, 1], [4, 1], [4, 7], [0, 7]], "add")
        b = ext(plane, circ(3, -2, 4), 1, 7)
        va, vb = float(action_to_manifold(a).volume()), float(action_to_manifold(b).volume())
        assert abs(va - vb) <= 1e-9 * vb
        assert np.allclose(np.asarray(action_to_manifold(a).bounding_box()),
                           np.asarray(action_to_manifold(b).bounding_box()), atol=1e-9)


def test_cut_before_material_is_a_no_op():
    prog = [rev("Z", 0, 0, [[0, 0], [3, 0], [0, 3]], "cut"), PLATE]
    assert abs(float(program_to_manifold(prog).volume()) - 62 * 40 * 10.0) < 1e-6


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_parameter_table_edit_of_one_radius_rebuilds_the_solid(name):
    from cadflash.track_a.annotate import annotate
    from cadflash.track_a.params import apply_params, build_param_table

    prog = PROGRAMS[name]
    table = build_param_table(prog, annotate(prog))
    step = max(i for i, a in enumerate(prog) if a.op == "revolve")
    feat = table["features"][str(step)]
    radii = [p for p in table["params"] if p["name"].startswith(feat + "_r")]
    assert radii, table["params"]
    assert apply_params(prog, table) == prog  # the table reproduces the program
    prm = max(radii, key=lambda q: q["value"])  # the outer radius always changes the solid
    new = apply_params(prog, table, {prm["name"]: prm["value"] * 0.9})
    assert new[step] != prog[step]
    v0, v1 = float(program_to_manifold(prog).volume()), float(program_to_manifold(new).volume())
    assert abs(v1 - v0) > 1e-6 * v0


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_cleanliness_and_feature_match_know_the_kind(name):
    from cadflash.track_a.cleanliness import cleanliness_report
    from cadflash.track_a.featurematch import feature_match, revolve_match
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    prog = PROGRAMS[name]
    rep = cleanliness_report(prog, program_to_trimesh(prog))
    assert rep["redundant_ops"] == [] and rep["iou"] > 0.9999
    fm = feature_match(prog, prog)
    assert fm["recall"] == 1.0
    rm = revolve_match(prog, prog)
    assert rm["one_op"] and rm["found"] == rm["n_gt"]
    assert not revolve_match(prog, [])["one_op"]
    # a revolve moved off its axis by 1 mm is not the same revolve
    moved = [a if a.op != "revolve" else Action("revolve", dict(a.params, cx=a.params["cx"] + 1.0)) for a in prog]
    assert not revolve_match(prog, moved)["one_op"]


def test_redundant_revolve_is_reported():
    from cadflash.track_a.cleanliness import cleanliness_report
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    prog = PROGRAMS["countersink_cut_Z"]
    rep = cleanliness_report(prog + [prog[-1]], program_to_trimesh(prog))
    assert rep["redundant_ops"] == [3]


# ---------------------------------------------------------------- the clean-up rule

@pytest.mark.parametrize("axis, plane", [("Z", "XY"), ("Y", "XZ"), ("X", "YZ")])
@pytest.mark.parametrize("mode, profile, kind", [
    ("cut", [[0, -25], [3, -25], [3, 50], [0, 50]], "through"),
    ("cut", [[0, 4], [3, 4], [3, 8], [0, 8]], "blind"),
    ("add", [[0, 40], [4, 40], [4, 46], [0, 46]], "add"),
])
def test_rectangular_revolve_is_rewritten_with_equal_volume(axis, plane, mode, profile, kind):
    from cadflash.track_a.mesh_kernel import program_to_trimesh
    from cadflash.track_a.simplify import cleanup_program

    if axis != "Z" and kind == "add":
        profile = [[0, 20], [4, 20], [4, 26], [0, 26]]
    prog = [BLOCK, rev(axis, 5, 20 if axis != "Z" else 5, profile, mode)]
    out, log = cleanup_program(prog, program_to_trimesh(prog))
    assert len(out) == 2 and out[1].op == ("extrude" if mode == "add" else "hole")
    assert out[1].params["plane"] == plane
    if kind == "through":
        assert out[1].params.get("z0") is None
    if kind == "blind":
        assert (out[1].params["z0"], out[1].params["z1"]) == (4, 8)
    v0, v1 = float(program_to_manifold(prog).volume()), float(program_to_manifold(out).volume())
    assert abs(v1 - v0) <= 1e-6 * v0
    assert any(c.get("stage") == "revolve" for c in log["changes"])


def test_non_rectangular_revolve_is_kept_by_the_rule():
    from cadflash.track_a.revolve_proposals import rect_revolve_rewrite

    prog = PROGRAMS["countersink_cut_Z"]
    out, notes = rect_revolve_rewrite(prog)
    assert out == prog and notes == []
    annulus = [BLOCK, rev("Z", 0, 0, [[2, 10], [5, 10], [5, 20], [2, 20]], "cut")]
    assert rect_revolve_rewrite(annulus)[0] == annulus  # the shorter program is the revolve


# ---------------------------------------------------------------- exports

def _cq_volume(prog, tmp_path):
    cq = pytest.importorskip("cadquery")
    from cadflash.track_a.codegen_cq import program_to_cadquery
    from cadflash.track_a.export import run_cadquery_script

    result = run_cadquery_script(program_to_cadquery(prog, version="test"))
    solids = result.solids().vals()
    assert len(solids) == 1 and solids[0].isValid()
    path = tmp_path / "model.step"
    cq.exporters.export(result, str(path))
    back = cq.importers.importStep(str(path)).solids().vals()
    assert len(back) == 1 and back[0].isValid()
    return float(back[0].Volume())


@pytest.mark.cad
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_step_within_0_1_percent_of_the_kernel(name, tmp_path):
    prog = PROGRAMS[name]
    k = float(program_to_manifold(prog, segments=256).volume())
    assert abs(_cq_volume(prog, tmp_path) - k) <= 1e-3 * k


@pytest.mark.cad
def test_step_with_a_parameter_table(tmp_path):
    cq = pytest.importorskip("cadquery")  # noqa: F841
    from cadflash.track_a.codegen_cq import program_to_cadquery
    from cadflash.track_a.export import run_cadquery_script
    from cadflash.track_a.params import build_param_table

    prog = PROGRAMS["countersink_cut_Y"]
    table = build_param_table(prog)
    src = program_to_cadquery(prog, version="test", params=table)
    assert "revolve(\"Y\"" in src and "_r1" in src
    v = float(run_cadquery_script(src).val().Volume())
    k = float(program_to_manifold(prog, segments=256).volume())
    assert abs(v - k) <= 1e-3 * k


def _scad_render(args):
    src, path, openscad = args
    scad = path.with_suffix(".scad")
    stl = path.with_suffix(".stl")
    scad.write_text(src, encoding="utf-8")
    r = subprocess.run([openscad, "-o", str(stl), str(scad)], capture_output=True, text=True, timeout=300)
    return r.returncode, stl, r.stderr[-1500:]


@pytest.mark.scad
def test_openscad_within_0_5_percent_and_closed(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    from cadflash.track_a.codegen_scad import program_to_openscad
    from cadflash.track_a.export import find_openscad

    openscad = find_openscad()
    if openscad is None:
        pytest.skip("OpenSCAD not found")
    jobs = {k: (program_to_openscad(p, version="test"), tmp_path / k, openscad) for k, p in PROGRAMS.items()}
    with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
        res = dict(zip(jobs, pool.map(_scad_render, jobs.values())))
    bad = []
    for k, (code, stl, err) in res.items():
        assert code == 0 and stl.exists(), (k, err)
        m = trimesh.load(str(stl), force="mesh")
        kv = float(program_to_manifold(PROGRAMS[k], segments=256).volume())
        if not m.is_watertight or abs(float(m.volume) - kv) > 5e-3 * kv:
            bad.append((k, float(m.volume), kv, m.is_watertight))
    assert not bad


def test_scripts_without_a_revolve_have_no_revolve_helper():
    from cadflash.track_a.codegen_cq import program_to_cadquery
    from cadflash.track_a.codegen_scad import program_to_openscad

    plain = [PLATE, hole("XY", 0, 0, 3)]
    assert "revolve" not in program_to_cadquery(plain, version="t")
    assert "revolve" not in program_to_openscad(plain, version="t")
    assert "def revolve(" in program_to_cadquery(PROGRAMS["cap_add_Y"], version="t")
    assert "rotate_extrude" in program_to_openscad(PROGRAMS["cap_add_Y"], version="t")


# ---------------------------------------------------------------- generator and search

def test_generate_revolve_has_exactly_one_revolve_and_leaves_generate_alone():
    from cadflash.track_a.generator import FAMILIES, generate, generate_revolve

    axes = set()
    for fam in FAMILIES:
        smp = generate_revolve(3, fam)
        assert sum(1 for a in smp.program if a.op == "revolve") == 1
        assert [a.key() for a in smp.program[:-1]] != [] and smp.program[-1].op == "revolve"
        axes.add(smp.program[-1].params["axis"])
        assert all(a.op != "revolve" for a in generate(3, fam).program)
    assert "Z" in axes


def test_cone_detection_only_on_cones():
    from cadflash.track_a.mesh_kernel import program_to_trimesh
    from cadflash.track_a.revolve_proposals import find_cones

    assert find_cones(program_to_trimesh([PLATE, hole("XY", 0, 0, 3), ext("XY", circ(10, 5, 4), 10, 14)])) == []
    cones = find_cones(program_to_trimesh(PROGRAMS["countersink_cut_X"]))
    assert len(cones) == 1 and cones[0]["axis"] == 0
    assert abs(cones[0]["cu"] - 5) < 1e-6 and abs(cones[0]["cv"] - 20) < 1e-6


def test_countersunk_hole_mesh_converts_to_one_revolve(tmp_path):
    pytest.importorskip("trimesh")
    from cadflash.track_a.cli import run_mesh2cad
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    prog = [ext("XY", rect(0, 0, 50, 36), 0, 8), hole("XY", 14, 0, 3),
            rev("Z", -12, 4, [[0, -1], [3.5, -1], [3.5, 4], [7.5, 8], [7.5, 9], [0, 9]], "cut")]
    mesh = program_to_trimesh(prog)
    path = tmp_path / "countersunk.stl"
    mesh.export(str(path))
    run_mesh2cad(str(path), str(tmp_path / "out"), step=False)
    out = json.loads((tmp_path / "out" / "program.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert sum(1 for a in out if a["op"] == "revolve") == 1, out
    assert summary["exact_iou"] >= 0.97


def test_policy_switch_off_and_no_cones_change_nothing():
    from cadflash.track_a.revolve_proposals import offer
    from cadflash.track_a.search_policy import GreedyResidualPolicy

    assert GreedyResidualPolicy.revolve is True

    class _P:
        revolve = False

    class _C:
        J = object()
        thr = 0.0
        mesh = None

    best = object()
    assert offer(_P(), None, _C(), best, ["v"]) == (best, ["v"])
    _P.revolve = True
    assert offer(_P(), None, _C(), best, ["v"]) == (best, ["v"])  # no mesh: nothing to propose


def test_tuple_revolve_edit_and_snap_preserve_source():
    from cadflash.track_a.env import _round_params
    from cadflash.track_a.params import apply_params, build_param_table

    points = ((0, 0), (4, 0), (4, 8), (0, 8))
    prog = [rev("Z", 0, 0, points, "add")]
    REGISTRY.validate(prog[0])
    table = build_param_table(prog)
    assert apply_params(prog, table) == prog
    edited = apply_params(prog, table, {"revolve_1_r1": 3.6})
    assert edited[0].params["profile"] == ((0, 0), (3.6, 0), (3.6, 8), (0, 8))
    assert prog[0].params["profile"] == points
    snapped = _round_params(edited[0].params, 1.0)
    assert snapped["profile"] == [list(point) for point in points]


@pytest.mark.parametrize("axis, plane", [("X", "YZ"), ("Y", "XZ"), ("Z", "XY")])
def test_boss_follows_edited_revolve_cap(axis, plane):
    from cadflash.track_a.params import apply_params, build_param_table

    # The closing edge is the top cap. Lowering it must not leave a floating boss.
    base = rev(axis, 0, 0, [[0, 8], [0, 0], [10, 0], [8, 8]], "add")
    prog = [base, ext(plane, circ(2, 0, 3), 8, 10)]
    table = build_param_table(prog)
    assert table["features"]["1"] == "boss_1"
    assert apply_params(prog, table) == prog
    edited = apply_params(prog, table, {"revolve_1_h2": 7})
    assert (edited[1].params["z0"], edited[1].params["z1"]) == (7, 9)
    assert len(program_to_manifold(edited).decompose()) == 1
