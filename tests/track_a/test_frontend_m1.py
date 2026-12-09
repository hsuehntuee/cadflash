"""Track A mesh front end (M1 package B): loading and repair, alignment in the env, trace payloads,
hint pinning in snap_program, run_mesh2cad / mesh2cad timings and outputs."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

pytest.importorskip("manifold3d")
sys.path.insert(0, str(Path(__file__).parent))
import mesh_fixtures_b as F  # noqa: E402

from cadflash.core.dsl import Action  # noqa: E402
from cadflash.core.events import read_trace, validate_trace  # noqa: E402
from cadflash.track_a.env import MeshToCadEnv, hint_pins, snap_program  # noqa: E402
from cadflash.track_a.executor import VoxelExecutor  # noqa: E402
from cadflash.track_a.metrics import iou  # noqa: E402
from cadflash.track_a.voxelize import decode_mesh_payload, voxelize_mesh  # noqa: E402

STAGES = ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "export_ms", "total_ms")


@pytest.fixture(scope="module")
def bracket_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("bracket")
    mesh = F.make("bracket")
    mesh.export(str(d / "aligned.stl"))
    F.rotate(mesh, F.fixed_rotation()).export(str(d / "rotated27.stl"))
    return d


# ---------------------------------------------------------------- loading, repair, alignment

def test_from_mesh_aligns_rotated_input(bracket_files):
    env_a = MeshToCadEnv.from_mesh(bracket_files / "aligned.stl")
    env_r = MeshToCadEnv.from_mesh(bracket_files / "rotated27.stl")
    assert np.array_equal(env_a.rotation, np.eye(3)) and env_a.aligned
    assert np.abs(env_r.rotation @ F.fixed_rotation() - np.eye(3)).max() < 1e-6
    # env.mesh is the aligned mesh: same place as the original part (float32 STL precision)
    assert np.abs(env_r.mesh.bounds - F.make("bracket").bounds).max() < 1e-4
    assert np.array_equal(env_a.target, env_r.target)  # identical voxel targets
    for env in (env_a, env_r):
        info = env.input_info
        assert set(info["timings"]) == {"load_ms", "repair_ms", "align_ms", "voxelize_ms", "hints_ms"}
        assert info["voxelize_ms"] > 0 and info["triangles"] == 1072 and info["watertight"]
        assert info["align"]["aligned"] is True and np.asarray(info["align"]["rotation"]).shape == (3, 3)
        assert info["repair"]["vertices_merged"] > 0  # STL stores every corner separately
    assert env_r.input_info["align"]["angle_deg"] == pytest.approx(27.0, abs=1e-3)


def test_from_mesh_without_alignment(bracket_files):
    env = MeshToCadEnv.from_mesh(bracket_files / "rotated27.stl", align=False)
    assert np.array_equal(env.rotation, np.eye(3)) and not env.aligned
    assert env.frame()["aligned"] is False
    assert env.input_info["align"]["method"] == "none"


@pytest.mark.parametrize("name", ["bracket", "l_bracket", "box"])
def test_random_rotations_give_relabeled_identical_targets(name):
    mesh = F.make(name)
    for seed in range(3):
        Q = F.random_rotation(seed)
        rot = F.rotate(mesh, Q)
        rot.vertices = np.asarray(rot.vertices).astype(np.float32).astype(np.float64)  # STL precision
        env = MeshToCadEnv.from_mesh(rot, hints=False)
        P = np.round(env.rotation @ Q)
        ref = MeshToCadEnv.from_mesh(F.rotate(mesh, P), align=False, hints=False)
        assert np.array_equal(env.target, ref.target), (name, seed)


@pytest.mark.parametrize("frac", [0.02, 0.10])
def test_repair_fills_holes(tmp_path, frac):
    mesh = F.make("bracket")
    ref = voxelize_mesh(mesh, res=64)[0]
    for seed in range(3):
        broken = F.drop_faces(F.rotate(mesh, F.fixed_rotation()), frac, seed)
        broken.export(str(tmp_path / "broken.stl"))
        env = MeshToCadEnv.from_mesh(tmp_path / "broken.stl", hints=False)
        rep = env.input_info["repair"]
        assert rep["watertight_in"] is False and rep["watertight"] is True and rep["faces_added"] > 0
        assert rep["loops_capped"] > 0 and env.mesh.volume == pytest.approx(mesh.volume, rel=1e-4)
        assert iou(env.target, ref) >= 0.99, (frac, seed)


def test_repair_drops_degenerate_and_duplicate_faces_and_fixes_inversion():
    box = trimesh.creation.box((10, 20, 30))
    v = np.asarray(box.vertices)
    f = np.asarray(box.faces)
    faces = np.concatenate([f[:, ::-1], f[:3, ::-1], [[0, 0, 1]], [[0, 1, 1]]])  # inverted + dups + degenerate
    env = MeshToCadEnv.from_mesh(trimesh.Trimesh(v, faces, process=False), hints=False)
    rep = env.input_info["repair"]
    assert rep["degenerate_removed"] == 2 and rep["duplicates_removed"] == 3
    assert rep.get("inverted") is True and env.mesh.volume == pytest.approx(6000.0)
    assert env.input_info["triangles"] == 12


def test_scene_files_are_concatenated(tmp_path):
    a = trimesh.creation.box((10, 10, 10))
    b = trimesh.creation.box((10, 10, 10))
    b.apply_translation((20, 0, 0))
    scene = trimesh.Scene([a, b])
    path = tmp_path / "two.glb"
    scene.export(str(path))
    env = MeshToCadEnv.from_mesh(path, hints=False, res=32)
    assert env.input_info["triangles"] == 24 and env.target.sum() > 0


def test_empty_file_is_rejected(tmp_path):
    p = tmp_path / "empty.stl"
    trimesh.Trimesh(np.zeros((3, 3)), np.array([[0, 1, 2]])).export(str(p))
    with pytest.raises(ValueError):
        MeshToCadEnv.from_mesh(p)


# ---------------------------------------------------------------- hints, observation, payloads

def test_mesh_hints_in_observation(bracket_files, monkeypatch):
    env = MeshToCadEnv.from_mesh(bracket_files / "aligned.stl")
    assert "mesh_hints" in env.observe().extra_info
    assert env.observe().extra_info["mesh_hints"] is env.mesh_hints
    monkeypatch.setitem(sys.modules, "cadflash.track_a.mesh_hints", None)  # module absent
    env2 = MeshToCadEnv.from_mesh(bracket_files / "aligned.stl")
    assert env2.mesh_hints is None and env2.observe().extra_info == {"mesh_hints": None}
    assert "not available" in env2.input_info["hints_note"]
    grid_env = MeshToCadEnv(env.target, env.origin, env.pitch)
    assert grid_env.observe().extra_info == {"mesh_hints": None}


def test_start_payload_target_mesh_and_align(bracket_files):
    env = MeshToCadEnv.from_mesh(bracket_files / "rotated27.stl")
    sp = env.start_payload()
    tm = sp["target_mesh"]
    assert tm["kind"] == "mesh" and tm["n_faces"] == len(env.mesh.faces)
    v, f = decode_mesh_payload(tm)
    assert np.array_equal(v, np.asarray(env.mesh.vertices, dtype=np.float32))
    assert np.array_equal(f, env.mesh.faces)
    al = sp["input"]["align"]
    assert np.allclose(al["rotation"], env.rotation) and al["aligned"] is True and al["method"] == "normals"
    json.dumps(sp)  # serialisable


def test_no_target_mesh_above_50k_triangles():
    big = trimesh.creation.icosphere(subdivisions=6, radius=20.0)
    assert len(big.faces) > 50_000
    env = MeshToCadEnv.from_mesh(big, hints=False, res=32)
    sp = env.start_payload()
    assert "target_mesh" not in sp and "align" in sp["input"]
    grid_env = MeshToCadEnv(env.target, env.origin, env.pitch)
    assert "target_mesh" not in grid_env.start_payload()


# ---------------------------------------------------------------- snapping with pinned hints

def _plate_case(thickness, value):
    ex = VoxelExecutor((48, 48, 48), (-4.0, -4.0, -4.0), 1.0)
    target = ex.execute([Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 20.0, "cy": 15.0,
                                                                         "w": 40.0, "h": 30.0},
                                             "z0": 0.0, "z1": thickness, "mode": "add"})])
    prog = [Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 20.02, "cy": 14.99, "w": 39.97,
                                                          "h": 30.01},
                               "z0": 0.004, "z1": value, "mode": "add"})]
    return ex, target, prog


HINTS = {"planes": {0: [0.0, 40.0], 1: [0.0, 30.0], 2: [0.0, 12.7]},
         "plane_area": {0: [1.0, 1.0], 1: [1.0, 1.0], 2: [1.0, 1.0]},
         "cylinders": [{"axis": 2, "cu": 10.0, "cv": 7.5, "r": 3.175, "n0": 0.0, "n1": 12.7, "concave": True,
                        "area_frac": 1.0}]}


def test_snap_pins_hinted_values():
    ex, target, prog = _plate_case(12.7, 12.7)
    out = snap_program(prog, ex, target, hints=HINTS)[0].params
    assert out["z1"] == 12.7 and out["z0"] == 0.0
    assert out["profile"]["cx"] == 20.0 and out["profile"]["w"] == 40.0
    assert out["profile"]["cy"] == 15.0 and out["profile"]["h"] == 30.0
    # pinned values are not moved to the coarse grid even when the IoU budget would allow it
    loose = snap_program(prog, ex, target, budget=0.2, hints=HINTS)[0].params
    assert loose["z1"] == 12.7
    assert snap_program(prog, ex, target, budget=0.2)[0].params["z1"] in (12.0, 13.0, 12.5)


def test_snap_unhinted_value_snaps_as_before():
    ex, target, prog = _plate_case(12.7, 12.68)
    plain = snap_program(prog, ex, target)
    hinted_elsewhere = {"planes": {2: [0.0, 30.0]}, "cylinders": []}  # no hint near 12.68
    other = snap_program(prog, ex, target, hints=hinted_elsewhere)
    z = other[0].params["z1"]
    assert plain[0].params["z1"] == z and abs(z * 10 - round(z * 10)) < 1e-9
    # a hint off the 0.1 grid wins over the grid
    ex2, target2, prog2 = _plate_case(12.73, 12.72)
    h = {"planes": {"2": [0.0, 12.73]}}  # JSON-style string keys work too
    assert snap_program(prog2, ex2, target2, hints=h)[0].params["z1"] == 12.73
    z2 = snap_program(prog2, ex2, target2)[0].params["z1"]  # at 1 mm pitch 13.0 voxelises the same
    assert z2 != 12.73 and abs(z2 * 10 - round(z2 * 10)) < 1e-9


def test_hint_pins_holes_circles_polygons_fillets():
    hole = Action("hole", {"plane": "XY", "cx": 10.01, "cy": 7.49, "r": 3.16})
    pins = hint_pins(hole, HINTS)
    assert pins == {("cx",): 10.0, ("cy",): 7.5, ("r",): 3.18}  # 3.175 rounded to 0.01 mm
    side = Action("hole", {"plane": "YZ", "cx": 10.01, "cy": 7.49, "r": 3.16})
    assert hint_pins(side, HINTS) == {}  # the cylinder runs along Z, not X
    far = Action("hole", {"plane": "XY", "cx": 10.05, "cy": 7.5, "r": 3.175})
    assert ("cx",) not in hint_pins(far, HINTS)
    poly = Action("extrude", {"plane": "XY", "profile": {"type": "polygon", "points": [[0.01, 0.0], [39.99, 0.02],
                                                                                         [20.0, 29.985]]},
                              "z0": 0.0, "z1": 12.69, "mode": "add"})
    pins = hint_pins(poly, HINTS)
    assert pins[("profile", "points", 0, 0)] == 0.0 and pins[("profile", "points", 1, 0)] == 40.0
    assert pins[("profile", "points", 2, 1)] == 30.0 and pins[("z1",)] == 12.7
    assert ("profile", "points", 2, 0) not in pins
    prog = [poly, Action("fillet", {"step": 0, "r": 3.19})]
    assert hint_pins(prog[1], HINTS, prog) == {("r",): 3.18}
    assert hint_pins(poly, None) == {} and hint_pins(Action("stop", {}), HINTS) == {}
    # a hint at -7e-7 (float noise of a rotated STL) pins to +0.0, never -0.0
    z = hint_pins(Action("extrude", dict(poly.params, z0=0.001)), {"planes": {2: [-7e-7]}})[("z0",)]
    assert z == 0.0 and str(z) == "0.0"


# ---------------------------------------------------------------- run_mesh2cad and the CLI

def test_make_policy_passes_only_non_default_kwargs(monkeypatch):
    from cadflash.track_a import cli, search_policy

    seen = []

    class Fake:
        name = "search"

        def __init__(self, **kw):
            seen.append(kw)

    monkeypatch.setattr(search_policy, "GreedyResidualPolicy", Fake)
    cli.make_policy("search")
    cli.make_policy("search", beam=1, depth=2, hints=None)
    cli.make_policy("search", beam=3, depth=4, k=8)
    assert seen == [{}, {}, {"beam": 3, "depth": 4, "k": 8}]
    with pytest.raises(ValueError):
        cli.make_policy("no-such-policy")


def test_rotated_bracket_matches_aligned_run(bracket_files, tmp_path):
    """Done criterion: rotated input within 0.01 IoU of the aligned input, at most 2 more steps,
    total time at most 1.5x (each input run twice, best time kept, to damp machine noise)."""
    from cadflash.track_a.cli import run_mesh2cad

    runs = {"aligned": [], "rot": []}
    for i in range(2):
        for key, fname in (("aligned", "aligned.stl"), ("rot", "rotated27.stl")):
            runs[key].append(run_mesh2cad(bracket_files / fname, tmp_path / f"{key}{i}"))
    a, r = runs["aligned"][0], runs["rot"][0]
    assert r["status"] != "failed" and a["status"] != "failed"
    assert r["metrics"]["iou"] >= a["metrics"]["iou"] - 0.01
    assert r["steps"] <= a["steps"] + 2
    t_a = min(x["total_ms"] for x in runs["aligned"])
    t_r = min(x["total_ms"] for x in runs["rot"])
    assert t_r <= 1.5 * t_a, (t_r, t_a)
    for res in (a, r):
        for k in STAGES:
            assert isinstance(res[k], float) and res[k] >= 0, k
        assert res["total_ms"] >= res["loop_ms"]
    assert r["frame"]["aligned"] is True and abs(np.linalg.det(np.asarray(r["frame"]["rotation"])) - 1) < 1e-9
    summ = json.loads((tmp_path / "rot0" / "summary.json").read_text())
    assert summ["status"] == r["status"] and summ["steps"] == r["steps"]
    assert all(k in summ and k in summ["timings"] for k in STAGES)


def test_mesh2cad_cli_outputs(bracket_files, tmp_path):
    out = tmp_path / "rot"
    r = subprocess.run([sys.executable, "-m", "cadflash", "mesh2cad", str(bracket_files / "rotated27.stl"),
                        "-o", str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    for name in ("trace.jsonl", "program.json", "model.py", "model.stl", "frame.json", "summary.json"):
        assert (out / name).exists(), name
    events = read_trace(out / "trace.jsonl")
    validate_trace(events)
    start = events[0]["data"]
    assert start["target_mesh"]["kind"] == "mesh"
    v, f = decode_mesh_payload(start["target_mesh"])
    # the command runs in the canonical pose (M2): the trace's target mesh is that mesh
    env = MeshToCadEnv.from_mesh(bracket_files / "rotated27.stl", hints=False, canonical=True, body="largest")
    assert np.array_equal(v, np.asarray(env.mesh.vertices, dtype=np.float32)) and np.array_equal(f, env.mesh.faces)
    assert np.asarray(start["input"]["align"]["rotation"]).shape == (3, 3)
    frame = json.loads((out / "frame.json").read_text())
    R = np.asarray(frame["rotation"])
    assert frame["aligned"] is True and frame["convention"] == "p_aligned = rotation @ p_input"
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1.0) < 1e-9
    summ = json.loads((out / "summary.json").read_text())
    for k in STAGES:
        assert k in summ, k
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("timings:")]
    assert line and all(s in line[0] for s in ("load", "align", "voxelize", "hints", "loop", "export", "total"))
    r2 = subprocess.run([sys.executable, "-m", "cadflash", "validate", str(out / "trace.jsonl")],
                        capture_output=True, text=True, timeout=120)
    assert r2.returncode == 0 and r2.stdout.startswith("OK")


def test_mesh2cad_cli_no_align_and_bad_args(bracket_files, tmp_path, capsys):
    from cadflash.cli import main

    out = tmp_path / "noalign"
    assert main(["mesh2cad", str(bracket_files / "aligned.stl"), "-o", str(out), "--no-align",
                 "--max-steps", "3", "--res", "32"]) == 0
    frame = json.loads((out / "frame.json").read_text())
    assert frame["aligned"] is False and frame["rotation"] == np.eye(3).tolist()
    assert main(["mesh2cad", str(bracket_files / "aligned.stl"), "-o", str(out), "--res", "200"]) == 2
    assert main(["mesh2cad", str(tmp_path / "missing.stl"), "-o", str(out)]) == 2
    assert "error" in capsys.readouterr().err


def test_mesh2cad_cli_beam_not_implemented(bracket_files, tmp_path, monkeypatch, capsys):
    from cadflash.cli import main
    from cadflash.track_a import search_policy

    class M0Like:
        name = "search"

        def __init__(self, beam: int = 1, **kw):
            if beam > 1:
                raise NotImplementedError("beam search (beam > 1) is not implemented in M0")

    monkeypatch.setattr(search_policy, "GreedyResidualPolicy", M0Like)
    rc = main(["mesh2cad", str(bracket_files / "aligned.stl"), "-o", str(tmp_path / "b"), "--beam", "3"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--beam" in err and "not implemented" in err


def test_generated_env_writes_identity_frame(tmp_path):
    from cadflash.track_a.cli import run_demo

    res = run_demo(1, tmp_path / "demo", max_steps=4)
    frame = json.loads((tmp_path / "demo" / "frame.json").read_text())
    assert frame["rotation"] == np.eye(3).tolist() and frame["aligned"] is False
    assert "frame" in res["outputs"]


def test_snap_with_an_exact_score_guards_sub_voxel_moves():
    """At 1 mm voxels a move of 0.3 mm on z1 is invisible to the voxel guard; an exact ``score``
    (here: the plate's true volume IoU) refuses it."""
    ex, target, prog = _plate_case(12.7, 12.7)
    prog = [Action("extrude", {**prog[0].params, "z0": 0.0, "profile": {"type": "rect", "cx": 20.0, "cy": 15.0,
                                                                         "w": 40.0, "h": 30.0}})]

    def exact(p):
        z1 = p[0].params["z1"]
        return min(z1, 12.7) / max(z1, 12.7)

    assert snap_program(prog, ex, target)[0].params["z1"] != 12.7  # voxel guard: snapped to the grid
    out = snap_program(prog, ex, target, score=exact)[0].params["z1"]
    assert exact([Action("extrude", {**prog[0].params, "z1": out})]) >= exact(prog) - 0.002
