"""Track A pipeline around the loop (M2 package C): STL reader, canonical pose, bodies, resolution
from the part, exact acceptance, summary.json, convert command, batch, STEP outside the timed path."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh

pytest.importorskip("manifold3d")
sys.path.insert(0, str(Path(__file__).parent))
import mesh_fixtures_b as F  # noqa: E402

from cadflash.core.dsl import Action  # noqa: E402
from cadflash.core.events import read_trace, validate_trace  # noqa: E402
from cadflash.track_a import cli as A  # noqa: E402
from cadflash.track_a.env import (MeshToCadEnv, load_mesh, preferred_pins, snap_program,  # noqa: E402
                                  split_bodies)
from cadflash.track_a.executor import VoxelExecutor  # noqa: E402
from cadflash.track_a.metrics import mesh_volume_iou  # noqa: E402
from cadflash.track_a.stl_io import Mesh, read_stl, write_stl  # noqa: E402
from cadflash.track_a.voxelize import resolution_for_wall, thinnest_wall_estimate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ("exact_iou", "voxel_iou", "iou_method", "res_used", "passes", "status", "loop_status", "timings", "config")


def _run(path, out, **kw):
    kw.setdefault("step", False)
    return A.run_mesh2cad(path, out, **kw)


def independent_iou(run_dir: Path, input_path: Path) -> float:
    """``metrics.mesh_volume_iou`` of the written model.stl against the input read by trimesh and
    moved into the output frame with frame.json (rotation and scale)."""
    fr = json.loads((run_dir / "frame.json").read_text())
    R = np.asarray(fr["rotation"])
    inp = trimesh.load(str(input_path), force="mesh")
    v = np.asarray(inp.vertices) * float(fr.get("scale", 1.0))
    inp = trimesh.Trimesh(v @ R.T, inp.faces, process=False)
    got = trimesh.load(str(run_dir / "model.stl"), force="mesh")
    return float(mesh_volume_iou(got, inp)[0])


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("m2in")
    for name in ("thin_box", "two_boxes", "box", "bracket"):
        F.make(name).export(str(d / f"{name}.stl"))
    return d


# ---------------------------------------------------------------- STL reader, light mesh

def test_read_stl_binary_and_ascii_match_trimesh(tmp_path):
    mesh = F.make("bracket")
    for kind in ("binary", "ascii"):
        p = tmp_path / f"b_{kind}.stl"
        mesh.export(str(p), file_type="stl" if kind == "binary" else "stl_ascii")
        v, f = read_stl(p)
        ref = trimesh.load(str(p), process=False)
        assert len(f) == len(mesh.faces)
        assert np.allclose(v[f].reshape(-1, 3), np.asarray(ref.vertices)[np.asarray(ref.faces)].reshape(-1, 3),
                           atol=1e-5)


def test_read_stl_multi_solid_ascii_and_garbage(tmp_path):
    tri = "facet normal 0 0 1\n outer loop\n  vertex 0 0 0\n  vertex 1 0 0\n  vertex 0 1.5e0 0\n endloop\nendfacet\n"
    p = tmp_path / "two.stl"
    p.write_text(f"solid a\n{tri}endsolid a\nsolid b\n{tri.replace('0 0 0', '-2 -2 3')}endsolid b\n")
    v, f = read_stl(p)
    assert f.shape == (2, 3) and v[2, 1] == 1.5 and v[3].tolist() == [-2, -2, 3]
    bad = tmp_path / "bad.stl"
    bad.write_bytes(b"not a mesh")
    with pytest.raises(ValueError):
        read_stl(bad)


def test_write_stl_round_trip_and_light_mesh(tmp_path):
    m = F.light(F.make("box"))
    write_stl(tmp_path / "w.stl", m.vertices, m.faces)
    back = trimesh.load(str(tmp_path / "w.stl"))
    assert back.volume == pytest.approx(40 * 25 * 12, rel=1e-6)
    assert m.volume == pytest.approx(12000.0) and m.is_watertight and np.allclose(m.extents, [40, 25, 12])
    assert m.area == pytest.approx(F.make("box").area)
    assert m.convex_hull.volume == pytest.approx(12000.0)  # unknown attributes go to trimesh


def test_clean_stl_loads_without_trimesh(tmp_path):
    F.make("bracket").export(str(tmp_path / "b.stl"))
    code = ("import sys; from cadflash.track_a.env import load_mesh, prepare_mesh; "
            f"m, i = load_mesh(r'{tmp_path / 'b.stl'}'); p = prepare_mesh(r'{tmp_path / 'b.stl'}', canonical=True, "
            "body='largest'); print(len(m.faces), 'trimesh' in sys.modules, 'networkx' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["1072", "False", "False"]


# ---------------------------------------------------------------- bodies

def test_split_bodies_largest_first_and_cavities_stay():
    two = split_bodies(load_mesh(F.make("two_boxes"))[0])
    assert [round(b["volume"]) for b in two] == [12000, 1000]
    hollow = split_bodies(load_mesh(F.make("hollow_block"))[0])
    assert len(hollow) == 1 and hollow[0]["volume"] == pytest.approx(64000 - 8000)


def test_body_whole_largest_and_all(files, tmp_path, capsys):
    """M3 (decision 0038): the whole file is the default target; ``largest`` is partial; ``all`` is
    the alias of ``each`` (one folder per body)."""
    from cadflash.cli import main

    out = tmp_path / "whole"
    assert main(["convert", str(files / "two_boxes.stl"), "-o", str(out), "--no-step"]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["bodies"]["n"] == 2 and s["bodies"]["converted"] == 2 and s["bodies"]["mode"] == "whole"
    assert s["exact_iou"] > 0.999 and s["status"] == "converged"  # against the whole file
    out = tmp_path / "largest"
    assert main(["convert", str(files / "two_boxes.stl"), "-o", str(out), "--no-step", "--body", "largest"]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["bodies"]["n"] == 2 and s["bodies"]["selected"] == 0 and s["status"] == "partial"
    assert s["exact_iou_converted"] > 0.999  # against the selected body
    assert "2 separate bodies" in capsys.readouterr().out
    out = tmp_path / "all"
    assert main(["convert", str(files / "two_boxes.stl"), "-o", str(out), "--no-step", "--body", "all"]) == 0
    top = json.loads((out / "summary.json").read_text())
    assert top["n_bodies"] == 2 and [b["dir"] for b in top["bodies_list"]] == ["body_1", "body_2"]
    assert top["bodies"]["mode"] == "each" and top["exact_iou"] > 0.999
    for b in ("body_1", "body_2"):
        assert json.loads((out / b / "summary.json").read_text())["status"] == "converged"


# ---------------------------------------------------------------- resolution from the part

def test_thinnest_wall_estimate():
    # (manifold3d meshes are float32: 1e-4 mm)
    assert thinnest_wall_estimate(F.make("thin_box")) == pytest.approx(1.6, abs=1e-4)
    assert thinnest_wall_estimate(F.make("box")) == pytest.approx(12.0, abs=1e-4)
    assert thinnest_wall_estimate(F.make("bracket")) == pytest.approx(6.0, abs=1e-4)
    # two separate bodies 20 mm apart side by side: the 10 mm cube is the thinnest pair of faces
    assert thinnest_wall_estimate(F.make("two_boxes")) == pytest.approx(10.0, abs=1e-4)


def test_resolution_for_wall():
    b = [[0, 0, 0], [100, 80, 50]]
    assert resolution_for_wall(None, b) == 64
    assert resolution_for_wall(10.0, b) == 64
    assert resolution_for_wall(3.0, b) == 96  # 2 * 100 / 92 = 2.17
    assert resolution_for_wall(1.6, b) == 160
    assert resolution_for_wall(0.1, b) == 160


def test_thin_wall_box_uses_higher_resolution_and_exact_iou(files, tmp_path):
    out = tmp_path / "thin"
    r = _run(files / "thin_box.stl", out)
    s = json.loads((out / "summary.json").read_text())
    assert s["res_used"] > 64 or len(s["passes"]) > 1
    assert s["passes"] and s["passes"][0]["res"] == s["res_auto"]["first_res"]
    assert s["res_auto"]["thinnest_wall_mm"] == pytest.approx(1.6, abs=0.01)
    assert abs(s["exact_iou"] - independent_iou(out, files / "thin_box.stl")) <= 0.002
    assert r["exact_iou"] == s["exact_iou"] and s["iou_method"] == "exact"
    assert sum(p["kept"] for p in s["passes"]) == 1


@pytest.mark.parametrize("seed,family", [(0, "plate_holes"), (3, None)])
def test_exact_iou_matches_independent_check_on_generator_parts(tmp_path, seed, family):
    from cadflash.track_a.meshgen import make_mesh_sample

    smp = make_mesh_sample(seed, family, "rotated")
    p = tmp_path / "part.stl"
    smp.mesh.export(str(p))
    out = tmp_path / "run"
    _run(p, out)
    s = json.loads((out / "summary.json").read_text())
    assert abs(s["exact_iou"] - independent_iou(out, p)) <= 0.002
    # summary: the written model.stl; trace metrics: the program (the same solid, float32 apart)
    assert s["metrics"]["exact_iou"] == pytest.approx(s["exact_iou"], abs=1e-3)
    assert s["metrics"]["iou"] == pytest.approx(s["voxel_iou"])


def test_second_pass_when_exact_disagrees_keeps_better_pass(files, tmp_path, monkeypatch):
    from cadflash.track_a import env as E

    real = E.exact_iou
    calls = []

    def fake(program, mesh, cache=None):
        iou, method, judge = real(program, mesh, cache)
        calls.append(iou)
        return (0.5 if len(calls) == 1 else iou), method, None  # the first pass looks wrong

    monkeypatch.setattr(E, "exact_iou", fake)

    monkeypatch.setattr(A, "_stl_readback_iou", lambda mesh, env: (None, None))  # judge by the fake
    monkeypatch.setattr(A, "_thinnest_wall", lambda prep: (None, "none"))
    out = tmp_path / "esc"
    r = _run(files / "box.stl", out)
    s = json.loads((out / "summary.json").read_text())
    assert [p["res"] for p in s["passes"]] == [64, 96]
    assert s["passes"][0]["exact_iou"] == 0.5 and s["res_used"] == 96 and s["passes"][1]["kept"]
    assert r["status"] == "converged"
    # the written files are the kept pass's, and the pass folders are gone
    start = read_trace(out / "trace.jsonl")[0]
    assert start["data"]["config"]["res"] == 96
    assert not list(out.glob(".pass-*"))


def test_no_second_pass_beyond_the_time_budget(files, tmp_path, monkeypatch):
    from cadflash.track_a import env as E

    monkeypatch.setattr(E, "exact_iou", lambda program, mesh, cache=None: (0.5, "exact", None))

    monkeypatch.setattr(A, "_stl_readback_iou", lambda mesh, env: (None, None))  # judge by the fake
    monkeypatch.setattr(A, "_thinnest_wall", lambda prep: (None, "none"))
    out = tmp_path / "budget"
    r = _run(files / "box.stl", out, pass_budget_ms=1.0)
    s = json.loads((out / "summary.json").read_text())
    assert len(s["passes"]) == 1 and s["res_auto"]["skipped"][0]["res"] == 96
    assert r["status"] == "approximate" and s["status"] == "approximate"


def test_high_first_pass_has_no_fallback_pass(files, tmp_path, monkeypatch):
    """M2 fell back to the base resolution (64) once after a pass at the top of the ladder; in M2's
    dev run that pass never won (4 runs, 0 kept: docs/results/m2-C-frontend.md), so M3 drops it
    (docs/results/m3-C-frontend.md, pass policy)."""
    from cadflash.track_a import env as E

    real = E.exact_iou
    monkeypatch.setattr(A, "_thinnest_wall", lambda prep: (0.1, "test"))  # first pass at the top: 160
    calls = []

    def fake(program, mesh, cache=None):
        iou, method, judge = real(program, mesh, cache)
        calls.append(iou)
        return (0.6 if len(calls) == 1 else iou), method, None

    monkeypatch.setattr(E, "exact_iou", fake)

    monkeypatch.setattr(A, "_stl_readback_iou", lambda mesh, env: (None, None))  # judge by the fake
    out = tmp_path / "down"
    _run(files / "box.stl", out)
    s = json.loads((out / "summary.json").read_text())
    assert [p["res"] for p in s["passes"]] == [160] and s["res_used"] == 160
    assert s["passes"][0]["exact_iou"] == 0.6 and not list(out.glob(".pass-*"))


def test_fixed_resolution_is_one_pass(files, tmp_path):
    s = _run(files / "box.stl", tmp_path / "fixed", res=48)
    assert [p["res"] for p in s["passes"]] == [48] and s["res_used"] == 48


# ---------------------------------------------------------------- status from the exact IoU

def test_low_exact_iou_is_never_converged(files, tmp_path, monkeypatch):
    from cadflash.track_a import env as E

    # the loop converges on voxels, the exact check says otherwise
    monkeypatch.setattr(E, "exact_iou", lambda program, mesh, cache=None: (0.9, "exact", None))
    monkeypatch.setattr(A, "_stl_readback_iou", lambda mesh, env: (None, None))  # judge by the fake
    r = _run(files / "box.stl", tmp_path / "low", res=64)
    s = json.loads((tmp_path / "low" / "summary.json").read_text())
    assert r["loop_status"] == "converged" and s["loop_status"] == "converged"
    assert s["status"] == "approximate" and s["exact_iou"] == 0.9
    trace = read_trace(tmp_path / "low" / "trace.jsonl")
    assert trace[-1]["data"]["status"] == "converged"  # the loop's own word is kept in the trace (K14)
    assert trace[-1]["data"]["metrics"]["exact_iou"] == 0.9


def test_written_file_decides_when_it_differs_from_the_program(files, tmp_path, monkeypatch):
    """model.stl is what the user gets and what benchmarks score: when it reads back worse than the
    program (touching bodies, faces closer than float32), its IoU is the result and the run says so."""
    monkeypatch.setattr(A, "_stl_readback_iou", lambda mesh, env: (0.5, "exact"))
    r = _run(files / "box.stl", tmp_path / "file", res=64)
    s = json.loads((tmp_path / "file" / "summary.json").read_text())
    assert s["exact_iou"] == 0.5 and s["status"] == "approximate" and r["status"] == "approximate"
    assert s["program_exact_iou"] > 0.99 and s["passes"][0]["program_exact_iou"] == s["program_exact_iou"]
    assert any("model.stl as written" in n for n in s["notes"])


def test_file_check_matches_mesh_volume_iou(files, tmp_path):
    """The read-back measures the file as ``metrics.mesh_volume_iou`` does, also for a file that is
    not a valid manifold (two cubes sharing an edge: voxels at 128^3)."""
    import manifold3d as m3

    from cadflash.track_a.stl_io import Mesh as LMesh
    env = MeshToCadEnv.from_mesh(files / "box.stl", hints=False, res=32)
    a = m3.Manifold.cube([10, 10, 10])
    b = m3.Manifold.cube([10, 10, 10]).translate([10, 10, 0])  # touches a along one edge only
    mm = (a + b).to_mesh()
    stl = tmp_path / "edge.stl"
    write_stl(stl, np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))
    rm = A._read_result_mesh(stl)
    iou, method = A._stl_readback_iou(rm, env)
    ref, ref_method = mesh_volume_iou(LMesh(*read_stl(stl)), env.mesh)
    assert iou == pytest.approx(ref, abs=1e-9)
    assert method == ("exact" if ref_method == "exact" else "voxel128")


def test_real_low_accuracy_run_is_approximate(files, tmp_path):
    r = _run(files / "bracket.stl", tmp_path / "short", max_steps=1, res=64)
    assert r["exact_iou"] < 0.97 and r["status"] == "approximate"


# ---------------------------------------------------------------- summary, paths, frame

def test_summary_keys_paths_and_outputs(files, tmp_path):
    out = tmp_path / "keys"
    r = _run(files / "bracket.stl", out)
    s = json.loads((out / "summary.json").read_text())
    for k in REQUIRED:
        assert k in s, k
    assert "step_ms" not in s["timings"]
    assert s["config"]["min_feature"] > 0 and s["config"]["step"] is False
    for k in ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "export_ms", "total_ms", "cleanup_ms"):
        assert isinstance(s["timings"][k], float), k
    assert s["timings"]["total_ms"] >= s["timings"]["loop_ms"]
    assert s["input"]["path"] == "bracket.stl"
    assert all("/" not in v and "\\" not in v for v in s["outputs"].values())
    assert (out / "program_raw.json").exists() and s["outputs"]["program_raw"] == "program_raw.json"
    for p in s["passes"]:
        assert set(p) >= {"res", "exact_iou", "voxel_iou", "ops", "ms"}
    for f in ("trace.jsonl", "summary.json"):
        text = (out / f).read_text()
        assert str(tmp_path) not in text and str(files) not in text
        assert str(tmp_path).replace("\\", "\\\\") not in text
    validate_trace(read_trace(out / "trace.jsonl"))
    assert read_trace(out / "trace.jsonl")[0]["data"]["input"]["path"] == "bracket.stl"
    assert r["exact_iou"] == s["exact_iou"] and r["status"] == s["status"]
    if s.get("unexplained") is not None:
        assert {"missing_frac", "extra_frac", "boxes"} <= set(s["unexplained"])


def test_summary_keys_of_other_packages(files, tmp_path):
    pytest.importorskip("cadflash.track_a.cleanliness")
    pytest.importorskip("cadflash.track_a.simplify")
    out = tmp_path / "pk"
    _run(files / "bracket.stl", out)
    s = json.loads((out / "summary.json").read_text())
    assert {"clean", "dirt", "n_ops"} <= set(s["cleanliness"])
    assert "ops_before" in s["cleanup"] and isinstance(s["removed_small"], list)
    pytest.importorskip("cadflash.track_a.params")
    pytest.importorskip("cadflash.track_a.annotate")
    assert s["params"] == "params.json" and (out / "params.json").exists()


def test_no_cleanup_keeps_raw_program(files, tmp_path):
    out = tmp_path / "nc"
    r = _run(files / "bracket.stl", out, cleanup=False)
    raw = json.loads((out / "program_raw.json").read_text())
    assert raw == json.loads((out / "program.json").read_text()) == r["program"]
    assert json.loads((out / "summary.json").read_text())["config"]["cleanup"] is False


def test_scale_and_unit_note(files, tmp_path):
    small = F.make("box")
    small.apply_scale(0.1)  # 4 x 2.5 x 1.2: probably centimetres
    p = tmp_path / "small.stl"
    small.export(str(p))
    r = _run(p, tmp_path / "s1")
    assert any("millimetres" in n for n in r["notes"])
    r = _run(p, tmp_path / "s10", scale=10.0)
    assert not any("millimetres" in n for n in r["notes"])
    fr = json.loads((tmp_path / "s10" / "frame.json").read_text())
    assert fr["scale"] == 10.0 and "scale" in fr["convention"]
    assert abs(r["exact_iou"] - independent_iou(tmp_path / "s10", p)) <= 0.002
    assert json.loads((tmp_path / "s10" / "summary.json").read_text())["input"]["bounds"][1][0] == pytest.approx(40.0)


# ---------------------------------------------------------------- canonical pose

@pytest.mark.parametrize("name", ["bracket", "l_bracket", "box"])
def test_canonical_pose_is_rotation_invariant(name):
    from cadflash.track_a.env import prepare_mesh

    mesh = F.light(F.make(name))
    ref = prepare_mesh(mesh, canonical=True, hints=False)
    ext = ref.mesh.extents
    assert ext[0] >= ext[1] >= ext[2]
    for seed in range(4):
        Q = F.random_rotation(seed)
        rot = Mesh((mesh.vertices @ Q.T).astype(np.float32).astype(np.float64), mesh.faces)
        prep = prepare_mesh(rot, canonical=True, hints=False)
        assert abs(np.linalg.det(prep.rotation) - 1.0) < 1e-9
        assert np.abs(prep.mesh.bounds - ref.mesh.bounds).max() < 1e-3
        # the same solid in the same place (a symmetric box may get any of its symmetries)
        a = np.unique(np.round(prep.mesh.vertices, 2), axis=0)
        b = np.unique(np.round(ref.mesh.vertices, 2), axis=0)
        assert a.shape == b.shape and np.abs(a - b).max() <= 0.011, (name, seed)
        if name != "box":  # no symmetry: the rotation itself is unique
            assert np.allclose(prep.rotation @ Q, ref.rotation, atol=1e-5), (name, seed)


def test_probe_shapes_same_program_when_rotated(tmp_path):
    """Done criterion (pose): the in-DSL probe parts and the same parts under an arbitrary rotation give
    the same operation list (kinds, and parameters within 0.02 mm) for at least 4 of 8, and exact IoU
    within 0.005 for all 8."""
    sys.path.insert(0, str(ROOT / "bench"))
    B = pytest.importorskip("bench_ood")
    from cadflash.track_a.mesh_kernel import manifold_to_trimesh

    # the 8 in-DSL parts of the M1 probe a_ood_v0 (the dev set keeps them first, unchanged, then adds more)
    parts = [(i, n, b) for i, (n, g, b, _) in enumerate(B.PARTS) if g == "in_dsl"][:8]
    assert len(parts) == 8
    same, rows = 0, []
    for i, name, build in parts:
        m = F.light(manifold_to_trimesh(build()))
        Q = F.random_rotation(100 + i)
        mr = Mesh(m.vertices @ Q.T, m.faces)
        a = _run(m, tmp_path / f"{name}-a")
        b = _run(mr, tmp_path / f"{name}-r")
        eq = _same_ops(a["program"], b["program"])
        same += eq
        rows.append((name, a["exact_iou"], b["exact_iou"], eq, a.get("error"), b.get("error")))
        assert abs(a["exact_iou"] - b["exact_iou"]) <= 0.005, rows[-1]
    assert same >= 4, rows


def _flat(x, pre=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_flat(v, f"{pre}.{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(_flat(v, f"{pre}[{i}]"))
        return out
    return {pre: x}


def _same_ops(p, q, tol=0.02) -> bool:
    if len(p) != len(q):
        return False
    for a, b in zip(p, q):
        fa, fb = _flat(a), _flat(b)
        if fa.keys() != fb.keys():
            return False
        for k, va in fa.items():
            vb = fb[k]
            if isinstance(va, (int, float)) and not isinstance(va, bool):
                if abs(va - vb) > tol:
                    return False
            elif va != vb:
                return False
    return True


# ---------------------------------------------------------------- snapping to a profile's values

def test_preferred_pins_and_snap():
    hole = Action("hole", {"plane": "XY", "cx": 10.0, "cy": 10.0, "r": 2.56})
    pref = {"diameter": [5.0, 8.0], "depth": [6.0], "fillet_r": [2.0], "length": [40.0]}
    assert preferred_pins(hole, pref) == {("r",): 2.5}
    assert preferred_pins(hole, pref, pins={("r",): 2.56}) == {}  # a hint wins
    ex = Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 20, "cy": 15, "w": 40.3, "h": 30.0,
                                                      "corner_r": 2.05}, "z0": 0.0, "z1": 5.8, "mode": "add"})
    pp = preferred_pins(ex, pref)
    assert pp == {("z1",): 6.0, ("profile", "w"): 40.0, ("profile", "corner_r"): 2.0}
    assert preferred_pins(hole, {"diameter": [7.0]}) == {}  # too far
    # snap_program takes a preferred value when the IoU budget allows it
    exe = VoxelExecutor((48, 48, 48), (-4.0, -4.0, -4.0), 1.0)
    plate = Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 20.0, "cy": 15.0, "w": 40.0,
                                                         "h": 30.0}, "z0": 0.0, "z1": 6.0, "mode": "add"})
    target = exe.execute([plate, Action("hole", {"plane": "XY", "cx": 10.0, "cy": 10.0, "r": 4.0})])
    prog = [plate, Action("hole", {"plane": "XY", "cx": 10.0, "cy": 10.0, "r": 4.13})]
    snapped = snap_program(prog, exe, target, grids=(0.1,), preferred={"diameter": [8.0]})
    assert snapped[1].params["r"] == 4.0
    assert snap_program(prog, exe, target, grids=(0.1,))[1].params["r"] == pytest.approx(4.1)


def test_profile_file_loads_and_missing_ranker_is_noted(files, tmp_path):
    prof = {"version": 1, "n_parts": 3, "preferred": {"diameter": [6.0], "depth": [], "fillet_r": [],
                                                       "length": [40.0]}, "ranker": "nope.npz"}
    pf = tmp_path / "profile.json"
    pf.write_text(json.dumps(prof))
    p = A.load_profile(pf)
    assert p["preferred"]["diameter"] == [6.0] and p["_ranker_path"].endswith("nope.npz")
    r = _run(files / "box.stl", tmp_path / "prof", profile=pf)
    s = json.loads((tmp_path / "prof" / "summary.json").read_text())
    assert s["config"]["profile"] == "profile.json" and s["config"]["ranker"] is False
    assert any("ranker" in n for n in r["notes"])


def test_make_policy_drops_unknown_new_keywords(monkeypatch):
    from cadflash.track_a import search_policy

    seen = []

    class Old:
        name = "search"

        def __init__(self, beam: int = 1, depth: int = 2):
            seen.append((beam, depth))

    monkeypatch.setattr(search_policy, "GreedyResidualPolicy", Old)
    A.make_policy("search", min_feature=0.5, ranker=lambda o, c: [0.0] * len(c))
    assert seen == [(1, 2)]


# ---------------------------------------------------------------- commands

def test_convert_help_and_alias(files, tmp_path):
    r = subprocess.run([sys.executable, "-m", "cadflash", "convert", "--help"], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0
    for flag in ("--no-step", "--no-cleanup", "--min-feature", "--body", "--profile", "--res", "--scale",
                 "--simplify-budget"):
        assert flag in r.stdout, flag
    top = subprocess.run([sys.executable, "-m", "cadflash", "--help"], capture_output=True, text=True, timeout=120)
    assert "convert" in top.stdout and "Track A: mesh (STL" in top.stdout
    assert "mesh2cad  " not in top.stdout  # the alias has no help line
    out = tmp_path / "alias"
    r = subprocess.run([sys.executable, "-m", "cadflash", "mesh2cad", str(files / "box.stl"), "-o", str(out),
                        "--no-step"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert json.loads((out / "summary.json").read_text())["status"] == "converged"
    assert "result: converged, IoU" in r.stdout


def test_convert_bad_args(files, tmp_path, capsys):
    from cadflash.cli import main

    for extra in (["--res", "200"], ["--res", "fine"], ["--scale", "0"], ["--min-feature", "-1"]):
        assert main(["convert", str(files / "box.stl"), "-o", str(tmp_path / "x")] + extra) == 2, extra
    assert main(["convert", str(tmp_path / "missing.stl"), "-o", str(tmp_path / "x")]) == 2
    assert main(["convert", str(files / "box.stl"), "-o", str(tmp_path / "x"), "--profile",
                 str(tmp_path / "nope.json")]) == 2
    assert "error" in capsys.readouterr().err


def test_batch_folder_one_process(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    for name in ("box", "bracket", "l_bracket"):
        F.make(name).export(str(src / f"{name}.stl"))
    (src / "notes.txt").write_text("not a mesh")
    out = tmp_path / "batch"
    r = subprocess.run([sys.executable, "-m", "cadflash", "convert", str(src), "-o", str(out), "--no-step"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    s = json.loads((out / "summary.json").read_text())
    assert s["n"] == 3 and [f["file"] for f in s["files"]] == ["box.stl", "bracket.stl", "l_bracket.stl"]
    for f in s["files"]:
        assert (out / f["dir"] / "summary.json").exists() and (out / f["dir"] / "model.stl").exists()
        assert isinstance(f["exact_iou"], float)
    assert (out / "summary.md").read_text().count("\n") == 5
    assert str(tmp_path) not in (out / "summary.json").read_text()


def test_no_step_does_not_import_cadquery(files, tmp_path):
    code = ("import sys; from cadflash.track_a.cli import run_mesh2cad; "
            f"r = run_mesh2cad(r'{files / 'box.stl'}', r'{tmp_path / 'ns'}', step=False); "
            "print(r['status'], 'cadquery' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[-1] == "False"
    assert not (tmp_path / "ns" / "model.step").exists()


def test_convert_of_clean_stl_does_not_import_trimesh(files, tmp_path):
    """Cold start: a closed STL goes through load, loop, clean-up, export, the exact check and the
    cleanliness report (fed the written model.stl) without importing trimesh or networkx."""
    code = ("import sys; from cadflash.track_a.cli import run_mesh2cad; "
            f"r = run_mesh2cad(r'{files / 'bracket.stl'}', r'{tmp_path / 'nt'}', step=False); "
            "print(r['status'], (r.get('cleanliness') or {}).get('mesh_source'), "
            "'trimesh' in sys.modules, 'networkx' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    status, source, tm, nx = r.stdout.split()[-4:]
    assert (tm, nx) == ("False", "False")
    if source != "None":  # the cleanliness module (package A) is present
        assert source == "result_mesh"


def test_step_outside_timed_path(files, tmp_path):
    pytest.importorskip("cadquery")
    out = tmp_path / "step"
    t = time.perf_counter()
    r = A.run_mesh2cad(files / "box.stl", out, step=True)
    wall = (time.perf_counter() - t) * 1000.0
    s = json.loads((out / "summary.json").read_text())
    assert (out / "model.step").exists() and s["outputs"]["step"] == "model.step"
    st = s["timings"]["step_ms"]
    assert st > 0 and r["step_ms"] == pytest.approx(st, abs=1e-3)
    # total_ms ends before STEP starts: both fit in the measured wall time
    assert s["timings"]["total_ms"] + st <= wall + 1.0


def test_from_mesh_keeps_m1_frame_by_default(files):
    env = MeshToCadEnv.from_mesh(files / "bracket.stl", hints=False)
    assert np.array_equal(env.rotation, np.eye(3))
    env2 = MeshToCadEnv.from_mesh(files / "two_boxes.stl", hints=False, res=32)
    assert env2.input_info["triangles"] == len(F.make("two_boxes").faces)  # body="all": whole mesh
