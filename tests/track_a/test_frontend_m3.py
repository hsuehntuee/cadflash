"""Track A front end, M3 package C: the whole file is the target (contract K17, decision 0038),
status ``partial`` (K14), the ``summary.json`` additions (K9), the time budget (K18, decision 0039),
finish stages once per run on the kept pass, a bounded snap, the numpy oriented box and the faster
body split."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("manifold3d")
sys.path.insert(0, str(Path(__file__).parent))
import mesh_fixtures_b as F  # noqa: E402

from cadflash.core.dsl import Action  # noqa: E402
from cadflash.core.events import read_trace, validate_trace  # noqa: E402
from cadflash.track_a import cli as A  # noqa: E402
from cadflash.track_a import env as E  # noqa: E402
from cadflash.track_a.env import MeshToCadEnv, load_mesh, snap_program, split_bodies  # noqa: E402
from cadflash.track_a.executor import VoxelExecutor  # noqa: E402
from cadflash.track_a.metrics import iou as voxel_iou  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
K9_BODIES = {"n", "converted", "mode", "dropped_small"}


def _run(path, out, **kw):
    kw.setdefault("step", False)
    return A.run_mesh2cad(path, out, **kw)


def _summary(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text())


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("m3in")
    for name in ("two_boxes", "three_boxes", "nine_cubes", "box_with_debris", "box", "bracket"):
        F.make(name).export(str(d / f"{name}.stl"))
    return d


# ---------------------------------------------------------------- K17 / K14 / K9: bodies


def test_two_bodies_largest_is_partial_and_whole_is_the_default(files, tmp_path):
    out = tmp_path / "largest"
    r = _run(files / "two_boxes.stl", out, body="largest")
    s = _summary(out)
    assert s["status"] == "partial" and r["status"] == "partial"
    assert {k: s["bodies"][k] for k in K9_BODIES} == {"n": 2, "converted": 1, "mode": "largest", "dropped_small": 0}
    assert s["exact_iou"] < 0.97  # against the whole file as loaded: 12000 of 13000 mm^3
    assert s["exact_iou"] == pytest.approx(12000 / 13000, abs=2e-3)
    assert s["exact_iou_converted"] > 0.999  # the converted body itself is right
    assert any("partial" in n for n in s["notes"])

    out = tmp_path / "default"
    r = _run(files / "two_boxes.stl", out)
    s = _summary(out)
    assert s["bodies"]["mode"] == "whole" and s["bodies"]["converted"] == 2 and s["bodies"]["n"] == 2
    assert s["status"] == "converged" and s["exact_iou"] > 0.999
    assert "exact_iou_converted" not in s  # nothing was left out
    assert r["bodies"]["mode"] == "whole"


def test_three_bodies_whole_file_one_program(files, tmp_path):
    out = tmp_path / "three"
    _run(files / "three_boxes.stl", out)
    s = _summary(out)
    assert {k: s["bodies"][k] for k in K9_BODIES} == {"n": 3, "converted": 3, "mode": "whole", "dropped_small": 0}
    assert s["status"] == "converged" and s["exact_iou"] >= 0.999
    assert json.loads((out / "program.json").read_text())
    validate_trace(read_trace(out / "trace.jsonl"))


def test_nine_bodies_converts_the_eight_largest_and_is_partial(files, tmp_path):
    out = tmp_path / "nine"
    r = _run(files / "nine_cubes.stl", out)
    s = _summary(out)
    assert {k: s["bodies"][k] for k in K9_BODIES} == {"n": 9, "converted": 8, "mode": "whole", "dropped_small": 0}
    assert s["status"] == "partial" and r["status"] == "partial"
    vols = [k ** 3 for k in range(12, 3, -1)]
    # the smallest cube is never in the result: against the whole file the IoU is at most V8 / V9
    assert s["exact_iou"] <= sum(vols[:8]) / sum(vols) + 1e-3
    assert s["exact_iou"] < s["exact_iou_converted"] and s["exact_iou_converted"] > 0.9


def test_debris_is_left_out_of_the_search_but_not_out_of_the_score(files, tmp_path):
    out = tmp_path / "debris"
    _run(files / "box_with_debris.stl", out)
    s = _summary(out)
    assert {k: s["bodies"][k] for k in K9_BODIES} == {"n": 2, "converted": 1, "mode": "whole", "dropped_small": 1}
    assert s["status"] == "converged"  # debris is not a left-out body: the score includes it
    assert s["exact_iou_converted"] == pytest.approx(1.0, abs=1e-6)
    assert 0.999 < s["exact_iou"] <= s["exact_iou_converted"]  # the speck (0.001 mm^3) counts, at 6 decimals


def test_each_mode_and_its_alias(files, tmp_path):
    out = tmp_path / "each"
    r = _run(files / "three_boxes.stl", out, body="all")
    top = _summary(out)
    assert top["bodies"] == {"n": 3, "converted": 3, "mode": "each", "dropped_small": 0}
    assert [b["dir"] for b in top["bodies_list"]] == ["body_1", "body_2", "body_3"]
    assert top["exact_iou"] > 0.999 and top["status"] == "converged" and r["status"] == "converged"
    assert set(top["budget"]) >= {"seconds", "exhausted", "stage"}
    for k in (1, 2, 3):
        b = _summary(out / f"body_{k}")
        assert b["status"] == "converged" and b["bodies"]["mode"] == "each" and b["exact_iou"] > 0.999


def test_bad_body_mode_and_budget(files, tmp_path):
    with pytest.raises(ValueError):
        _run(files / "box.stl", tmp_path / "x", body="some")
    with pytest.raises(ValueError):
        _run(files / "box.stl", tmp_path / "x", time_budget=-1)


def test_summary_k9_keys_on_a_single_body(files, tmp_path):
    out = tmp_path / "keys"
    _run(files / "bracket.stl", out)
    s = _summary(out)
    assert K9_BODIES <= set(s["bodies"]) and s["bodies"]["n"] == 1
    assert s["budget"] == {"seconds": 20.0, "exhausted": False, "stage": None, "by": None}
    assert s["config"]["time_budget"] == 20.0
    for k in ("readback_ms", "finish_ms", "export_ms", "total_ms"):
        assert isinstance(s["timings"][k], float), k


def test_split_bodies_matches_label_propagation():
    """The union-find split gives the bodies of M2's min-label propagation."""
    for name in ("two_boxes", "three_boxes", "nine_cubes", "hollow_block", "bracket"):
        m = load_mesh(F.make(name))[0]
        f = np.asarray(m.faces)
        parent = np.arange(len(m.vertices))
        a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
        b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
        while True:
            mm = np.minimum(parent[a], parent[b])
            new = parent.copy()
            np.minimum.at(new, a, mm)
            np.minimum.at(new, b, mm)
            new = new[new]
            if np.array_equal(new, parent):
                break
            parent = new
        n_old = len(np.unique(parent[f[:, 0]]))
        bodies = split_bodies(m)
        assert len(bodies) <= n_old  # cavities join their host
        assert sum(b["triangles"] for b in bodies) == len(f)
    assert [round(b["volume"]) for b in split_bodies(load_mesh(F.make("nine_cubes"))[0])] == [
        k ** 3 for k in range(12, 3, -1)]


# ---------------------------------------------------------------- K18: time budget


def _dense_part(path: Path) -> Path:
    from cadflash.track_a.meshgen import make_mesh_sample

    smp = make_mesh_sample(102, "plate_holes", "dense")
    smp.mesh.export(str(path))
    return path


@pytest.mark.parametrize("expired", [False, True], ids=["normal", "expired"])
def test_dense_part_time_budget_and_outputs(tmp_path, monkeypatch, expired):
    src = _dense_part(tmp_path / "dense.stl")
    A._preload()  # imports are outside the budget (total_ms starts after them)
    budget = 2.0
    if expired:
        # Simulate an already spent budget without relying on the speed of the runner.
        real_budget = A._Budget
        monkeypatch.setattr(A, "_Budget", lambda seconds, t0: real_budget(seconds, t0 - budget))
    out = tmp_path / "run"
    t = time.perf_counter()
    r = _run(src, out, time_budget=budget)
    wall = time.perf_counter() - t
    for f in ("program.json", "model.stl", "summary.json", "trace.jsonl"):
        assert (out / f).exists(), f
    s = _summary(out)
    report = s["budget"]
    assert report["seconds"] == budget and report == r["budget"]
    if expired:
        assert report["exhausted"] is True and report["by"] == "clock"
    if report["exhausted"]:
        assert isinstance(report["stage"], str) and report["stage"]
    else:
        assert report["stage"] is None and report["by"] is None
    assert wall <= 1.25 * budget + 1.0, wall
    assert s["status"] in ("converged", "approximate")  # a budget stop keeps the status its IoU gives
    validate_trace(read_trace(out / "trace.jsonl"))


def test_no_budget_means_no_cut(files, tmp_path):
    out = tmp_path / "nob"
    r = _run(files / "box.stl", out, time_budget=0)
    s = _summary(out)
    assert s["budget"] == {"seconds": 0.0, "exhausted": False, "stage": None, "by": None} and r["status"] == "converged"


def test_recorder_stops_at_the_deadline():
    calls = []

    class Slow:
        name = "slow"

        def decide(self, obs):
            calls.append(1)
            return "decision"

    rec = A._Recorder(Slow(), deadline=time.perf_counter() - 1.0)

    class Obs:
        program = []

    assert rec.decide(Obs()) == "decision"  # the first decision is always made
    Obs.program = [Action("stop", {})]
    d = rec.decide(Obs())
    assert d.chosen.action.op == "stop" and d.chosen.meta["budget_exhausted"] and rec.budget_stop
    assert len(calls) == 1 and rec.last == "decision"  # the policy's last decision is kept (K6)
    assert A._Recorder(Slow()).decide(Obs()) == "decision"  # no deadline: never stops


def test_policy_gets_the_deadline_when_it_accepts_it(monkeypatch):
    from cadflash.track_a import search_policy as sp

    seen = {}

    class P:
        name = "search"

        def __init__(self, deadline=None, **kw):
            seen["deadline"] = deadline

    monkeypatch.setattr(sp, "GreedyResidualPolicy", P)
    A.make_policy("search", deadline=123.0)
    assert seen["deadline"] == 123.0

    class Old:
        name = "search"

        def __init__(self, beam=1, depth=2):
            seen["old"] = True

    monkeypatch.setattr(sp, "GreedyResidualPolicy", Old)
    A.make_policy("search", deadline=123.0)  # an older policy: the keyword is dropped
    assert seen["old"]


def test_finish_degrades_snap_first_then_cleanup(files, tmp_path):
    env = MeshToCadEnv.from_mesh(files / "bracket.stl", res=48, hints=False)
    env._push([Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 40.03, "cy": 25.02, "w": 80.04,
                                                                "h": 50.01, "rot": 0.0}, "z0": 0.0, "z1": 6.02,
                                    "mode": "add"})])
    now = time.perf_counter()
    # enough for the clean-up but not for the snap as well
    env.complete_finish(tmp_path / "a", deadline=now + E.FINISH_RESERVE_S + 0.5 * E.CLEANUP_RESERVE_S)
    cut = env.finish_info["budget_cut"]  # face landing (K23, when the module exists) goes before the clean-up
    assert cut[0] == "snap" and "cleanup" not in cut and set(cut) <= {"snap", "face_land"}
    env.complete_finish(tmp_path / "b", deadline=now - 1.0)
    cut = env.finish_info["budget_cut"]
    assert cut[0] == "snap" and cut[-1] == "cleanup" and set(cut) <= {"snap", "face_land", "cleanup"}
    assert (tmp_path / "b" / "model.stl").exists() and (tmp_path / "b" / "program.json").exists()


def test_budget_line_is_printed(files, tmp_path, capsys, monkeypatch):
    from cadflash.cli import main

    orig = A._Budget.as_dict

    def exhausted(self):
        self.cut("loop")
        return orig(self)

    monkeypatch.setattr(A._Budget, "as_dict", exhausted)
    assert main(["convert", str(files / "box.stl"), "-o", str(tmp_path / "o"), "--no-step",
                 "--time-budget", "5"]) == 0
    text = capsys.readouterr().out
    assert sum(line.startswith("time budget: 5 s used up (cut: loop)") for line in text.splitlines()) == 1


def test_convert_help_body_and_time_budget():
    out = subprocess.run([sys.executable, "-m", "cadflash", "convert", "--help"], capture_output=True, text=True,
                         cwd=ROOT, timeout=120).stdout
    assert "--body {whole,largest,each}" in out and "whole (default" in out
    assert "--time-budget SECONDS" in out and "(default 20; 0 = none)" in out


# ---------------------------------------------------------------- finish once, on the kept pass


def test_finish_stages_run_once_on_the_kept_pass(files, tmp_path, monkeypatch):
    from cadflash.track_a import export as X

    real_exact, real_export = E.exact_iou, X.export_program
    exports, calls = [], []

    def fake(program, mesh, cache=None):
        iou, method, _ = real_exact(program, mesh, cache)
        calls.append(iou)
        return (0.5 if len(calls) == 1 else iou), method, None  # the first pass looks wrong

    def counting(*a, **k):
        exports.append(1)
        return real_export(*a, **k)

    monkeypatch.setattr(E, "exact_iou", fake)
    monkeypatch.setattr(X, "export_program", counting)
    monkeypatch.setattr(A, "_thinnest_wall", lambda prep: (None, "none"))
    out = tmp_path / "once"
    _run(files / "bracket.stl", out, pass_work=1e12)
    s = _summary(out)
    assert len(s["passes"]) == 2 and s["passes"][1]["kept"]
    assert len(exports) == 1  # M2 exported every pass
    ev = read_trace(out / "trace.jsonl")
    validate_trace(ev)
    end = ev[-1]["data"]
    assert end["outputs"]["stl"] == "model.stl" and "exact_iou" in end["metrics"]
    assert [a["op"] for a in end["program"]] == [a["op"] for a in json.loads((out / "program.json").read_text())]
    assert any(e["type"] == "log" and "exact IoU" in e["data"]["msg"] for e in ev)


def test_patch_trace_keeps_the_trace_valid(tmp_path):
    from cadflash.core.events import TraceWriter

    p = tmp_path / "t.jsonl"
    with TraceWriter(p, track="a") as tw:
        tw.emit("run.start", {"input": {}, "config": {}, "target": {}, "units": "mm", "policy": "x"})
        tw.emit("run.end", {"status": "stopped", "steps": 0, "metrics": {"iou": 0.5}, "timing": {},
                            "program": [], "outputs": {}})
    A._patch_trace(p, [("info", "snapped"), ("warning", "w")], {"outputs": {"stl": "model.stl"},
                                                                 "metrics": {"iou": 0.9}}, 12.0)
    ev = read_trace(p)
    validate_trace(ev)
    assert [e["type"] for e in ev] == ["run.start", "log", "log", "run.end"]
    assert ev[-1]["data"]["outputs"] == {"stl": "model.stl"} and ev[-1]["data"]["status"] == "stopped"


def test_window_score_equals_the_full_replay():
    rng = np.random.default_rng(100)
    ex = VoxelExecutor((40, 40, 40), (0.0, 0.0, 0.0), 1.0)
    base = [Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 20.3, "cy": 19.7, "w": 30.4,
                                                          "h": 28.2, "rot": 0.0}, "z0": 1.2, "z1": 20.6, "mode": "add"}),
            Action("hole", {"plane": "XY", "cx": 14.4, "cy": 15.2, "r": 3.3, "z0": None, "z1": None}),
            Action("extrude", {"plane": "XZ", "profile": {"type": "circle", "cx": 20.1, "cy": 12.2, "r": 4.6},
                               "z0": 5.0, "z1": 35.4, "mode": "cut"})]
    target = ex.execute(base)
    ws = E._WindowScore(ex, target, base)
    assert ws.score(base) == 1.0
    for _ in range(12):
        prog = [Action(a.op, E._round_params(a.params, float(rng.choice([0.5, 1.0, 2.0])))) for a in base]
        k = int(rng.integers(len(base)))
        trial = base[:k] + [prog[k]] + base[k + 1:]
        assert ws.score(trial) == pytest.approx(voxel_iou(ex.execute(trial), target), abs=1e-12)
    snapped = snap_program(base, ex, target, budget=0.05)
    assert voxel_iou(ex.execute(snapped), target) >= 1.0 - 0.05


def test_snap_respects_its_deadline():
    ex = VoxelExecutor((40, 40, 40), (0.0, 0.0, 0.0), 1.0)
    prog = [Action("extrude", {"plane": "XY", "profile": {"type": "circle", "cx": 20.3, "cy": 19.7, "r": 9.4},
                               "z0": 1.2, "z1": 20.6, "mode": "add"})]
    target = ex.execute(prog)
    assert snap_program(prog, ex, target, budget=0.5, deadline=time.perf_counter() - 1) == prog
    assert snap_program(prog, ex, target, budget=0.5) != prog


def test_exact_iou_is_memoised_per_program(files, monkeypatch):
    env = MeshToCadEnv.from_mesh(files / "box.stl", res=32, hints=False)
    n = []
    real = E.exact_iou

    def counting(program, mesh, cache=None):
        n.append(1)
        return real(program, mesh, cache)

    monkeypatch.setattr(E, "exact_iou", counting)
    prog = [Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 20.0, "cy": 12.5, "w": 40.0,
                                                          "h": 25.0, "rot": 0.0}, "z0": 0.0, "z1": 12.0, "mode": "add"})]
    assert env.exact_of(prog)[0] == pytest.approx(1.0) and env.exact_of(list(prog))[1] == "exact"
    assert len(n) == 1


def test_release_drops_the_loop_state(files):
    env = MeshToCadEnv.from_mesh(files / "box.stl", res=32, hints=False)
    a = Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 20.0, "cy": 12.5, "w": 40.0, "h": 25.0,
                                                      "rot": 0.0}, "z0": 0.0, "z1": 12.0, "mode": "add"})
    env.step(a)
    env.executor.execute([a])
    env.release()
    assert len(env._stack) == 1 and env.program() == [a] and not env.executor._cache


def test_executor_cache_is_bounded_in_bytes():
    small = MeshToCadEnv(np.zeros((32, 32, 32), bool), (0, 0, 0), 1.0)
    big = MeshToCadEnv(np.zeros((164, 164, 164), bool), (0, 0, 0), 1.0)
    assert small.executor.cache_size == E.EXECUTOR_CACHE_MAX
    assert big.executor.cache_size * 164 ** 3 <= max(E.EXECUTOR_CACHE_BYTES, E.EXECUTOR_CACHE_MIN * 164 ** 3)


# ---------------------------------------------------------------- K15: residual kinds in the summary


def test_residual_kinds_are_written_into_unexplained(files, tmp_path, monkeypatch):
    import types

    seen = {}

    def classify_residual(program, target_mesh, hints=None, max_regions=8):
        seen["n"] = len(target_mesh.faces)
        return [{"kind": "prismatic", "sign": "missing", "volume_mm3": 1.0, "frac": 0.001,
                 "min": [0, 0, 0], "max": [1, 1, 1]}]

    mod = types.ModuleType("cadflash.track_a.residual_kinds")
    mod.classify_residual = classify_residual
    monkeypatch.setitem(sys.modules, "cadflash.track_a.residual_kinds", mod)
    out = tmp_path / "kinds"
    _run(files / "two_boxes.stl", out, body="largest")
    s = _summary(out)
    assert s["unexplained"]["regions"][0]["kind"] == "prismatic"
    assert seen["n"] == 24  # classified against the whole file (both bodies), not the converted one
    assert "residual_kinds_ms" in s["timings"]


# ---------------------------------------------------------------- oriented box without trimesh


def test_oriented_box_rotation_matches_a_minimum_volume_box():
    import trimesh

    from cadflash.track_a.align import _closest_to_identity, _project_rotation, oriented_box_rotation

    rng = np.random.default_rng(101)
    pts = rng.normal(size=(400, 3)) * [30.0, 12.0, 5.0]
    Q = F.random_rotation(101)
    pts = pts @ Q.T
    mine = _closest_to_identity(oriented_box_rotation(pts))
    T = np.asarray(trimesh.points.PointCloud(pts).bounding_box_oriented.primitive.transform)
    ref = _closest_to_identity(_project_rotation(T[:3, :3].T))

    def vol(R):
        return float(np.prod(np.ptp(pts @ R.T, axis=0)))

    assert vol(mine) <= 1.01 * vol(ref)


def test_non_prismatic_alignment_does_not_import_trimesh(tmp_path):
    import trimesh

    p = tmp_path / "ball.stl"
    trimesh.creation.icosphere(3, radius=20.0).export(str(p))
    code = ("import sys; from cadflash.track_a.env import load_mesh; from cadflash.track_a.align import align_mesh; "
            f"m = load_mesh(r'{p}')[0]; R, info = align_mesh(m); "
            "print(info['method'], 'trimesh' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert r.stdout.split() == ["obb", "False"], r.stdout + r.stderr


def test_round_outline_keeps_the_input_angle_about_its_axis():
    """A noisy flange (round outline) falls back to the oriented box, whose angle about the flange
    axis is set by noise alone; the input's angle is kept (the a_mesh_v2 noisy flange seed 6 lost
    0.023 IoU to an arbitrary 41 degree turn). A part with a rectangular outline keeps its box."""
    from cadflash.track_a.align import align_mesh, round_axis
    from cadflash.track_a.meshgen import make_mesh_sample

    smp = make_mesh_sample(6, "flange", "noisy")
    R, info = align_mesh(smp.mesh)
    assert info["method"] == "obb"
    assert info.get("obb_round_axis") is True
    assert info["angle_deg"] == 0.0 and np.array_equal(R, np.eye(3))

    rng = np.random.default_rng(3)
    box = rng.uniform(-1, 1, size=(2000, 3)) * [40.0, 20.0, 5.0]
    k, ratio = round_axis(box, np.eye(3))
    assert k is None and ratio > 1.5
