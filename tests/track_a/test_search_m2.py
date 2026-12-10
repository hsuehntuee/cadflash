"""M2 search (package B): resolution independence, thin walls, loop guards, ``unexplained``, ranker.

Generated parts are reported on seeds 0..3 (the search was tuned on seeds 100 and above); the
mesh parts are built with manifold3d in ``tests/track_a/meshparts.py``.
"""
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.core.events import TraceWriter, validate_trace
from cadflash.core.loop import run_loop
from cadflash.track_a.env import MeshToCadEnv
from cadflash.track_a.generator import FAMILIES, generate
from cadflash.track_a.search_policy import (GreedyResidualPolicy, HintIndex, action_dims, default_min_feature,
                                            snap_action, unexplained_regions)

sys.path.insert(0, str(Path(__file__).parent))

K6_KEYS = {"missing_frac", "extra_frac", "boxes"}
BOX_KEYS = {"kind", "min", "max", "volume_mm3"}


# ---------------------------------------------------------------- helpers

def _loop(env, policy, max_steps=32):
    tw = TraceWriter(track="a")
    res = run_loop(env, policy, tw, max_steps=max_steps, out_dir=None)
    validate_trace(tw.events)
    chosen = [Action.from_dict(e["data"]["action"]) for e in tw.events if e["type"] == "decision.chosen"]
    return res, [a for a in chosen if a.op != "stop"], tw.events


def _exact(env, program) -> float:
    from cadflash.track_a.mesh_kernel import volume_iou

    return volume_iou(program, env.mesh)


def _mesh_env(mesh, res=64, **kw):
    return MeshToCadEnv.from_mesh(mesh, res=res, iou_done=0.998, **kw)


def _run_pipeline(path, out, res):
    """run_mesh2cad at a fixed resolution (no STEP file when the CLI can skip it); returns
    (result, exact IoU of model.stl against the input in the output frame, final program)."""
    import trimesh

    from cadflash.track_a.cli import run_mesh2cad
    from cadflash.track_a.metrics import mesh_volume_iou

    kw = {"res": res}
    if "step" in inspect.signature(run_mesh2cad).parameters:
        kw["step"] = False
    r = run_mesh2cad(str(path), out, **kw)
    out = Path(out)
    fr = json.loads((out / "frame.json").read_text(encoding="utf-8"))
    R = np.asarray(fr.get("rotation", np.eye(3)), dtype=np.float64)
    m_in = trimesh.load(str(path), force="mesh")
    m_in = trimesh.Trimesh(np.asarray(m_in.vertices) @ R.T, np.asarray(m_in.faces), process=False)
    m_out = trimesh.load(str(out / "model.stl"), force="mesh")
    iou, method = mesh_volume_iou(m_out, m_in)
    assert method == "exact"
    prog = json.loads((out / "program.json").read_text(encoding="utf-8"))
    prog = prog["program"] if isinstance(prog, dict) else prog
    return r, iou, prog


# ---------------------------------------------------------------- unit: dims, min_feature, unexplained

def test_action_dims_and_default_min_feature():
    rect = Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 0, "cy": 0, "w": 10, "h": 0.3},
                              "z0": 0, "z1": 5, "mode": "add"})
    assert sorted(action_dims(rect)) == [0.3, 5.0, 10.0]
    hole = Action("hole", {"plane": "XY", "cx": 0, "cy": 0, "r": 0.15, "z0": 0, "z1": 2})
    assert sorted(action_dims(hole)) == [pytest.approx(0.3), 2.0]
    tri = Action("extrude", {"plane": "XY", "profile": {"type": "polygon", "points": [[0, 0], [10, 0], [0, 10]]},
                             "z0": 0, "z1": 1, "mode": "add"})
    assert min(action_dims(tri)) == pytest.approx(1.0)  # depth; the hull width is 10/sqrt(2)
    assert action_dims(tri)[1] == pytest.approx(10 / math.sqrt(2))
    assert action_dims(Action("fillet", {"step": 0, "r": 2.0})) == [2.0]
    assert default_min_feature([[0, 0, 0], [10, 10, 10]]) == 0.4
    assert default_min_feature([[0, 0, 0], [300, 400, 0]]) == pytest.approx(2.0)


def test_unexplained_regions_contract():
    t = np.zeros((20, 20, 20), bool)
    t[2:10, 2:10, 2:10] = True
    t[14:16, 14:16, 14:16] = True
    c = np.zeros_like(t)
    c[2:10, 2:10, 2:10] = True
    c[2:4, 12:14, 2:4] = True  # extra
    u = unexplained_regions(t, c, origin=(1.0, 2.0, 3.0), pitch=0.5)
    assert set(u) == K6_KEYS
    assert u["missing_frac"] == pytest.approx(8 / 520) and u["extra_frac"] == pytest.approx(8 / 520)
    assert len(u["boxes"]) == 2 and all(set(b) == BOX_KEYS for b in u["boxes"])
    miss = [b for b in u["boxes"] if b["kind"] == "missing"][0]
    assert miss["min"] == pytest.approx([1 + 14 * 0.5, 2 + 14 * 0.5, 3 + 14 * 0.5])
    assert miss["max"] == pytest.approx([1 + 16 * 0.5, 2 + 16 * 0.5, 3 + 16 * 0.5])
    assert miss["volume_mm3"] == pytest.approx(8 * 0.125)
    json.dumps(u)  # plain types


def test_policy_constructor_keywords():
    GreedyResidualPolicy(beam=1, depth=2, hints=None)  # M1 interface
    p = GreedyResidualPolicy(min_feature=0.5, ranker=None, verify_chunk=4)
    assert p.min_feature == 0.5 and p.verify_chunk == 4
    with pytest.raises(ValueError):
        GreedyResidualPolicy(min_feature=-1)
    with pytest.raises(ValueError):
        GreedyResidualPolicy(verify_chunk=0)


def test_make_policy_forwards_m2_keywords():
    from cadflash.track_a.cli import make_policy

    rk = lambda obs, cands: [0.0] * len(cands)  # noqa: E731
    p = make_policy("search", ranker=rk, min_feature=0.7)
    assert p.ranker is rk and p.min_feature == 0.7


# ---------------------------------------------------------------- unit: hints in the policy

def test_snap_polygon_edges_to_line_hints():
    # a hexagon fitted from voxels, 0.3 mm off; the hints know its six faces
    R = 10.0 / math.cos(math.pi / 6)
    true = [[R * math.cos(math.pi / 6 + k * math.pi / 3), R * math.sin(math.pi / 6 + k * math.pi / 3)] for k in range(6)]
    lines = []
    for k in range(6):
        a = math.pi / 3 * k + math.pi / 3  # outward normal of the edge from vertex k to k+1
        lines.append({"axis": 2, "nu": math.cos(a), "nv": math.sin(a), "d": 10.0, "area": 300.0, "n0": 0, "n1": 30})
    H = HintIndex({"planes": {0: [], 1: [], 2: [0.0, 30.0]}, "cylinders": [], "lines": lines})
    rough = [[x * 1.03 + 0.1, y * 0.98 - 0.1] for x, y in true]
    a = Action("extrude", {"plane": "XY", "profile": {"type": "polygon", "points": rough}, "z0": 0.4, "z1": 29.7,
                           "mode": "add"})
    b = snap_action(a, H, 1.0)
    pts = np.asarray(b.params["profile"]["points"])
    assert np.allclose(pts, np.asarray(true), atol=1e-3)
    assert (b.params["z0"], b.params["z1"]) == (0.0, 30.0)


def test_rounded_rect_snaps_to_slot_end_cylinders():
    # a fully rounded slot 24.5 x 6 at (0, 0.5): two concave half cylinders r = 3
    cyl = [{"axis": 2, "cu": s * 9.25, "cv": 0.5, "r": 3.0, "n0": 0.0, "n1": 6.0, "concave": True, "area_frac": 0.5}
           for s in (-1, 1)]
    H = HintIndex({"planes": {0: [], 1: [-2.5, 3.5], 2: [0.0, 6.0]}, "cylinders": cyl})
    a = Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 0.2, "cy": 0.4, "w": 23.6, "h": 6.2,
                                                      "corner_r": 2.7}, "z0": 0.0, "z1": 6.0, "mode": "cut"})
    b = snap_action(a, H, 1.0).params["profile"]
    assert (b["cx"], b["cy"], b["w"], b["h"], b["corner_r"]) == pytest.approx((0.0, 0.5, 24.5, 6.0, 3.0), abs=1e-4)


# ---------------------------------------------------------------- thin walls, pockets, crossing holes

@pytest.fixture(scope="module")
def m2_parts(tmp_path_factory):
    pytest.importorskip("manifold3d")
    import meshparts

    d = tmp_path_factory.mktemp("m2parts")
    return {n: meshparts.write_fixture(n, d / f"{n}.stl") for n in meshparts.FIXTURES_M2}


def test_thinnest_wall_of_the_open_box():
    pytest.importorskip("manifold3d")
    import meshparts

    from cadflash.track_a.mesh_hints import extract_hints, thinnest_wall

    h = extract_hints(meshparts.build("open_box"))
    assert thinnest_wall(h) == pytest.approx(1.6, abs=0.05)
    assert thinnest_wall(h, bounds=[[0, 0, 0], [100, 70, 26]]) == pytest.approx(1.6, abs=0.05)
    h = extract_hints(meshparts.build("pocket_plate"))
    assert thinnest_wall(h) == pytest.approx(3.0, abs=0.05)  # the pocket floor
    assert thinnest_wall({"planes": {0: [], 1: [], 2: []}, "cylinders": []}) is None
    assert thinnest_wall(None) is None


@pytest.mark.parametrize("name,max_ops", [("open_box", 6), ("pocket_plate", 6)])
def test_thin_walled_parts_at_res_128(m2_parts, tmp_path, name, max_ops):
    r, iou, prog = _run_pipeline(m2_parts[name], tmp_path / name, 128)
    assert iou >= 0.97, (name, iou, prog)
    assert len(prog) <= max_ops, (name, len(prog), prog)
    assert r["status"] != "max_steps"


def test_open_box_is_block_and_pocket(m2_parts):
    env = _mesh_env(m2_parts["open_box"], res=128, align=False)
    res, actions, _ = _loop(env, GreedyResidualPolicy())
    assert len(actions) == 2 and _exact(env, actions) >= 0.999, actions
    assert actions[0].params["mode"] == "add" and actions[1].params["mode"] == "cut"


def test_crossing_holes_one_hole_per_cylinder(m2_parts):
    for res in (64, 128):
        env = _mesh_env(m2_parts["cross_holes"], res=res, align=False)
        _, actions, _ = _loop(env, GreedyResidualPolicy())
        assert len(actions) <= 5 and _exact(env, actions) >= 0.995, (res, actions)
        holes = [a for a in actions if a.op == "hole"]
        assert sorted(round(h.params["r"], 3) for h in holes) == [4.0, 5.0, 8.0]


def test_hexagon_corners_from_line_hints(m2_parts):
    env = _mesh_env(m2_parts["hex_standoff"], res=64, align=False)
    assert len([ln for ln in env.mesh_hints["lines"] if ln["axis"] == 2]) >= 4
    _, actions, _ = _loop(env, GreedyResidualPolicy())
    assert len(actions) <= 3 and _exact(env, actions) >= 0.995, actions


def test_rounded_slot_plate_is_rect_with_corner_radii():
    from cadflash.track_a.meshgen import make_mesh_sample

    pytest.importorskip("manifold3d")
    smp = make_mesh_sample(1, "plate_slot_rounded")
    env = _mesh_env(smp.mesh, res=64, align=False)
    _, actions, _ = _loop(env, GreedyResidualPolicy())
    assert len(actions) <= 3 and _exact(env, actions) >= 0.999, actions
    radii = sorted(a.params["profile"].get("corner_r", 0) for a in actions if a.op == "extrude")
    assert radii == pytest.approx([4.5, 8.0], abs=1e-3)  # the slot ends and the r = 8 corners


# ---------------------------------------------------------------- resolution independence

@pytest.fixture(scope="module")
def res_runs(tmp_path_factory):
    pytest.importorskip("manifold3d")
    from cadflash.track_a.meshgen import make_mesh_sample

    d = tmp_path_factory.mktemp("resruns")
    out = {}
    for fam in FAMILIES:
        for seed in range(4):
            p = d / f"{fam}_{seed}.stl"
            make_mesh_sample(seed, fam).mesh.export(str(p))
            for res in (64, 96, 128):
                r, iou, prog = _run_pipeline(p, d / f"{fam}_{seed}_{res}", res)
                out[(fam, seed, res)] = (iou, int(r["steps"]), len(prog))
    return out


@pytest.mark.parametrize("family", FAMILIES)
def test_same_part_same_program_at_64_96_128(res_runs, family):
    for seed in range(4):
        rows = {res: res_runs[(family, seed, res)] for res in (64, 96, 128)}
        assert all(iou >= 0.97 for iou, _, _ in rows.values()), (family, seed, rows)
        steps = [s for _, s, _ in rows.values()]
        assert max(steps) - min(steps) <= 2, (family, seed, rows)


# ---------------------------------------------------------------- loop guards and unexplained

@pytest.fixture(scope="module")
def bench_clean_runs():
    """The policy loop on the clean generated meshes, seeds 0..7 (as a_mesh_v1 clean, res 64)."""
    pytest.importorskip("manifold3d")
    from cadflash.track_a.meshgen import make_mesh_sample

    out = []
    for fam in FAMILIES:
        for seed in range(8):
            env = _mesh_env(make_mesh_sample(seed, fam).mesh, res=64)
            pol = GreedyResidualPolicy()
            decisions = []
            decide = pol.decide

            def spy(obs, decide=decide, decisions=decisions):
                d = decide(obs)
                decisions.append(d)
                return d

            pol.decide = spy
            res, actions, _ = _loop(env, pol)
            out.append((fam, seed, res, actions, decisions, pol))
    return out


def test_no_operation_below_min_feature_on_generated_benchmark(bench_clean_runs):
    for fam, seed, res, actions, decisions, pol in bench_clean_runs:
        mf = pol.last_info["min_feature"]
        assert 0.4 <= mf < 2.0
        for a in actions:
            assert min(action_dims(a) or [math.inf]) >= mf - 1e-9, (fam, seed, a)
        assert res["status"] != "max_steps", (fam, seed)


def test_unexplained_on_the_final_decision(bench_clean_runs):
    for fam, seed, res, actions, decisions, pol in bench_clean_runs:
        final = decisions[-1]
        for info in (final.info, pol.last_info):
            u = info["unexplained"]
            assert set(u) >= K6_KEYS, (fam, seed, u)
            assert 0.0 <= u["missing_frac"] <= 1.0 and 0.0 <= u["extra_frac"] <= 1.0
            assert len(u["boxes"]) <= 8 and all(set(b) == BOX_KEYS for b in u["boxes"])
            assert all(b["kind"] in ("missing", "extra") for b in u["boxes"])
        if final.chosen.action.op == "stop":
            assert set(final.chosen.meta["unexplained"]) >= K6_KEYS
        json.dumps(dict(pol.last_info))


def test_min_feature_drops_small_holes_and_reports_them():
    """With min_feature above the hole diameter (5 mm) and the pocket depth (3 mm) but below the
    plate thickness (6 mm), neither holes nor the pocket are proposed; they stay unexplained."""
    pytest.importorskip("manifold3d")
    import meshparts

    env = _mesh_env(meshparts.build("pocket_plate"), res=64, align=False)
    pol = GreedyResidualPolicy(min_feature=5.5)
    res, actions, _ = _loop(env, pol)
    assert actions and not [a for a in actions if a.op == "hole" or a.params.get("mode") == "cut"], actions
    assert all(min(action_dims(a)) >= 5.5 for a in actions)
    u = pol.last_info["unexplained"]
    assert u["extra_frac"] > 0 and any(b["kind"] == "extra" for b in u["boxes"])
    assert res["status"] != "max_steps"


def test_stop_rule_uses_the_part_scale():
    smp = generate(3, "flange")
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch)
    pol = GreedyResidualPolicy(min_feature=30.0)  # a 30 mm cube is a large share of a flange
    d = pol.decide(env.reset())
    vol = np.count_nonzero(smp.target_grid) * smp.pitch ** 3
    assert pol.last_info["threshold"] == pytest.approx(max(pol.eps, 30.0 ** 3 / vol))
    assert pol.last_info["exact"] is False  # no mesh: voxels only
    # every feature of a flange is thinner than 30 mm: nothing may be proposed, the loop stops
    assert d.chosen.action.op == "stop" and d.chosen.meta["threshold"] == pol.last_info["threshold"]
    assert d.chosen.meta["unexplained"]["missing_frac"] == pytest.approx(1.0)


# ---------------------------------------------------------------- ranker hook (contract K7)

def _bracket_env(res=64):
    pytest.importorskip("manifold3d")
    import meshparts

    return _mesh_env(meshparts.build("bracket"), res=res, align=False)


def test_ranker_none_is_identical_to_no_keyword():
    a = _loop(_bracket_env(), GreedyResidualPolicy())
    b = _loop(_bracket_env(), GreedyResidualPolicy(ranker=None, verify_chunk=4))
    assert [x.key() for x in a[1]] == [x.key() for x in b[1]]
    assert a[0]["metrics"]["iou"] == b[0]["metrics"]["iou"]


def test_reversed_ranker_costs_time_not_accuracy():
    calls = []

    def reverse(obs, cands):
        calls.append(len(cands))
        assert all("prior" in c.meta for c in cands)
        return [-c.meta["prior"] for c in cands]

    env0 = _bracket_env()
    base_res, base_actions, _ = _loop(env0, GreedyResidualPolicy())
    env1 = _bracket_env()
    pol = GreedyResidualPolicy(ranker=reverse, verify_chunk=4)
    res, actions, events = _loop(env1, pol)
    n_dec = len([e for e in events if e["type"] == "decision.chosen"])
    assert len(calls) == n_dec  # once per decision
    assert abs(_exact(env1, actions) - _exact(env0, base_actions)) <= 0.002


def test_good_ranker_verifies_fewer_chunks():
    """Scores equal to the priors: the first chunk holds the best candidate, so verification stops
    early (fewer candidates measured than without a ranker)."""
    env = _bracket_env()
    obs = env.reset()
    p0 = GreedyResidualPolicy()
    p0.decide(obs)
    n0 = p0.last_stats["executor_calls"]
    p1 = GreedyResidualPolicy(ranker=lambda o, cs: [c.meta["prior"] for c in cs], verify_chunk=2)
    d1 = p1.decide(obs)
    assert p1.last_stats["executor_calls"] <= n0
    assert d1.chosen.action.op != "stop"


# ---------------------------------------------------------------- M1 behaviour without a mesh

def test_voxel_only_path_and_trace_shape():
    smp = generate(2, "l_bracket")
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch, iou_done=0.998)
    res, actions, events = _loop(env, GreedyResidualPolicy(beam=1, depth=2, hints=None))
    assert res["metrics"]["iou"] >= 0.99
    chosen = [e for e in events if e["type"] == "decision.chosen"]
    assert all({"action", "confidence", "score", "policy", "ms", "label", "meta"} <= set(e["data"]) for e in chosen)


def test_exact_judge_is_used_with_a_mesh_and_can_be_switched_off():
    env = _bracket_env()
    obs = env.reset()
    p = GreedyResidualPolicy()
    p.decide(obs)
    assert p.last_info["exact"] is True and p.last_stats["exact_calls"] > 0
    p = GreedyResidualPolicy(exact=False)
    p.decide(obs)
    assert p.last_info["exact"] is False and p.last_stats["exact_calls"] == 0


# ---------------------------------------------------------------- noise

def test_noisy_plate_holes_come_back_as_holes():
    """On a noisy mesh the hole walls differ layer by layer, so a hole is no slab; it is seen in
    projection (``_through``) and its radius is set by a short exact line search: the holes come
    back as holes near the noise-free values, and the result is close to the noise-free part."""
    pytest.importorskip("manifold3d")
    from cadflash.track_a.meshgen import make_mesh_sample
    from cadflash.track_a.mesh_kernel import volume_iou

    for seed in range(3):
        noisy = make_mesh_sample(seed, "plate_holes", "noisy")
        clean = make_mesh_sample(seed, "plate_holes", "clean")
        env = _mesh_env(noisy.mesh, res=64, align=False)
        res, actions, _ = _loop(env, GreedyResidualPolicy())
        assert volume_iou(actions, clean.mesh) >= 0.99, (seed, actions)
        got = [a.params for a in actions if a.op == "hole"]
        truth = [a.params for a in noisy.program if a.op == "hole"]
        matched = [t for t in truth if any(math.hypot(g["cx"] - t["cx"], g["cy"] - t["cy"]) <= 0.4
                                           and abs(g["r"] - t["r"]) <= 0.25 for g in got)]
        assert len(matched) >= len(truth) - 1, (seed, got, truth)


def test_short_eps_below_the_success_bar():
    """With ``short_eps`` set (the default from M3: 0.001), the stop threshold uses it while the
    exact IoU is below ``success_iou`` (from M3 only within ``short_window`` of it, 0.025 by
    default); with ``short_eps=None`` the threshold is ``eps`` throughout."""
    env = _bracket_env()
    obs = env.reset()
    assert GreedyResidualPolicy().short_eps == 0.001
    p = GreedyResidualPolicy(short_eps=0.001, short_window=1.0)
    d = p.decide(obs)
    assert p.last_info["threshold"] == pytest.approx(max(p.eps, p.last_info["min_feature"] ** 3 / _vol(env)), rel=1e-6)
    env.step(d.chosen.action)
    obs = env.observe()
    p.decide(obs)  # one plate of the bracket: far below 0.97
    assert p.last_info["threshold"] == pytest.approx(max(p.short_eps, p.last_info["min_feature"] ** 3 / _vol(env)),
                                                     rel=1e-6)
    w = GreedyResidualPolicy()  # far below the bar: outside the default window
    w.decide(obs)
    assert w.last_info["threshold"] == pytest.approx(max(w.eps, w.last_info["min_feature"] ** 3 / _vol(env)), rel=1e-6)
    q = GreedyResidualPolicy(short_eps=None)
    q.decide(obs)
    assert q.last_info["threshold"] == pytest.approx(max(q.eps, q.last_info["min_feature"] ** 3 / _vol(env)), rel=1e-6)


def _vol(env):
    from cadflash.track_a.mesh_kernel import mesh_to_manifold

    return float(mesh_to_manifold(env.mesh).volume())
