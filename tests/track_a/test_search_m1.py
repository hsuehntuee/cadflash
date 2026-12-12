"""M1 search (package A-search): exact gain evaluation, scan helpers, concave contour fits,
mesh hints in the policy, lookahead beam, and the mesh fixtures of ``meshparts.py``."""
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from cadflash.core.dsl import Action
from cadflash.core.events import TraceWriter, validate_trace
from cadflash.core.loop import run_loop
from cadflash.track_a.env import MeshToCadEnv
from cadflash.track_a.fitting import contour_polygon, fit_component, raster_iou, trace_boundary
from cadflash.track_a.generator import generate
from cadflash.track_a.metrics import iou
from cadflash.track_a.ops import REGISTRY, polygon_is_simple
from cadflash.track_a.profiles import inside, polygon_area
from cadflash.track_a.search_policy import (
    GainEvaluator,
    GreedyResidualPolicy,
    HintIndex,
    _key,
    _plane_struct,
    _round_action,
    fill_holes_planar,
    snap_action,
)

sys.path.insert(0, str(Path(__file__).parent))


def ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def random_action(rng, lo, hi, program_len):
    plane = ["XY", "XZ", "YZ"][rng.integers(3)]
    ua, va, na = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}[plane]
    cu, cv = rng.uniform(lo[ua], hi[ua]), rng.uniform(lo[va], hi[va])
    size = 0.4 * float(np.max(hi - lo))
    z0 = rng.uniform(lo[na] - 2, hi[na])
    z1 = z0 + rng.uniform(0.5, hi[na] - lo[na] + 2)
    mode = "add" if rng.uniform() < 0.5 else "cut"
    kind = rng.integers(6)
    if kind == 0:
        prof = {"type": "rect", "cx": cu, "cy": cv, "w": rng.uniform(1, size), "h": rng.uniform(1, size)}
    elif kind == 1:
        prof = {"type": "rect", "cx": cu, "cy": cv, "w": rng.uniform(1, size), "h": rng.uniform(1, size),
                "rot": rng.uniform(-80, 80), "corner_r": rng.uniform(0, 2)}
    elif kind == 2:
        prof = {"type": "circle", "cx": cu, "cy": cv, "r": rng.uniform(0.5, size / 2)}
    elif kind == 3:  # concave L, maybe rounded
        w, h, t = rng.uniform(4, size), rng.uniform(4, size), rng.uniform(1, 3)
        pts = [[cu, cv], [cu + w, cv], [cu + w, cv + t], [cu + t, cv + t], [cu + t, cv + h], [cu, cv + h]]
        prof = {"type": "polygon", "points": pts, "corner_r": float(rng.choice([0.0, 0.8]))}
    elif kind == 4:
        return Action("hole", {"plane": plane, "cx": cu, "cy": cv, "r": rng.uniform(0.5, size / 3)})
    else:
        return Action("hole", {"plane": plane, "cx": cu, "cy": cv, "r": rng.uniform(0.5, size / 3), "z0": z0, "z1": z1})
    return ext(plane, prof, z0, z1, mode)


# ---------------------------------------------------------------- exact gain evaluation

@pytest.mark.parametrize("family,seed", [("plate_holes", 101), ("l_bracket", 102), ("block_pocket_boss", 103),
                                         ("plate_slot_rounded", 104)])
def test_gain_evaluator_matches_reference(family, seed):
    """The prefix-sum / direct-sum evaluator equals applying the action with the executor and
    counting, for random extrudes (rect, rotated rounded rect, circle, concave polygon), holes and
    fillets, with and without a focus box."""
    smp = generate(seed, family)
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch)
    for a in smp.program[: max(1, len(smp.program) // 2)]:
        env.step(a)
    obs = env.observe()
    ex = env.executor
    lo = smp.origin + 2 * smp.pitch
    hi = smp.origin + (np.asarray(smp.target_grid.shape) - 2) * smp.pitch
    rng = np.random.default_rng(seed)
    ev = GainEvaluator(obs)
    checked = 0
    for i in range(80):
        a = random_action(rng, lo, hi, len(obs.program))
        ref = iou(ex.apply(obs.current, a), obs.target)
        got = ev.detail(a)[0]
        assert got == pytest.approx(ref, abs=1e-12), a
        if i % 4 == 0 and a.op == "extrude":  # focus, then nearby variants use the prefix sums
            ev.focus(a)
            for d in (-1.3 * smp.pitch, 0.4 * smp.pitch):
                b = Action(a.op, dict(a.params, z1=float(a.params["z1"]) + d))
                if float(b.params["z0"]) < float(b.params["z1"]):
                    assert ev.detail(b)[0] == pytest.approx(iou(ex.apply(obs.current, b), obs.target), abs=1e-12)
        checked += 1
    for i, a in enumerate(obs.program):
        if a.op == "extrude" and a.params["profile"]["type"] in ("rect", "polygon"):
            for r in (0.7, 2.0, 5.0):
                f = Action("fillet", {"step": i, "r": r})
                ref = iou(ex.execute(list(obs.program) + [f]), obs.target)
                assert ev.detail(f)[0] == pytest.approx(ref, abs=1e-12)
    assert checked == 80


def test_execute_window_matches_full_execution():
    smp = generate(5, "plate_slot_rounded")
    ex = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch).executor
    full = ex.execute(smp.program)
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = sorted(rng.integers(0, 64, 2))
        b = sorted(rng.integers(0, 64, 2))
        c = sorted(rng.integers(0, 64, 2))
        w = (slice(a[0], a[1] + 1), slice(b[0], b[1] + 1), slice(c[0], c[1] + 1))
        assert np.array_equal(ex.execute_window(smp.program, w), full[w])


def test_fill_holes_planar_matches_scipy():
    rng = np.random.default_rng(1)
    for _ in range(12):
        g = rng.uniform(size=(rng.integers(3, 20), rng.integers(3, 20), rng.integers(3, 20))) < rng.uniform(0.3, 0.8)
        for axis in range(3):
            ref = ndimage.binary_fill_holes(g, structure=_plane_struct(axis))
            assert np.array_equal(fill_holes_planar(g, axis), ref)


def test_fast_key_equals_action_key():
    rng = np.random.default_rng(2)
    for _ in range(200):
        a = random_action(rng, np.zeros(3), np.full(3, 50.0), 0)
        params = json.loads(json.dumps(a.params))
        params = {k: (np.float64(v) if isinstance(v, float) else v) for k, v in params.items()}
        a = Action(a.op, params)
        r = _round_action(a)
        assert _key(r) == a.key() == r.key()


# ---------------------------------------------------------------- concave contour fit

def _poly_mask(pts, shape):
    g = np.mgrid[0:shape[0], 0:shape[1]] + 0.5
    return inside(g[0], g[1], {"type": "polygon", "points": pts})


@pytest.mark.parametrize("deg", [0, 10, 25, 45])
def test_contour_fit_recovers_concave_outlines(deg):
    th = math.radians(deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    L = np.array([[0, 0], [30, 0], [30, 8], [8, 8], [8, 30], [0, 30]], float) @ R.T + [16, 6]
    U = np.array([[0, 0], [40, 0], [40, 24], [33, 24], [33, 6], [7, 6], [7, 24], [0, 24]], float) @ R.T + [14, 6]
    for pts, n in ((L, 6), (U, 8)):
        comp = _poly_mask(pts.tolist(), (64, 64))
        poly = contour_polygon(comp)
        assert poly is not None and 3 <= len(poly) <= 16
        assert polygon_area(poly) > 0 and polygon_is_simple(poly.tolist())
        assert raster_iou({"type": "polygon", "points": poly.tolist()}, comp, (0, 0)) > 0.97
        if deg == 0:  # axis-parallel edges are snapped exactly, corners land on pixel corners
            assert len(poly) == n
            assert np.allclose(poly, np.round(poly))
        fits = {k: s for k, _, s in fit_component(comp, (0, 0))}
        assert fits["contour"] > max(fits["rect"], fits.get("polygon", 0.0))


def test_trace_boundary_is_ccw_and_closed():
    comp = np.zeros((6, 5), bool)
    comp[1:5, 1:4] = True
    comp[2:4, 2] = False  # a hole: only the outer boundary is traced
    loop = trace_boundary(comp)
    assert len(loop) == 14 and polygon_area(loop) == pytest.approx(12.0)


def test_polygon_limits_in_the_dsl():
    th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    star = np.c_[np.cos(th), np.sin(th)] * np.where(np.arange(12) % 2, 3.0, 8.0)[:, None]
    REGISTRY.validate(ext("XY", {"type": "polygon", "points": star.tolist()}, 0, 1))  # concave, 12 points
    from cadflash.track_a.ops import POLYGON_MAX_POINTS  # 16 in M1, 64 in M2 (decision 0024)

    n = POLYGON_MAX_POINTS
    th = np.linspace(0, 2 * np.pi, n + 1, endpoint=False)
    too_many = (np.c_[np.cos(th), np.sin(th)] * 50).tolist()
    with pytest.raises(ValueError, match=f"3..{n}"):
        REGISTRY.validate(ext("XY", {"type": "polygon", "points": too_many}, 0, 1))
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    REGISTRY.validate(ext("XY", {"type": "polygon", "points": (np.c_[np.cos(th), np.sin(th)] * 50).tolist()}, 0, 1))
    bow = [[0, 0], [4, 4], [4, 0], [0, 4]]
    with pytest.raises(ValueError):
        REGISTRY.validate(ext("XY", {"type": "polygon", "points": bow}, 0, 1))
    touching = [[0, 0], [6, 0], [6, 6], [3, 0.0], [0, 6]]  # vertex on another edge
    with pytest.raises(ValueError, match="simple"):
        REGISTRY.validate(ext("XY", {"type": "polygon", "points": touching}, 0, 1))


# ---------------------------------------------------------------- hints in the policy

def _program_hints(program):
    """Exact hints from a ground-truth program (planes of every slab end / rect edge, holes)."""
    planes = {0: set(), 1: set(), 2: set()}
    cyl = []
    axes = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}
    for a in program:
        p = a.params
        if a.op == "extrude":
            ua, va, na = axes[p["plane"]]
            planes[na] |= {p["z0"], p["z1"]}
            pr = p["profile"]
            if pr["type"] == "rect":
                planes[ua] |= {pr["cx"] - pr["w"] / 2, pr["cx"] + pr["w"] / 2}
                planes[va] |= {pr["cy"] - pr["h"] / 2, pr["cy"] + pr["h"] / 2}
        elif a.op == "hole":
            ua, va, na = axes[p["plane"]]
            cyl.append({"axis": na, "cu": p["cx"], "cv": p["cy"], "r": p["r"], "n0": -1e3, "n1": 1e3,
                        "concave": True, "area_frac": 1.0})
    return {"planes": {k: sorted(v) for k, v in planes.items()}, "plane_area": {k: [1.0] * len(v) for k, v in
                                                                                 planes.items()}, "cylinders": cyl}


def test_snap_action_and_hint_index():
    H = HintIndex({"planes": {"0": [0.0, 80.0], "1": [0.0, 50.0], "2": [0.0, 6.0]},
                   "cylinders": [{"axis": 2, "cu": 10.0, "cv": 10.0, "r": 3.0, "n0": 0.0, "n1": 6.0,
                                  "concave": True, "area_frac": 1.0}]})
    a = ext("XY", {"type": "rect", "cx": 40.3, "cy": 25.4, "w": 80.2, "h": 49.5}, -0.6, 5.4)
    b = snap_action(a, H, tol=1.0)
    pr = b.params["profile"]
    assert (b.params["z0"], b.params["z1"]) == (0.0, 6.0)
    assert (pr["cx"] - pr["w"] / 2, pr["cx"] + pr["w"] / 2, pr["cy"] - pr["h"] / 2, pr["cy"] + pr["h"] / 2) == (
        0.0, 80.0, 0.0, 50.0)
    h = snap_action(Action("hole", {"plane": "XY", "cx": 10.4, "cy": 9.7, "r": 3.2}), H, tol=1.0)
    assert (h.params["cx"], h.params["cy"], h.params["r"]) == (10.0, 10.0, 3.0)
    assert snap_action(Action("hole", {"plane": "XY", "cx": 14.0, "cy": 9.7, "r": 3.2}), H, tol=1.0) is None
    assert snap_action(ext("XY", {"type": "rect", "cx": 40, "cy": 25, "w": 80, "h": 50}, 0, 6), H, 1.0) is None


def test_policy_reads_hints_from_observation_and_can_switch_them_off():
    smp = generate(100, "plate_holes")
    hints = _program_hints(smp.program)
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch)
    obs = env.reset()
    obs.extra_info = {"mesh_hints": hints}
    plate = smp.program[0]
    d = GreedyResidualPolicy().decide(obs)
    assert d.chosen.action.params["z0"] == plate.params["z0"] and d.chosen.action.params["z1"] == plate.params["z1"]
    assert d.chosen.action.params["profile"]["w"] == pytest.approx(plate.params["profile"]["w"], abs=1e-4)
    d_off = GreedyResidualPolicy(hints=False).decide(obs)
    assert GreedyResidualPolicy(hints=False)._hints_for(obs) is None
    assert d_off.chosen.action.op == "extrude"
    # constructor hints win over the observation's
    other = {"planes": {0: [], 1: [], 2: []}, "plane_area": {0: [], 1: [], 2: []}, "cylinders": []}
    assert GreedyResidualPolicy(hints=other)._hints_for(obs).planes[2].size == 0


def test_synthetic_run_with_program_hints_is_exact():
    smp = generate(101, "plate_holes")
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch, iou_done=0.998)
    tw = TraceWriter(track="a")
    res = run_loop(env, GreedyResidualPolicy(hints=_program_hints(smp.program)), tw)
    assert res["metrics"]["iou"] >= 0.998 and res["steps"] <= len(smp.program)
    got = sorted((round(a["params"]["cx"], 3), round(a["params"]["cy"], 3), a["params"]["r"])
                 for a in res["program"] if a["op"] == "hole")
    want = sorted((round(a.params["cx"], 3), round(a.params["cy"], 3), a.params["r"]) for a in smp.program
                  if a.op == "hole")
    assert got == want


def test_m0_keywords_and_beam_construct():
    sig = inspect.signature(GreedyResidualPolicy)
    for k in ("k", "eps", "min_area", "slab_iou", "refine_passes", "fillet_radii", "beam", "max_features",
              "pool_frac", "clean_prec", "depth", "hints"):
        assert k in sig.parameters
    assert sig.parameters["beam"].default == 1 and sig.parameters["depth"].default == 2
    assert sig.parameters["hints"].default is None
    GreedyResidualPolicy(beam=3, depth=2)
    with pytest.raises(ValueError):
        GreedyResidualPolicy(beam=0)


def test_beam_decision_on_synthetic_part():
    smp = generate(102, "stepped_block")
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch, iou_done=0.998)
    tw = TraceWriter(track="a")
    res = run_loop(env, GreedyResidualPolicy(beam=3, depth=2), tw)
    validate_trace(tw.events)
    assert res["metrics"]["iou"] >= 0.99
    looks = [e["data"]["meta"].get("lookahead") for e in tw.events if e["type"] == "decision.chosen"]
    assert any(looks) and all(len(x) <= 3 for x in looks if x)


# ---------------------------------------------------------------- mesh fixtures

def _fixture_env(name, tmp_path_factory):
    meshparts = pytest.importorskip("meshparts")
    path = tmp_path_factory.mktemp("meshparts") / f"{name}.stl"
    meshparts.write_fixture(name, path)
    kw = {"iou_done": 0.998}
    if "align" in inspect.signature(MeshToCadEnv.from_mesh).parameters:
        kw["align"] = False  # the fixtures are built axis-aligned; keep their frame for the checks
    return MeshToCadEnv.from_mesh(path, **kw)


def _run(env, policy):
    tw = TraceWriter(track="a")
    res = run_loop(env, policy, tw, out_dir=None)
    validate_trace(tw.events)
    chosen = [Action.from_dict(e["data"]["action"]) for e in tw.events if e["type"] == "decision.chosen"]
    return res, [a for a in chosen if a.op != "stop"]


def _z_extent(action, x, y):
    """(z0, z1) of the solid of an add extrude through the vertical line at (x, y), or None."""
    p = action.params
    pr = p["profile"]
    if p["plane"] == "XY":
        return (p["z0"], p["z1"]) if inside(np.array([x]), np.array([y]), pr)[0] else None
    u, n = (x, y) if p["plane"] == "XZ" else (y, x)
    if not p["z0"] <= n <= p["z1"]:
        return None
    zs = np.arange(-1.0, 200.0, 0.001)
    m = inside(np.full_like(zs, u), zs, pr)
    if not m.any():
        return None
    first = int(np.argmax(m))
    last = first + int(np.argmin(m[first:])) - 1 if not m[first:].all() else len(m) - 1
    return float(zs[first]), float(zs[last])


@pytest.fixture(scope="module")
def fixture_runs(tmp_path_factory):
    pytest.importorskip("manifold3d")
    meshparts = pytest.importorskip("meshparts")
    from cadflash.track_a.mesh_hints import extract_hints

    out = {}
    for name, (_, ideal, _) in meshparts.FIXTURES.items():
        env = _fixture_env(name, tmp_path_factory)
        hints = extract_hints(env.mesh)
        greedy = _run(env, GreedyResidualPolicy(hints=hints))
        beam = _run(env, GreedyResidualPolicy(hints=hints, beam=3, depth=2))
        out[name] = {"ideal": ideal, "greedy": greedy, "beam": beam}
    return out


def test_bracket_with_hints_is_exact(fixture_runs):
    r = fixture_runs["bracket"]
    res, actions = r["greedy"]
    assert res["metrics"]["iou"] >= 0.99 and res["steps"] <= 8
    # the plate: whichever add extrude carries it, its solid at a plate corner is z = 0..6
    plate = [z for a in actions if a.op == "extrude" and a.params["mode"] == "add"
             for z in [_z_extent(a, 3.0, 3.0)] if z is not None]
    assert plate, actions
    z0, z1 = plate[0]
    assert abs((z1 - z0) - 6.0) <= 0.05 and abs(z0) <= 0.05
    holes = []
    for a in actions:
        p = a.params
        if a.op == "hole" and p["plane"] == "XY":
            holes.append((p["cx"], p["cy"], p["r"]))
        elif a.op == "extrude" and p["mode"] == "cut" and p["plane"] == "XY" and p["profile"]["type"] == "circle":
            holes.append((p["profile"]["cx"], p["profile"]["cy"], p["profile"]["r"]))
    assert len(holes) == 4
    for (x, y), (cx, cy, rr) in zip(sorted([(10, 10), (10, 40), (70, 10), (70, 40)]), sorted(holes)):
        assert abs(cx - x) <= 0.05 and abs(cy - y) <= 0.05 and abs(rr - 3.0) <= 0.05
    x_hole = [a for a in actions if a.op == "hole" and a.params["plane"] == "YZ"]
    assert len(x_hole) == 1 and x_hole[0].params["r"] == pytest.approx(8.0, abs=0.05)


def test_l_bracket_body_is_one_concave_polygon(fixture_runs):
    r = fixture_runs["l_bracket"]
    res, actions = r["greedy"]
    assert res["steps"] <= r["ideal"] + 1 and res["metrics"]["iou"] >= 0.99
    adds = [a for a in actions if a.op == "extrude" and a.params["mode"] == "add"]
    assert len(adds) == 1
    pr = adds[0].params["profile"]
    assert pr["type"] == "polygon" and len(pr["points"]) == 6
    pts = np.asarray(pr["points"])
    d0 = pts - np.roll(pts, 1, axis=0)
    d1 = np.roll(pts, -1, axis=0) - pts
    turn = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
    assert min(turn) < 0 < max(turn)  # one reflex corner: concave
    assert sorted(map(tuple, np.round(pts, 3).tolist())) == sorted(
        [(0, 0), (40, 0), (40, 6), (6, 6), (6, 45), (0, 45)])
    assert (adds[0].params["z0"], adds[0].params["z1"]) == (0.0, 60.0)


def test_all_fixtures_with_hints(fixture_runs):
    rows = {n: (r["greedy"][0]["metrics"]["iou"], r["greedy"][0]["steps"], r["ideal"]) for n, r in fixture_runs.items()}
    good = [n for n, (i, s, ideal) in rows.items() if i >= 0.99 and s <= ideal + 1]
    assert len(rows) >= 6 and len(good) >= len(rows) - 1, rows
    assert all(i >= 0.98 for i, _, _ in rows.values()), rows


def test_beam_is_never_worse_than_greedy_on_fixtures(fixture_runs):
    tot_g = tot_b = 0
    for name, r in fixture_runs.items():
        g, b = r["greedy"][0], r["beam"][0]
        assert b["metrics"]["iou"] >= g["metrics"]["iou"] - 0.001, name
        tot_g += g["steps"]
        tot_b += b["steps"]
    assert tot_b <= tot_g


def test_fixtures_without_hints(tmp_path_factory):
    pytest.importorskip("manifold3d")
    for name in ("bracket", "u_channel"):
        env = _fixture_env(name, tmp_path_factory)
        res, _ = _run(env, GreedyResidualPolicy(hints=False))
        assert res["metrics"]["iou"] >= 0.99, name


def test_refit_edges_merges_again_after_crossing_contour_start():
    from cadflash.track_a.fitting import _refit_edges

    # The two short bottom edges differ by over 4 degrees. Only after merging
    # the long closing edge with the first can we merge the second as well.
    mids = np.array([[10, 0], [11, 0.05], [12, 0.015], [12, 5], [0, 5], [0, 0]])
    fitted = _refit_edges(mids, np.arange(len(mids)), snap_deg=0)
    assert fitted.shape == (4, 2)
    np.testing.assert_allclose(fitted, [[0, 0], [12, 0], [12, 5], [0, 5]], atol=0.06)
