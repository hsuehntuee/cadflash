"""M3 search (package B): deadline (K16), order-independent verification (K7), mesh sections,
no extra bodies, faces on faces, fewer exact judgements.

Generated parts are reported on seeds 0..7 (the search was tuned on seeds 100 and above); the
mesh parts are built with manifold3d in ``tests/track_a/meshparts.py``.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.track_a.env import MeshToCadEnv
from cadflash.track_a.search_policy import GainEvaluator, GreedyResidualPolicy

sys.path.insert(0, str(Path(__file__).parent))


def _mesh_env(mesh, res=64, **kw):
    return MeshToCadEnv.from_mesh(mesh, res=res, iou_done=0.998, **kw)


def _bracket_env(res=64):
    pytest.importorskip("manifold3d")
    import meshparts

    return _mesh_env(meshparts.build("bracket"), res=res, align=False)


def _run(env, policy, max_steps=32):
    """The loop without a trace: (program, decisions)."""
    obs = env.reset()
    decisions = []
    for _ in range(max_steps):
        d = policy.decide(obs)
        decisions.append(d)
        if d.chosen.action.op == "stop":
            break
        r = env.step(d.chosen.action)
        m = env.metrics()
        if not r.ok or float(m.delta.get("iou", 0.0)) < -1e-4:
            env.undo()
            env.ban(d.chosen.action)
        elif env.done(m):
            break
        obs = env.observe()
    return env.program(), decisions


# ---------------------------------------------------------------- deadline (contract K16)

def test_deadline_in_the_past_stops_at_the_first_decision():
    env = _bracket_env()
    obs = env.reset()
    pol = GreedyResidualPolicy(deadline=time.perf_counter() - 1.0)
    d = pol.decide(obs)
    assert d.chosen.action.op == "stop"
    assert d.info["budget_exhausted"] is True
    assert pol.last_info["budget_exhausted"] is True
    assert d.chosen.meta["budget_exhausted"] is True
    assert pol.last_stats["exact_calls"] == 0
    # the stop still says what is unexplained (contract K6): nothing was built yet
    assert d.chosen.meta["unexplained"]["missing_frac"] == pytest.approx(1.0)


def test_no_deadline_and_a_far_deadline_change_nothing():
    a, _ = _run(_bracket_env(), GreedyResidualPolicy())
    b, dec = _run(_bracket_env(), GreedyResidualPolicy(deadline=time.perf_counter() + 3600.0))
    assert [x.key() for x in a] == [x.key() for x in b]
    assert all(d.info["budget_exhausted"] is False for d in dec)


def test_deadline_passing_during_a_run_stops_the_policy():
    """A deadline that passes inside a decision (between two exact judgements) ends it with a stop;
    every later decision is a stop too."""
    env = _bracket_env()
    obs = env.reset()
    pol = GreedyResidualPolicy(deadline=time.perf_counter() + 3600.0)
    from cadflash.track_a import search_policy as sp

    calls = {"n": 0}
    orig = sp._Judge.detail

    def detail(self, program, action):
        calls["n"] += 1
        if calls["n"] == 2:  # the clock passes the deadline between the first and the second judgement
            pol.deadline = self.deadline = time.perf_counter() - 1e-3
        return orig(self, program, action)

    sp._Judge.detail = detail
    try:
        d = pol.decide(obs)
    finally:
        sp._Judge.detail = orig
    assert d.chosen.action.op == "stop" and d.info["budget_exhausted"] is True
    d2 = pol.decide(obs)
    assert d2.chosen.action.op == "stop" and d2.info["budget_exhausted"] is True
    # the shared judge does not keep the deadline after the decision
    assert all(j.deadline is None for _, j in sp._JUDGES.values())


def test_make_policy_forwards_the_deadline():
    from cadflash.track_a.cli import make_policy

    t = time.perf_counter() + 5.0
    p = make_policy("search", deadline=t)
    assert p.deadline == t


# ---------------------------------------------------------------- K7: a ranker changes time only

def _reverse(obs, cands):
    return [-c.meta["prior"] for c in cands]


def _shuffle(seed):
    rng = np.random.default_rng(seed)

    def rank(obs, cands):
        return list(rng.random(len(cands)))

    return rank


def test_ranker_is_called_once_per_decision_with_priors():
    calls = []

    def rank(obs, cands):
        calls.append(len(cands))
        assert all("prior" in c.meta for c in cands)
        return [0.0] * len(cands)

    _, dec = _run(_bracket_env(), GreedyResidualPolicy(ranker=rank))
    assert len(calls) == len(dec) and all(n > 0 for n in calls)


def test_bad_ranker_length_is_an_error():
    env = _bracket_env()
    with pytest.raises(ValueError):
        GreedyResidualPolicy(ranker=lambda o, c: [1.0]).decide(env.reset())


@pytest.mark.parametrize("family", ["plate_holes", "l_bracket", "flange", "stepped_block", "plate_slot_rounded",
                                    "block_pocket_boss"])
def test_reversed_ranker_gives_identical_programs(family):
    """Contract K7 (M3): on generated clean and noisy parts, seeds 0..7, a reversed ranker (and a
    random one) chooses exactly the programs of no ranker, decision for decision."""
    pytest.importorskip("manifold3d")
    from cadflash.track_a.generator import FAMILIES
    from cadflash.track_a.meshgen import make_mesh_sample

    assert family in FAMILIES
    for variant in ("clean", "noisy"):
        for seed in range(8):
            smp = make_mesh_sample(seed, family, variant)
            env = _mesh_env(smp.mesh, res=64)
            obs = env.reset()
            p0 = GreedyResidualPolicy()
            p1 = GreedyResidualPolicy(ranker=_reverse if seed % 2 == 0 else _shuffle(seed))
            for _ in range(32):
                d0 = p0.decide(obs)
                d1 = p1.decide(obs)
                assert d1.chosen.action.key() == d0.chosen.action.key(), (family, variant, seed, len(env.program()))
                if d0.chosen.action.op == "stop":
                    break
                r = env.step(d0.chosen.action)
                m = env.metrics()
                if not r.ok or float(m.delta.get("iou", 0.0)) < -1e-4:
                    env.undo()
                    env.ban(d0.chosen.action)
                elif env.done(m):
                    break
                obs = env.observe()


# ---------------------------------------------------------------- speed helpers give the same answers

def _random_simple_polygon(rng, n):
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    r = rng.uniform(5.0, 20.0, n)
    return [[float(round(x, 3)), float(round(y, 3))] for x, y in zip(r * np.cos(ang), r * np.sin(ang))]


def test_local_simplicity_check_matches_the_full_check():
    from cadflash.track_a.ops import polygon_is_simple
    from cadflash.track_a.search_policy import _simple_after_move

    rng = np.random.default_rng(7)
    n_bad = 0
    for _ in range(400):
        n = int(rng.integers(3, 14))
        pts = _random_simple_polygon(rng, n)
        if not polygon_is_simple(pts):
            continue
        q = [list(p) for p in pts]
        k = int(rng.integers(0, n))
        moved = [k]
        q[k] = [q[k][0] + float(rng.normal(0, 8)), q[k][1] + float(rng.normal(0, 8))]
        if rng.random() < 0.3:
            q[(k + 1) % n] = list(q[k]) if rng.random() < 0.2 else [q[(k + 1) % n][0] + 3.0, q[(k + 1) % n][1]]
            moved.append(k + 1)
        full = polygon_is_simple(q)
        n_bad += not full
        assert _simple_after_move(q, moved) == full
    assert n_bad > 20  # the moves did produce invalid polygons


def test_incremental_polygon_mask_is_the_full_mask():
    from cadflash.track_a.executor import VoxelExecutor
    from cadflash.track_a.profiles import inside
    from cadflash.track_a.search_policy import _bump, _polygon_paths

    class _Obs:
        pass

    rng = np.random.default_rng(3)
    shape = (48, 48, 16)
    ex = VoxelExecutor(shape, np.array([-24.0, -24.0, 0.0]), 1.0)
    obs = _Obs()
    obs.executor = ex
    obs.target = np.zeros(shape, bool)
    obs.current = np.zeros(shape, bool)
    obs.missing = obs.target
    obs.extra = obs.current
    ev = GainEvaluator(obs)
    for _ in range(30):
        pts = _random_simple_polygon(rng, int(rng.integers(4, 12)))
        a = Action("extrude", {"plane": "XY", "profile": {"type": "polygon", "points": pts}, "z0": 0.0, "z1": 5.0,
                               "mode": "add"})
        ev.footprint(a)
        for _ in range(6):
            path = _polygon_paths(a.params["profile"]["points"])
            path = path[int(rng.integers(0, len(path)))]
            b = _bump(a, path, float(rng.choice([1.0, -1.0, 0.5, -0.25])))
            if b is None:
                continue
            fp = ev.footprint(b)
            prof = b.params["profile"]
            from cadflash.track_a.profiles import profile_bounds

            umin, vmin, umax, vmax = profile_bounds(prof)
            i0, i1 = ex._irange(0, umin, umax)
            j0, j1 = ex._irange(1, vmin, vmax)
            full = inside(ex.centres[0][i0:i1 + 1, None], ex.centres[1][None, j0:j1 + 1], prof)
            if fp is None:
                assert not full.any()
            else:
                assert (fp[3], fp[4]) == (i0, j0) and np.array_equal(fp[5], full)
            a = b


def test_incremental_hole_filling_matches_the_full_fill():
    from cadflash.track_a.search_policy import _fill_cached, fill_holes_planar

    rng = np.random.default_rng(5)
    g = rng.random((20, 24, 18)) < 0.55
    cache = {}
    for step in range(6):
        for axis in range(3):
            assert np.array_equal(_fill_cached(g, axis, ("k", axis), cache), fill_holes_planar(g, axis))
        g = g.copy()
        a, b = sorted(rng.integers(0, 20, 2))
        g[a:b + 1, 3:9, 2:7] = rng.random((b - a + 1, 6, 5)) < 0.5  # a local change, as after one step


# ---------------------------------------------------------------- profiles from the mesh's section

def _loop_exact(env, policy, max_steps=16):
    from cadflash.track_a.mesh_kernel import volume_iou

    prog, dec = _run(env, policy, max_steps)
    return volume_iou(prog, env.mesh), prog, dec


def test_curved_profile_on_a_second_plane_comes_from_the_section():
    """A block whose side profile (on YZ) has a curved top: the profile is taken from the mesh's
    exact section and the part is explained far better than by the voxel contour."""
    pytest.importorskip("manifold3d")
    import meshparts

    mesh = meshparts.build("saddle_block")
    iou_sec, prog, dec = _loop_exact(_mesh_env(mesh, align=False), GreedyResidualPolicy())
    iou_vox, _, _ = _loop_exact(_mesh_env(mesh, align=False), GreedyResidualPolicy(sections=False))
    assert iou_sec >= 0.995 and iou_sec > iou_vox + 0.005
    assert len(prog) <= 3
    assert any(d.chosen.meta.get("section") for d in dec)
    yz = [a for a in prog if a.params.get("plane") == "YZ"]
    assert yz and yz[0].params["profile"]["type"] == "polygon" and len(yz[0].params["profile"]["points"]) >= 8


def test_simplify_loop_gives_a_canonical_simple_polygon():
    from cadflash.track_a.fitting import simplify_loop
    from cadflash.track_a.ops import polygon_is_simple

    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    circle = np.c_[10 * np.cos(t), 10 * np.sin(t)][::-1]  # clockwise input
    pts = simplify_loop(circle, 0.05, max_points=48)
    assert pts is not None and 3 <= len(pts) <= 48 and polygon_is_simple(pts)
    a = np.asarray(pts)
    area = 0.5 * np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1])
    assert area > 0.98 * np.pi * 100  # counter-clockwise, close to the circle
    assert pts[0] == min(pts)  # starts at the smallest (u, v)
    assert simplify_loop(circle[:2], 0.05) is None


# ---------------------------------------------------------------- no extra bodies

def _judge(mesh):
    from cadflash.track_a import search_policy as sp

    return sp._Judge(mesh)


def _box(x0, y0, z0, x1, y1, z1, mode="add"):
    return Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2,
                                                          "w": x1 - x0, "h": y1 - y0},
                              "z0": float(z0), "z1": float(z1), "mode": mode})


def test_an_add_floating_apart_from_a_one_body_part_creates_a_body():
    pytest.importorskip("manifold3d")
    import meshparts

    J = _judge(meshparts.build("stepped_block"))
    lo, hi = np.asarray(J.T.bounding_box()[:3]), np.asarray(J.T.bounding_box()[3:])
    base = [_box(lo[0], lo[1], lo[2], hi[0], hi[1], lo[2] + 5.0)]
    float_add = _box(lo[0] + 5, lo[1] + 5, lo[2] + 8.0, lo[0] + 15, lo[1] + 15, lo[2] + 12.0)
    touching_add = _box(lo[0] + 5, lo[1] + 5, lo[2] + 5.0, lo[0] + 15, lo[1] + 15, lo[2] + 12.0)
    assert J.creates_body(base, float_add, 1e-3) is True
    assert J.creates_body(base, touching_add, 1e-3) is False
    # a cut that splits a slab off the part makes two bodies of one
    slab = [_box(lo[0], lo[1], lo[2], hi[0], hi[1], lo[2] + 5.0)]
    split = _box(lo[0] + 10, lo[1] - 1, lo[2] - 1, lo[0] + 12, hi[1] + 1, lo[2] + 6.0, mode="cut")
    assert J.creates_body(slab, split, 1e-3) is True


def test_a_second_body_is_fine_where_the_target_has_one():
    """Decision 0038: a file with several bodies is one target; the add that starts the second
    body is chosen, and the program has the target's two bodies, no more."""
    pytest.importorskip("manifold3d")
    import meshparts

    from cadflash.track_a.mesh_kernel import program_to_manifold

    iou, prog, dec = _loop_exact(_mesh_env(meshparts.build("two_posts"), align=False), GreedyResidualPolicy())
    assert iou >= 0.99
    assert len(program_to_manifold(prog).decompose()) == 2


# ---------------------------------------------------------------- fewer exact judgements

def test_reused_judgements_equal_fresh_ones():
    """A judgement of an action whose box no later step touched is reused (no boolean) and gives
    the same numbers as a fresh judge."""
    pytest.importorskip("manifold3d")
    import meshparts

    mesh = meshparts.build("bracket")
    J = _judge(mesh)
    lo, hi = np.asarray(J.T.bounding_box()[:3]), np.asarray(J.T.bounding_box()[3:])
    plate = _box(lo[0], lo[1], lo[2], hi[0], hi[1], lo[2] + 6.0)
    far = _box(lo[0], lo[1], lo[2] + 6.0, lo[0] + 20.0, lo[1] + 20.0, lo[2] + 20.0)
    hole = Action("hole", {"plane": "XY", "cx": float(lo[0] + 10), "cy": float(lo[1] + 10), "r": 3.0})
    rib = _box(lo[0] + 37, lo[1], lo[2] + 6.0, lo[0] + 43, hi[1], lo[2] + 36.0)
    a1 = J.detail([plate], far)
    a2 = J.detail([plate, rib], far)  # the rib is outside the box of ``far``: reused
    assert J.reused >= 1
    F = _judge(mesh)
    b2 = F.detail([plate, rib], far)
    assert a2 == pytest.approx(b2, abs=1e-9)
    assert a1[2] == pytest.approx(a2[2], abs=1e-6)  # the same material is added
    n = J.calls
    J.detail([plate, rib], hole)
    assert J.calls == n + 1  # a through hole is judged (no earlier state)


# ---------------------------------------------------------------- faces on faces

def test_program_faces_join_the_planes_a_candidate_lands_on():
    from cadflash.track_a.search_policy import _face_index, snap_action

    prog = [_box(0, 0, 0, 40, 30, 6)]
    F = _face_index(None, prog)
    assert list(F.planes[2]) == [0.0, 6.0] and list(F.planes[0]) == [0.0, 40.0]
    cand = _box(5, 5, 6.3, 15, 15, 20)
    landed = snap_action(cand, F, 0.5)
    assert landed is not None and landed.params["z0"] == 6.0
    assert snap_action(cand, F, 0.2) is None  # farther than the tolerance: stays


# ---------------------------------------------------------------- circles from the mesh's section

def test_fit_circle_recovers_a_noisy_circle():
    from cadflash.track_a.fitting import fit_circle

    rng = np.random.default_rng(2)
    t = rng.uniform(0, 2 * np.pi, 60)
    P = np.c_[4.0 + 7.5 * np.cos(t), -3.0 + 7.5 * np.sin(t)] + rng.normal(0, 0.01, (60, 2))
    cu, cv, r, rms = fit_circle(P)
    assert (cu, cv, r) == pytest.approx((4.0, -3.0, 7.5), abs=0.01) and rms < 0.02
    assert fit_circle(P[:2]) is None
    assert fit_circle(np.c_[np.arange(5.0), np.arange(5.0)]) is None  # collinear


def test_hole_circle_comes_from_the_section_where_the_hole_is():
    """A through hole fitted a little off (as from voxels) gets the centre and radius of the
    mesh's section through the layers where the target has the hole (the bracket's plate, not
    the middle of the part's height); a square opening is not a circle."""
    env = _bracket_env()
    obs = env.reset()
    pol = GreedyResidualPolicy()
    ctx = pol._context(obs)
    lo = np.asarray(ctx.J._tlo)
    off = Action("hole", {"plane": "XY", "cx": float(lo[0] + 10.4), "cy": float(lo[1] + 9.7), "r": 2.6})
    b = pol._section_circle(ctx.J, obs, off, ctx)
    assert b is not None
    assert (b.params["cx"], b.params["cy"]) == pytest.approx((lo[0] + 10.0, lo[1] + 10.0), abs=0.02)
    assert 2.9 <= b.params["r"] <= 3.0  # a 48-gon's section: between its in- and circumradius
    assert GreedyResidualPolicy(circle_sections=False)._section_circle(ctx.J, obs, off, ctx) is None
    nowhere = Action("hole", {"plane": "XY", "cx": float(lo[0] + 40.0), "cy": float(lo[1] + 25.0), "r": 2.6})
    assert pol._section_circle(ctx.J, obs, nowhere, ctx) is None  # no hole there (the rib)
    # the exact line search starts from it and stops: the result is at least as good, in fewer judgements
    ev = GainEvaluator(obs)
    ge0 = ctx.J.detail(obs.program, off)
    n0 = ctx.J.calls
    a1, ge1, _, _ = pol._exact_circle(ev, ctx.J, obs, off, ge0[0] - ge0[4], ctx)
    n1 = ctx.J.calls - n0
    assert ge1 >= ge0[0] - ge0[4] - 1e-9 and n1 <= 2


def test_simplify_loop_of_a_noisy_dense_section_is_fast_and_close():
    """A noisy mesh's section has thousands of tiny segments: the loop is decimated along its arc
    before Douglas-Peucker, and the polygon stays within the tolerance band of the circle."""
    from cadflash.track_a.fitting import simplify_loop

    rng = np.random.default_rng(4)
    t = np.linspace(0, 2 * np.pi, 6000, endpoint=False)
    r = 30.0 + rng.normal(0, 0.03, len(t))
    L = np.c_[r * np.cos(t), r * np.sin(t)]
    t0 = time.perf_counter()
    pts = simplify_loop(L, 0.004 * 60.0)
    assert time.perf_counter() - t0 < 1.0
    a = np.asarray(pts)
    assert 8 <= len(a) <= 48
    d = np.hypot(a[:, 0], a[:, 1])
    assert np.all(np.abs(d - 30.0) < 1.0)
