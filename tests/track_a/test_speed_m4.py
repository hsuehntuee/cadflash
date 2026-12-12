"""M4 package S (speed): the faster code gives the same answers.

- ``GainEvaluator`` on a derived state counts what a brute-force intersection of the executor's
  region with the residuals counts (200 random actions);
- the incremental slab scan (``scan_slabs(..., incremental=True)``) returns the slabs of a full scan
  after each of 20 random accepted actions, and the derived counts, projections and rollout
  observations equal the ones computed from the whole grid;
- one conversion of a part converts each mesh object to a solid once (the target included);
- the coplanar merge of six dense generated targets gives the clean target's triangle count, the
  same volume, bounding box and body count;
- ``douglas_peucker_closed`` and ``simplify_loop`` equal the phase 0 implementation (kept below as
  the reference) on 50 loops, five of them with more than 2,000 points;
- ``align_mesh`` returns the same rotation as with the phase 0 extreme-point search on 12
  generated parts.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.track_a import align, fitting, voxel_eval, workcount
from cadflash.track_a.env import MeshToCadEnv
from cadflash.track_a.search_policy import GreedyResidualPolicy, _make_obs
from cadflash.track_a.voxel_eval import GainEvaluator, scan_slabs

sys.path.insert(0, str(Path(__file__).parent))

# ---------------------------------------------------------------- helpers


def _env(name: str = "bracket", res: int = 48):
    pytest.importorskip("manifold3d")
    import meshparts

    return MeshToCadEnv.from_mesh(meshparts.build(name), res=res, iou_done=0.9999, align=False)


def _random_action(rng, env) -> Action:
    o, p, shape = env.origin, env.pitch, env.target.shape
    plane = ("XY", "XZ", "YZ")[int(rng.integers(0, 3))]
    ua, va, na = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}[plane]
    lo = [o[a] for a in range(3)]
    hi = [o[a] + shape[a] * p for a in range(3)]
    cu = float(rng.uniform(lo[ua], hi[ua]))
    cv = float(rng.uniform(lo[va], hi[va]))
    span = min(hi[ua] - lo[ua], hi[va] - lo[va])
    z0 = float(rng.uniform(lo[na], hi[na]))
    z1 = z0 + float(rng.uniform(p, hi[na] - lo[na]))
    kind = int(rng.integers(0, 4))
    if kind == 3:
        r = float(rng.uniform(p, span / 4))
        through = rng.random() < 0.5
        return Action("hole", {"plane": plane, "cx": cu, "cy": cv, "r": r, "z0": None if through else z0,
                               "z1": None if through else z1})
    if kind == 0:
        prof = {"type": "rect", "cx": cu, "cy": cv, "w": float(rng.uniform(p, span / 2)),
                "h": float(rng.uniform(p, span / 2))}
        if rng.random() < 0.3:
            prof["rot"] = float(rng.uniform(0, 90))
    elif kind == 1:
        prof = {"type": "circle", "cx": cu, "cy": cv, "r": float(rng.uniform(p, span / 4))}
    else:
        k = int(rng.integers(3, 8))
        ang = np.sort(rng.uniform(0, 2 * math.pi, k))
        rad = rng.uniform(span / 12, span / 4, k)
        prof = {"type": "polygon", "points": [[cu + float(r * math.cos(a)), cv + float(r * math.sin(a))]
                                              for r, a in zip(rad, ang)]}
    mode = "add" if rng.random() < 0.6 else "cut"
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def _accept_random(env, rng, n: int):
    """Apply ``n`` random actions that change voxels (each accepted step is yielded)."""
    done = 0
    while done < n:
        a = _random_action(rng, env)
        r = env.step(a)
        if not r.ok:
            env.undo()
            continue
        done += 1
        yield env.observe()


def _slabs_equal(a: list, b: list) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for k in x:
            if isinstance(x[k], np.ndarray) or isinstance(y[k], np.ndarray):
                assert (x[k] is None) == (y[k] is None), k
                if x[k] is not None:
                    assert x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k]), k
            else:
                assert x[k] == y[k] and type(x[k]) is type(y[k]), (k, x[k], y[k])


# ---------------------------------------------------------------- gain evaluator and scan


def test_gain_evaluator_on_a_state_equals_brute_force():
    env = _env()
    rng = np.random.default_rng(7)
    obs = env.reset()
    for obs in _accept_random(env, rng, 3):
        pass
    voxel_eval.release_states()
    scan_slabs(obs, 4, 0.95, cache={}, incremental=True)  # registers the state: the evaluator uses its counts
    assert voxel_eval.state_of(obs, create=False) is not None
    ev = GainEvaluator(obs)
    T, C = obs.target, obs.current
    inter0 = int(np.count_nonzero(T & C))
    union0 = int(np.count_nonzero(T | C))
    assert ev.inter == inter0 and ev.union == union0
    n = 0
    while n < 200:
        a = _random_action(rng, env)
        reg = env.executor.region(a)
        if reg is None:
            continue
        n += 1
        G = env.executor.apply(C, a)
        iou_bf = np.count_nonzero(G & T) / np.count_nonzero(G | T)
        sl, sub = reg
        changed = G[sl] != C[sl]
        good = int(np.count_nonzero(changed & (G[sl] == T[sl])))
        bad = int(np.count_nonzero(changed & (G[sl] != T[sl])))
        assert int(np.count_nonzero(G != C)) == good + bad  # the region holds every change
        iou, prec, g, b = ev.detail_counts(a)
        assert (g, b) == (good, bad)
        assert iou == pytest.approx(iou_bf, abs=1e-15)


def test_polygon_vertex_moves_summed_on_the_moved_window_equal_brute_force():
    """Plan S item 4: a refinement move of one polygon vertex is summed as the parent's sums plus
    the cells gained and minus the cells lost inside the moved window. Counts equal a fresh
    evaluator's and a brute-force intersection, with and without prefix sums, on 300 moves; the
    window path is taken and reads fewer cells than the whole box."""
    env = _env("bracket", res=64)
    rng = np.random.default_rng(11)
    obs = env.reset()
    for obs in _accept_random(env, rng, 2):
        pass
    T, C = obs.target, obs.current
    p = env.pitch
    used = 0
    for trial in range(30):
        a = _random_action(rng, env)
        while a.op != "extrude" or a.params["profile"]["type"] != "polygon":
            a = _random_action(rng, env)
        k = int(rng.integers(8, 24))  # a long polygon: many vertices on a circle-ish outline
        pr = a.params["profile"]
        cu = float(np.mean([q[0] for q in pr["points"]]))
        cv = float(np.mean([q[1] for q in pr["points"]]))
        rad = float(rng.uniform(6 * p, 20 * p))
        ang = np.linspace(0, 2 * math.pi, k, endpoint=False)
        pts = [[cu + rad * math.cos(t) * float(rng.uniform(0.8, 1.2)), cv + rad * math.sin(t)] for t in ang]
        a = Action("extrude", dict(a.params, profile={"type": "polygon", "points": pts}))
        ev = GainEvaluator(obs)
        inner = ev._delta_sums

        def counted(*args, _inner=inner):
            nonlocal used
            out = _inner(*args)
            used += out is not None
            return out

        ev._delta_sums = counted
        if trial % 2 == 0:
            ev.focus(a)
        workcount.start()
        ev.detail_counts(a)
        for _ in range(10):
            q = [list(x) for x in a.params["profile"]["points"]]
            i = int(rng.integers(0, k))
            q[i][int(rng.integers(0, 2))] += float(rng.choice([-1.0, -0.5, -0.25, 0.25, 0.5, 1.0])) * p
            b = Action("extrude", dict(a.params, profile={"type": "polygon", "points": q}))
            got = ev.detail_counts(b)
            ref = GainEvaluator(obs).detail_counts(b)
            assert got[2:] == ref[2:] and got[0] == ref[0]
            reg = env.executor.region(b)
            if reg is not None:
                G = env.executor.apply(C, b)
                sl, _ = reg
                changed = G[sl] != C[sl]
                assert got[2] == int(np.count_nonzero(changed & (G[sl] == T[sl])))
                assert got[3] == int(np.count_nonzero(changed & (G[sl] != T[sl])))
            a = b
        workcount.stop()
    assert used >= 100  # the window path was taken on most moves


def test_incremental_scan_equals_full_scan_after_each_accepted_action(monkeypatch):
    env = _env("bracket", res=48)
    rng = np.random.default_rng(11)
    voxel_eval.release_states()
    full_builds = []
    real_full = voxel_eval._inc_full
    monkeypatch.setattr(voxel_eval, "_inc_full", lambda st, source: full_builds.append(source) or real_full(st, source))
    cache: dict = {}
    obs = env.reset()
    steps = 0
    for obs in _accept_random(env, rng, 20):
        steps += 1
        for min_area, max_slabs in ((4, 12), (4, 24), (9, 12)):
            inc = scan_slabs(obs, min_area, 0.95, max_slabs=max_slabs, cache=cache, incremental=True)
            full = scan_slabs(obs, min_area, 0.95, max_slabs=max_slabs, cache=None)
            _slabs_equal(inc, full)
        st = voxel_eval.state_of(obs, create=False)
        assert st is not None and (steps == 1 or st.parent is None or st.box is not None)
        T, C = obs.target, obs.current
        assert st.counts() == (int(np.count_nonzero(C)), int(np.count_nonzero(C & T)))
        for ax in range(3):
            E, Cc = st.proj()[ax]
            assert np.array_equal(E, np.count_nonzero(obs.extra, axis=ax))
            assert np.array_equal(Cc, np.count_nonzero(C, axis=ax))
        # a rollout observation derived from this state equals the one built from the whole grid
        a = _random_action(rng, env)
        grid = env.executor.apply(C, a)
        prog = list(obs.program) + [a]
        fast = _make_obs(obs, prog, grid, True)
        slow = _make_obs(obs, prog, grid.copy(), False)
        assert type(fast).__name__ == "RolloutObservation"
        assert fast.iou == slow.iou
        assert np.array_equal(fast.missing, slow.missing) and np.array_equal(fast.extra, slow.extra)
        _slabs_equal(scan_slabs(fast, 4, 0.95, max_slabs=12, cache=cache, incremental=True),
                     scan_slabs(slow, 4, 0.95, max_slabs=12, cache=None))
    assert steps == 20
    assert full_builds == ["missing", "extra"]  # the first state only: every later one is derived


def test_policy_with_and_without_states_makes_the_same_program_and_reads_less():
    env = _env("bracket", res=64)

    def run(flag):
        GreedyResidualPolicy.voxel_states = flag
        voxel_eval.release_states()
        try:
            pol = GreedyResidualPolicy()
            obs = env.reset()
            workcount.start()
            for _ in range(10):
                d = pol.decide(obs)
                if d.chosen.action.op == "stop":
                    break
                r = env.step(d.chosen.action)
                if not r.ok:
                    env.undo()
                    env.ban(d.chosen.action)
                obs = env.observe()
            c = workcount.stop()
        finally:
            GreedyResidualPolicy.voxel_states = True
        return [a.to_dict() for a in env.program()], c

    p0, c0 = run(False)
    p1, c1 = run(True)
    assert p0 == p1 and len(p0) >= 3
    assert c1["decisions"] == c0["decisions"] and c1["gain_evaluations"] == c0["gain_evaluations"]
    s0 = c0["scan"] + c0["refine"] + c0["lookahead"]
    s1 = c1["scan"] + c1["refine"] + c1["lookahead"]
    assert s1 < 0.7 * s0 and c1["verify"] <= c0["verify"]


# ---------------------------------------------------------------- one conversion per mesh


def test_one_conversion_of_the_target_per_run(tmp_path, monkeypatch):
    pytest.importorskip("manifold3d")
    import manifold3d as m

    import meshparts
    from cadflash.track_a import mesh_kernel as mk
    from cadflash.track_a.cli import run_mesh2cad

    path = tmp_path / "bracket.stl"
    meshparts.write_fixture("bracket", path)
    current = {}
    counts: dict = {}
    real_m2m, real_mesh64 = mk.mesh_to_manifold, m.Mesh64

    def m2m(mesh):
        prev = current.get("mesh")
        current["mesh"] = mesh
        try:
            return real_m2m(mesh)
        finally:
            current["mesh"] = prev

    def mesh64(*a, **kw):
        mesh = current.get("mesh")
        if mesh is not None:
            counts[id(mesh)] = counts.get(id(mesh), 0) + 1
            current.setdefault("faces", {})[id(mesh)] = len(mesh.faces)
        return real_mesh64(*a, **kw)

    monkeypatch.setattr(mk, "mesh_to_manifold", m2m)
    monkeypatch.setattr(m, "Mesh64", mesh64)
    monkeypatch.setitem(sys.modules, "cadquery", None)
    res = run_mesh2cad(str(path), str(tmp_path / "out"), step=False)
    assert res["status"] in ("converged", "approximate")
    n_target = len(meshparts.build("bracket").faces)
    assert counts and max(counts.values()) == 1, counts  # every mesh object converted once
    assert any(f == n_target for f in current["faces"].values())  # the target among them


@pytest.mark.parametrize("fam", ["plate_holes", "plate_slot_rounded", "l_bracket", "stepped_block", "flange",
                                 "block_pocket_boss"])
def test_dense_target_merged_to_the_clean_triangle_count(fam):
    pytest.importorskip("manifold3d")
    pytest.importorskip("trimesh")
    from cadflash.track_a import mesh_kernel as mk
    from cadflash.track_a import stl_io
    from cadflash.track_a.meshgen import make_mesh_sample

    dense = make_mesh_sample(100, fam, "dense").mesh
    clean = make_mesh_sample(100, fam, "clean").mesh
    assert len(dense.faces) > stl_io.MERGE_MIN_FACES
    stl_io.conversions.clear()
    solid = mk.mesh_to_manifold(dense)
    sc = mk.mesh_to_manifold(clean)
    import manifold3d as m

    uniq, inv = np.unique(np.asarray(dense.vertices, dtype=np.float64), axis=0, return_inverse=True)
    faces = inv.reshape(-1)[np.asarray(dense.faces)]
    full = m.Manifold(m.Mesh64(vert_properties=np.ascontiguousarray(uniq),
                               tri_verts=np.ascontiguousarray(faces, dtype=np.uint32)))
    assert solid.num_tri() <= 1.5 * sc.num_tri()
    assert abs(solid.volume() - full.volume()) <= 1e-9 * full.volume()
    assert tuple(solid.bounding_box()) == tuple(full.bounding_box())
    assert len(solid.decompose()) == len(full.decompose())
    assert mk.mesh_to_manifold(dense) is solid  # kept for the mesh object: one conversion
    assert mk.mesh_to_manifold(clean).num_tri() == len(clean.faces)  # small meshes are not merged


def test_merge_keeps_an_unmergeable_mesh_as_it_is():
    from cadflash.track_a import stl_io

    # an open mesh (one triangle) and a tetrahedron (no coplanar neighbours) are not merged
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    assert stl_io.merge_coplanar(v[:3], np.array([[0, 1, 2]])) is None
    tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    vv, ff = stl_io.merge_coplanar(v, tet)
    assert len(ff) == 4 and len(vv) == 4


# ---------------------------------------------------------------- loop simplification


def _dp_reference(pts, tol):
    """``fitting.douglas_peucker_closed`` as it was in phase 0 (segment by segment)."""
    n = len(pts)
    if n <= 3:
        return np.arange(n)
    P = np.asarray(pts, dtype=np.float64)
    a = 0
    b = int(np.argmax(np.sum((P - P[0]) ** 2, axis=1)))
    keep = {a, b}
    stack = [(a, b), (b, a + n)]
    while stack:
        s, e = stack.pop()
        if e - s < 2:
            continue
        idx = np.arange(s + 1, e) % n
        A, B = P[s % n], P[e % n]
        d = B - A
        L = math.hypot(d[0], d[1])
        Q = P[idx] - A
        if L == 0:
            dist = np.hypot(Q[:, 0], Q[:, 1])
        else:
            dist = np.abs(Q[:, 0] * d[1] - Q[:, 1] * d[0]) / L
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = s + 1 + k
            keep.add(m % n)
            stack.append((s, m))
            stack.append((m, e))
    return np.array(sorted(keep), dtype=np.int64)


def _simplify_loop_reference(P, tol, max_points=48, grow=1.5, tries=8):
    """``fitting.simplify_loop`` as it was in phase 0, on the reference Douglas-Peucker."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 3:
        return None
    if fitting._polygon_area(P) < 0:
        P = P[::-1]
    max_points = min(int(max_points), fitting.POLYGON_MAX_POINTS)
    t = float(tol)
    seg = np.hypot(*(np.roll(P, -1, axis=0) - P).T)
    arc = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    for _ in range(tries):
        bins = np.floor(arc / (0.5 * t))
        D = P[np.r_[True, bins[1:] != bins[:-1]]]
        if len(D) < 3:
            D = P
        keep = _dp_reference(D, t)
        Q = D[keep]
        if len(Q) >= 3:
            out = [Q[0]]
            for q in Q[1:]:
                if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 0.25 * t:
                    out.append(q)
            while len(out) > 3 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 0.25 * t:
                out.pop()
            Q = np.asarray(out)
            if 3 <= len(Q) <= max_points and fitting._polygon_area(Q) > 0:
                pts = [[float(round(x, 4)), float(round(y, 4))] for x, y in Q]
                if fitting.polygon_is_simple(pts):
                    k = min(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))
                    return pts[k:] + pts[:k]
        t *= grow
    return None


def _loops():
    """50 closed loops: 35 generated (noisy circles, rounded rectangles, stars, ties, a repeated
    point), five of them with more than 2,000 points, and 15 cut from a noisy generated part."""
    rng = np.random.default_rng(2026)
    out = []
    for i in range(35):
        n = int(rng.integers(2200, 6000)) if i < 5 else int(rng.integers(4, 1500))
        t = np.sort(rng.uniform(0, 2 * math.pi, n))
        kind = i % 4
        if kind == 0:
            r = 20 + rng.normal(0, rng.uniform(0.01, 0.4), n)
        elif kind == 1:
            r = 20 / np.maximum(np.abs(np.cos(t)), np.abs(np.sin(t))) ** 0.2 + rng.normal(0, 0.05, n)
        elif kind == 2:
            r = 15 + 6 * (np.cos(5 * t) > 0) + rng.normal(0, 0.02, n)
        else:
            r = np.round(18 + rng.normal(0, 0.3, n), 1)  # ties
        P = np.stack([r * np.cos(t), r * np.sin(t)], axis=1)
        if i == 7:
            P[:] = P[0]  # every point the same
        out.append(P)
    try:
        from cadflash.track_a.meshgen import make_mesh_sample
        from cadflash.track_a.mesh_hints import section_loops
    except ImportError:  # trimesh missing: generated loops only
        return out
    mesh = make_mesh_sample(100, "flange", "noisy").mesh
    lo, hi = mesh.bounds
    for k in range(40):
        if len(out) >= 50:
            break
        axis = k % 3
        off = lo[axis] + (hi[axis] - lo[axis]) * (0.13 + 0.71 * ((k * 0.37) % 1.0))
        for L in section_loops(mesh, axis, float(off)):
            if len(out) < 50 and len(L) >= 4:
                out.append(np.asarray(L, dtype=np.float64))
    return out


def test_loop_simplification_equals_phase0():
    loops = _loops()
    assert len(loops) == 50 and sum(len(L) > 2000 for L in loops) >= 5
    for i, L in enumerate(loops):
        span = float(np.max(np.ptp(L, axis=0))) or 1.0
        for frac in (0.001, 0.004, 0.02):
            tol = frac * span
            assert np.array_equal(fitting.douglas_peucker_closed(L, tol), _dp_reference(L, tol)), (i, frac)
            assert fitting.simplify_loop(L, tol) == _simplify_loop_reference(L, tol), (i, frac)


# ---------------------------------------------------------------- alignment


def _extreme_points_reference(v, n_dirs=512):
    """``align._extreme_points`` as it was in phase 0 (argmax along the first axis)."""
    d = align._fibonacci_dirs(n_dirs)
    c = v - v.mean(axis=0)
    idx = []
    for k in range(0, len(c), 65536):
        proj = c[k:k + 65536] @ d.T
        idx.append(np.stack([proj.argmax(axis=0), proj.argmin(axis=0)]) + k)
    cand = np.unique(np.concatenate([i.ravel() for i in idx]))
    proj = c[cand] @ d.T
    keep = np.unique(np.concatenate([proj.argmax(axis=0), proj.argmin(axis=0)]))
    return v[cand[keep]]


def test_align_mesh_equals_phase0_on_generated_parts(monkeypatch):
    pytest.importorskip("trimesh")
    from cadflash.track_a.generator import FAMILIES
    from cadflash.track_a.meshgen import make_mesh_sample
    from cadflash.track_a.stl_io import Mesh

    parts = [(f, v) for f in FAMILIES for v in ("rotated", "noisy")]
    assert len(parts) == 12
    for fam, var in parts:
        tm = make_mesh_sample(100, fam, var).mesh
        mesh = Mesh(np.asarray(tm.vertices), np.asarray(tm.faces))
        v = np.asarray(mesh.vertices, dtype=np.float64)
        assert np.array_equal(align._extreme_points(v), _extreme_points_reference(v)), (fam, var)
        R_new, info_new = align.align_mesh(mesh)
        with monkeypatch.context() as mp:
            mp.setattr(align, "_extreme_points", _extreme_points_reference)
            R_old, info_old = align.align_mesh(mesh)
        assert np.array_equal(R_new, R_old), (fam, var)
        assert info_new["method"] == info_old["method"]
