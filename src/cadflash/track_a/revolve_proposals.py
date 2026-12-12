"""Revolve proposals for the Track A search (M4, contract K25).

``candidates(obs, ctx, judge) -> list[Candidate]`` proposes ``revolve`` actions (contract K22)
where the target mesh has cone faces, each judged exactly before it is offered. The policy wires
it at one place after its exact choice (:func:`offer`, switched by the policy's class attribute
``revolve``); with the switch off, or on a mesh without cone faces, nothing here runs and the
policy decides as it does without this module.

**Cones** (:func:`find_cones`). Faces whose normal is neither along nor across a principal axis
(``CONE_MIN_SLOPE < |n . axis| < CONE_MAX_SLOPE``), connected across shared edges, form bands.
A band is a cone about that axis when the lines through its face centroids along their in-plane
normals meet in one point (weighted least squares, RMS miss under ``CONE_RMS_FRAC`` of the band's
radius) and those normals turn by at least ``CONE_MIN_SPAN_DEG`` about it. A slanted flat face
(a ramp) has one in-plane normal direction and is not a cone. Bands of one axis line are merged.
Coaxial hint cylinders of changing radius alone do not open the gate: a profile with only
axis-parallel edges is a stack of cylinders, which holes and round extrusions already express
(and the clean-up rewrites a rectangular revolve as one of them).

**Profiles.** For each cone the target solid and the current program's solid are cut by the two
planes through the axis at 0 and 90 degrees (``Manifold.slice`` of the rotated solid), giving
four half-sections in the (r, h) half-plane inside a window ``0 <= r <= r_cone + margin`` over the
part's extent along the axis. What the four agree on is rotationally consistent:

- cut: the free space of the target (empty at all four angles) where the current solid has
  material at some angle, swept by ``g`` along the axis both ways and toward the axis and kept
  inside that free space (so the tool's faces do not lie on the faces it meets, and its slanted
  edges are the target's own);
- add: material of the target at all four angles that the current solid lacks at some angle,
  swept the same way and kept inside the target's material (so it overlaps the material it stands
  on instead of touching it).

Each connected piece that meets the cone band's (r, h) box becomes a polyline (simplified until
it has at most ``REVOLVE_MAX_POINTS`` points), its radii and heights landed on hint cylinders and
planes within the reference length, its axis on a coaxial hint cylinder's centre. A candidate
must change voxels without lowering the voxel IoU (the loop's own check) and is judged by its
exact IoU gain (``judge.iou``).

:func:`offer` takes the best candidate when its exact gain is above the policy's threshold and
above the exact choice's gain by more than ``policy.tie_tol``.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.dsl import Action
from ..core.policy import Candidate
from . import workcount as _wc
from .ops import PLANE_AXES, REGISTRY, REVOLVE_MAX_POINTS, REVOLVE_PLANE

__all__ = ["find_cones", "candidates", "offer", "section_profiles", "CONE_MIN_SLOPE", "CONE_MAX_SLOPE",
           "CONE_MIN_SPAN_DEG", "CONE_RMS_FRAC", "MAX_CONES", "MAX_CANDIDATES"]

AXES = "XYZ"
CONE_MIN_SLOPE = 0.08  # |n . axis| of a cone face: above this (not a wall parallel to the axis) ...
CONE_MAX_SLOPE = 0.996  # ... and below this (not a face across the axis)
CONE_MIN_SPAN_DEG = 100.0  # the in-plane normals of a cone band turn at least this much
CONE_RMS_FRAC = 0.03  # RMS miss of the normal lines, as a fraction of the band's mean radius
CONE_MIN_AREA_FRAC = 2e-4  # bands below this fraction of the surface area are ignored
MAX_CONES = 4
MAX_CANDIDATES = 6
_CONES: dict = {}
_SOLIDS: dict = {}


# ---------------------------------------------------------------- cones on the mesh

def _edge_pairs(F: np.ndarray, nv: int) -> np.ndarray:
    """(k, 2) pairs of faces that share an edge (manifold edges: exactly two faces)."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e.sort(axis=1)
    key = e[:, 0].astype(np.int64) * np.int64(nv) + e[:, 1]
    fid = np.tile(np.arange(len(F)), 3)
    order = np.argsort(key, kind="stable")
    ks, fs = key[order], fid[order]
    same = ks[1:] == ks[:-1]
    return np.stack([fs[:-1][same], fs[1:][same]], axis=1)


def find_cones(mesh) -> list[dict]:
    """Cone bands of a triangle mesh: ``[{"axis": 0|1|2, "cu", "cv", "r0", "r1", "h0", "h1",
    "area"}]`` with ``(cu, cv)`` in the ``PLANE_AXES`` order of the plane normal to the axis,
    ``r0..r1`` the band's distances from the axis and ``h0..h1`` its extent along it. Cached per
    mesh object."""
    hit = _CONES.get(id(mesh))
    if hit is not None and hit[0] is mesh:
        return hit[1]
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    out: list[dict] = []
    if len(F):
        T = V[F]
        N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        A2 = np.linalg.norm(N, axis=1)
        ok = A2 > 0
        N = np.where(ok[:, None], N / np.maximum(A2, 1e-300)[:, None], 0.0)
        area = 0.5 * A2
        total = float(area.sum())
        C = T.mean(axis=1)
        pairs = _edge_pairs(F, len(V))  # not counted as voxel work: a part without cones keeps its counts
        from .labels import graph_components

        for ax in range(3):
            ua, va, _ = PLANE_AXES[("YZ", "XZ", "XY")[ax]]
            s = np.abs(N[:, ax])
            cand = ok & (s > CONE_MIN_SLOPE) & (s < CONE_MAX_SLOPE)
            if not cand.any():
                continue
            idx = np.flatnonzero(cand)
            pos = -np.ones(len(F), dtype=np.int64)
            pos[idx] = np.arange(len(idx))
            pp = pairs[cand[pairs[:, 0]] & cand[pairs[:, 1]]]
            n, lab = graph_components(len(idx), pos[pp[:, 0]], pos[pp[:, 1]])
            for k in range(n):
                sel = idx[lab == k]
                w = area[sel]
                if w.sum() < CONE_MIN_AREA_FRAC * total or len(sel) < 6:
                    continue
                band = _fit_band(ax, ua, va, sel, w, N, C, V, F)
                if band is not None:
                    out.append(band)
    out = _merge_bands(out)
    out.sort(key=lambda b: -b["area"])
    if len(_CONES) > 16:
        _CONES.clear()
    _CONES[id(mesh)] = (mesh, out)
    return out


def _fit_band(ax, ua, va, sel, w, N, C, V, F):
    m = N[sel][:, [ua, va]]
    ml = np.linalg.norm(m, axis=1)
    m = m / np.maximum(ml, 1e-300)[:, None]
    c = C[sel][:, [ua, va]]
    # least squares point closest to every line c_i + t m_i: sum w (I - m m^T) p = sum w (I - m m^T) c
    P = np.eye(2)[None, :, :] - m[:, :, None] * m[:, None, :]
    A = np.einsum("i,ijk->jk", w, P)
    b = np.einsum("i,ijk,ik->j", w, P, c)
    ev = np.linalg.eigvalsh(A)
    if ev[0] <= 0.05 * ev[1]:  # one normal direction: a slanted flat face, not a cone
        return None
    p = np.linalg.solve(A, b)
    d = c - p
    miss = np.abs(d[:, 0] * m[:, 1] - d[:, 1] * m[:, 0])
    rad = np.linalg.norm(d, axis=1)
    rmean = float(np.average(rad, weights=w))
    if rmean <= 0 or float(np.sqrt(np.average(miss ** 2, weights=w))) > CONE_RMS_FRAC * max(rmean, 1e-9):
        return None
    ang = np.sort(np.mod(np.arctan2(m[:, 1], m[:, 0]), 2 * math.pi))
    gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * math.pi]))
    if 360.0 - math.degrees(float(gaps.max())) < CONE_MIN_SPAN_DEG:
        return None
    vid = np.unique(F[sel])
    pv = V[vid]
    rv = np.hypot(pv[:, ua] - p[0], pv[:, va] - p[1])
    return {"axis": int(ax), "cu": float(p[0]), "cv": float(p[1]), "r0": float(rv.min()), "r1": float(rv.max()),
            "h0": float(pv[:, ax].min()), "h1": float(pv[:, ax].max()), "area": float(w.sum())}


def _merge_bands(bands: list[dict]) -> list[dict]:
    out: list[dict] = []
    for b in sorted(bands, key=lambda x: -x["area"]):
        for o in out:
            tol = 0.02 * max(o["r1"], b["r1"], 1e-9) + 1e-6
            if o["axis"] == b["axis"] and math.hypot(o["cu"] - b["cu"], o["cv"] - b["cv"]) <= tol:
                o["r0"], o["r1"] = min(o["r0"], b["r0"]), max(o["r1"], b["r1"])
                o["h0"], o["h1"] = min(o["h0"], b["h0"]), max(o["h1"], b["h1"])
                o["area"] += b["area"]
                break
        else:
            out.append(dict(b))
    return out


# ---------------------------------------------------------------- sections through the axis

def _half_sections(solid, ax: int, cu: float, cv: float, rw: float, h0: float, h1: float):
    """The four half-sections (angles 0, 90, 180, 270 degrees) of ``solid`` in the (r, h)
    half-plane, each clipped to the window ``[0, rw] x [h0, h1]``."""
    import manifold3d as m3

    ua, va, _ = PLANE_AXES[("YZ", "XZ", "XY")[ax]]
    e = np.zeros(3)
    e[ax] = 1.0
    c = np.zeros(3)
    c[ua], c[va] = cu, cv
    win = m3.CrossSection.square((rw, h1 - h0)).translate((0.0, h0))
    neg = m3.CrossSection.square((rw, h1 - h0)).translate((-rw, h0))
    out = []
    for th in (0.0, 0.5 * math.pi):
        d = np.zeros(3)
        d[ua], d[va] = math.cos(th), math.sin(th)
        wv = np.cross(d, e)
        M = np.stack([d, e, wv])
        t = -M @ c
        t[1] = 0.0
        cs = solid.transform(np.hstack([M, t[:, None]])).slice(0.0)
        out.append(cs ^ win)
        out.append((cs ^ neg).mirror((1.0, 0.0)))
    return out


def _all(cs_list):
    acc = cs_list[0]
    for x in cs_list[1:]:
        acc = acc ^ x
    return acc


def _any(cs_list):
    acc = cs_list[0]
    for x in cs_list[1:]:
        acc = acc + x
    return acc


def _outline(cs, max_pts: int, span: float, max_loss: float = 0.01):
    """The outer contour of a one-piece cross-section with at most ``max_pts`` points, or None
    when it has a hole or cannot be simplified to that many points while keeping the symmetric
    difference with the piece under ``max_loss`` of its area."""
    import manifold3d as m3

    polys = [np.asarray(p, dtype=np.float64) for p in cs.to_polygons()]
    if len(polys) != 1:
        return None
    area = cs.area()
    eps = 1e-6 * span
    while eps <= 0.05 * span:
        s = cs.simplify(eps)
        pp = [np.asarray(p, dtype=np.float64) for p in s.to_polygons()]
        if len(pp) == 1 and 3 <= len(pp[0]) <= max_pts:
            q = m3.CrossSection([pp[0]], m3.FillRule.EvenOdd)
            if ((q - cs).area() + (cs - q).area()) <= max_loss * area:
                return pp[0]
            return None
        eps *= 1.5
    return None


def _sweep(cs, r0: float, r1: float, h0: float, h1: float):
    """Minkowski sum of a cross-section with the rectangle ``[r0, r1] x [h0, h1]``: the piece
    itself and every edge swept over the rectangle (each a convex hull)."""
    import manifold3d as m3

    corners = np.array([[r0, h0], [r1, h0], [r1, h1], [r0, h1]])
    parts = [cs.translate((float(x), float(y))) for x, y in corners]
    for poly in cs.to_polygons():
        p = np.asarray(poly, dtype=np.float64)
        q = np.roll(p, -1, axis=0)
        for a, b in zip(p, q):
            pts = np.concatenate([a + corners, b + corners])
            parts.append(m3.CrossSection.hull_points(pts))
    return m3.CrossSection.batch_boolean(parts, m3.OpType.Add)


def _drop_collinear(prof: list) -> list:
    """The polyline without points that lie on the line through their neighbours (snapping can
    put three points on one hint plane)."""
    out = list(prof)
    changed = True
    while changed and len(out) > 3:
        changed = False
        for i in range(len(out)):
            (ax, ay), (bx, by), (cx, cy) = out[i - 1], out[i], out[(i + 1) % len(out)]
            if abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) <= 1e-12 * max(1.0, abs(cx - ax) + abs(cy - ay)) ** 2:
                del out[i]
                changed = True
                break
    return out


def _snap(x: float, cands, tol: float) -> float:
    best, bd = x, tol
    for c in cands:
        dd = abs(x - c)
        if dd <= bd:
            best, bd = c, dd
    return best


def section_profiles(target, current, cone: dict, mode: str, lo, hi, margin: float, grow: float) -> list:
    """Profiles ``[[r, h], ...]`` (unrounded) for one cone and mode from the half-sections of the
    target and current solids (see the module docstring)."""
    ax = cone["axis"]
    rw = cone["r1"] + margin
    h0, h1 = float(lo[ax]) - margin, float(hi[ax]) + margin
    T4 = _half_sections(target, ax, cone["cu"], cone["cv"], rw, h0, h1)
    if current is not None and not current.is_empty():
        C4 = _half_sections(current, ax, cone["cu"], cone["cv"], rw, h0, h1)
    else:
        C4 = None
    import manifold3d as m3

    win = m3.CrossSection.square((rw, h1 - h0)).translate((0.0, h0))
    if mode == "cut":
        if C4 is None:
            return []
        free = win - _any(T4)
        eff = free ^ _any(C4)
        region = free ^ _sweep(eff, -grow, 0.0, -grow, grow)
    else:
        tall = _all(T4)
        eff = tall - _all(C4) if C4 is not None else tall
        region = tall ^ _sweep(eff, -grow, 0.0, -grow, grow)
    if region.is_empty():
        return []
    fb = m3.CrossSection.square((cone["r1"] - cone["r0"] + 2 * grow, cone["h1"] - cone["h0"] + 2 * grow)).translate(
        (cone["r0"] - grow, cone["h0"] - grow))
    span = max(rw, h1 - h0)
    out = []
    pieces = sorted(region.decompose(), key=lambda p: -p.area())
    for piece in pieces[:3]:
        if piece.area() <= 1e-6 * span * span or (piece ^ fb).area() <= 0.02 * fb.area():
            continue
        if (piece ^ eff).area() <= 1e-6 * span * span:
            continue
        pts = _outline(piece, REVOLVE_MAX_POINTS, span)
        if pts is not None:
            out.append(pts)
    return out


# ---------------------------------------------------------------- candidates

def _target_solid(mesh, judge):
    T = getattr(judge, "T", None)
    if T is not None and hasattr(T, "slice"):
        return T
    hit = _SOLIDS.get(id(mesh))
    if hit is not None and hit[0] is mesh:
        return hit[1]
    from .mesh_kernel import mesh_to_manifold

    T = mesh_to_manifold(mesh)
    if len(_SOLIDS) > 4:
        _SOLIDS.clear()
    _SOLIDS[id(mesh)] = (mesh, T)
    return T


def _hint_values(obs, ax: int, cu: float, cv: float, tol: float):
    """(radii of hint cylinders coaxial with the axis, hint plane offsets along it, centre)."""
    hints = (getattr(obs, "extra_info", None) or {}).get("mesh_hints") or {}
    radii, centre, best = [], None, tol
    for c in hints.get("cylinders") or []:
        if not isinstance(c, dict) or int(c.get("axis", -1)) != ax:
            continue
        d = math.hypot(float(c["cu"]) - cu, float(c["cv"]) - cv)
        if d <= tol:
            radii.append(float(c["r"]))
            if d < best:
                centre, best = (float(c["cu"]), float(c["cv"])), d
    planes = hints.get("planes") or {}
    pl = planes.get(ax, planes.get(str(ax))) or []
    return radii, [float(x) for x in pl], centre


def _voxel_change(obs, a: Action):
    """(voxel IoU after the action, voxels changed), from the executor's region of the action."""
    ex = getattr(obs, "executor", None)
    if ex is None:
        return None, 0
    reg = ex.region(a)
    if reg is None:
        return obs.iou, 0
    sl, sub = reg
    cur, tgt = obs.current[sl], obs.target[sl]
    new = (cur | sub) if a.params["mode"] == "add" else (cur & ~sub)
    _wc.add(3 * sub.size)
    changed = int(np.count_nonzero(new != cur))
    st = getattr(obs, "_revolve_counts", None)
    if st is None:
        inter = int(np.count_nonzero(obs.current & obs.target))
        st = (inter, int(np.count_nonzero(obs.current)), int(np.count_nonzero(obs.target)))
        try:
            obs._revolve_counts = st
        except AttributeError:
            pass
    inter, vol, nt = st
    di = int(np.count_nonzero(new & tgt)) - int(np.count_nonzero(cur & tgt))
    dv = int(np.count_nonzero(new)) - int(np.count_nonzero(cur))
    u = vol + dv + nt - inter - di
    return ((inter + di) / u if u else 1.0), changed


def candidates(obs, ctx, judge) -> list:
    """Exactly judged revolve candidates for one decision, best first (contract K25)."""
    mesh = getattr(ctx, "mesh", None)
    if mesh is None or judge is None:
        return []
    cones = find_cones(mesh)
    if not cones:
        return []
    from .mesh_kernel import program_to_manifold

    program = list(obs.program)
    target = _target_solid(mesh, judge)
    if target is None:
        return []
    seg = int(getattr(judge, "segments", 64) or 64)
    current = program_to_manifold(program, seg) if program else None
    V = np.asarray(mesh.vertices, dtype=np.float64)
    lo, hi = V.min(axis=0), V.max(axis=0)
    ref = float(getattr(ctx, "ref", 1.0) or 1.0)
    mf = float(getattr(ctx, "mf", 0.0) or 0.0)
    margin = max(2.0 * ref, mf)
    grow = max(0.5 * ref, 0.5 * mf)
    base = judge.iou(program) if program else 0.0
    banned = getattr(obs, "banned", set()) or set()
    seen, out = set(), []
    for cone in cones[:MAX_CONES]:
        ax = cone["axis"]
        radii, planes, centre = _hint_values(obs, ax, cone["cu"], cone["cv"], max(ref, 0.02 * cone["r1"]))
        cu, cv = centre if centre is not None else (cone["cu"], cone["cv"])
        cone = dict(cone, cu=cu, cv=cv)
        for mode in ("cut", "add"):
            for pts in section_profiles(target, current, cone, mode, lo, hi, margin, grow):
                prof = []
                for r, h in pts:
                    r = 0.0 if r < 0.2 * ref else _snap(float(r), radii, 0.2 * ref)
                    prof.append([round(r, 4) + 0.0, round(_snap(float(h), planes, 0.2 * ref), 4) + 0.0])
                prof = _drop_collinear(prof)
                if len(prof) < 3 or any(prof[i] == prof[i - 1] for i in range(len(prof))):
                    continue
                a = Action("revolve", {"axis": AXES[ax], "cx": round(cu, 4), "cy": round(cv, 4), "profile": prof,
                                       "mode": mode})
                k = a.key()
                if k in seen or k in banned:
                    continue
                seen.add(k)
                try:
                    REGISTRY.validate(a)
                except ValueError:
                    continue
                viou, changed = _voxel_change(obs, a)
                if viou is None or changed == 0 or viou < obs.iou - 0.5e-4:
                    continue
                _wc.tick("exact_judgements")
                g = judge.iou(program + [a]) - base
                if g <= 0:
                    continue
                out.append(Candidate(a, float(g), 0.0, {
                    "variant": f"revolve-{mode}", "revolve": True, "exact_gain": float(g),
                    "verified_gain": float(viou - obs.iou), "changed": changed, "clean": True, "net_precision": 1.0,
                    "cone": {k2: round(float(v), 4) for k2, v in cone.items() if k2 != "axis"}}))
                if len(out) >= MAX_CANDIDATES:
                    break
    out.sort(key=lambda c: -c.score)
    return out


def offer(policy, obs, ctx, best, verified):
    """Contract K25 at the policy's one place after its exact choice: the best revolve candidate
    replaces ``best`` when its exact gain is above the threshold and above ``best``'s exact gain by
    more than the policy's ``tie_tol``. Returns ``(best, verified)``."""
    if not getattr(policy, "revolve", False) or getattr(ctx, "J", None) is None:
        return best, verified
    cands = candidates(obs, ctx, ctx.J)
    if not cands:
        return best, verified
    top = cands[0]
    bar = float(ctx.thr)
    if best is not None:
        bar = max(bar, float(best.score) + float(getattr(policy, "tie_tol", 0.0)))
    if top.score > bar:
        return top, [top] + list(verified)
    return best, verified


# ---------------------------------------------------------------- clean-up rule (plan V item 4)

def _rect_of(profile, eps: float = 1e-9):
    """``(r1, h0, h1)`` when the profile is a rectangle with one side on the axis
    (``0 <= r <= r1``, ``h0 <= h <= h1``), else None. Collinear points are ignored."""
    pts = [(float(r), float(h)) for r, h in profile]
    keep = []
    n = len(pts)
    for i in range(n):
        (ax, ay), (bx, by), (cx, cy) = pts[i - 1], pts[i], pts[(i + 1) % n]
        if abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) > eps:
            keep.append((bx, by))
    if len(keep) != 4:
        return None
    rs = sorted({r for r, _ in keep})
    hs = sorted({h for _, h in keep})
    if len(rs) != 2 or len(hs) != 2 or rs[0] != 0.0 or not rs[1] > 0 or not hs[1] > hs[0]:
        return None
    if set(keep) != {(rs[0], hs[0]), (rs[1], hs[0]), (rs[1], hs[1]), (rs[0], hs[1])}:
        return None
    return rs[1], hs[0], hs[1]


def rect_revolve_rewrite(program, rel_tol: float = 1e-6):
    """The clean-up rule for revolves: a revolve whose profile is a rectangle touching the axis is
    rewritten as a round extrusion (add) or a hole (cut; through all when it spans the material
    added before it along the axis, else blind from h0 to h1). The two programs have the same
    length, so the one of the older kinds wins. The rewritten program is kept only when the
    kernel gives it the same volume to ``rel_tol``. Returns ``(program, notes)`` with one note per
    rewritten step (a ``changes`` entry of the clean-up log)."""
    from .mesh_kernel import _grow_extent, program_to_manifold

    prog = [a if isinstance(a, Action) else Action.from_dict(a) for a in program]
    if not any(a.op == "revolve" for a in prog):
        return prog, []
    out, notes, extent = [], [], None
    for i, a in enumerate(prog):
        b = a
        if a.op == "revolve":
            rect = _rect_of(a.params["profile"])
            if rect is not None:
                r1, h0, h1 = rect
                p = a.params
                plane = REVOLVE_PLANE[p["axis"]]
                na = PLANE_AXES[plane][2]
                if p["mode"] == "add":
                    b = Action("extrude", {"plane": plane, "profile": {"type": "circle", "cx": p["cx"], "cy": p["cy"],
                                                                     "r": r1}, "z0": h0, "z1": h1, "mode": "add"})
                elif extent is not None and h0 <= extent[0][na] and h1 >= extent[1][na]:
                    b = Action("hole", {"plane": plane, "cx": p["cx"], "cy": p["cy"], "r": r1})
                else:
                    b = Action("hole", {"plane": plane, "cx": p["cx"], "cy": p["cy"], "r": r1, "z0": h0, "z1": h1})
                try:
                    REGISTRY.validate(b)
                except ValueError:
                    b = a
        if b is not a:
            notes.append({"stage": "revolve", "ops": [i], "iou_before": None, "iou_after": None,
                          "note": f"rectangular revolve at step {i} written as a {b.op}"})
        out.append(b)
        if a.op in ("extrude", "revolve") and a.params["mode"] == "add":
            extent = _grow_extent(extent, a)
    if not notes:
        return prog, []
    v0 = float(program_to_manifold(prog).volume())
    v1 = float(program_to_manifold(out).volume())
    if abs(v1 - v0) > rel_tol * max(abs(v0), 1e-12):
        return prog, []
    return out, notes
