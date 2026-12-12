"""Cleanliness report of a Track A program (decision 0025, contract K1).

``cleanliness_report(program, target_mesh=None)`` counts the defects a CAD user sees in a
rebuilt feature list. Every rule needs no ground truth, so the report works on real meshes:

=================  ==========================================================================
``redundant_ops``  steps whose removal changes the exact volume IoU against the target by less
                   than 1e-4 or improves it. Without a target the program's own solid is the
                   reference: a step whose removal leaves the solid unchanged (IoU > 1 - 1e-4).
``tiny_ops``       steps (not already redundant) whose own effect, the volume of the symmetric
                   difference between the solid with and without the step, is below 0.02% of
                   the part volume (the target's when given, else the result's).
``sliver_ops``     steps with a dimension below ``min_feature``: extrude depth, rect side,
                   circle or hole diameter, polygon minimum width, hole depth, fillet or corner
                   radius.
``near_coincident`` pairs ``[i, j]`` of steps owning parallel planar faces that both appear on
                   the result's surface, overlap in projection (within ``min_feature``) and are
                   offset by more than 1e-6 mm and less than ``min_feature``.
``bodies_extra``   connected bodies of the result minus those of the target (decision 0038: the
                   whole file is the target; counted on ``target_mesh`` when it is a valid
                   manifold, else ``input_bodies``, else 1).
=================  ==========================================================================

Reported but not part of the tier: ``sliver_faces`` (triangles of the result mesh with aspect
ratio above 1,000 that are not on a cylinder), ``n_ops``, ``n_params`` and ``n_shared`` (from
:func:`cadflash.track_a.params.build_param_table` when available, else distinct numeric values),
``untidy_values`` (numbers that are not a multiple of 0.01 mm), ``min_feature_mm`` (smallest
dimension of any step) and ``min_feature_used`` (the threshold).

``clean`` is ``dirt == 0`` with ``dirt`` the sum of the first five counts. A step is listed in at
most one of ``redundant_ops`` and ``tiny_ops`` (redundant wins), so one duplicated hole is one
defect, not two.

Revolves (M4, contract K22) are judged like the other steps, with exact 3D booleans of their
solid (they are not prisms); their sliver dimension is the profile's minimum width, and their
annular caps are planar faces.

Step indices are positions in the program as given (``stop`` steps keep their index and are
never reported). Needs manifold3d; without it :func:`cleanliness_report` raises ImportError.

Cost (M3): the report imports neither trimesh nor scipy (each costs seconds on a cold, loaded
machine, which was most of the 14.6 s seen inside one run); hulls, face pairs and polygon widths
are numpy. ``deadline`` (an absolute ``time.perf_counter()`` value) bounds it: steps not judged
by then are not counted, later stages are skipped, and the report says ``truncated: true``.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..core.dsl import Action

__all__ = [
    "default_min_feature",
    "cleanliness_report",
    "format_cleanliness",
    "op_dimensions",
    "polygon_min_width",
    "REDUNDANT_IOU",
    "TINY_FRAC",
    "SLIVER_ASPECT",
    "COINCIDENT_EPS",
]

REDUNDANT_IOU = 1e-4  # an IoU change smaller than this does not justify an operation
TINY_FRAC = 2e-4  # 0.02% of the part volume
MESH_SEGMENTS = 32  # circle segments of the solid built for faces and bodies (no result_mesh)
SLIVER_ASPECT = 1000.0  # triangle aspect ratio (longest edge / smallest height)
COINCIDENT_EPS = 1e-6  # mm: faces closer than this are the same face
MIN_FEATURE_FLOOR = 0.4  # mm
MIN_FEATURE_FRAC = 0.004  # of the bounding-box diagonal

_GEOM_OPS = ("extrude", "hole", "fillet", "revolve")


# ---------------------------------------------------------------- small helpers

def default_min_feature(bounds) -> float:
    """``max(0.4, 0.004 * diagonal)`` for ``bounds = [[x0, y0, z0], [x1, y1, z1]]`` (mm)."""
    b = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
    diag = float(np.linalg.norm(b[1] - b[0]))
    if not math.isfinite(diag):
        diag = 0.0
    return max(MIN_FEATURE_FLOOR, MIN_FEATURE_FRAC * diag)


def _actions(program) -> list[Action]:
    return [a if isinstance(a, Action) else Action.from_dict(a) for a in program]


def _hull(p: np.ndarray) -> np.ndarray:
    """Convex hull vertices of 2D points, counter-clockwise, collinear points left out (Andrew's
    monotone chain; numpy and Python only, so the report never imports scipy)."""
    pts = sorted(set(map(tuple, np.asarray(p, dtype=np.float64).tolist())))
    if len(pts) < 3:
        return np.asarray(pts, dtype=np.float64).reshape(-1, 2)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    upper: list = []
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64).reshape(-1, 2)


def polygon_min_width(points) -> float:
    """Smallest width of a polygon profile: the smaller of its convex width (rotating calipers
    over the hull edges) and the smallest gap between two antiparallel edges whose projections
    overlap (the thickness of a thin arm of a concave profile). A degenerate (collinear) polygon
    has width 0."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    hull = _hull(p)
    if len(hull) < 3:  # collinear
        return 0.0
    # convex width over the hull edges
    d = np.roll(hull, -1, axis=0) - hull
    L = np.array([math.hypot(x, y) for x, y in d.tolist()])  # math.hypot, as a loop would
    ok = L > 0
    best = math.inf
    if ok.any():
        n = np.stack([-d[ok, 1], d[ok, 0]], axis=1) / L[ok, None]
        rel = hull[None, :, :] - hull[ok][:, None, :]  # (edges, vertices, 2)
        w = np.abs(rel[..., 0] * n[:, None, 0] + rel[..., 1] * n[:, None, 1])
        best = float(np.min(np.max(w, axis=1)))
    # thin arms: antiparallel edge pairs that face each other (same arithmetic as a loop over
    # the pairs: x @ y of two 2-vectors is x0 * y0 + x1 * y1)
    def dot(x, y):
        return x[:, 0] * y[:, 0] + x[:, 1] * y[:, 1]

    nxt = np.roll(p, -1, axis=0)
    da = nxt - p
    La = np.array([math.hypot(x, y) for x, y in da.tolist()])
    good = La > 0
    t = np.zeros_like(da)
    t[good] = da[good] / La[good, None]
    i, j = np.triu_indices(len(p), k=1)
    sel = good[i] & good[j] & ~(dot(t[i], t[j]) > -0.999)
    i, j = i[sel], j[sel]
    if len(i):
        ta = t[i]
        s_0, s_1 = dot(p[j] - p[i], ta), dot(nxt[j] - p[i], ta)
        lo, hi = np.minimum(s_0, s_1), np.maximum(s_0, s_1)
        overlap = ~(np.minimum(hi, La[i]) - np.maximum(lo, 0.0) <= 1e-9)
        nrm = np.stack([-ta[:, 1], ta[:, 0]], axis=1)
        gap = np.abs(dot(p[j] - p[i], nrm))
        gap = gap[overlap & (gap > 0)]
        if len(gap):
            best = min(best, float(gap.min()))
    return float(best) if math.isfinite(best) else 0.0


def op_dimensions(action: Action) -> list[tuple[str, float]]:
    """The named dimensions of one step that ``sliver_ops`` checks (mm)."""
    p = action.params
    out: list[tuple[str, float]] = []
    if action.op == "extrude":
        out.append(("depth", float(p["z1"]) - float(p["z0"])))
        pr = p["profile"]
        t = pr.get("type")
        if t == "rect":
            out.append(("width", min(float(pr["w"]), float(pr["h"]))))
        elif t == "circle":
            out.append(("diameter", 2.0 * float(pr["r"])))
        elif t == "polygon":
            out.append(("width", polygon_min_width(pr["points"])))
        cr = float(pr.get("corner_r", 0.0) or 0.0)
        if cr > 0:
            out.append(("corner_r", cr))
    elif action.op == "hole":
        out.append(("diameter", 2.0 * float(p["r"])))
        if p.get("z0") is not None and p.get("z1") is not None:
            out.append(("depth", float(p["z1"]) - float(p["z0"])))
    elif action.op == "fillet":
        out.append(("radius", float(p["r"])))
    elif action.op == "revolve":
        out.append(("width", polygon_min_width(p["profile"])))
    return out


def _numeric_leaves(action: Action):
    """(key, value) of the numbers of a step a user would edit (not the fillet's step index)."""
    p = action.params

    def walk(x, key):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            yield key, float(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                if k in ("type", "mode", "plane", "step"):
                    continue
                yield from walk(v, k)
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from walk(v, key)

    if action.op in _GEOM_OPS:
        yield from walk(p, "")


def _untidy(v: float) -> bool:
    x = abs(v) * 100.0
    return abs(x - round(x)) > 1e-6 * max(1.0, x)


def _params_count(acts: list[Action]) -> tuple[int, int, str]:
    """(n_params, n_shared, method)."""
    try:
        from .params import build_param_table  # package E (decision 0027)

        table = build_param_table(acts)
        params = table.get("params", []) if isinstance(table, dict) else []
        n_shared = sum(1 for q in params if q.get("shared"))
        if not n_shared:
            uses: dict = {}
            for r in table.get("refs", []):
                for term in r.get("terms", []):
                    uses.setdefault(term[0], set()).add(r.get("step"))
            n_shared = sum(1 for s in uses.values() if len(s) > 1)
        return len(params), int(n_shared), "param_table"
    except Exception:
        pass
    users: dict = {}
    for i, a in enumerate(acts):
        for _k, v in _numeric_leaves(a):
            users.setdefault(round(v, 6), set()).add(i)
    return len(users), sum(1 for s in users.values() if len(s) > 1), "distinct_values"


# ---------------------------------------------------------------- planar faces of the steps

def _plane_basis(plane: str):
    from .ops import PLANE_AXES

    return PLANE_AXES[plane]


def _profile_edges_uv(pr: dict):
    """Straight side edges (uv start, uv end) of a profile, or [] for a circle."""
    t = pr.get("type")
    if t == "rect":
        hw, hh = float(pr["w"]) / 2.0, float(pr["h"]) / 2.0
        r = min(float(pr.get("corner_r", 0.0) or 0.0), hw, hh)
        pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
        rot = math.radians(float(pr.get("rot", 0.0) or 0.0))
        c, s = math.cos(rot), math.sin(rot)
        Rm = np.array([[c, -s], [s, c]])
        ctr = np.array([float(pr["cx"]), float(pr["cy"])])
        out = []
        for i in range(4):
            a, b = pts[i], pts[(i + 1) % 4]
            d = (b - a) / max(np.linalg.norm(b - a), 1e-12)
            a2, b2 = a + d * r, b - d * r  # the straight part between corner arcs
            if np.linalg.norm(b2 - a2) > 1e-9:
                out.append((Rm @ a2 + ctr, Rm @ b2 + ctr))
        return out
    if t == "polygon":
        pts = np.asarray(pr["points"], dtype=np.float64)
        return [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    return []


def _step_faces(i: int, a: Action):
    """Planar faces of one effective step: (step, normal (3,), offset, lo (3,), hi (3,))."""
    p = a.params
    if a.op == "extrude":
        plane, pr = p["plane"], p["profile"]
        z0, z1 = float(p["z0"]), float(p["z1"])
        if pr.get("type") == "circle":
            r = float(pr["r"])
            ulo, vlo, uhi, vhi = pr["cx"] - r, pr["cy"] - r, pr["cx"] + r, pr["cy"] + r
        else:
            from .profiles import profile_bounds

            ulo, vlo, uhi, vhi = profile_bounds(pr)
        edges = _profile_edges_uv(pr)
    elif a.op == "hole":
        if p.get("z0") is None or p.get("z1") is None:
            return []
        plane = p["plane"]
        z0, z1 = float(p["z0"]), float(p["z1"])
        r = float(p["r"])
        ulo, vlo, uhi, vhi = p["cx"] - r, p["cy"] - r, p["cx"] + r, p["cy"] + r
        edges = []
    elif a.op == "revolve":
        return _revolve_faces(i, a)
    else:
        return []
    ua, va, na = _plane_basis(plane)
    faces = []
    for z in (z0, z1):  # the two caps
        nrm = np.zeros(3)
        nrm[na] = 1.0
        lo, hi = np.zeros(3), np.zeros(3)
        lo[ua], hi[ua], lo[va], hi[va], lo[na], hi[na] = ulo, uhi, vlo, vhi, z, z
        faces.append((i, nrm, z, lo, hi))
    for e0, e1 in edges:  # the sides
        d = np.asarray(e1, float) - np.asarray(e0, float)
        L = float(np.hypot(*d))
        if L <= 0:
            continue
        n2 = np.array([d[1], -d[0]]) / L
        nrm = np.zeros(3)
        nrm[ua], nrm[va] = n2
        # canonical sign: first non-zero component positive
        k = int(np.argmax(np.abs(nrm) > 1e-12))
        sgn = 1.0 if nrm[k] > 0 else -1.0
        nrm = nrm * sgn
        lo, hi = np.zeros(3), np.zeros(3)
        lo[ua], hi[ua] = min(e0[0], e1[0]), max(e0[0], e1[0])
        lo[va], hi[va] = min(e0[1], e1[1]), max(e0[1], e1[1])
        lo[na], hi[na] = z0, z1
        w0 = np.zeros(3)
        w0[ua], w0[va] = e0
        faces.append((i, nrm, float(nrm @ w0), lo, hi))
    return faces


def _revolve_faces(i: int, a: Action):
    """Planar faces of a revolve: the annular caps of its profile edges at a constant height."""
    from .ops import REVOLVE_PLANE

    p = a.params
    ua, va, na = _plane_basis(REVOLVE_PLANE[p["axis"]])
    pts = [(float(q[0]), float(q[1])) for q in p["profile"]]
    faces = []
    for k in range(len(pts)):
        (r0, h0), (r1, h1) = pts[k], pts[(k + 1) % len(pts)]
        if h0 != h1 or r0 == r1:
            continue
        rr = max(r0, r1)
        nrm = np.zeros(3)
        nrm[na] = 1.0
        lo, hi = np.zeros(3), np.zeros(3)
        lo[ua], hi[ua] = float(p["cx"]) - rr, float(p["cx"]) + rr
        lo[va], hi[va] = float(p["cy"]) - rr, float(p["cy"]) + rr
        lo[na] = hi[na] = h0
        faces.append((i, nrm, h0, lo, hi))
    return faces


def _realized(faces, tri_n, tri_c, tol: float):
    """Faces that appear on the result surface: some result triangle lies in the face's plane
    and its centroid is inside the face's box (grown by ``tol``)."""
    out = []
    for f in faces:
        _i, nrm, d, lo, hi = f
        par = np.abs(tri_n @ nrm) > 1.0 - 1e-9
        if not par.any():
            continue
        on = par & (np.abs(tri_c @ nrm - d) < 1e-5 + 1e-9 * abs(d))
        if not on.any():
            continue
        c = tri_c[on]
        inside = np.all((c >= lo - tol) & (c <= hi + tol), axis=1)
        if inside.any():
            out.append(f)
    return out


def _near_coincident(faces, min_feature: float, block: int = 512) -> list[list[int]]:
    """Pairs of steps with parallel faces offset by more than ``COINCIDENT_EPS`` and less than
    ``min_feature`` that overlap in projection (boxes grown by ``min_feature``). All face pairs
    are tested at once with numpy, ``block`` rows at a time (bounded memory)."""
    if len(faces) < 2:
        return []
    step = np.array([f[0] for f in faces], dtype=np.int64)
    nrm = np.array([f[1] for f in faces], dtype=np.float64)
    off = np.array([f[2] for f in faces], dtype=np.float64)
    lo = np.array([f[3] for f in faces], dtype=np.float64)
    hi = np.array([f[4] for f in faces], dtype=np.float64)
    # in-plane axes for principal normals; else all axes
    inplane = np.abs(nrm) < 1e-9
    inplane[~inplane.any(axis=1)] = True
    pairs = set()
    n = len(faces)
    for x0 in range(0, n, block):
        xs = np.arange(x0, min(n, x0 + block))
        dot = nrm[xs] @ nrm.T  # (bx, n)
        y = np.arange(n)[None, :]
        cand = (y > xs[:, None]) & (step[xs][:, None] != step[None, :]) & ~(np.abs(dot) < 1.0 - 1e-9)
        if not cand.any():
            continue
        gx, gy = np.nonzero(cand)
        fx = xs[gx]
        dj = np.where(dot[gx, gy] > 0, off[gy], -off[gy])
        gap = np.abs(off[fx] - dj)
        keep = (COINCIDENT_EPS < gap) & (gap < min_feature)
        fx, gy = fx[keep], gy[keep]
        if not len(fx):
            continue
        ok = np.minimum(hi[fx], hi[gy]) + min_feature >= np.maximum(lo[fx], lo[gy])
        ok = np.all(ok | ~inplane[fx], axis=1)
        for i, j in zip(step[fx[ok]].tolist(), step[gy[ok]].tolist()):
            pairs.add((min(i, j), max(i, j)))
    return [list(p) for p in sorted(pairs)]


# ---------------------------------------------------------------- triangles

def _sliver_faces(mesh, round_axes) -> int:
    """Triangles with aspect ratio > SLIVER_ASPECT that are not on a cylinder of the program."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return 0
    t = v[f]
    e = np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 1], t[:, 0] - t[:, 2]], axis=1)
    L = np.linalg.norm(e, axis=2)
    longest = L.max(axis=1)
    area2 = np.linalg.norm(np.cross(e[:, 0], -e[:, 2]), axis=1)  # twice the area
    with np.errstate(divide="ignore", invalid="ignore"):
        aspect = np.where(area2 > 0, longest * longest / area2, np.inf)  # longest / height
    bad = np.flatnonzero(aspect > SLIVER_ASPECT)
    if len(bad) == 0:
        return 0
    keep = np.ones(len(bad), dtype=bool)
    tb = t[bad]
    for axis, centre, r in round_axes:  # (normal axis index, centre (3,), radius)
        off = tb - centre
        off[..., axis] = 0.0
        dist = np.linalg.norm(off, axis=2)
        on = np.all(np.abs(dist - r) < 1e-4 + 1e-3 * r, axis=1)
        keep &= ~on
    return int(keep.sum())


def _round_axes(eff: list[Action]):
    """Cylinders of the program (holes, circle extrudes, rect corner arcs) for ``sliver_faces``."""
    out = []
    for a in eff:
        p = a.params
        if a.op == "revolve":  # a revolve's cylinders: profile edges at a constant radius
            from .ops import REVOLVE_PLANE

            ua, va, na = _plane_basis(REVOLVE_PLANE[p["axis"]])
            pts = p["profile"]
            for k in range(len(pts)):
                if float(pts[k][0]) == float(pts[(k + 1) % len(pts)][0]) > 0:
                    c = np.zeros(3)
                    c[ua], c[va] = float(p["cx"]), float(p["cy"])
                    out.append((na, c, float(pts[k][0])))
            continue
        if a.op == "hole":
            ua, va, na = _plane_basis(p["plane"])
            c = np.zeros(3)
            c[ua], c[va] = float(p["cx"]), float(p["cy"])
            out.append((na, c, float(p["r"])))
        elif a.op == "extrude":
            pr = p["profile"]
            ua, va, na = _plane_basis(p["plane"])
            if pr["type"] == "circle":
                c = np.zeros(3)
                c[ua], c[va] = float(pr["cx"]), float(pr["cy"])
                out.append((na, c, float(pr["r"])))
            elif pr["type"] == "rect" and float(pr.get("corner_r", 0.0) or 0.0) > 0:
                hw, hh = float(pr["w"]) / 2, float(pr["h"]) / 2
                r = min(float(pr["corner_r"]), hw, hh)
                rot = math.radians(float(pr.get("rot", 0.0) or 0.0))
                cs, sn = math.cos(rot), math.sin(rot)
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        lx, ly = sx * (hw - r), sy * (hh - r)
                        c = np.zeros(3)
                        c[ua] = float(pr["cx"]) + cs * lx - sn * ly
                        c[va] = float(pr["cy"]) + sn * lx + cs * ly
                        out.append((na, c, r))
    return out


# ---------------------------------------------------------------- regions of space
#
# Every step of a Track A program is a prism along one principal axis. A point's state in the
# final solid is the mode of the *last* step whose prism covers it (empty when none does), so
# removing step ``i`` flips exactly the points of its prism that no later step covers and whose
# state before ``i`` differs from ``i``'s mode. Those regions are computed here as "slabs": 2D
# cross-sections (manifold3d ``CrossSection``, the exact profiles of the kernel) times a range
# along one axis. Prisms along another axis are converted when they are axis-aligned boxes;
# anything else falls back to 3D booleans. Volumes are exact (area times length), and the
# overlap with the target is taken from exact slices of the target where it is a prism over the
# slab's range, else from a 3D boolean. A report therefore costs a few 2D booleans per step
# instead of rebuilding the part once per step.

def _axis_frame(axis: int):
    """(ua, va, M, s): in-plane axes of the plane normal to ``axis`` and the proper rotation
    ``M`` taking world to local (u, v, w) with ``w = s * world[axis]``."""
    from .ops import NORMAL_TO_PLANE, PLANE_AXES

    ua, va, na = PLANE_AXES[NORMAL_TO_PLANE[axis]]
    M = np.zeros((3, 3))
    M[0, ua], M[1, va], M[2, na] = 1.0, 1.0, 1.0
    s = 1.0
    if np.linalg.det(M) < 0:
        M[2, na] = -1.0
        s = -1.0
    return ua, va, M, s


_FRAMES: dict = {}


def _frame(axis: int):
    if axis not in _FRAMES:
        _FRAMES[axis] = _axis_frame(axis)
    return _FRAMES[axis]


def _slab_solid(m, axis: int, cs, z0: float, z1: float):
    """3D solid of a slab (cross-section ``cs`` in the plane normal to ``axis``, ``z0..z1``)."""
    _ua, _va, M, s = _frame(axis)
    w0 = z0 if s > 0 else -z1
    solid = cs.extrude(float(z1 - z0)).translate((0.0, 0.0, float(w0)))
    return solid.transform(np.hstack([M.T, np.zeros((3, 1))]))


def _overlap(a, b, eps: float = 1e-9) -> bool:
    return a is not None and b is not None and bool(np.all(a[0] <= b[1] + eps) and np.all(b[0] <= a[1] + eps))


def _rectilinear_boxes(polys, tol: float = 1e-9):
    """Decompose a 2D region whose edges are all axis-aligned into disjoint rectangles
    ``(umin, umax, vmin, vmax)`` (vertical strips between vertex u-coordinates, merged when
    neighbours have the same v-intervals); ``None`` when an edge is not axis-aligned."""
    hedges, us = [], []
    for poly in polys:
        q = np.asarray(poly, dtype=np.float64)
        for i in range(len(q)):
            (u0, v0), (u1, v1) = q[i], q[(i + 1) % len(q)]
            us.append(u0)
            if abs(v1 - v0) <= tol * max(1.0, abs(v0)):
                if abs(u1 - u0) > tol:
                    hedges.append((min(u0, u1), max(u0, u1), 0.5 * (v0 + v1)))
            elif abs(u1 - u0) > tol * max(1.0, abs(u0)):
                return None
    if not us:
        return []
    us = np.unique(np.round(us, 9))
    boxes, prev = [], None
    for j in range(len(us) - 1):
        mid = 0.5 * (us[j] + us[j + 1])
        vs = sorted(v for a, b, v in hedges if a < mid < b)
        if len(vs) % 2:
            return None
        ivs = tuple((vs[k], vs[k + 1]) for k in range(0, len(vs), 2))
        if prev is not None and prev[2] == ivs and abs(prev[1] - us[j]) < 1e-12:
            prev[1] = us[j + 1]
        else:
            prev = [us[j], us[j + 1], ivs]
            boxes.append(prev)
    return [(a, b, v0, v1) for a, b, ivs in boxes for v0, v1 in ivs]


class _Prism:
    """One effective step: its cross-section, range along its axis, box and mode. ``boxes`` is
    its decomposition into axis-aligned boxes when its profile is rectilinear (else None)."""

    def __init__(self, m, k: int, axis: int, cs, z0: float, z1: float, mode: str):
        self.m, self.k, self.axis, self.cs, self.z0, self.z1 = m, k, axis, cs, float(z0), float(z1)
        self.mode = mode
        ua, va, _M, _s = _frame(axis)
        b = cs.bounds()  # (umin, vmin, umax, vmax)
        lo, hi = np.zeros(3), np.zeros(3)
        lo[ua], lo[va], lo[axis] = b[0], b[1], self.z0
        hi[ua], hi[va], hi[axis] = b[2], b[3], self.z1
        self.box = np.array([lo, hi])
        self._solid = None
        self._along: dict = {}
        rects = _rectilinear_boxes(cs.to_polygons())
        self.boxes = None
        if rects is not None:
            self.boxes = []
            for u0, u1, v0, v1 in rects:
                lo, hi = np.zeros(3), np.zeros(3)
                lo[ua], hi[ua], lo[va], hi[va], lo[axis], hi[axis] = u0, u1, v0, v1, self.z0, self.z1
                self.boxes.append((lo, hi))

    def slabs_along(self, axis: int):
        """The prism as disjoint slabs along ``axis``, or None."""
        if axis == self.axis:
            return [(self.cs, self.z0, self.z1)]
        if self.boxes is None:
            return None
        if axis not in self._along:
            ua, va, _M, _s = _frame(axis)
            self._along[axis] = [
                (self.m.CrossSection.square([hi[ua] - lo[ua], hi[va] - lo[va]]).translate([lo[ua], lo[va]]),
                 lo[axis], hi[axis]) for lo, hi in self.boxes]
        return self._along[axis]

    def solid(self):
        if self._solid is None:
            self._solid = _slab_solid(self.m, self.axis, self.cs, self.z0, self.z1)
        return self._solid


class _RevolvePrism:
    """A revolve step in the interface of :class:`_Prism`: no cross-section (``cs`` is None) and
    no boxes, so every region operation with it is an exact 3D boolean of its solid."""

    cs = None
    boxes = None

    def __init__(self, m, k: int, axis: int, solid, mode: str):
        self.m, self.k, self.axis, self.mode = m, k, axis, mode
        b = solid.bounding_box()
        self.box = np.array([[b[0], b[1], b[2]], [b[3], b[4], b[5]]])
        self.z0, self.z1 = float(self.box[0][axis]), float(self.box[1][axis])
        self._solid = solid

    @classmethod
    def make(cls, m, k: int, a: Action, mode: str, segments: int):
        from .mesh_kernel import _revolve
        from .ops import PLANE_AXES, REVOLVE_PLANE

        solid = _revolve(a.params, segments)
        if solid is None:
            return None
        return cls(m, k, PLANE_AXES[REVOLVE_PLANE[a.params["axis"]]][2], solid, mode)

    def slabs_along(self, axis: int):
        return None

    def solid(self):
        return self._solid


class _Target:
    """The target solid with exact slices along each axis, used where it is a prism."""

    MAX_INTERVALS = 8

    def __init__(self, m, solid, mesh=None):
        self.m, self.solid = m, solid
        if mesh is None:
            mm = solid.to_mesh64()
            v = np.asarray(mm.vert_properties, dtype=np.float64)[:, :3]
            f = np.asarray(mm.tri_verts, dtype=np.int64).reshape(-1, 3)
        else:
            v = np.asarray(mesh.vertices, dtype=np.float64)
            f = np.asarray(mesh.faces, dtype=np.int64)
        self.tri = v[f]
        n = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        nl = np.linalg.norm(n, axis=1)
        self.normals = np.where(nl[:, None] > 0, n / np.maximum(nl, 1e-300)[:, None], 0.0)
        self._axis: dict = {}
        self._slices: dict = {}
        self.n_boolean = 0
        self.n_sliced = 0

    def _axis_info(self, axis: int):
        if axis not in self._axis:
            z = self.tri[..., axis]
            levels = np.unique(np.round(z.ravel(), 9))
            zmin, zmax = z.min(axis=1), z.max(axis=1)
            sloped = (np.abs(self.normals[:, axis]) > 1e-9) & (zmax - zmin > 1e-9)
            bad = np.zeros(len(levels), dtype=np.int64)
            i0 = np.searchsorted(levels, np.round(zmin[sloped], 9))
            i1 = np.searchsorted(levels, np.round(zmax[sloped], 9))
            np.add.at(bad, i0, 1)
            np.add.at(bad, i1, -1)
            prismatic = np.cumsum(bad)[:-1] == 0  # interval k is levels[k]..levels[k+1]
            _ua, _va, M, s = _frame(axis)
            local = self.solid.transform(np.hstack([M, np.zeros((3, 1))]))
            self._axis[axis] = (levels, prismatic, local, s)
        return self._axis[axis]

    def _slice(self, axis: int, k: int):
        key = (axis, k)
        if key not in self._slices:
            levels, _p, local, s = self._axis_info(axis)
            self._slices[key] = local.slice(float(s * 0.5 * (levels[k] + levels[k + 1])))
        return self._slices[key]

    def slab_inter(self, axis: int, cs, z0: float, z1: float) -> float:
        """Exact volume of (slab ``cs`` x ``z0..z1``) inside the target."""
        levels, prismatic, _local, _s = self._axis_info(axis)
        if z1 <= levels[0] or z0 >= levels[-1] or cs.is_empty():
            return 0.0
        a = max(z0, levels[0])
        b = min(z1, levels[-1])
        k0 = max(int(np.searchsorted(levels, a, side="right")) - 1, 0)
        k1 = min(int(np.searchsorted(levels, b, side="left")), len(levels) - 1)
        if k1 - k0 <= self.MAX_INTERVALS and bool(np.all(prismatic[k0:k1])):
            total = 0.0
            for k in range(k0, k1):
                lo, hi = max(a, levels[k]), min(b, levels[k + 1])
                if hi > lo:
                    total += float((cs ^ self._slice(axis, k)).area()) * (hi - lo)
            self.n_sliced += 1
            return total
        self.n_boolean += 1
        return float((_slab_solid(self.m, axis, cs, z0, z1) ^ self.solid).volume())

    def inter(self, region) -> float:
        total = sum(self.slab_inter(ax, cs, z0, z1) for ax, cs, z0, z1, _b in region.slabs)
        for s3 in region.solids:
            self.n_boolean += 1
            total += float((s3 ^ self.solid).volume())
        return total


def _slab(axis: int, cs, z0: float, z1: float):
    """A slab with its 3D box: ``(axis, cs, z0, z1, box)``."""
    ua, va, _M, _s = _frame(axis)
    b = cs.bounds()
    lo, hi = np.zeros(3), np.zeros(3)
    lo[ua], lo[va], lo[axis] = b[0], b[1], z0
    hi[ua], hi[va], hi[axis] = b[2], b[3], z1
    return axis, cs, float(z0), float(z1), np.array([lo, hi])


def _box_cs(m, axis: int, lo, hi):
    ua, va, _M, _s = _frame(axis)
    return m.CrossSection.square([hi[ua] - lo[ua], hi[va] - lo[va]]).translate([lo[ua], lo[va]])


def _slab_op(slabs, axis: int, pcs, a: float, b: float, keep_inside: bool):
    """Slabs along ``axis`` intersected with (or minus) the slab ``pcs`` x ``a..b``."""
    out = []
    for _ax, cs, z0, z1, box in slabs:
        lo, hi = max(z0, a), min(z1, b)
        if hi <= lo:
            if not keep_inside:
                out.append((cs, z0, z1))
            continue
        if keep_inside:
            out.append((cs ^ pcs, lo, hi))
        else:
            if z0 < lo:
                out.append((cs, z0, lo))
            out.append((cs - pcs, lo, hi))
            if hi < z1:
                out.append((cs, hi, z1))
    return [_slab(axis, cs, z0, z1) for cs, z0, z1 in out
            if z1 - z0 > 1e-12 and not cs.is_empty() and cs.area() > 0]


class _Region:
    """A set of points: disjoint slabs (each along its own axis) plus, where a step could not be
    expressed that way, 3D solids."""

    __slots__ = ("m", "slabs", "solids", "_box")

    def __init__(self, m, slabs=None, solids=None):
        self.m = m
        self.slabs = slabs or []
        self.solids = [s for s in (solids or []) if not s.is_empty()]
        self._box = False

    @classmethod
    def of(cls, m, axis: int, cs, z0: float, z1: float):
        if z1 - z0 <= 1e-12 or cs.is_empty() or cs.area() <= 0:
            return cls(m)
        return cls(m, [_slab(axis, cs, z0, z1)])

    def box(self):
        if self._box is False:
            boxes = [sl[4] for sl in self.slabs]
            for s3 in self.solids:
                b = s3.bounding_box()
                boxes.append(np.array([[b[0], b[1], b[2]], [b[3], b[4], b[5]]]))
            self._box = (np.array([np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)])
                         if boxes else None)
        return self._box

    def empty(self) -> bool:
        return not self.slabs and not self.solids

    def volume(self) -> float:
        return float(sum(cs.area() * (z1 - z0) for _a, cs, z0, z1, _b in self.slabs)
                     + sum(s3.volume() for s3 in self.solids))

    def _op(self, prism: _Prism, keep_inside: bool) -> "_Region":
        m = self.m
        slabs, solids = [], []
        for sl in self.slabs:
            ax, cs, z0, z1, box = sl
            if not _overlap(box, prism.box):
                if not keep_inside:
                    slabs.append(sl)
                continue
            work = [sl]
            psl = prism.slabs_along(ax)
            if psl is None:
                # the slab itself may be a union of boxes: express it along the prism's axis
                # (not for a revolve, which has no cross-section: its solid is used in 3D)
                rects = None if prism.cs is None else _rectilinear_boxes(cs.to_polygons())
                if rects is not None:
                    ua, va, _M, _s = _frame(ax)
                    work = []
                    for u0, u1, v0, v1 in rects:
                        lo, hi = np.zeros(3), np.zeros(3)
                        lo[ua], hi[ua], lo[va], hi[va], lo[ax], hi[ax] = u0, u1, v0, v1, z0, z1
                        work.append(_slab(prism.axis, _box_cs(m, prism.axis, lo, hi), lo[prism.axis], hi[prism.axis]))
                    ax, psl = prism.axis, [(prism.cs, prism.z0, prism.z1)]
                else:
                    # only the part of the slab inside the prism's box goes to 3D
                    bcs = _box_cs(m, ax, *prism.box)
                    inside = _slab_op([sl], ax, bcs, prism.box[0][ax], prism.box[1][ax], True)
                    if not keep_inside:
                        slabs.extend(_slab_op([sl], ax, bcs, prism.box[0][ax], prism.box[1][ax], False))
                    for _a, ics, iz0, iz1, _b in inside:
                        s3 = _slab_solid(m, ax, ics, iz0, iz1)
                        solids.append((s3 ^ prism.solid()) if keep_inside else (s3 - prism.solid()))
                    continue
            if keep_inside:  # the prism's slabs are disjoint: concatenate the pieces
                for pcs, a, b in psl:
                    slabs.extend(_slab_op(work, ax, pcs, a, b, True))
            else:
                for pcs, a, b in psl:
                    work = _slab_op(work, ax, pcs, a, b, False)
                slabs.extend(work)
        for s3 in self.solids:
            b = s3.bounding_box()
            if not _overlap(np.array([[b[0], b[1], b[2]], [b[3], b[4], b[5]]]), prism.box):
                if not keep_inside:
                    solids.append(s3)
                continue
            solids.append((s3 ^ prism.solid()) if keep_inside else (s3 - prism.solid()))
        return _Region(m, slabs, solids)

    def intersect(self, prism: _Prism) -> "_Region":
        return self._op(prism, True)

    def subtract(self, prism: _Prism) -> "_Region":
        return self._op(prism, False)


class _Program:
    """The effective program: one :class:`_Prism` per step with volume, and the lazily built
    exact solid of the whole program (for the mesh, the bodies and the faces)."""

    def __init__(self, acts: list[Action], segments: int):
        import copy

        from .executor import resolve_fillets
        from .mesh_kernel import _require
        from .ops import PLANE_AXES

        self.m = _require()
        self.seg = segments
        self.acts = acts
        self.eff = resolve_fillets(acts)
        self.prisms: dict[int, _Prism] = {}
        self.removed: set[int] = set()
        add_lo, add_hi = np.full(3, np.inf), np.full(3, -np.inf)
        solid = self.m.Manifold()
        for k, a in enumerate(self.eff):
            if a is None:
                continue
            mode = "add" if (a.op in ("extrude", "revolve") and a.params["mode"] == "add") else "cut"
            if a.op == "revolve":
                pr = _RevolvePrism.make(self.m, k, a, mode, self.seg)
                if pr is None or (mode == "cut" and not np.isfinite(add_lo[0])):
                    continue  # no volume, or a cut before any material
                self.prisms[k] = pr
                if mode == "add":
                    add_lo, add_hi = np.minimum(add_lo, pr.box[0]), np.maximum(add_hi, pr.box[1])
                    solid = solid + pr.solid()
                else:
                    solid = solid - pr.solid()
                continue
            if a.op == "hole" and (a.params.get("z0") is None or a.params.get("z1") is None):
                na = PLANE_AXES[a.params["plane"]][2]
                if not np.isfinite(add_lo[na]):
                    continue  # a through hole before any material cuts nothing
                # through all: the extent of everything added so far plus a margin (the solid is
                # the same as with the kernel's extent; only the part outside the solid differs)
                margin = 1.0 + 0.05 * (add_hi[na] - add_lo[na])
                a = Action("hole", {**copy.deepcopy(a.params), "z0": add_lo[na] - margin, "z1": add_hi[na] + margin})
            pr = self._make(k, a, mode)
            if pr is None:
                continue
            self.prisms[k] = pr
            if mode == "add":
                add_lo, add_hi = np.minimum(add_lo, pr.box[0]), np.maximum(add_hi, pr.box[1])
                solid = solid + pr.solid()
            elif np.isfinite(add_lo[0]):  # (no is_empty(): it would evaluate the CSG tree)
                solid = solid - pr.solid()
        self.solid = solid

    def _make(self, k: int, a: Action, mode: str):
        from .mesh_kernel import _cross_section
        from .ops import PLANE_AXES

        p = a.params
        if a.op == "extrude":
            prof = p["profile"]
        else:
            prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
        z0, z1 = float(p["z0"]), float(p["z1"])
        if not z1 > z0:
            return None
        cs = _cross_section(prof, self.seg)
        if cs.is_empty():
            return None
        return _Prism(self.m, k, PLANE_AXES[p["plane"]][2], cs, z0, z1, mode)

    def live(self):
        return [k for k in self.prisms if k not in self.removed]

    def fillets_of(self, s: int) -> list[int]:
        return [j for j, a in enumerate(self.acts)
                if a.op == "fillet" and int(a.params["step"]) == s and j not in self.removed]

    def prism_with_fillets(self, s: int, fillets: list[int]) -> _Prism | None:
        """Prism of extrude ``s`` with the radius of the last fillet in ``fillets`` (or none)."""
        import copy

        params = copy.deepcopy(self.acts[s].params)
        params["profile"].pop("corner_r", None)
        if fillets:
            params["profile"]["corner_r"] = float(self.acts[fillets[-1]].params["r"])
        if self.acts[s].params["profile"].get("corner_r") and not fillets:
            params["profile"]["corner_r"] = self.acts[s].params["profile"]["corner_r"]
        return self._make(s, Action("extrude", params), self.prisms[s].mode)

    def region_of(self, pr: _Prism) -> _Region:
        if pr.cs is None:  # a revolve: its solid
            return _Region(self.m, [], [pr.solid()])
        return _Region.of(self.m, pr.axis, pr.cs, pr.z0, pr.z1)

    def last_cover(self, pos: int) -> _Region:
        """Points whose last covering step is ``pos``."""
        A = self.region_of(self.prisms[pos])
        for k in self.live():
            if k > pos and _overlap(A.box(), self.prisms[k].box):
                A = A.subtract(self.prisms[k])
                if A.empty():
                    break
        return A

    def changed_region(self, A: _Region, pos: int, new_mode: str | None):
        """Pieces of ``A`` whose state flips. ``new_mode=None``: step ``pos`` (mode m) is removed,
        and the points of ``A`` (already free of later covers) fall back to their state before
        ``pos``; else (a fillet removal) the points of ``A`` take the mode ``new_mode``.
        Returns ``(pieces, sign)``; ``sign`` is +1 when the pieces become filled."""
        m = self.prisms[pos].mode if new_mode is None else new_mode
        pieces = []
        undecided = A
        for j in sorted((k for k in self.live() if k < pos), reverse=True):
            if undecided.empty():
                break
            pj = self.prisms[j]
            if not _overlap(undecided.box(), pj.box):
                continue
            piece = undecided.intersect(pj)
            if piece.empty():
                continue
            if pj.mode != m:
                pieces.append(piece)
            undecided = undecided.subtract(pj)
        if m == "add" and not undecided.empty():  # prior state empty, differs from add
            pieces.append(undecided)
        if new_mode is None:
            sign = -1 if m == "add" else 1
        else:
            sign = 1 if m == "add" else -1
        return pieces, sign


class _ArrayMesh:
    """Vertices and faces of a solid, without trimesh."""

    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def _solid_arrays(solid) -> _ArrayMesh:
    mm = solid.to_mesh64()
    return _ArrayMesh(np.asarray(mm.vert_properties, dtype=np.float64)[:, :3], np.asarray(mm.tri_verts))


def _edge_components(mesh) -> int:
    """Connected pieces of a triangle soup (faces sharing an edge after exactly coincident
    vertices are merged); for result meshes that are not valid manifolds."""
    from .labels import graph_components

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if not len(f):
        return 0
    _u, inv = np.unique(v, axis=0, return_inverse=True)
    f = inv.reshape(-1)[f]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(f)), 3)
    _ue, eid = np.unique(e, axis=0, return_inverse=True)
    order = np.argsort(eid.reshape(-1), kind="stable")
    se, so = eid.reshape(-1)[order], owner[order]
    same = se[1:] == se[:-1]
    n, _lab = graph_components(len(f), so[1:][same], so[:-1][same])
    return int(n)


def _target_solid(target_mesh):
    if target_mesh is None:
        return None
    from .mesh_kernel import mesh_to_manifold

    if hasattr(target_mesh, "faces") or not hasattr(target_mesh, "volume"):
        return mesh_to_manifold(target_mesh)
    return None if target_mesh.is_empty() else target_mesh  # already a Manifold


def _bounds_of(solid):
    b = solid.bounding_box()
    return [[b[0], b[1], b[2]], [b[3], b[4], b[5]]]


# ---------------------------------------------------------------- the report

def cleanliness_report(program, target_mesh=None, *, min_feature=None, input_bodies=None,
                       result_mesh=None, segments: int | None = None,
                       mesh_segments: int = MESH_SEGMENTS, deadline: float | None = None) -> dict:
    """Defect counts of decision 0025 for ``program`` (list of :class:`Action` or dicts).

    ``target_mesh`` (trimesh mesh or Manifold, in the program's frame) is the reference for
    ``redundant_ops`` and the part volume of ``tiny_ops``; without it, or when it is not a valid
    manifold, the program's own solid is used (``reference`` says which).

    Steps are judged from the last to the first; a step found redundant is taken out before the
    earlier ones are judged, so of two identical holes only one is reported. Each removal is
    judged against the better of the current and the full program's IoU, so the redundant steps
    together never cost more than 1e-4.

    Volumes use the kernel's profiles at ``segments`` (default: the kernel's 96). The faces,
    bodies and sliver triangles are read from ``result_mesh`` (the program's exact mesh in the
    program frame, e.g. the run's ``model.stl``) when given; otherwise the program's solid is
    built at ``mesh_segments`` (default 32, a vertex subset of the 96-gon), because evaluating
    the full-resolution solid alone costs more than the whole report (``mesh_source`` says
    which).

    ``bodies_extra`` counts the result's bodies beyond the target's (decision 0038);
    ``input_bodies`` is the count used when there is no valid target.

    ``deadline``: absolute ``time.perf_counter()`` time. Past it, the steps not yet judged are
    not counted as redundant or tiny, the face, body and sliver-triangle stage is skipped, and
    ``truncated`` is True (``steps_judged`` says how many steps were judged). Without a deadline
    the report always completes."""
    from .mesh_kernel import DEFAULT_SEGMENTS

    t0 = time.perf_counter()
    truncated = False

    def late() -> bool:
        return deadline is not None and time.perf_counter() > deadline

    seg = int(segments or DEFAULT_SEGMENTS)
    acts = _actions(program)
    steps = [i for i, a in enumerate(acts) if a.op in _GEOM_OPS]
    P = _Program(acts, seg)
    m = P.m

    Tsolid = _target_solid(target_mesh)
    T = _Target(m, Tsolid, target_mesh if hasattr(target_mesh, "faces") else None) if Tsolid is not None else None
    reference = "target" if T is not None else "self"
    vt = float(Tsolid.volume()) if T is not None else 0.0

    # volume of the solid and its overlap with the target, from the last-cover regions
    vol, inter = 0.0, 0.0
    for k, pr in P.prisms.items():
        if late():
            truncated = True
            break
        if pr.mode == "add":
            R = P.last_cover(k)
            if not R.empty():
                vol += R.volume()
                if T is not None:
                    inter += T.inter(R)

    def iou(v, i_):
        u = v + vt - i_
        return 1.0 if u <= 0 else max(0.0, min(1.0, i_ / u))

    base_iou = iou(vol, inter) if T is not None else 1.0
    part_vol = vt if T is not None else vol

    redundant, tiny = [], []
    cur_vol, cur_inter, cum_sym = vol, inter, 0.0
    judged = 0
    for i in sorted(steps, reverse=True):
        if truncated or late():
            truncated = True
            break
        judged += 1
        a = acts[i]
        pieces, sign = [], 1
        if a.op == "fillet":
            s = int(a.params["step"])
            if s in P.removed or s not in P.prisms:
                redundant.append(i)
                P.removed.add(i)
                continue
            others = [j for j in P.fillets_of(s) if j != i]
            sharp = P.prism_with_fillets(s, others)
            cur = P.prisms[s]
            if sharp is not None:
                A = _Region.of(m, cur.axis, sharp.cs - cur.cs, cur.z0, cur.z1)
                for k in P.live():
                    if k > s and not A.empty() and _overlap(A.box(), P.prisms[k].box):
                        A = A.subtract(P.prisms[k])
                if not A.empty():
                    pieces, sign = P.changed_region(A, s, cur.mode)
        elif i in P.prisms:
            A = P.last_cover(i)
            if not A.empty():
                pieces, sign = P.changed_region(A, i, None)
        e = sum(p.volume() for p in pieces)
        if T is not None:
            e_t = sum(T.inter(p) for p in pieces) if e > 0 else 0.0
            new_vol, new_inter = cur_vol + sign * e, cur_inter + sign * e_t
            is_red = iou(new_vol, new_inter) >= max(iou(cur_vol, cur_inter), base_iou) - REDUNDANT_IOU
        else:
            new_vol, new_inter = cur_vol + sign * e, 0.0
            is_red = (cum_sym + e) < REDUNDANT_IOU * max(vol, 1e-12)
        if is_red:
            redundant.append(i)
            P.removed.add(i)
            cur_vol, cur_inter, cum_sym = new_vol, new_inter, cum_sym + e
            if a.op == "fillet":  # the extrude goes back to its remaining (or no) fillet
                s = int(a.params["step"])
                p_new = P.prism_with_fillets(s, P.fillets_of(s))
                if p_new is not None:
                    P.prisms[s] = p_new
        elif part_vol > 0 and e < TINY_FRAC * part_vol:
            tiny.append(i)
    redundant.sort()
    tiny.sort()

    # min_feature
    if min_feature is None:
        if T is not None:
            min_feature = default_min_feature(_bounds_of(Tsolid))
        elif vol > 0:
            lo = np.min([pr.box[0] for pr in P.prisms.values() if pr.mode == "add"], axis=0)
            hi = np.max([pr.box[1] for pr in P.prisms.values() if pr.mode == "add"], axis=0)
            min_feature = default_min_feature([lo, hi])
        else:
            min_feature = MIN_FEATURE_FLOOR
    min_feature = float(min_feature)

    sliver, dims_all = [], []
    for i in steps:
        dims = op_dimensions(acts[i])
        dims_all.extend(d for _k, d in dims)
        if min_feature > 0 and any(d < min_feature for _k, d in dims):
            sliver.append(i)

    # result mesh: faces, bodies, sliver triangles
    mesh, mesh_source, bodies = None, None, 0
    if truncated or late():
        truncated = True
    elif result_mesh is not None:
        mesh, mesh_source = result_mesh, "result_mesh"
        rm = _target_solid(mesh) if len(mesh.faces) else None
        bodies = len(rm.decompose()) if rm is not None else _edge_components(mesh)
    else:
        solid = _Program(acts, int(mesh_segments)).solid if int(mesh_segments) != seg else P.solid
        mesh_source = f"kernel_{int(mesh_segments)}"
        mesh = _solid_arrays(solid) if not solid.is_empty() else None
        bodies = len(solid.decompose()) if mesh is not None else 0
    near: list[list[int]] = []
    sliver_faces = 0
    if mesh is not None and len(mesh.faces):
        tri = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.faces)]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nl = np.linalg.norm(n, axis=1)
        ok = nl > 0
        tri_n = n[ok] / nl[ok, None]
        tri_c = tri[ok].mean(axis=1)
        faces = []
        for k, a in enumerate(P.eff):
            if a is not None:
                faces.extend(_step_faces(k, a))
        if min_feature > 0:
            near = _near_coincident(_realized(faces, tri_n, tri_c, 1e-6), min_feature)
        sliver_faces = _sliver_faces(mesh, _round_axes([a for a in P.eff if a is not None]))

    if T is not None:
        target_bodies = len(Tsolid.decompose())
    else:
        target_bodies = 1 if input_bodies is None else int(input_bodies)
    bodies_extra = max(0, bodies - target_bodies) if mesh is not None else 0

    n_params, n_shared, pmethod = _params_count([acts[i] for i in steps])
    untidy = sum(1 for i in steps for _k, v in _numeric_leaves(acts[i]) if _untidy(v))

    dirt = len(redundant) + len(tiny) + len(sliver) + len(near) + bodies_extra
    return {
        "redundant_ops": redundant,
        "tiny_ops": tiny,
        "sliver_ops": sliver,
        "near_coincident": near,
        "bodies": int(bodies),
        "bodies_extra": int(bodies_extra),
        "target_bodies": int(target_bodies),
        "sliver_faces": int(sliver_faces),
        "n_ops": len(steps),
        "n_params": int(n_params),
        "n_shared": int(n_shared),
        "params_method": pmethod,
        "untidy_values": int(untidy),
        "min_feature_mm": round(min(dims_all), 6) if dims_all else None,
        "min_feature_used": round(min_feature, 6),
        "reference": reference,
        "mesh_source": mesh_source,
        "volume_mm3": round(vol, 6),
        "iou": round(base_iou, 6) if T is not None else None,
        "dirt": int(dirt),
        "clean": dirt == 0 and not truncated,
        "truncated": bool(truncated),
        "steps_judged": int(judged),
        "ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def format_cleanliness(report: dict) -> str:
    """One line: ``clean: yes, 7 operations, 9 parameters (3 shared), smallest feature 3.0 mm``,
    or ``clean: no (1 redundant [3], 1 sliver [5]), ...`` with the defects named."""
    r = report or {}
    tail = (f"{r.get('n_ops', 0)} operations, {r.get('n_params', 0)} parameters "
            f"({r.get('n_shared', 0)} shared)")
    mf = r.get("min_feature_mm")
    if mf is not None:
        tail += f", smallest feature {float(mf):.1f} mm"
    if r.get("clean"):
        return f"clean: yes, {tail}"
    parts = []
    for key, word in (("redundant_ops", "redundant"), ("tiny_ops", "tiny"), ("sliver_ops", "sliver"),
                      ("near_coincident", "near-coincident")):
        items = r.get(key) or []
        if items:
            shown = ", ".join("-".join(str(x) for x in it) if isinstance(it, (list, tuple)) else str(it)
                              for it in items[:6])
            more = ", ..." if len(items) > 6 else ""
            parts.append(f"{len(items)} {word} [{shown}{more}]")
    if r.get("bodies_extra"):
        parts.append(f"{r['bodies_extra']} extra bod{'y' if r['bodies_extra'] == 1 else 'ies'}")
    return f"clean: no ({'; '.join(parts) or 'dirt ' + str(r.get('dirt'))}), {tail}"
