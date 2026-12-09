"""Constraint snaps for Track B. Each is an atomic edit: a function from an entity list to
a new entity list (the input is never modified), so the environment can undo it.

* axis: lines within 2 deg of horizontal / vertical become exact.
* weld: joined end points move to the intersection of their primitives (line-line,
  line-arc, arc-arc); after a weld a loop closes with zero gap.
* tangent: line-arc joints within ~5 deg of tangency become exactly tangent (an arc between
  two lines is rebuilt as the exact fillet of its radius; between two parallel lines it
  becomes the half circle that fits them).
* equal_radius: near-equal radii (within 3%) are set to their mean (circles, or fillet arcs).
* concentric: near-coincident centres are merged (circles move onto arcs, arcs stay).
* close: joints still open after the others are closed by moving the line end onto its
  neighbour (last resort, a kink far below the joint tolerance).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import geom
from .geom import arc_point, endpoints, norm_deg

AXIS_DEG = 2.0
TAN_DEG = 5.0
FRAME_MIN_DEG = 0.5  # smaller common rotations snap to true horizontal / vertical
WELD_TAN_DEG = 8.0   # line-arc joints closer than this to tangent are welded at the touch point
RAD_REL = 0.05      # radii within this fraction are made equal (fillets, holes)
PARALLEL_SIN = 0.1  # lines closer than ~6 deg to parallel use the bisector fillet
EXACT = 1e-9
KINDS_ORDER = ("axis", "weld", "tangent", "equal_radius", "concentric", "close")


@dataclass
class SnapContext:
    join_tol: float     # mm, end points closer than this are "joined"
    centre_tol: float   # mm, centres closer than this are "coincident"


# ------------------------------------------------------------ small helpers

def _set_end(e, end: int, p):
    """Return a copy of a line with end ``end`` moved to p, or of an arc with the angle of
    end ``end`` set to the direction of p (the arc end lands on its own circle)."""
    q = dict(e.params)
    if e.op == "line":
        k = ("x1", "y1") if end == 0 else ("x2", "y2")
        q[k[0]], q[k[1]] = float(p[0]), float(p[1])
    elif e.op == "arc":
        a = math.degrees(math.atan2(p[1] - q["cy"], p[0] - q["cx"]))
        q["a0" if end == 0 else "a1"] = norm_deg(a)
    return type(e)(e.op, q)


def _line_pd(e):
    a, b = endpoints(e)
    d = b - a
    return a, d / max(np.linalg.norm(d), 1e-12)


def _cross(u, v):
    return float(u[0] * v[1] - u[1] * v[0])


def _line_line(e1, e2):
    p, d = _line_pd(e1)
    q, f = _line_pd(e2)
    den = _cross(d, f)
    if abs(den) < 0.02:
        return None
    t = _cross(q - p, f) / den
    return p + t * d


def _line_circle(e, c, r, near):
    p, d = _line_pd(e)
    w = p - c
    b = float(w @ d)
    disc = b * b - (float(w @ w) - r * r)
    if disc < 0:
        return None
    s = math.sqrt(disc)
    cands = [p + (-b - s) * d, p + (-b + s) * d]
    return min(cands, key=lambda x: np.linalg.norm(x - near))


def _circle_circle(c1, r1, c2, r2, near):
    d = float(np.linalg.norm(c2 - c1))
    if d < 1e-12 or d > r1 + r2 or d < abs(r1 - r2):
        return None
    a = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h = math.sqrt(max(r1 * r1 - a * a, 0.0))
    u = (c2 - c1) / d
    m = c1 + a * u
    nrm = np.array([-u[1], u[0]])
    return min([m + h * nrm, m - h * nrm], key=lambda x: np.linalg.norm(x - near))


def _centre(e):
    return np.array([e.params["cx"], e.params["cy"]], float)


def _weld_pair(ents, i, ei, j, ej, max_move):
    """Join end ``ei`` of entity i with end ``ej`` of entity j in place (list of Actions)."""
    A, B = ents[i], ents[j]
    pa, pb = endpoints(A)[ei], endpoints(B)[ej]
    mid = 0.5 * (pa + pb)
    if A.op == "arc" and B.op == "line":
        A, B, i, j, ei, ej, pa, pb = B, A, j, i, ej, ei, pb, pa
    J = None
    if A.op == "line" and B.op == "line":
        J = _line_line(A, B)
        if J is None or np.linalg.norm(J - mid) > max_move:
            J = mid
        ents[i], ents[j] = _set_end(A, ei, J), _set_end(B, ej, J)
        return
    if A.op == "line" and B.op == "arc":
        c, r = _centre(B), B.params["r"]
        p, d = _line_pd(A)
        ang = B.params["a0"] if ej == 0 else B.params["a1"]
        t = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
        if abs(float(t @ d)) >= math.cos(math.radians(WELD_TAN_DEG)):
            # near-tangent joint: the secant intersection is ill-conditioned (it can slide far
            # along the line), so join at the touch point (the foot of the centre on the line).
            # Both ends land on their own primitive (the line keeps its direction); the gap
            # |dist(c, line) - r| left is closed exactly by `tangent`, or else by `close`.
            foot = p + float((c - p) @ d) * d
            ents[j], ents[i] = _set_end(B, ej, foot), _set_end(A, ei, foot)
            if abs(np.linalg.norm(foot - c) - r) < 1e-9 * max(1.0, r):
                ents[i] = _set_end(A, ei, endpoints(ents[j])[ej])
            return
        J = _line_circle(A, c, r, mid)
        if J is None or np.linalg.norm(J - mid) > max_move:
            foot = p + float((c - p) @ d) * d
            v = foot - c
            J = c + r * v / max(np.linalg.norm(v), 1e-12)
            if np.linalg.norm(J - mid) > max_move:
                J = mid  # never move a joint far: the arc end turns towards the gap instead
        nb = _set_end(B, ej, J)
        P = endpoints(nb)[ej]
        ents[j], ents[i] = nb, _set_end(A, ei, P)
        return
    # arc - arc
    J = _circle_circle(_centre(A), A.params["r"], _centre(B), B.params["r"], mid)
    if J is None or np.linalg.norm(J - mid) > max_move:
        J = mid
    ents[i], ents[j] = _set_end(A, ei, J), _set_end(B, ej, J)


def _tangent_neighbours(ents, k, join_tol, max_deg=TAN_DEG, pairs=None):
    """For arc k: {end: (line index, line end, deviation deg)} of joined lines within
    ``max_deg`` of tangency. ``pairs`` may pass precomputed geom.endpoint_pairs."""
    out = {}
    e = ents[k]
    for a, b, _ in (pairs if pairs is not None else geom.endpoint_pairs(ents, join_tol)):
        for (i, ei), (j, ej) in ((a, b), (b, a)):
            if i != k or ents[j].op != "line":
                continue
            ang = e.params["a0"] if ei == 0 else e.params["a1"]
            t = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
            _, d = _line_pd(ents[j])
            dev = math.degrees(math.acos(min(1.0, abs(float(t @ d)))))
            if dev <= max_deg:
                out[ei] = (j, ej, dev)
    return out


def _fillet(ents, k, nb, r_new=None):
    """Rebuild arc k tangent to its line neighbours ``nb`` ({end: (j, ej, dev)}). In place."""
    e = ents[k]
    c, r = _centre(e), e.params["r"] if r_new is None else r_new
    lines = {end: _line_pd(ents[j]) for end, (j, _, _) in nb.items()}
    if len(nb) == 2:
        (p1, d1), (p2, d2) = lines[0], lines[1]
        n1, n2 = np.array([-d1[1], d1[0]]), np.array([-d2[1], d2[0]])
        s1 = 1.0 if float(n1 @ (c - p1)) >= 0 else -1.0
        s2 = 1.0 if float(n2 @ (c - p2)) >= 0 else -1.0
        if abs(_cross(d1, d2)) < PARALLEL_SIN:
            # (nearly) parallel lines: the offset-line intersection is ill-conditioned, so the
            # centre is the current centre projected onto the bisector of the two lines (the
            # mid line for exactly parallel ones) and r its distance to them
            e1 = d1 if float(d1 @ d2) >= 0 else -d1
            b = e1 + d2
            b /= max(float(np.linalg.norm(b)), 1e-12)
            # a point on the bisector: the midpoint of the feet of c on both lines
            f1 = p1 + float((c - p1) @ d1) * d1
            f2 = p2 + float((c - p2) @ d2) * d2
            m = 0.5 * (f1 + f2)
            c = m + float((c - m) @ b) * b
            r = 0.5 * (abs(float(n1 @ (c - p1))) + abs(float(n2 @ (c - p2))))
        else:
            q1, q2 = p1 + s1 * r * n1, p2 + s2 * r * n2
            den = _cross(d1, d2)
            c = q1 + (_cross(q2 - q1, d2) / den) * d1
    elif len(nb) == 1:
        end = next(iter(nb))
        p, d = lines[end]
        n = np.array([-d[1], d[0]])
        delta = float(n @ (c - p))
        c = c + ((1.0 if delta >= 0 else -1.0) * r - delta) * n
    q = dict(e.params, cx=float(c[0]), cy=float(c[1]), r=float(r))
    ents[k] = type(e)("arc", q)
    for end, (j, ej, _) in nb.items():
        p, d = lines[end]
        foot = p + float((c - p) @ d) * d
        ents[k] = _set_end(ents[k], end, foot)
        P = endpoints(ents[k])[end]
        ents[j] = _set_end(ents[j], ej, P)


# ------------------------------------------------------------ snap kinds

def _axis_dev(e) -> float:
    """Signed deviation (deg) of a line from the nearest multiple of 90 deg, in (-45, 45]."""
    p = e.params
    ang = math.degrees(math.atan2(p["y2"] - p["y1"], p["x2"] - p["x1"]))
    return (ang + 45.0) % 90.0 - 45.0


def axis_frame(ents) -> float:
    """Dominant frame rotation (deg): length-weighted median deviation of the near-axis lines,
    0 when it is under FRAME_MIN_DEG (an unrotated drawing snaps to true horizontal/vertical)."""
    dv, wt = [], []
    for e in ents:
        if e.op == "line":
            d = _axis_dev(e)
            if abs(d) <= AXIS_DEG + 1.0:
                dv.append(d)
                wt.append(geom.length(e))
    if not dv:
        return 0.0
    order = np.argsort(dv)
    cw = np.cumsum(np.array(wt)[order])
    th = float(np.array(dv)[order][np.searchsorted(cw, 0.5 * cw[-1])])
    return 0.0 if abs(th) < FRAME_MIN_DEG else round(th, 4)


def snap_axis(ents, ids, ctx, value=None):
    """Lines within AXIS_DEG of the axis frame (rotated by ``value`` deg, default 0) become
    exactly parallel / perpendicular to it, rotating about their mid points."""
    th = float(value or 0.0)
    out = list(ents)
    for i in ids:
        e = out[i]
        if e.op != "line":
            raise ValueError(f"axis: entity {i} is not a line")
        rel = _axis_dev(e) - th
        rel = (rel + 45.0) % 90.0 - 45.0
        if abs(rel) > AXIS_DEG:
            raise ValueError(f"axis: line {i} is {rel:.1f} deg off the axis frame")
        p = dict(e.params)
        if th == 0.0:  # exact floats for the common case
            ang = math.degrees(math.atan2(p["y2"] - p["y1"], p["x2"] - p["x1"])) % 180.0
            if min(ang, 180 - ang) <= 45:
                p["y1"] = p["y2"] = 0.5 * (p["y1"] + p["y2"])
            else:
                p["x1"] = p["x2"] = 0.5 * (p["x1"] + p["x2"])
        else:
            a, b = np.array([p["x1"], p["y1"]]), np.array([p["x2"], p["y2"]])
            m, L = 0.5 * (a + b), float(np.linalg.norm(b - a))
            t = math.radians(math.degrees(math.atan2(*(b - a)[::-1])) - rel)
            d = np.array([math.cos(t), math.sin(t)]) * L / 2
            p.update(x1=float(m[0] - d[0]), y1=float(m[1] - d[1]), x2=float(m[0] + d[0]), y2=float(m[1] + d[1]))
        out[i] = type(e)("line", p)
    return out


def snap_weld(ents, ids, ctx, value=None):
    out = list(ents)
    ids = [i for i in ids if out[i].op in ("line", "arc")]
    for (i, ei), (j, ej), _ in geom.endpoint_pairs(out, ctx.join_tol, ids):
        _weld_pair(out, i, ei, j, ej, 3 * ctx.join_tol)
    return out


def snap_tangent(ents, ids, ctx, value=None):
    out = list(ents)
    for k in ids:
        if out[k].op != "arc":
            raise ValueError(f"tangent: entity {k} is not an arc")
        nb = _tangent_neighbours(out, k, ctx.join_tol)
        if nb:
            _fillet(out, k, nb)
    return snap_weld(out, range(len(out)), ctx)


def snap_equal_radius(ents, ids, ctx, value=None):
    out = list(ents)
    rs = [out[i].params["r"] for i in ids if out[i].op in ("arc", "circle")]
    if len(rs) != len(ids):
        raise ValueError("equal_radius: ids must be arcs or circles")
    r = float(np.median(rs)) if value is None else float(value)
    if any(abs(x - r) > 2 * RAD_REL * r for x in rs):
        raise ValueError("equal_radius: radii are not near-equal")
    for i in ids:
        e = out[i]
        if e.op == "circle":
            out[i] = type(e)("circle", dict(e.params, r=r))
        else:
            nb = _tangent_neighbours(out, i, ctx.join_tol, max_deg=0.01)
            if len(nb) == 2:
                _fillet(out, i, nb, r_new=r)
            else:
                out[i] = type(e)("arc", dict(e.params, r=r))
    return snap_weld(out, range(len(out)), ctx)


def snap_concentric(ents, ids, ctx, value=None):
    out = list(ents)
    arcs = [i for i in ids if out[i].op == "arc"]
    pts = np.array([_centre(out[i]) for i in (arcs or ids)])
    c = pts.mean(axis=0)
    for i in ids:
        if np.linalg.norm(_centre(out[i]) - c) > 2 * ctx.centre_tol:
            raise ValueError("concentric: centres are not near-coincident")
    for i in ids:
        if out[i].op == "circle":
            out[i] = type(out[i])("circle", dict(out[i].params, cx=float(c[0]), cy=float(c[1])))
    return out


def snap_close(ents, ids, ctx, value=None):
    """Last resort for joints still open after weld and tangent (a line a few degrees off
    tangent to its arc, e.g. in perspective): the line end moves onto the arc end, a kink
    below the joint tolerance, so every loop is closed. Line-line gaps meet at their midpoint.
    (Bending the arc through the line ends instead keeps the lines exact but lowered the
    closed-loop rate on the development seeds; see docs/results/m1-E-trackb.md.)"""
    out = list(ents)
    ids = [i for i in ids if out[i].op in ("line", "arc")]
    for (i, ei), (j, ej), d in geom.endpoint_pairs(out, ctx.join_tol, ids):
        if d <= EXACT:
            continue
        A, B = out[i], out[j]
        if A.op == "arc" and B.op == "line":
            i, ei, j, ej, A, B = j, ej, i, ei, B, A
        if A.op == "line" and B.op == "arc":
            out[i] = _set_end(A, ei, endpoints(B)[ej])
        elif A.op == "line" and B.op == "line":
            m = 0.5 * (endpoints(A)[ei] + endpoints(B)[ej])
            out[i], out[j] = _set_end(A, ei, m), _set_end(B, ej, m)
    return out


SNAPS = {"axis": snap_axis, "weld": snap_weld, "tangent": snap_tangent,
         "equal_radius": snap_equal_radius, "concentric": snap_concentric, "close": snap_close}


def apply_snap(ents, kind: str, ids, ctx: SnapContext, value=None) -> list:
    if kind not in SNAPS:
        raise ValueError(f"unknown snap kind {kind!r}")
    ids = [int(i) for i in ids]
    if any(i < 0 or i >= len(ents) for i in ids):
        raise ValueError("snap: entity index out of range")
    if not ids:
        raise ValueError("snap: no ids")
    return SNAPS[kind](ents, ids, ctx, value)


# ------------------------------------------------------------ what is still to snap

def _clusters(vals: list[tuple[int, float]], rel: float):
    vals = sorted(vals, key=lambda t: t[1])
    groups, cur = [], []
    for i, v in vals:
        if cur and v > cur[0][1] * (1 + rel):
            groups.append(cur)
            cur = []
        cur.append((i, v))
    if cur:
        groups.append(cur)
    return [g for g in groups if len(g) >= 2]


def find_pending(ents, ctx: SnapContext) -> dict:
    """Snaps that would still change something: {kind: [{"ids": [...], "value": v|None}]}."""
    out = {k: [] for k in KINDS_ORDER}
    th = axis_frame(ents)
    ax = []
    for i, e in enumerate(ents):
        if e.op == "line":
            rel = (_axis_dev(e) - th + 45.0) % 90.0 - 45.0
            if 1e-7 < abs(rel) <= AXIS_DEG:
                ax.append(i)
    if ax:
        out["axis"].append({"ids": ax, "value": th if th else None})
    curves = [i for i, e in enumerate(ents) if e.op in ("line", "arc")]
    pairs = geom.endpoint_pairs(ents, ctx.join_tol, curves)
    if any(d > EXACT for _, _, d in pairs):
        out["weld"].append({"ids": curves, "value": None})
        if any(d > EXACT and "line" in (ents[a[0]].op, ents[b[0]].op) for a, b, d in pairs):
            out["close"].append({"ids": curves, "value": None})
    tan = []
    for k, e in enumerate(ents):
        if e.op == "arc":
            nb = _tangent_neighbours(ents, k, ctx.join_tol, pairs=pairs)
            gaps = [np.linalg.norm(endpoints(e)[end] - endpoints(ents[j])[ej]) for end, (j, ej, _) in nb.items()]
            if any(dev > 1e-4 for _, _, dev in nb.values()) or any(g > EXACT for g in gaps):
                tan.append(k)
    if tan:
        out["tangent"].append({"ids": tan, "value": None})
    circles = [(i, e.params["r"]) for i, e in enumerate(ents) if e.op == "circle"]
    fillets = [(i, e.params["r"]) for i, e in enumerate(ents)
               if e.op == "arc" and len(_tangent_neighbours(ents, i, ctx.join_tol, pairs=pairs)) == 2]
    for vals in (circles, fillets):
        for g in _clusters(vals, RAD_REL):
            rs = [v for _, v in g]
            if max(rs) - min(rs) > EXACT:
                out["equal_radius"].append({"ids": [i for i, _ in g], "value": float(np.median(rs))})
    cen = [(i, _centre(e)) for i, e in enumerate(ents) if e.op in ("arc", "circle")]
    used = set()
    for a, (i, ci) in enumerate(cen):
        if i in used:
            continue
        grp = [i] + [j for j, cj in cen[a + 1:] if j not in used and np.linalg.norm(cj - ci) <= ctx.centre_tol]
        if len(grp) < 2 or not any(ents[j].op == "circle" for j in grp):
            continue
        used.update(grp)
        arcs = [j for j in grp if ents[j].op == "arc"]
        target = np.array([_centre(ents[j]) for j in (arcs or grp)]).mean(axis=0)
        if any(np.linalg.norm(_centre(ents[j]) - target) > EXACT for j in grp if ents[j].op == "circle"):
            out["concentric"].append({"ids": grp, "value": None})
    return {k: v for k, v in out.items() if v}
