"""2D entity helpers for Track B (mm, Y up, degrees, arcs counter-clockwise a0 -> a1).

Entities are ``Action`` objects with op ``line`` {x1,y1,x2,y2}, ``arc`` {cx,cy,r,a0,a1}
or ``circle`` {cx,cy,r}. Everything here is pure numpy.
"""
from __future__ import annotations

import math

import numpy as np

from ._compat import Action

ENTITY_OPS = ("line", "arc", "circle")


def norm_deg(a: float) -> float:
    a = math.fmod(float(a), 360.0)
    return a + 360.0 if a < 0 else a


def sweep_deg(a0: float, a1: float) -> float:
    s = norm_deg(a1 - a0)
    return 360.0 if s < 1e-9 else s


def arc_point(cx, cy, r, a_deg) -> np.ndarray:
    t = math.radians(a_deg)
    return np.array([cx + r * math.cos(t), cy + r * math.sin(t)])


def line(x1, y1, x2, y2) -> Action:
    return Action("line", {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)})


def arc(cx, cy, r, a0, a1) -> Action:
    return Action("arc", {"cx": float(cx), "cy": float(cy), "r": float(r), "a0": norm_deg(a0), "a1": norm_deg(a1)})


def circle(cx, cy, r) -> Action:
    return Action("circle", {"cx": float(cx), "cy": float(cy), "r": float(r)})


def endpoints(e) -> list[np.ndarray]:
    """[start, end] for line/arc (arc start = a0), [] for circle."""
    p = e.params
    if e.op == "line":
        return [np.array([p["x1"], p["y1"]], float), np.array([p["x2"], p["y2"]], float)]
    if e.op == "arc":
        return [arc_point(p["cx"], p["cy"], p["r"], p["a0"]), arc_point(p["cx"], p["cy"], p["r"], p["a1"])]
    return []


def length(e) -> float:
    p = e.params
    if e.op == "line":
        return math.hypot(p["x2"] - p["x1"], p["y2"] - p["y1"])
    if e.op == "arc":
        return math.radians(sweep_deg(p["a0"], p["a1"])) * p["r"]
    if e.op == "circle":
        return 2 * math.pi * p["r"]
    return 0.0


def sample(e, step: float) -> np.ndarray:
    """Points along an entity, spacing <= step (mm). Shape (n, 2)."""
    p = e.params
    if e.op == "line":
        a, b = np.array([p["x1"], p["y1"]]), np.array([p["x2"], p["y2"]])
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / max(step, 1e-9))) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        return a * (1 - t) + b * t
    if e.op in ("arc", "circle"):
        if e.op == "arc":
            a0, sw = math.radians(p["a0"]), math.radians(sweep_deg(p["a0"], p["a1"]))
        else:
            a0, sw = 0.0, 2 * math.pi
        n = max(3, int(math.ceil(sw * p["r"] / max(step, 1e-9))) + 1)
        t = a0 + np.linspace(0.0, sw, n)
        return np.stack([p["cx"] + p["r"] * np.cos(t), p["cy"] + p["r"] * np.sin(t)], axis=1)
    return np.zeros((0, 2))


def map_entity(e, fn, rscale: float | None = None) -> Action:
    """Apply a point map ``fn(np.array([x, y])) -> np.array`` to an entity.

    For arcs and circles the centre is mapped and the radius scaled by ``rscale``
    (estimated from the map when None); arc angles follow the mapped end points.
    """
    p = e.params
    if e.op == "line":
        a, b = fn(np.array([p["x1"], p["y1"]])), fn(np.array([p["x2"], p["y2"]]))
        return line(a[0], a[1], b[0], b[1])
    c = np.array([p["cx"], p["cy"]], float)
    c2 = fn(c)
    if rscale is None:
        d = 1e-3 * max(p["r"], 1.0)
        rscale = 0.5 * (np.linalg.norm(fn(c + [d, 0]) - c2) + np.linalg.norm(fn(c + [0, d]) - c2)) / d
    r2 = p["r"] * rscale
    if e.op == "circle":
        return circle(c2[0], c2[1], r2)
    s, t = endpoints(e)
    s2, t2 = fn(s), fn(t)
    a0 = math.degrees(math.atan2(s2[1] - c2[1], s2[0] - c2[0]))
    a1 = math.degrees(math.atan2(t2[1] - c2[1], t2[0] - c2[0]))
    return arc(c2[0], c2[1], r2, a0, a1)


def rotate_entities(ents, angle_deg: float, center) -> list:
    c = np.asarray(center, float)
    t = math.radians(angle_deg)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return [map_entity(e, lambda q: R @ (q - c) + c, 1.0) for e in ents]


def bounds(ents) -> tuple[float, float, float, float]:
    pts = [sample(e, 1e9 if e.op == "line" else 0.5) for e in ents]
    pts = np.concatenate(pts) if pts else np.zeros((1, 2))
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def point_to_entity_dist(pts: np.ndarray, e) -> np.ndarray:
    """Euclidean distance from points (n,2) to an entity."""
    p = e.params
    pts = np.asarray(pts, float)
    if e.op == "line":
        a, b = np.array([p["x1"], p["y1"]]), np.array([p["x2"], p["y2"]])
        d = b - a
        L2 = float(d @ d)
        t = np.clip(((pts - a) @ d) / L2, 0, 1) if L2 > 0 else np.zeros(len(pts))
        return np.linalg.norm(pts - (a + t[:, None] * d), axis=1)
    c = np.array([p["cx"], p["cy"]])
    v = pts - c
    rad = np.linalg.norm(v, axis=1)
    dc = np.abs(rad - p["r"])
    if e.op == "circle":
        return dc
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    inside = np.array([norm_deg(a - p["a0"]) <= sweep_deg(p["a0"], p["a1"]) + 1e-9 for a in ang])
    s, t = endpoints(e)
    de = np.minimum(np.linalg.norm(pts - s, axis=1), np.linalg.norm(pts - t, axis=1))
    return np.where(inside, dc, de)


# ------------------------------------------------------------------ loops

def endpoint_pairs(ents, tol: float, ids=None) -> list[tuple[tuple[int, int], tuple[int, int], float]]:
    """Mutual-nearest endpoint pairs between different entities within ``tol``.

    Returns [((i, end_i), (j, end_j), dist)], end 0 = start, 1 = end.
    """
    ids = range(len(ents)) if ids is None else ids
    nodes, pts = [], []
    for i in ids:
        for k, q in enumerate(endpoints(ents[i])):
            nodes.append((i, k))
            pts.append(q)
    if len(pts) < 2:
        return []
    P = np.array(pts)
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    owner = np.array([n[0] for n in nodes])
    D[owner[:, None] == owner[None, :]] = np.inf
    pairs, used = [], set()
    order = np.argsort(D, axis=None)
    for flat in order:
        a, b = divmod(int(flat), len(nodes))
        if D[a, b] > tol:
            break
        if a in used or b in used or a > b:
            continue
        used.update((a, b))
        pairs.append((nodes[a], nodes[b], float(D[a, b])))
    return pairs


def chain_loops(ents, tol: float) -> list[dict]:
    """Group entities into chains/loops by joined endpoints.

    Returns [{"ids": [...], "order": [(idx, forward), ...], "closed": bool, "max_gap": float}].
    Circles are single closed loops.
    """
    curve_ids = [i for i, e in enumerate(ents) if e.op in ("line", "arc")]
    pairs = endpoint_pairs(ents, tol, curve_ids)
    link = {}
    for a, b, d in pairs:
        link[a] = (b, d)
        link[b] = (a, d)
    loops, seen = [], set()
    for i, e in enumerate(ents):
        if e.op == "circle":
            loops.append({"ids": [i], "order": [(i, True)], "closed": True, "max_gap": 0.0})
    for i in curve_ids:
        if i in seen:
            continue
        # walk backwards to a chain start (or around a loop)
        start, fwd = i, True
        cur, cur_fwd, steps = i, True, 0
        while True:
            entry = (cur, 0 if cur_fwd else 1)  # the end we entered from
            if entry not in link or steps > len(ents):
                break
            (j, ej), _ = link[entry]
            nxt_fwd = ej == 1  # entering j at its end means walking j backwards... see below
            cur, cur_fwd = j, nxt_fwd
            steps += 1
            if cur == i:
                break
            start, fwd = cur, cur_fwd
        order, gaps, closed = [], [], False
        cur, cur_fwd = start, fwd
        while True:
            order.append((cur, cur_fwd))
            seen.add(cur)
            exit_end = (cur, 1 if cur_fwd else 0)
            if exit_end not in link:
                break
            (j, ej), d = link[exit_end]
            gaps.append(d)
            if j == start:
                closed = True
                break
            if j in seen:
                break
            cur, cur_fwd = j, ej == 0
        loops.append({"ids": [o[0] for o in order], "order": order, "closed": closed,
                      "max_gap": max(gaps) if gaps else 0.0})
    return loops
