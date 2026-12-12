"""Vectorised 2D inside tests for Track A profiles.

All functions take coordinate arrays ``u``, ``v`` (any broadcastable shapes, mm) and a
profile dict, and return a bool array.

Rounded profiles:
- rect: exact rounded-box signed distance (corner radius clipped to min(w, h) / 2).
- polygon (3..64 points, simple, may be concave): ``corner_r`` is the morphological opening by a
  disk of that radius (decision 0021): erode by r, then dilate by r. Convex corners are rounded
  with radius r, concave corners stay sharp, parts narrower than 2r disappear, and the result is
  never larger than the polygon. When the erosion is empty (r above the polygon's inradius) the
  profile stays sharp. The test is exact (see :func:`opening_pieces`); the mesh kernel and both
  code generators compute the same set.

Revolve (M4, contract K22): ``inside_revolve(r, h, points)`` is the same crossing-number test in
the (radius, height) half-plane: a sample point is inside the revolved solid when its distance to
the axis and its coordinate along the axis lie in the profile polygon.

Point-in-polygon uses the crossing-number (even-odd) rule, which is exact for any simple
polygon, convex or not. ``profile_bounds`` of a polygon is the bounding box of its points; corner
rounding only removes area, so the box stays valid.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

__all__ = ["inside", "inside_rect", "inside_circle", "inside_polygon", "profile_bounds", "polygon_area",
           "opening_pieces", "opened_polygon_inside", "rounding_applies", "inside_revolve", "revolve_extent"]


def inside_circle(u, v, p: dict) -> np.ndarray:
    du = np.asarray(u, dtype=np.float64) - float(p["cx"])
    dv = np.asarray(v, dtype=np.float64) - float(p["cy"])
    r = float(p["r"])
    return du * du + dv * dv <= r * r


def inside_rect(u, v, p: dict) -> np.ndarray:
    du = np.asarray(u, dtype=np.float64) - float(p["cx"])
    dv = np.asarray(v, dtype=np.float64) - float(p["cy"])
    rot = float(p.get("rot", 0.0) or 0.0)
    if rot:
        c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        du, dv = c * du + s * dv, -s * du + c * dv
    hw, hh = float(p["w"]) / 2.0, float(p["h"]) / 2.0
    r = min(float(p.get("corner_r", 0.0) or 0.0), hw, hh)
    if r <= 0:
        return (np.abs(du) <= hw) & (np.abs(dv) <= hh)
    qx = np.abs(du) - (hw - r)
    qy = np.abs(dv) - (hh - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    sdf = outside + np.minimum(np.maximum(qx, qy), 0.0) - r
    return sdf <= 0.0


def polygon_area(pts) -> float:
    a = np.asarray(pts, dtype=np.float64)
    x, y = a[:, 0], a[:, 1]
    xr = np.concatenate((x[1:], x[:1]))  # == np.roll(x, -1)
    yr = np.concatenate((y[1:], y[:1]))
    return 0.5 * float(np.sum(x * yr - xr * y))


def _crossing(u, v, pts: np.ndarray) -> np.ndarray:
    """Crossing-number point-in-polygon test (even-odd rule).

    Fast path for a grid (``u`` a column, ``v`` an ascending row, the executor's layout): an edge
    only touches the rows with min(y0, y1) <= v < max(y0, y1), found by binary search; the
    arithmetic per element is the same as in the general path, so results are identical."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    n = len(pts)
    if (u.ndim == 2 and v.ndim == 2 and u.shape[1] == 1 and v.shape[0] == 1 and v.shape[1] > 1
            and u.shape[0] > 1 and bool(np.all(v[0, 1:] >= v[0, :-1])) and bool(np.all(u[1:, 0] >= u[:-1, 0]))):
        uu, vv = u[:, 0], v[0]
        nu, nv = len(uu), len(vv)
        P = np.asarray(pts, dtype=np.float64)
        Q = np.roll(P, -1, axis=0)
        keep = P[:, 1] != Q[:, 1]
        x0, y0 = P[keep, 0:1], P[keep, 1:2]
        x1, y1 = Q[keep, 0:1], Q[keep, 1:2]
        V = vv[None, :]
        cond = (y0 > V) != (y1 > V)  # (edges, rows)
        if not cond.any():
            return np.zeros((nu, nv), dtype=bool)
        xint = x0 + (V - y0) * (x1 - x0) / (y1 - y0)
        e, r = np.nonzero(cond)
        # u < xint  <=>  index < searchsorted(uu, xint, "left") because uu is ascending
        sidx = np.searchsorted(uu, xint[e, r], "left")
        cnt = np.bincount(sidx * nv + r, minlength=(nu + 1) * nv).reshape(nu + 1, nv)
        suffix = np.cumsum(cnt[::-1], axis=0)[::-1]  # suffix[i] = crossings with index >= i
        return (suffix[1:] & 1).astype(bool)
    inside = np.zeros(np.broadcast(u, v).shape, dtype=bool)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        if y0 == y1:
            continue
        cond = (y0 > v) != (y1 > v)
        xint = x0 + (v - y0) * (x1 - x0) / (y1 - y0)
        inside ^= cond & (u < xint)
    return inside


def _seg_dist2(u, v, a, b) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    if denom == 0.0:
        return (u - a[0]) ** 2 + (v - a[1]) ** 2
    t = np.clip(((u - a[0]) * ab[0] + (v - a[1]) * ab[1]) / denom, 0.0, 1.0)
    px = a[0] + t * ab[0]
    py = a[1] + t * ab[1]
    return (u - px) ** 2 + (v - py) ** 2


def _seg_dist2_many(u, v, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared distance from points (u, v) (same shape) to the nearest of the segments A[k]->B[k]."""
    best = np.full(np.broadcast(u, v).shape, np.inf)
    for a, b in zip(A, B):
        best = np.minimum(best, _seg_dist2(u, v, a, b))
    return best


# ---------------------------------------------------------------- rounded polygons (decision 0021)
#
# corner_r on a polygon is the morphological opening O = (P erode D_r) dilate D_r. The erosion E is
# the set of points of P at distance >= r from the polygon's boundary. Its boundary consists of
# pieces of the edges offset inward by r and of arcs of radius r around vertices (the reflex ones).
# ``opening_pieces`` finds those pieces exactly: every candidate (offset edge, circle around a
# vertex) is cut at its intersections with the boundaries of the other edges' r-capsules and with
# the polygon, and each sub-piece is kept when its midpoint is inside P and at distance >= r from
# every edge. Then a point p is in O exactly when p is in E or within r of a boundary piece of E.

_REL_TOL = 1e-9


def _norm_poly(points) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if polygon_area(pts) < 0:
        pts = pts[::-1].copy()
    return pts


def _edges_dist2(X: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(k,) squared distance from points X (k, 2) to the nearest segment A[j]->B[j] (broadcast)."""
    D = B - A
    dd = np.einsum("ij,ij->i", D, D)
    dd[dd == 0] = 1e-300
    W = X[:, None, :] - A[None, :, :]
    t = np.clip(np.einsum("kij,ij->ki", W, D) / dd, 0.0, 1.0)
    R = W - t[:, :, None] * D[None, :, :]
    return np.einsum("kij,kij->ki", R, R).min(axis=1)


def _inside_poly_pts(X: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Crossing-number test of points X (k, 2), vectorised over the edges."""
    x, y = X[:, 0:1], X[:, 1:2]
    x0, y0, x1, y1 = A[:, 0], A[:, 1], B[:, 0], B[:, 1]
    cond = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (np.count_nonzero(cond & (x < xint), axis=1) & 1).astype(bool)


def _in_erosion(X: np.ndarray, A: np.ndarray, B: np.ndarray, r: float, tol: float) -> np.ndarray:
    ok = _edges_dist2(X, A, B) >= (r - tol) ** 2 if tol else _edges_dist2(X, A, B) >= r * r
    if ok.any():
        ok &= _inside_poly_pts(X, A, B)
    return ok


def _runs(keep: np.ndarray, cuts: np.ndarray):
    """Merge consecutive kept sub-intervals [cuts[k], cuts[k+1]] into (lo, hi) runs."""
    out = []
    lo = None
    for k, kp in enumerate(keep):
        if kp and lo is None:
            lo = cuts[k]
        elif not kp and lo is not None:
            out.append((lo, cuts[k]))
            lo = None
    if lo is not None:
        out.append((lo, cuts[len(keep)]))
    return out


def _uniq_cuts(vals: np.ndarray, lo: float, hi: float, eps: float) -> np.ndarray:
    vals = vals[np.isfinite(vals)]
    v = np.concatenate((vals[(vals > lo) & (vals < hi)], [lo, hi]))
    v.sort()
    return v[np.concatenate(([True], np.diff(v) > eps))]


def _acos_pairs(center: np.ndarray, x: np.ndarray) -> np.ndarray:
    ok = np.abs(x) <= 1.0
    h = np.arccos(np.clip(x[ok], -1.0, 1.0))
    c = np.broadcast_to(center, x.shape)[ok]
    return np.concatenate((c - h, c + h))


def opening_pieces(points, r: float):
    """Boundary pieces of the erosion of a polygon by a disk of radius ``r``.

    Returns ``(segments, arcs, area)``: ``segments`` is an (k, 2, 2) array of oriented segments,
    ``arcs`` an (m, 4) array ``(cx, cy, a0, a1)`` of arcs of radius ``r`` from angle a0 to a1 > a0
    (radians, counter-clockwise), and ``area`` the area of the erosion (the segments run with the
    erosion on their left, the arcs clockwise). Pieces that bound no area (two offset edges that
    coincide in a strip exactly 2r wide) are dropped. Exact up to floating point; cached."""
    key = (tuple(map(tuple, np.asarray(points, dtype=np.float64).round(12).tolist())), float(r))
    return _opening_pieces_cached(key)


@lru_cache(maxsize=256)
def _opening_pieces_cached(key):
    pts = _norm_poly(np.asarray(key[0], dtype=np.float64))
    r = float(key[1])
    n = len(pts)
    A = pts
    B = np.roll(pts, -1, axis=0)
    D = B - A
    L = np.hypot(D[:, 0], D[:, 1])
    Ls = np.where(L == 0, 1e-300, L)
    T = D / Ls[:, None]
    N = np.stack([-T[:, 1], T[:, 0]], axis=1)  # inward normals (CCW polygon)
    scale = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), r, 1e-12)
    tol = _REL_TOL * scale
    nudge = 1e-7 * scale
    two_pi = 2 * math.pi
    pieces = []  # (kind, index, cuts)
    mids, sides = [], []
    # ---- offset edges: X(s) = A_i + r N_i + s D_i, s in [0, 1]
    for i in range(n):
        if L[i] == 0:
            continue
        P0, Di = A[i] + r * N[i], D[i]
        dd = float(Di @ Di)
        W = P0 - A  # vertex circles |P0 + s Di - A_j| = r
        bq = 2.0 * (W @ Di)
        cq = np.einsum("ij,ij->i", W, W) - r * r
        disc = bq * bq - 4.0 * dd * cq
        ok = disc >= 0
        sq = np.sqrt(disc[ok])
        cuts = [(-bq[ok] - sq) / (2 * dd), (-bq[ok] + sq) / (2 * dd)]
        dn, bn = N @ Di, np.einsum("ij,ij->i", W, N)
        nz = np.abs(dn) > 1e-15
        for k in (-r, 0.0, r):
            cuts.append((k - bn[nz]) / dn[nz])
        dt, bt = T @ Di, np.einsum("ij,ij->i", W, T)
        nz = np.abs(dt) > 1e-15
        cuts += [(0.0 - bt[nz]) / dt[nz], (L[nz] - bt[nz]) / dt[nz]]
        cu = _uniq_cuts(np.concatenate(cuts), 0.0, 1.0, 1e-12)
        m = (cu[:-1] + cu[1:]) / 2.0
        X = P0 + m[:, None] * Di
        pieces.append(("s", i, cu, len(m)))
        mids.append(X)
        sides.append(X + nudge * N[i])
    # ---- circles of radius r around the vertices: X(t) = v + r (cos t, sin t)
    psiN = np.arctan2(N[:, 1], N[:, 0])
    psiT = np.arctan2(T[:, 1], T[:, 0])
    for jv in range(n):
        v = A[jv]
        Wc = A - v
        dist = np.hypot(Wc[:, 0], Wc[:, 1])
        sel = (dist > 0) & (dist <= 2 * r)
        phi = np.arctan2(Wc[sel, 1], Wc[sel, 0])
        cuts = [_acos_pairs(phi, dist[sel] / (2 * r))]
        bn = np.einsum("ij,ij->i", v - A, N)
        for k in (-r, 0.0, r):
            cuts.append(_acos_pairs(psiN, (k - bn) / r))
        bt = np.einsum("ij,ij->i", v - A, T)
        cuts += [_acos_pairs(psiT, (0.0 - bt) / r), _acos_pairs(psiT, (L - bt) / r)]
        cu = _uniq_cuts(np.mod(np.concatenate(cuts), two_pi), 0.0, two_pi, 1e-12)
        m = (cu[:-1] + cu[1:]) / 2.0
        dirs = np.stack([np.cos(m), np.sin(m)], axis=1)
        pieces.append(("a", jv, cu, len(m)))
        mids.append(v + r * dirs)
        sides.append(v + (r + nudge) * dirs)
    if mids:
        Xm, Xs = np.concatenate(mids), np.concatenate(sides)
        keep_all = _in_erosion(Xm, A, B, r, tol) & _in_erosion(Xs, A, B, r, 0.0)
    segs, arcs = [], []
    at = 0
    for kind, idx, cu, k in pieces:
        keep = keep_all[at:at + k]
        at += k
        runs = _runs(keep, cu)
        if kind == "s":
            P0, Di = A[idx] + r * N[idx], D[idx]
            segs += [[P0 + s0 * Di, P0 + s1 * Di] for s0, s1 in runs]
        else:
            if len(runs) > 1 and runs[0][0] == 0.0 and runs[-1][1] == two_pi:  # wrap around
                runs = [(runs[-1][0], runs[0][1] + two_pi)] + runs[1:-1]
            arcs += [[A[idx][0], A[idx][1], a0, a1] for a0, a1 in runs]
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 2, 2)
    arcs = np.asarray(arcs, dtype=np.float64).reshape(-1, 4)
    area = 0.5 * float(np.sum(segs[:, 0, 0] * segs[:, 1, 1] - segs[:, 1, 0] * segs[:, 0, 1]))
    if len(arcs):
        cx, cy, a0, a1 = arcs.T
        ccw = 0.5 * (r * r * (a1 - a0) + r * (cx * (np.sin(a1) - np.sin(a0)) - cy * (np.cos(a1) - np.cos(a0))))
        area -= float(np.sum(ccw))  # arcs run clockwise around their centre
    segs.flags.writeable = False
    arcs.flags.writeable = False
    return segs, arcs, area


def rounding_applies(points, r: float) -> bool:
    """Whether ``corner_r = r`` changes this polygon: the erosion by ``r`` has positive area.
    When it is empty (the radius is larger than the polygon's inradius) the profile stays sharp
    (decision 0021). Every implementation (voxel executor, mesh kernel, code generators) uses
    this one test."""
    r = float(r or 0.0)
    if r <= 0:
        return False
    pts = _norm_poly(points)
    _, _, area = opening_pieces(pts, r)
    return area > 1e-9 * abs(polygon_area(pts))


def _arc_dist2(u, v, cx, cy, r, a0, a1) -> np.ndarray:
    du = u - cx
    dv = v - cy
    ang = np.mod(np.arctan2(dv, du) - a0, 2 * math.pi)
    on = ang <= (a1 - a0)
    rad = np.hypot(du, dv)
    d_on = (rad - r) ** 2
    e0 = (u - (cx + r * math.cos(a0))) ** 2 + (v - (cy + r * math.sin(a0))) ** 2
    e1 = (u - (cx + r * math.cos(a1))) ** 2 + (v - (cy + r * math.sin(a1))) ** 2
    return np.where(on, d_on, np.minimum(e0, e1))


def opened_polygon_inside(u, v, points, r: float) -> np.ndarray:
    """Exact inside test of the opening of a polygon by a disk of radius ``r`` (decision 0021)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    pts = _norm_poly(points)
    inp = _crossing(u, v, pts)
    if not inp.any():
        return inp
    segs, arcs, _ = opening_pieces(pts, r)
    shape = inp.shape
    U, V = np.broadcast_to(u, shape), np.broadcast_to(v, shape)
    uu, vv = U[inp], V[inp]
    A = pts
    B = np.roll(pts, -1, axis=0)
    r2 = r * r
    ok = _seg_dist2_many(uu, vv, A, B) >= r2  # in the erosion itself
    rest = ~ok
    if rest.any():
        ur, vr = uu[rest], vv[rest]
        best = np.full(ur.shape, np.inf)
        for s in segs:
            best = np.minimum(best, _seg_dist2(ur, vr, s[0], s[1]))
        for cx, cy, a0, a1 in arcs:
            best = np.minimum(best, _arc_dist2(ur, vr, cx, cy, r, a0, a1))
        ok[rest] = best <= r2 * (1 + 1e-12)
    out = np.zeros(shape, dtype=bool)
    out[inp] = ok
    return out


def inside_polygon(u, v, p: dict) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    pts = _norm_poly(p["points"])
    r = float(p.get("corner_r", 0.0) or 0.0)
    if r <= 0 or not rounding_applies(pts, r):  # no radius, or larger than the polygon: sharp
        return _crossing(u, v, pts)
    return opened_polygon_inside(u, v, pts, r)


def inside(u, v, profile: dict) -> np.ndarray:
    t = profile["type"]
    if t == "rect":
        return inside_rect(u, v, profile)
    if t == "circle":
        return inside_circle(u, v, profile)
    if t == "polygon":
        return inside_polygon(u, v, profile)
    raise ValueError(f"unknown profile type {t!r}")


def inside_revolve(r, h, points) -> np.ndarray:
    """Inside test of a revolve profile (contract K22): ``r`` (distance to the axis, >= 0) and
    ``h`` (coordinate along the axis) are broadcastable arrays; ``points`` the ``[r, h]`` polyline.
    Even-odd crossing rule, as for polygon profiles (the orientation does not matter)."""
    pts = np.asarray(points, dtype=np.float64)
    return _crossing(np.asarray(r, dtype=np.float64), np.asarray(h, dtype=np.float64), pts)


def revolve_extent(points) -> tuple[float, float, float]:
    """``(r_max, h_min, h_max)`` of a revolve profile: the solid lies within ``r_max`` of the axis
    and between ``h_min`` and ``h_max`` along it."""
    pts = np.asarray(points, dtype=np.float64)
    return float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max())


def profile_bounds(profile: dict) -> tuple[float, float, float, float]:
    """Axis-aligned (umin, vmin, umax, vmax) of the profile."""
    t = profile["type"]
    if t == "circle":
        cx, cy, r = float(profile["cx"]), float(profile["cy"]), float(profile["r"])
        return cx - r, cy - r, cx + r, cy + r
    if t == "rect":
        cx, cy = float(profile["cx"]), float(profile["cy"])
        hw, hh = float(profile["w"]) / 2, float(profile["h"]) / 2
        rot = math.radians(float(profile.get("rot", 0.0) or 0.0))
        c, s = abs(math.cos(rot)), abs(math.sin(rot))
        eu, ev = c * hw + s * hh, s * hw + c * hh
        return cx - eu, cy - ev, cx + eu, cy + ev
    if t == "polygon":
        a = np.asarray(profile["points"], dtype=np.float64)
        return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())
    raise ValueError(f"unknown profile type {t!r}")
