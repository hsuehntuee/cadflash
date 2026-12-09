"""Vectorised 2D inside tests for Track A profiles.

All functions take coordinate arrays ``u``, ``v`` (any broadcastable shapes, mm) and a
profile dict, and return a bool array.

Rounded profiles:
- rect: exact rounded-box signed distance (corner radius clipped to min(w, h) / 2).
- polygon (3..16 points, simple, may be concave; decision 0017): the polygon's edges are offset
  inward by ``corner_r`` (each vertex of the inner polygon is the intersection of its two offset
  neighbour edges), and a point is inside when it is inside that inner polygon or within
  ``corner_r`` of its boundary. This is the morphological opening of the polygon by a disk:
  every convex corner is rounded with radius ``corner_r`` and every concave (reflex) corner stays
  sharp. A CAD vertical-edge fillet would round concave corners too; the DSL defines
  ``corner_r`` on convex corners only (decision 0017); exact kernels and code generators must
  follow the same definition.
  When the radius is so large that the inner polygon degenerates (non-positive area or
  self-intersecting), the profile stays sharp.

Point-in-polygon uses the crossing-number (even-odd) rule, which is exact for any simple
polygon, convex or not. ``profile_bounds`` of a polygon is the bounding box of its points; corner
rounding only removes area, so the box stays valid.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["inside", "inside_rect", "inside_circle", "inside_polygon", "profile_bounds", "polygon_area"]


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


def _inner_polygon(pts: np.ndarray, r: float) -> np.ndarray:
    """Offset each edge of a CCW polygon inward by r and intersect neighbours."""
    n = len(pts)
    out = np.empty_like(pts)
    normals = []
    for i in range(n):
        d = pts[(i + 1) % n] - pts[i]
        L = math.hypot(*d) or 1.0
        normals.append(np.array([-d[1], d[0]]) / L)  # inward normal for CCW
    for i in range(n):
        n0, n1 = normals[i - 1], normals[i]
        # point p with (p - pts[i]) . n0 = r and (p - pts[i]) . n1 = r
        m = np.array([n0, n1])
        det = np.linalg.det(m)
        if abs(det) < 1e-9:
            out[i] = pts[i] + r * n1
        else:
            out[i] = pts[i] + np.linalg.solve(m, np.array([r, r]))
    return out


def _simple(pts: np.ndarray) -> bool:
    from .ops import polygon_is_simple

    return polygon_is_simple(pts.tolist())


def inside_polygon(u, v, p: dict) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    pts = np.asarray(p["points"], dtype=np.float64)
    if polygon_area(pts) < 0:
        pts = pts[::-1].copy()
    r = float(p.get("corner_r", 0.0) or 0.0)
    if r <= 0:
        return _crossing(u, v, pts)
    inner = _inner_polygon(pts, r)
    if polygon_area(inner) <= 0 or not _simple(inner):  # radius too large for this polygon: keep it sharp
        return _crossing(u, v, pts)
    inn = _crossing(u, v, inner)
    d2 = np.full(np.broadcast(u, v).shape, np.inf)
    n = len(inner)
    for i in range(n):
        d2 = np.minimum(d2, _seg_dist2(u, v, inner[i], inner[(i + 1) % n]))
    return inn | (d2 <= r * r)


def inside(u, v, profile: dict) -> np.ndarray:
    t = profile["type"]
    if t == "rect":
        return inside_rect(u, v, profile)
    if t == "circle":
        return inside_circle(u, v, profile)
    if t == "polygon":
        return inside_polygon(u, v, profile)
    raise ValueError(f"unknown profile type {t!r}")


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
