"""2D profile fitting for the Track A search (index space).

A component is a boolean crop ``comp`` of a slab cross-section; ``off = (i0, j0)`` is the index of
its corner in the full cross-section. Pixel ``(i, j)`` spans ``[i, i+1] x [j, j+1]`` in index
space, so a profile in index coordinates converts to mm with ``origin + coord * pitch``.

Fits (``fit_component``), each scored by the 2D IoU of the rasterised fit against the component:

- ``circle``: centroid and area radius.
- ``rect``: the crop's bounding box.
- ``rect_round``: the crop's bounding box with rounded corners, ``corner_r`` from the area the
  corners miss (``w h - area = (4 - pi) r^2``); tried when the plain rect leaves a small deficit.
  A fully rounded slot is the case ``corner_r = min(w, h) / 2``.
- ``rect_rot``: PCA-rotated rect (only when the rect and the circle fit badly).
- ``polygon``: convex hull of the pixel corners, simplified to at most 8 vertices (M0).
- ``contour``: the component's outer boundary traced in index space, simplified with
  Douglas-Peucker, edges within 3 degrees of an axis snapped to it, consecutive edge lines
  re-intersected; at most 16 vertices, simple and counter-clockwise; may be concave
  (decision 0017). It is only tried when the convex fits leave a gap.

``scale`` (>= 1) is the ratio of a reference length (the part's largest side / 64) to the voxel
pitch: pixel tolerances (contour simplification, minimum areas) are multiplied by it, so a
part seen at 128^3 is simplified like the same part at 64^3 (resolution independence).

``FitCache`` memoises fits by the component's bytes and offset; the scan re-sees the same
components on consecutive steps, so most fits after the first step are cache hits.
"""
from __future__ import annotations

import math

import numpy as np

from .ops import POLYGON_MAX_POINTS, polygon_is_simple
from .profiles import inside

__all__ = ["raster_iou", "fit_component", "trace_boundary", "douglas_peucker_closed", "contour_polygon",
           "simplify_hull", "FitCache", "to_mm", "simplify_loop", "fit_circle"]

AXIS_SNAP_DEG = 3.0
MERGE_DEG = 4.0
# the contour fit is tried only when the convex fits leave a real gap (concave notch)
CONTOUR_MIN_AREA = 12
CONTOUR_MAX_CONVEX = 0.97
# a fitted outline has at most 16 vertices (the DSL allows more, decision 0021; more vertices
# from a voxel boundary are noise, not features)
CONTOUR_MAX_POINTS = min(16, POLYGON_MAX_POINTS)


def raster_iou(prof: dict, comp: np.ndarray, off: tuple[int, int]) -> float:
    """2D IoU between a profile (index coords) rasterised on the crop and the component."""
    a, b = comp.shape
    uu = np.arange(a, dtype=np.float64)[:, None] + (off[0] + 0.5)
    vv = np.arange(b, dtype=np.float64)[None, :] + (off[1] + 0.5)
    if prof["type"] == "circle":
        du = uu - prof["cx"]
        dv = vv - prof["cy"]
        m = du * du + dv * dv <= prof["r"] * prof["r"]
    else:
        m = inside(uu, vv, prof)
    inter = np.count_nonzero(m & comp)
    union = np.count_nonzero(m) + np.count_nonzero(comp) - inter
    return inter / union if union else 0.0


def convex_hull(P: np.ndarray) -> np.ndarray:
    """Convex hull vertices, counter-clockwise, collinear points dropped (Andrew's monotone chain;
    scipy's Qhull opens a temporary file per call on Windows, which costs ~1 ms)."""
    pts = sorted(set(map(tuple, np.asarray(P, dtype=np.float64).tolist())))
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _hull_candidates(comp: np.ndarray) -> np.ndarray:
    """Pixel corners that can be on the convex hull: the outer corners of the first and last
    pixel of every row (column extremes are among them)."""
    rows = np.flatnonzero(comp.any(1))
    first = comp[rows].argmax(1)
    last = comp.shape[1] - 1 - comp[rows, ::-1].argmax(1)
    out = [np.stack([rows, first], 1), np.stack([rows + 1, first], 1),
           np.stack([rows, last + 1], 1), np.stack([rows + 1, last + 1], 1)]
    return np.concatenate(out).astype(np.float64)


def simplify_hull(pts: np.ndarray, max_v: int = 8, min_area: float = 0.25) -> np.ndarray:
    """Drop the vertex spanning the smallest triangle until at most ``max_v`` remain and every
    remaining triangle is at least ``min_area``."""
    p = np.asarray(pts, dtype=np.float64)
    while len(p) > 3:
        a, b, c = np.roll(p, 1, axis=0), p, np.roll(p, -1, axis=0)
        areas = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2
        i = int(np.argmin(areas))
        if len(p) > max_v or areas[i] < min_area:
            p = np.delete(p, i, axis=0)
        else:
            break
    return p


# ---------------------------------------------------------------- contour tracing

# direction codes: 0 = +u, 1 = +v, 2 = -u, 3 = -v
_DIRS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.int64)


def trace_boundary(comp: np.ndarray) -> np.ndarray:
    """Outer boundary of a 4-connected pixel set as a closed, counter-clockwise loop of pixel
    corners (index space of the crop, interior on the left). Collinear corners are kept: the
    result has one vertex per unit boundary edge. Returns an (n, 2) int array."""
    c = np.asarray(comp, dtype=bool)
    p = np.pad(c, 1)
    inner = p[1:-1, 1:-1]
    # unit edges with the interior on the left; start corner and direction per edge
    starts, dirs = [], []
    i, j = np.nonzero(inner & ~p[1:-1, :-2])  # bottom (v-1 outside): (i, j) -> (i+1, j), +u
    starts.append(np.stack([i, j], 1))
    dirs.append(np.zeros(len(i), np.int64))
    i, j = np.nonzero(inner & ~p[2:, 1:-1])  # right (u+1 outside): (i+1, j) -> (i+1, j+1), +v
    starts.append(np.stack([i + 1, j], 1))
    dirs.append(np.ones(len(i), np.int64))
    i, j = np.nonzero(inner & ~p[1:-1, 2:])  # top (v+1 outside): (i+1, j+1) -> (i, j+1), -u
    starts.append(np.stack([i + 1, j + 1], 1))
    dirs.append(np.full(len(i), 2, np.int64))
    i, j = np.nonzero(inner & ~p[:-2, 1:-1])  # left (u-1 outside): (i, j+1) -> (i, j), -v
    starts.append(np.stack([i, j + 1], 1))
    dirs.append(np.full(len(i), 3, np.int64))
    S = np.concatenate(starts)
    D = np.concatenate(dirs)
    if len(S) == 0:
        return np.zeros((0, 2), np.int64)
    W = c.shape[1] + 3
    keys = S[:, 0] * W + S[:, 1]
    E = S + _DIRS[D]
    ekeys = E[:, 0] * W + E[:, 1]
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    pos = np.searchsorted(sk, ekeys)
    nxt = order[pos]
    # a corner where two pixels touch diagonally has two outgoing edges: turn left (hug the
    # current pixel, 4-connectivity)
    dup = np.flatnonzero((pos + 1 < len(sk)) & (sk[np.minimum(pos + 1, len(sk) - 1)] == ekeys))
    for e in dup.tolist():
        a, b = int(order[pos[e]]), int(order[pos[e] + 1])
        left = (int(D[e]) + 1) % 4
        nxt[e] = a if int(D[a]) == left else b
    # start: the bottom edge of the lowest-then-leftmost pixel is on the outer boundary
    bottom = np.flatnonzero(D == 0)
    e0 = int(bottom[np.lexsort((S[bottom, 0], S[bottom, 1]))[0]])
    nx = nxt.tolist()
    idx = [e0]
    e = nx[e0]
    while e != e0 and len(idx) <= len(S):
        idx.append(e)
        e = nx[e]
    loop = S[idx]
    return np.asarray(loop, dtype=np.int64)


def douglas_peucker_closed(pts: np.ndarray, tol: float) -> np.ndarray:
    """Indices of the vertices kept by Douglas-Peucker on a closed loop.

    M4 (package S): every segment is split on its own, so the segments open at one depth are
    measured together in one numpy pass (same distances element by element, the first maximum of
    each segment, ``math.hypot`` for the chord length): the kept set is the one of the segment by
    segment version (tests/track_a/test_speed_m4.py keeps that version as the reference)."""
    n = len(pts)
    if n <= 3:
        return np.arange(n)
    P = np.asarray(pts, dtype=np.float64)
    a = 0
    b = int(np.argmax(np.sum((P - P[0]) ** 2, axis=1)))
    keep = {a, b}
    segs = [(a, b), (b, a + n)]
    while segs:
        segs = [(s, e) for s, e in segs if e - s >= 2]
        if not segs:
            break
        S = np.array([s for s, _ in segs], dtype=np.int64)
        lens = np.array([e - s - 1 for s, e in segs], dtype=np.int64)
        starts = np.cumsum(lens) - lens
        sid = np.repeat(np.arange(len(segs)), lens)
        idx = (np.arange(int(lens.sum())) - starts[sid] + S[sid] + 1) % n
        A = P[S % n]
        d = P[np.array([e for _, e in segs], dtype=np.int64) % n] - A
        L = np.array([math.hypot(x, y) for x, y in d])
        Q = P[idx] - A[sid]
        ds, Ls = d[sid], L[sid]
        flat = Ls == 0
        dist = np.abs(Q[:, 0] * ds[:, 1] - Q[:, 1] * ds[:, 0]) / np.where(flat, 1.0, Ls)
        if flat.any():
            dist[flat] = np.hypot(Q[flat, 0], Q[flat, 1])
        mx = np.maximum.reduceat(dist, starts)
        first = np.full(len(segs), -1, dtype=np.int64)
        at = np.flatnonzero(dist == mx[sid])
        u, i0 = np.unique(sid[at], return_index=True)
        first[u] = at[i0] - starts[u]
        nxt = []
        for q, (s, e) in enumerate(segs):
            if mx[q] > tol:  # a NaN maximum splits nothing, as np.argmax on the segment did
                m = s + 1 + int(first[q])
                keep.add(m % n)
                nxt.append((s, m))
                nxt.append((m, e))
        segs = nxt
    return np.array(sorted(keep), dtype=np.int64)


def _line_fit(Q: np.ndarray):
    """Total least squares line through points: (centroid, unit direction); closed-form 2x2 PCA."""
    c = Q.mean(0)
    if len(Q) < 2:
        return c, np.array([1.0, 0.0])
    X = Q - c
    sxx = float(X[:, 0] @ X[:, 0])
    syy = float(X[:, 1] @ X[:, 1])
    sxy = float(X[:, 0] @ X[:, 1])
    th = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    return c, np.array([math.cos(th), math.sin(th)])


def _intersect(p0, d0, p1, d1):
    det = d0[0] * d1[1] - d0[1] * d1[0]
    if abs(det) < 1e-9:
        return None
    t = ((p1[0] - p0[0]) * d1[1] - (p1[1] - p0[1]) * d1[0]) / det
    return p0 + t * d0


def _fit_segment(mids: np.ndarray, s: int, e: int, tan_snap: float):
    """Line (point, unit direction) through the boundary midpoints s..e (indices mod n); lines
    within the snap angle of an axis become exactly axis-parallel."""
    n = len(mids)
    # the endpoints sit at corners and may belong to the neighbouring edge: fit the interior
    # midpoints when there are enough of them
    idx = np.arange(s + 1, e) % n if e - s >= 4 else np.arange(s, e + 1) % n
    Q = mids[idx]
    c, d = _line_fit(Q)
    if abs(d[1]) <= tan_snap * abs(d[0]):
        return c, np.array([1.0, 0.0])  # c is the mean of the interior midpoints
    if abs(d[0]) <= tan_snap * abs(d[1]):
        return c, np.array([0.0, 1.0])
    return c, d


def _refit_edges(mids: np.ndarray, keep: np.ndarray, snap_deg: float) -> np.ndarray | None:
    """Fit a line to the boundary midpoints of each simplified edge, merge neighbouring edges that
    turn by less than MERGE_DEG, snap near-axis lines to the axis, and intersect consecutive
    lines. Returns the new vertices or None."""
    n = len(mids)
    tan_snap = math.tan(math.radians(snap_deg))
    sin_merge = math.sin(math.radians(MERGE_DEG))
    segs = []
    for q in range(len(keep)):
        s, e = int(keep[q]), int(keep[(q + 1) % len(keep)])
        if e <= s:
            e += n
        segs.append([s, e])
    lines = [_fit_segment(mids, s, e, tan_snap) for s, e in segs]
    changed = True
    while changed and len(segs) > 3:
        changed = False
        for q in range(len(segs)):
            r = (q + 1) % len(segs)
            if abs(lines[q][1][0] * lines[r][1][1] - lines[q][1][1] * lines[r][1][0]) < sin_merge:
                s, e = segs[q][0], segs[r][1]
                # After a wrap merge the first segment can itself straddle index zero.
                # Unwrap by endpoint order, including a second merge with its successor.
                if e <= s:
                    e += n
                seg = [s, e]
                if e - s >= n:
                    continue
                segs[q] = seg
                lines[q] = _fit_segment(mids, s, e, tan_snap)
                del segs[r], lines[r]
                if r == 0:  # keep indices ordered: the merged segment becomes the first one
                    segs.insert(0, segs.pop())
                    lines.insert(0, lines.pop())
                changed = True
                break
    if len(lines) < 3:
        return None
    verts = []
    for q in range(len(lines)):
        p = _intersect(lines[q - 1][0], lines[q - 1][1], lines[q][0], lines[q][1])
        if p is None:
            return None
        verts.append(p)
    return np.asarray(verts)


def _polygon_area(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def contour_polygon(comp: np.ndarray, max_points: int = CONTOUR_MAX_POINTS, snap_deg: float = AXIS_SNAP_DEG,
                    tols=(0.6, 0.9, 1.3, 1.8, 2.6)) -> np.ndarray | None:
    """Concave polygon (crop index coords, CCW, simple, <= max_points) of the component's outer
    boundary, or None when no tolerance gives a valid polygon."""
    loop = trace_boundary(comp)
    if len(loop) < 4:
        return None
    nxt = np.roll(loop, -1, axis=0)
    mids = (loop + nxt) / 2.0  # midpoints of the unit boundary edges
    for tol in tols:
        keep = douglas_peucker_closed(mids, tol)
        if len(keep) < 3:
            continue
        verts = _refit_edges(mids, keep, snap_deg)
        if verts is None or not 3 <= len(verts) <= max_points:
            continue
        # vertices far outside the crop mean a degenerate intersection of almost-parallel lines
        a, b = comp.shape
        if verts[:, 0].min() < -1 or verts[:, 1].min() < -1 or verts[:, 0].max() > a + 1 or verts[:, 1].max() > b + 1:
            continue
        if _polygon_area(verts) <= 0:
            continue
        if not polygon_is_simple(verts.tolist()):
            continue
        return verts
    return None


# ---------------------------------------------------------------- component fits

def fit_component(comp: np.ndarray, off: tuple[int, int], contour: bool = True, scale: float = 1.0) -> list:
    """Return [(kind, profile in index coords, score)] for one component crop."""
    scale = max(1.0, float(scale))
    idx = np.argwhere(comp).astype(np.float64) + 0.5
    area = len(idx)
    mean = idx.mean(0)
    cu, cv = mean + np.array(off, dtype=np.float64)
    out = []
    r = math.sqrt(area / math.pi)
    prof = {"type": "circle", "cx": float(cu), "cy": float(cv), "r": r}
    circle_score = raster_iou(prof, comp, off)
    out.append(("circle", prof, circle_score))
    a, b = comp.shape
    prof = {"type": "rect", "cx": off[0] + a / 2, "cy": off[1] + b / 2, "w": float(a), "h": float(b)}
    rect_score = area / float(a * b)  # the rect is the crop: IoU = area / crop area
    out.append(("rect", prof, rect_score))
    if area >= 12 and 0.75 <= rect_score < 0.9995:
        rr = math.sqrt(max(0.0, (a * b - area) / (4.0 - math.pi)))
        radii = []
        if 0.75 * scale <= rr <= min(a, b) / 2.0 + 1.0:
            radii.append(min(rr, min(a, b) / 2.0))
        if max(a, b) >= 1.5 * min(a, b) and rect_score < 0.97:  # a fully rounded slot
            radii.append(min(a, b) / 2.0)
        for i, r_ in enumerate(radii):
            if i and abs(r_ - radii[0]) < 0.25:
                continue
            prof = {"type": "rect", "cx": off[0] + a / 2, "cy": off[1] + b / 2, "w": float(a), "h": float(b),
                    "corner_r": float(r_)}
            out.append(("rect_round", prof, raster_iou(prof, comp, off)))
    if area >= 6 and rect_score < 0.97 and circle_score < 0.97:
        c = idx - mean
        cov = c.T @ c / area
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, 1]
        ang = math.degrees(math.atan2(major[1], major[0]))
        ang = (ang + 90) % 180 - 90
        if 3 < abs(ang) < 87:
            ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            pu = c[:, 0] * ca + c[:, 1] * sa
            pv = -c[:, 0] * sa + c[:, 1] * ca
            w = pu.max() - pu.min() + 1.0
            h = pv.max() - pv.min() + 1.0
            mu, mv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
            ccu = cu + mu * ca - mv * sa
            ccv = cv + mu * sa + mv * ca
            prof = {"type": "rect", "cx": float(ccu), "cy": float(ccv), "w": float(w), "h": float(h), "rot": ang}
            out.append(("rect_rot", prof, raster_iou(prof, comp, off)))
        best_convex = max(s for _, _, s in out)
        if area >= 8:
            hv = convex_hull(_hull_candidates(comp))
            if len(hv) >= 3:
                hp = simplify_hull(hv, min_area=0.25 * scale * scale) + np.array(off)
                if len(hp) >= 3:
                    prof = {"type": "polygon", "points": hp.tolist()}
                    s = raster_iou(prof, comp, off)
                    out.append(("polygon", prof, s))
                    best_convex = max(best_convex, s)
        if (contour and area >= CONTOUR_MIN_AREA * scale * scale and best_convex < CONTOUR_MAX_CONVEX
                and circle_score < 0.9):
            poly = contour_polygon(comp, tols=tuple(t * scale for t in (0.6, 0.9, 1.3, 1.8, 2.6)))
            if poly is not None:
                prof = {"type": "polygon", "points": (poly + np.array(off, dtype=np.float64)).tolist()}
                out.append(("contour", prof, raster_iou(prof, comp, off)))
    return out


def simplify_loop(P, tol: float, max_points: int = 48, grow: float = 1.5, tries: int = 8):
    """A closed loop (``(n, 2)`` mm, either orientation) as a profile polygon: arc-length decimation
    at half the tolerance, then Douglas-Peucker with
    tolerance ``tol`` (mm), then vertices closer than ``tol / 4`` dropped; the tolerance grows by
    ``grow`` until the polygon has at most ``max_points`` vertices and is simple. Returns the
    counter-clockwise point list starting at its smallest ``(u, v)``, or None."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 3:
        return None
    if _polygon_area(P) < 0:
        P = P[::-1]
    max_points = min(int(max_points), POLYGON_MAX_POINTS)
    t = float(tol)
    seg = np.hypot(*(np.roll(P, -1, axis=0) - P).T)
    arc = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    for _ in range(tries):
        # arc-length decimation first (points within t / 2 along the loop of a kept one): a noisy
        # mesh's section has thousands of tiny segments, and Douglas-Peucker on all of them is
        # quadratic; the kept points lie on the loop, so the result is within 1.5 t of it
        bins = np.floor(arc / (0.5 * t))
        D = P[np.r_[True, bins[1:] != bins[:-1]]]
        if len(D) < 3:
            D = P
        keep = douglas_peucker_closed(D, t)
        Q = D[keep]
        if len(Q) >= 3:
            # drop vertices closer than tol / 4 to their predecessor and those on a straight line
            out = [Q[0]]
            for q in Q[1:]:
                if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 0.25 * t:
                    out.append(q)
            while len(out) > 3 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 0.25 * t:
                out.pop()
            Q = np.asarray(out)
            if 3 <= len(Q) <= max_points and _polygon_area(Q) > 0:
                pts = [[float(round(x, 4)), float(round(y, 4))] for x, y in Q]
                if polygon_is_simple(pts):
                    k = min(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))
                    return pts[k:] + pts[:k]  # canonical start: the smallest (u, v)
        t *= grow
    return None


def fit_circle(P) -> tuple[float, float, float, float] | None:
    """Least-squares circle through points ``(n, 2)`` (algebraic fit, then the mean distance as
    the radius): ``(cu, cv, r, rms)`` with ``rms`` the root mean square of the distances from the
    circle, or None for fewer than 3 points or collinear ones."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 3:
        return None
    c = P.mean(axis=0)
    Q = P - c
    A = np.c_[2.0 * Q, np.ones(len(Q))]
    b = (Q ** 2).sum(axis=1)
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        return None
    cu, cv = float(sol[0] + c[0]), float(sol[1] + c[1])
    d = np.hypot(P[:, 0] - cu, P[:, 1] - cv)
    r = float(d.mean())
    if not math.isfinite(r) or r <= 0:
        return None
    return cu, cv, r, float(np.sqrt(np.mean((d - r) ** 2)))


class FitCache:
    """Bounded memo of ``fit_component`` keyed by the crop's bytes, shape and offset."""

    def __init__(self, max_entries: int = 4096):
        self.max_entries = max_entries
        self._d: dict = {}
        self.hits = 0
        self.misses = 0

    def fits(self, comp: np.ndarray, off: tuple[int, int], contour: bool = True, scale: float = 1.0) -> list:
        scale = round(max(1.0, float(scale)), 3)
        key = (comp.shape, int(off[0]), int(off[1]), bool(contour), scale, np.packbits(comp).tobytes())
        hit = self._d.get(key)
        if hit is not None:
            self.hits += 1
            return hit
        self.misses += 1
        res = fit_component(comp, off, contour, scale)
        if len(self._d) >= self.max_entries:
            self._d.clear()
        self._d[key] = res
        return res


def to_mm(prof: dict, ou: float, ov: float, p: float) -> dict:
    """Index-space profile -> mm profile on a plane whose index origin is (ou, ov)."""
    t = prof["type"]
    if t == "circle":
        return {"type": "circle", "cx": ou + prof["cx"] * p, "cy": ov + prof["cy"] * p, "r": prof["r"] * p}
    if t == "rect":
        out = {"type": "rect", "cx": ou + prof["cx"] * p, "cy": ov + prof["cy"] * p, "w": prof["w"] * p,
               "h": prof["h"] * p}
        if prof.get("rot"):
            out["rot"] = float(prof["rot"])
        if prof.get("corner_r"):
            out["corner_r"] = float(prof["corner_r"]) * p
        return out
    return {"type": "polygon", "points": [[ou + u * p, ov + v * p] for u, v in prof["points"]]}
