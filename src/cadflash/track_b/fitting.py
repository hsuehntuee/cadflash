"""Primitive fitting and contour segmentation (lines, circular arcs, full circles).

* line: total least squares.
* circle / arc: algebraic Kasa least squares inside a small RANSAC, refined by
  Gauss-Newton on the geometric distance.
* segmentation of a closed loop: optimal dynamic programming over candidate breakpoints
  with an MDL-style cost (per-segment penalty + chi^2 of the best primitive, arcs pay a
  little extra so a line wins unless the arc clearly lowers the residual). Interval fits
  come from prefix sums of point moments, so each of the O(M^2) intervals costs O(1).
  The loop start is the strongest corner (turning-angle peak on the smoothed contour);
  loops without corners (stadiums, rounded rectangles) are run twice, the second time
  starting at a breakpoint found by the first pass. Breakpoints are then refined at full
  resolution and adjacent segments are merged when one primitive explains both.
Tolerances scale with the stroke width (``sigma``) and the part size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .geom import norm_deg


# ------------------------------------------------------------------ primitive fits

def resample_closed(pts: np.ndarray, spacing: float) -> np.ndarray:
    P = np.vstack([pts, pts[:1]])
    d = np.hypot(*np.diff(P, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    n = max(8, int(round(s[-1] / spacing)))
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], axis=1)


def fit_line(pts: np.ndarray) -> dict:
    """TLS line. Returns centroid, unit direction, rms and max orthogonal residual."""
    c = pts.mean(axis=0)
    X = pts - c
    w, V = np.linalg.eigh(X.T @ X)
    d = V[:, 1]
    nrm = V[:, 0]
    res = X @ nrm
    return {"c": c, "d": d, "rms": float(np.sqrt(np.mean(res ** 2))), "max": float(np.abs(res).max())}


def fit_circle_kasa(pts: np.ndarray):
    m = pts.mean(axis=0)
    X = pts - m
    A = np.column_stack([X, np.ones(len(X))])
    z = (X ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, -z, rcond=None)
    D, E, F = sol
    cx, cy = -D / 2, -E / 2
    r2 = cx * cx + cy * cy - F
    if not np.isfinite(r2) or r2 <= 0:
        return None
    return np.array([cx + m[0], cy + m[1]]), float(math.sqrt(r2))


def refine_circle(pts: np.ndarray, c: np.ndarray, r: float, iters: int = 8):
    """Gauss-Newton on sum (|p - c| - r)^2."""
    c = np.asarray(c, float).copy()
    for _ in range(iters):
        v = pts - c
        dist = np.linalg.norm(v, axis=1)
        dist = np.maximum(dist, 1e-12)
        res = dist - r
        J = np.column_stack([-v[:, 0] / dist, -v[:, 1] / dist, -np.ones(len(pts))])
        try:
            step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        except np.linalg.LinAlgError:
            break
        c += step[:2]
        r += step[2]
        if np.abs(step).max() < 1e-9 * max(1.0, r):
            break
    res = np.linalg.norm(pts - c, axis=1) - r
    return c, float(abs(r)), float(np.sqrt(np.mean(res ** 2))), float(np.abs(res).max())


def fit_circle(pts: np.ndarray, tol: float | None = None, ransac_iters: int = 24, seed: int = 0):
    """Kasa (optionally inside a small RANSAC with inlier threshold ``tol``) + geometric refine.

    Returns dict(c, r, rms, max) or None.
    """
    best = fit_circle_kasa(pts)
    if best is None:
        return None
    if tol is not None and len(pts) >= 12:
        def inl(cr):
            return np.abs(np.linalg.norm(pts - cr[0], axis=1) - cr[1]) <= tol
        best_in = inl(best)
        if best_in.mean() < 0.95:  # only bother when the plain fit has outliers
            rng = np.random.default_rng(seed)
            n = len(pts)
            for _ in range(ransac_iters):
                i = np.sort(rng.choice(n, 3, replace=False))
                cr = fit_circle_kasa(pts[i])
                if cr is None:
                    continue
                m = inl(cr)
                if m.sum() > best_in.sum():
                    best_in, best = m, cr
            if best_in.sum() >= 5:
                cr = fit_circle_kasa(pts[best_in])
                if cr is not None:
                    best = cr
    c, r, rms, mx = refine_circle(pts, best[0], best[1])
    if not np.isfinite(r) or r <= 0:
        return None
    return {"c": c, "r": r, "rms": rms, "max": mx}


def turning_angles(pts: np.ndarray, k: int) -> np.ndarray:
    """Absolute turning angle (deg) at each point of a closed chain over a +-k window."""
    a = pts - np.roll(pts, k, axis=0)
    b = np.roll(pts, -k, axis=0) - pts
    cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dt = (a * b).sum(axis=1)
    return np.degrees(np.abs(np.arctan2(cr, dt)))


def detect_corners(pts: np.ndarray, k: int, min_angle: float = 30.0) -> list[tuple[int, float]]:
    """Corners as (index, angle) at local maxima of the turning angle above ``min_angle``."""
    n = len(pts)
    if n < 2 * k + 3:
        return []
    # light smoothing of the chain first
    ker = np.ones(3) / 3
    sm = np.stack([np.convolve(np.r_[pts[-1:, j], pts[:, j], pts[:1, j]], ker, "valid") for j in (0, 1)], 1)
    ang = turning_angles(sm, k)
    out = []
    for i in range(n):
        if ang[i] < min_angle:
            continue
        win = ang[[(i + j) % n for j in range(-k, k + 1)]]
        if ang[i] >= win.max() - 1e-12:
            if not out or (i - out[-1][0]) > k:
                out.append((i, float(ang[i])))
    return out


# ------------------------------------------------------------------ segmentation

@dataclass
class SegParams:
    sigma: float          # noise scale (mm)
    min_len: float        # minimum segment length (mm)
    trim: float           # length ignored at each segment end (corner rounding), mm
    max_r: float          # reject arcs larger than this (mm)
    min_r: float          # and smaller than this
    lam_seg: float = 12.0
    lam_arc: float = 6.0
    max_cand: int = 160   # candidate breakpoints per loop


@dataclass
class Segment:
    id: int
    loop_id: int
    i0: int               # dense indices in the loop (inclusive, may wrap)
    i1: int
    pts: np.ndarray       # dense points of the segment (mm)
    length: float
    line: dict | None
    arc: dict | None
    kind: str             # DP choice: "line" | "arc" | "circle"
    circle: dict | None = None
    extra: dict = field(default_factory=dict)


class _Moments:
    """Prefix sums of point moments of an open chain (normalised coordinates)."""

    def __init__(self, P: np.ndarray):
        self.m = P.mean(axis=0)
        self.L = max(float(np.abs(P - self.m).max()), 1e-9)
        X = (P - self.m) / self.L
        x, y = X[:, 0], X[:, 1]
        z = x * x + y * y
        cols = [np.ones_like(x), x, y, x * x, x * y, y * y, z, x * z, y * z, z * z]
        self.S = np.vstack([np.zeros(len(cols)), np.cumsum(np.stack(cols, 1), axis=0)])

    def costs(self, i, j, sig: float, max_r: float, min_r: float):
        """SSE/sigma^2 for line and arc on points i..j inclusive (arrays). Arc inf if invalid."""
        i = np.asarray(i)
        j = np.asarray(j)
        T = self.S[j + 1] - self.S[i]
        n, Sx, Sy, Sxx, Sxy, Syy, Sz, Sxz, Syz, Szz = T.T
        n = np.maximum(n, 1)
        cxx = Sxx - Sx * Sx / n
        cyy = Syy - Sy * Sy / n
        cxy = Sxy - Sx * Sy / n
        lam = (cxx + cyy) / 2 - np.sqrt(((cxx - cyy) / 2) ** 2 + cxy ** 2)
        line = np.maximum(lam, 0) / (sig / self.L) ** 2
        # Kasa normal equations, Cramer's rule
        a11, a12, a13, a22, a23, a33 = Sxx, Sxy, Sx, Syy, Sy, n
        b1, b2, b3 = -Sxz, -Syz, -Sz
        det = a11 * (a22 * a33 - a23 * a23) - a12 * (a12 * a33 - a23 * a13) + a13 * (a12 * a23 - a22 * a13)
        with np.errstate(divide="ignore", invalid="ignore"):
            D = (b1 * (a22 * a33 - a23 * a23) - a12 * (b2 * a33 - a23 * b3) + a13 * (b2 * a23 - a22 * b3)) / det
            E = (a11 * (b2 * a33 - a23 * b3) - b1 * (a12 * a33 - a23 * a13) + a13 * (a12 * b3 - b2 * a13)) / det
            F = (a11 * (a22 * b3 - b2 * a23) - a12 * (a12 * b3 - b2 * a13) + b1 * (a12 * a23 - a22 * a13)) / det
            r2 = D * D / 4 + E * E / 4 - F
            sse_alg = Szz + D * Sxz + E * Syz + F * Sz
            arc = np.maximum(sse_alg, 0) / (4 * r2) / (sig / self.L) ** 2
            r = np.sqrt(np.maximum(r2, 0)) * self.L
        bad = ~np.isfinite(arc) | (r2 <= 0) | (r > max_r) | (r < min_r) | (np.abs(det) < 1e-18)
        arc = np.where(bad, np.inf, arc)
        return line, arc


def _dp_open(mom: _Moments, n: int, cand: np.ndarray, sp: SegParams, step: float):
    """Optimal segmentation of open chain points 0..n-1 with breakpoints from ``cand``
    (sorted, includes 0 and n-1). Returns [(a, b, kind)] in dense indices."""
    M = len(cand)
    t = int(round(sp.trim / step))
    min_pts = max(3, int(round(sp.min_len / step)))
    A, B = np.triu_indices(M, 1)
    ia, ib = cand[A], cand[B]
    ok = (ib - ia) >= min_pts
    A, B, ia, ib = A[ok], B[ok], ia[ok], ib[ok]
    tt = np.minimum(t, (ib - ia) // 4)
    lo, hi = ia + tt, ib - tt
    cl, ca = mom.costs(lo, hi, sp.sigma, sp.max_r, sp.min_r)
    arc_cost = ca + sp.lam_arc
    use_arc = arc_cost < cl
    cost = np.where(use_arc, arc_cost, cl) + sp.lam_seg
    C = np.full((M, M), np.inf)
    C[A, B] = cost
    K = np.zeros((M, M), bool)
    K[A, B] = use_arc
    best = np.full(M, np.inf)
    best[0] = 0.0
    prev = np.zeros(M, int)
    for b in range(1, M):
        tot = best[:b] + C[:b, b]
        a = int(np.argmin(tot))
        best[b], prev[b] = tot[a], a
    segs, b = [], M - 1
    if not np.isfinite(best[b]):
        return [(0, n - 1, "line")]
    while b > 0:
        a = prev[b]
        segs.append((int(cand[a]), int(cand[b]), "arc" if K[a, b] else "line"))
        b = a
    return segs[::-1]


def _seg_costs(mom, a, b, kind, sp, step, trim_scale=1.0):
    """Vectorised segment cost for runs a..b (arrays) with a fixed kind."""
    a = np.atleast_1d(np.asarray(a))
    b = np.atleast_1d(np.asarray(b))
    t = int(round(trim_scale * sp.trim / step))
    tt = np.minimum(t, (b - a) // 4)
    cl, ca = mom.costs(a + tt, b - tt, sp.sigma, sp.max_r, sp.min_r)
    ca = ca + sp.lam_arc
    if kind == "line":
        return cl + sp.lam_seg
    if kind == "arc":
        return ca + sp.lam_seg
    return np.minimum(cl, ca) + sp.lam_seg


REFINE_TRIM = 0.25


def _seg_cost(mom, a, b, kind, sp, step):
    return float(_seg_costs(mom, a, b, kind, sp, step)[0])


def _refine_and_merge(mom, segs, sp, step, n):
    """Move each interior breakpoint within +-window to the best position, then merge
    neighbours whose union is cheaper. Works on an open chain 0..n-1."""
    min_pts = max(3, int(round(sp.min_len / step)))
    segs = [list(s) for s in segs]
    for _ in range(2):
        for k in range(len(segs) - 1):
            a0, b, k1 = segs[k]
            _, b1, k2 = segs[k + 1]
            w = min(max(2, (b - a0) // 3), max(2, (b1 - b) // 3))
            cs = np.arange(max(a0 + min_pts, b - w), min(b1 - min_pts, b + w) + 1)
            if len(cs) == 0:
                continue
            # trimming hides the run ends from the cost, which would leave the breakpoint
            # free to slide by the trim length: refine with a much shorter trim
            v = (_seg_costs(mom, np.full(len(cs), a0), cs, k1, sp, step, REFINE_TRIM)
                 + _seg_costs(mom, cs, np.full(len(cs), b1), k2, sp, step, REFINE_TRIM))
            bestb = int(cs[int(np.argmin(v))])
            segs[k][1] = bestb
            segs[k + 1][0] = bestb
    merged = True
    while merged and len(segs) > 1:
        merged = False
        for k in range(len(segs) - 1):
            a, b, k1 = segs[k]
            _, c, k2 = segs[k + 1]
            sep = _seg_cost(mom, a, b, k1, sp, step) + _seg_cost(mom, b, c, k2, sp, step)
            cl = _seg_cost(mom, a, c, "line", sp, step)
            ca = _seg_cost(mom, a, c, "arc", sp, step)
            if min(cl, ca) <= sep:
                segs[k] = [a, c, "line" if cl <= ca else "arc"]
                del segs[k + 1]
                merged = True
                break
    return [tuple(s) for s in segs]


def _fit_segment_prims(P: np.ndarray, sp: SegParams, step: float):
    """Final line and arc fits of a dense point run (trimmed at both ends)."""
    t = int(round(sp.trim / step))
    tt = min(t, (len(P) - 1) // 4)
    Q = P[tt:len(P) - tt] if len(P) - 2 * tt >= 3 else P
    a, b = P[0], P[-1]
    lf = fit_line(Q)
    d = lf["d"]
    pa = lf["c"] + d * ((a - lf["c"]) @ d)
    pb = lf["c"] + d * ((b - lf["c"]) @ d)
    line = {"x1": pa[0], "y1": pa[1], "x2": pb[0], "y2": pb[1], "rms": lf["rms"], "max": lf["max"]}
    arc = None
    cf = fit_circle(Q, tol=3 * sp.sigma)
    if cf is not None and sp.min_r <= cf["r"] <= sp.max_r:
        c, r = cf["c"], cf["r"]
        ang = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
        tot = ang[-1] - ang[0]
        aa, ab = math.degrees(ang[0]), math.degrees(ang[-1])
        a0, a1 = (aa, ab) if tot > 0 else (ab, aa)
        arc = {"cx": c[0], "cy": c[1], "r": r, "a0": norm_deg(a0), "a1": norm_deg(a1),
               "rms": cf["rms"], "max": cf["max"], "sweep": abs(math.degrees(tot))}
    return line, arc


def segment_loop(P: np.ndarray, sp: SegParams, loop_id: int = 0, first_id: int = 0,
                 sigma_hi: float | None = None) -> list[Segment]:
    """Split one closed dense loop (mm, ~uniform spacing) into line/arc segments,
    or return a single full-circle segment.

    With ``sigma_hi`` the noise scale is chosen per loop: a first pass at the loose
    ``sigma_hi`` measures how well its segments fit (median segment rms); clean strokes
    are then re-segmented at ``sp.sigma`` (keeps small fillets), wobbly hand-drawn ones
    keep a scale up to ``sigma_hi`` (avoids splitting every wobble).
    """
    if sigma_hi is None or sigma_hi <= sp.sigma:
        return _segment_loop(P, sp, loop_id, first_id)
    hi = _segment_loop(P, replace(sp, sigma=sigma_hi), loop_id, first_id)
    rms = [g.circle["rms"] if g.kind == "circle" else (g.arc["rms"] if g.kind == "arc" else g.line["rms"])
           for g in hi]
    sig = float(np.clip(NOISE_GAIN * float(np.median(rms)), sp.sigma, sigma_hi))
    if sig >= sigma_hi * 0.999:
        return hi
    out = _segment_loop(P, replace(sp, sigma=sig), loop_id, first_id)
    for g in out:
        g.extra["sigma"] = sig
    return out


NOISE_GAIN = 6.0


def _segment_loop(P: np.ndarray, sp: SegParams, loop_id: int = 0, first_id: int = 0) -> list[Segment]:
    n = len(P)
    step = float(np.mean(np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T)))
    perim = step * n
    # full circle test
    cf = fit_circle(P)
    if cf is not None and cf["rms"] < 1.0 * sp.sigma and cf["max"] < 4.0 * sp.sigma and cf["r"] <= sp.max_r:
        circ = {"cx": cf["c"][0], "cy": cf["c"][1], "r": cf["r"], "rms": cf["rms"], "max": cf["max"]}
        return [Segment(first_id, loop_id, 0, n - 1, P, perim, None, None, "circle", circle=circ)]

    k = max(2, int(round(max(3 * step, 1.2 * sp.trim + step) / step)))
    corners = detect_corners(P, k)
    q = max(1, int(math.ceil(n / sp.max_cand)))

    def run(start):
        idx = (np.arange(n + 1) + start) % n
        chain = P[idx]  # closed: last point == first point
        mom = _Moments(chain)
        cand = np.unique(np.r_[np.arange(0, n + 1, q), n])
        segs = _dp_open(mom, n + 1, cand, sp, step)
        segs = _refine_and_merge(mom, segs, sp, step, n + 1)
        return segs, mom

    if corners:
        start = max(corners, key=lambda c: c[1])[0]
        segs, mom = run(start)
    else:
        segs, _ = run(0)
        start = segs[0][1] if len(segs) > 1 else 0
        if len(segs) > 2:  # pick the breakpoint closest to a chain middle for stability
            start = segs[len(segs) // 2][0]
        segs, mom = run(start % n)
    out = []
    for (a, b, kind) in segs:
        idx = (np.arange(a, b + 1) + start) % n
        pts = P[idx]
        line, arc = _fit_segment_prims(pts, sp, step)
        L = float(np.hypot(*np.diff(pts, axis=0).T).sum())
        if kind == "arc" and arc is None:
            kind = "line"
        out.append(Segment(first_id + len(out), loop_id, int(idx[0]), int(idx[-1]), pts, L, line, arc, kind))
    return out
