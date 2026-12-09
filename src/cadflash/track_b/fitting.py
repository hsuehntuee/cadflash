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
    """Gauss-Newton on sum (|p - c| - r)^2 (3x3 normal equations)."""
    c = np.asarray(c, float).copy()
    for _ in range(iters):
        v = pts - c
        dist = np.maximum(np.sqrt((v * v).sum(axis=1)), 1e-12)
        res = dist - r
        J = np.empty((len(pts), 3))
        J[:, 0] = -v[:, 0] / dist
        J[:, 1] = -v[:, 1] / dist
        J[:, 2] = -1.0
        try:
            step = np.linalg.solve(J.T @ J, -(J.T @ res))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        c += step[:2]
        r += step[2]
        if np.abs(step).max() < 1e-9 * max(1.0, abs(r)):
            break
    v = pts - c
    res = np.sqrt((v * v).sum(axis=1)) - r
    return c, float(abs(r)), float(np.sqrt(np.mean(res ** 2))), float(np.abs(res).max())


def _circumcircles(A, B, C):
    """Vectorised circles through point triples (rows). Returns (centres, radii, ok)."""
    a2, b2, c2 = (A * A).sum(1), (B * B).sum(1), (C * C).sum(1)
    d = 2.0 * (A[:, 0] * (B[:, 1] - C[:, 1]) + B[:, 0] * (C[:, 1] - A[:, 1]) + C[:, 0] * (A[:, 1] - B[:, 1]))
    ok = np.abs(d) > 1e-12
    d = np.where(ok, d, 1.0)
    ux = (a2 * (B[:, 1] - C[:, 1]) + b2 * (C[:, 1] - A[:, 1]) + c2 * (A[:, 1] - B[:, 1])) / d
    uy = (a2 * (C[:, 0] - B[:, 0]) + b2 * (A[:, 0] - C[:, 0]) + c2 * (B[:, 0] - A[:, 0])) / d
    U = np.stack([ux, uy], 1)
    return U, np.linalg.norm(A - U, axis=1), ok


def fit_circle(pts: np.ndarray, tol: float | None = None, ransac_iters: int = 24, seed: int = 0):
    """Kasa (optionally inside a small RANSAC with inlier threshold ``tol``) + geometric refine.

    Returns dict(c, r, rms, max) or None.
    """
    best = fit_circle_kasa(pts)
    if best is None:
        return None
    if tol is not None and len(pts) >= 12:
        best_in = np.abs(np.linalg.norm(pts - best[0], axis=1) - best[1]) <= tol
        if best_in.mean() < 0.95:  # only bother when the plain fit has outliers
            rng = np.random.default_rng(seed)
            n = len(pts)
            idx = rng.integers(0, n, (ransac_iters, 3))
            # spread the triple over the run: sorted, distinct
            idx.sort(axis=1)
            U, R, ok = _circumcircles(pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]])
            ok &= (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2])
            if ok.any():
                U, R = U[ok], R[ok]
                D = np.sqrt(((pts[None, :, :] - U[:, None, :]) ** 2).sum(-1))
                inl = np.abs(D - R[:, None]) <= tol
                cnt = inl.sum(1)
                k = int(np.argmax(cnt))
                if cnt[k] > best_in.sum():
                    best_in = inl[k]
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
    merge_tol: float = 0.0   # mm; > 0 enables the wobble merge pass (see merge_segments)
    merge_deg: float = 8.0   # adjacent lines closer than this in direction may merge
    flat_tol: float = 0.0    # mm; arcs whose sagitta is below this are lines
    fillet_refit: bool = False  # refit arcs between two lines as tangent fillets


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
    ok = ((ib - ia) >= min_pts) & ((ib - ia) <= max(min_pts, int(DP_MAX_SPAN * n)))
    A, B, ia, ib = A[ok], B[ok], ia[ok], ib[ok]
    tt = np.minimum(t, (ib - ia) // TRIM_DIV)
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
    tt = np.minimum(t, (b - a) // TRIM_DIV)
    cl, ca = mom.costs(a + tt, b - tt, sp.sigma, sp.max_r, sp.min_r)
    ca = ca + sp.lam_arc
    if kind == "line":
        return cl + sp.lam_seg
    if kind == "arc":
        return ca + sp.lam_seg
    return np.minimum(cl, ca) + sp.lam_seg


REFINE_TRIM = 0.25
DP_MAX_SPAN = 0.6  # no single DP run covers more of a loop (the merge pass can still join)
COARSE_CAND = 60  # candidate breakpoints of the first pass on loops without corners
TRIM_DIV = 8  # trimming never removes more than 1/TRIM_DIV of a run at each end


def _seg_costs_pair(mom, a, b, sp, step, trim_scale=1.0) -> dict:
    """{"line": costs, "arc": costs} for runs a..b (arrays), one moment evaluation."""
    t = int(round(trim_scale * sp.trim / step))
    tt = np.minimum(t, (b - a) // TRIM_DIV)
    cl, ca = mom.costs(a + tt, b - tt, sp.sigma, sp.max_r, sp.min_r)
    return {"line": cl + sp.lam_seg, "arc": ca + sp.lam_arc + sp.lam_seg}


def _seg_costs_both(mom, a, b, sp, step):
    """(line cost, arc cost) of one run a..b, as _seg_costs."""
    t = int(round(sp.trim / step))
    tt = min(t, (b - a) // TRIM_DIV)
    cl, ca = mom.costs(np.array([a + tt]), np.array([b - tt]), sp.sigma, sp.max_r, sp.min_r)
    return float(cl[0]) + sp.lam_seg, float(ca[0]) + sp.lam_arc + sp.lam_seg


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
            m = len(cs)
            both = _seg_costs_pair(mom, np.r_[np.full(m, a0), cs], np.r_[cs, np.full(m, b1)], sp, step,
                                   REFINE_TRIM)
            v = both[k1][:m] + both[k2][m:]
            bestb = int(cs[int(np.argmin(v))])
            segs[k][1] = bestb
            segs[k + 1][0] = bestb
    memo: dict = {}

    def cost(a, b, kind):
        key = (a, b, kind)
        v = memo.get(key)
        if v is None:
            cl, ca = _seg_costs_both(mom, a, b, sp, step)
            memo[(a, b, "line")], memo[(a, b, "arc")] = cl, ca
            v = memo[key]
        return v

    merged = True
    while merged and len(segs) > 1:
        merged = False
        for k in range(len(segs) - 1):
            a, b, k1 = segs[k]
            _, c, k2 = segs[k + 1]
            sep = cost(a, b, k1) + cost(b, c, k2)
            cl = cost(a, c, "line")
            ca = cost(a, c, "arc")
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
    if sp.flat_tol > 0 and lf["max"] <= sp.flat_tol:
        return line, arc  # straight within the flatness tolerance: no arc can be meaningful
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
                 sigma_hi: float | None = None, support: np.ndarray | None = None) -> list[Segment]:
    """Split one closed dense loop (mm, ~uniform spacing) into line/arc segments,
    or return a single full-circle segment.

    With ``sigma_hi`` the noise scale is chosen per loop: a first pass at the loose
    ``sigma_hi`` measures how well its segments fit (median segment rms); clean strokes
    are then re-segmented at ``sp.sigma`` (keeps small fillets), wobbly hand-drawn ones
    keep a scale up to ``sigma_hi`` (avoids splitting every wobble).

    ``support`` (bool per point) marks points backed by ink; the others lie on a bridge
    drawn over a stroke gap. A loop whose supported points form a circle is a circle.
    """
    if support is not None and 0.5 <= float(np.mean(support)) < 1.0:
        circ = _supported_circle(P, sp, support, loop_id, first_id)
        if circ is not None:
            return circ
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


def _round_enough(P: np.ndarray, cf: dict, sp: SegParams) -> bool:
    """A corner-free loop is a circle when its circle fit is good relative to the wobble
    tolerance or the radius, after allowing low-order radial harmonics (an ellipse from mild
    perspective is harmonic 2, hand wobble mostly low order). A regular polygon's vertices are
    harmonic n >= 5 and stay in the remainder, so a pentagon..octagon is not a circle."""
    if cf["r"] > sp.max_r or cf["max"] > max(1.5 * sp.merge_tol, CIRCLE_REL * cf["r"]):
        return False
    if cf["rms"] <= 0.5 * sp.merge_tol:
        return True
    c, r = cf["c"], cf["r"]
    th = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
    rho = np.linalg.norm(P - c, axis=1) - r
    A = np.column_stack([np.ones_like(th)] + [f(k * th) for k in (1, 2, 3) for f in (np.cos, np.sin)])
    coef, *_ = np.linalg.lstsq(A, rho, rcond=None)
    rest = rho - A @ coef
    return float(np.sqrt(np.mean(rest ** 2))) <= max(0.5 * sp.merge_tol, CIRCLE_HI_REL * r)


def _supported_circle(P, sp, support, loop_id, first_id):
    """Circle test on the ink-backed points only (a hole drawn with a gap)."""
    Q = P[support]
    cf = fit_circle(Q)
    if cf is None or not _round_enough(Q, cf, sp):
        return None
    ang = np.sort(np.arctan2(Q[:, 1] - cf["c"][1], Q[:, 0] - cf["c"][0]))
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
    if float(gaps.max()) > math.radians(120.0):  # less than 240 deg of the circle is drawn
        return None
    n = len(P)
    step = float(np.mean(np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T)))
    perim = step * n
    circ = {"cx": cf["c"][0], "cy": cf["c"][1], "r": cf["r"], "rms": cf["rms"], "max": cf["max"]}
    return [Segment(first_id, loop_id, 0, n - 1, P, perim, None, None, "circle", circle=circ,
                    extra={"bridged": True})]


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
    if not corners and cf is not None and sp.merge_tol > 0 and _round_enough(P, cf, sp):
        # no corner and a circle within tolerance: a circle seen in mild perspective or drawn
        # by hand (an ellipse a few percent off round), not a chain of arcs
        circ = {"cx": cf["c"][0], "cy": cf["c"][1], "r": cf["r"], "rms": cf["rms"], "max": cf["max"]}
        return [Segment(first_id, loop_id, 0, n - 1, P, perim, None, None, "circle", circle=circ)]
    q = max(1, int(math.ceil(n / sp.max_cand)))

    def run(start, qq=q):
        idx = (np.arange(n + 1) + start) % n
        chain = P[idx]  # closed: last point == first point
        mom = _Moments(chain)
        cand = np.unique(np.r_[np.arange(0, n + 1, qq), n])
        segs = _dp_open(mom, n + 1, cand, sp, step)
        segs = _refine_and_merge(mom, segs, sp, step, n + 1)
        return segs, mom

    if corners:
        start = max(corners, key=lambda c: c[1])[0]
        segs, mom = run(start)
    else:
        # no corner to start from: a coarse first pass only picks a breakpoint to start at
        segs, _ = run(0, max(q, int(math.ceil(n / COARSE_CAND))))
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
    if sp.merge_tol > 0 or sp.flat_tol > 0:
        out = merge_segments(out, sp, step)
    if sp.fillet_refit:
        refit_fillets(out, sp)
    for k, g in enumerate(out):
        g.id = first_id + k
    return out


# ------------------------------------------------------------------ wobble merge

def _sagitta(arc: dict) -> float:
    return arc["r"] * (1.0 - math.cos(math.radians(min(arc["sweep"], 359.0)) / 2.0))


def is_flat_arc(arc: dict, sp: SegParams) -> bool:
    """An arc that bulges less than ``flat_tol`` from its chord, or a very large one (radius
    above 2x the image diagonal) that bulges less than the wobble tolerance, is a line."""
    if arc is None or sp.flat_tol <= 0:
        return False
    sag = _sagitta(arc)
    return sag <= sp.flat_tol or (arc["r"] > FLAT_R_FRAC * sp.max_r and sag <= max(sp.merge_tol, sp.flat_tol))


FLAT_R_FRAC = 0.4  # of max_r (5 image diagonals): radius above which a gentle bulge is wobble


def _norm_kind(g: Segment, sp: SegParams) -> str:
    if g.kind == "arc" and is_flat_arc(g.arc, sp):
        return "line"
    return g.kind


def _line_dir(ln: dict) -> np.ndarray:
    d = np.array([ln["x2"] - ln["x1"], ln["y2"] - ln["y1"]])
    return d / max(float(np.linalg.norm(d)), 1e-12)


def _union(a: Segment, b: Segment, sp: SegParams, step: float) -> Segment:
    pts = np.vstack([a.pts, b.pts[1:]])
    line, arc = _fit_segment_prims(pts, sp, step)
    return Segment(a.id, a.loop_id, a.i0, b.i1, pts, a.length + b.length, line, arc, "line",
                   extra=dict(a.extra, merged=True))


def _union_pts(a: Segment, b: Segment) -> np.ndarray:
    return np.vstack([a.pts, b.pts[1:]])


def _try_merge(a: Segment, b: Segment, ka: str, kb: str, sp: SegParams, step: float):
    tol = sp.merge_tol
    if ka == "line" and kb == "line":
        if abs(float(_line_dir(a.line) @ _line_dir(b.line))) < math.cos(math.radians(sp.merge_deg)):
            return None
        if fit_line(_union_pts(a, b))["max"] > tol:
            return None
        u = _union(a, b, sp, step)
        u.kind = "line"
        return u
    if ka == "arc" and kb == "arc" and a.arc is not None and b.arc is not None:
        ra, rb = a.arc["r"], b.arc["r"]
        dc = math.hypot(a.arc["cx"] - b.arc["cx"], a.arc["cy"] - b.arc["cy"])
        if abs(ra - rb) > 0.2 * max(ra, rb) or dc > 0.25 * max(ra, rb):
            return None
        cf = fit_circle(_union_pts(a, b))
        if cf is None or cf["max"] > max(tol, ARC_MERGE_REL * cf["r"]):
            return None
        u = _union(a, b, sp, step)
        if u.arc is not None and u.arc["max"] <= max(tol, ARC_MERGE_REL * u.arc["r"]):
            u.kind = "arc"
            return u
    return None


def merge_segments(segs: list[Segment], sp: SegParams, step: float) -> list[Segment]:
    """Undo splits caused by hand wobble: adjacent lines with nearly the same direction,
    or adjacent arcs with nearly the same circle, are merged when one primitive explains the
    union within ``merge_tol`` (max deviation). Nearly flat arcs count as lines. The loop
    is closed, so the last and the first segment are neighbours too."""
    segs = list(segs)
    for g in segs:
        k = _norm_kind(g, sp)
        if k != g.kind:
            g.kind = k
    if sp.merge_tol <= 0:
        return segs
    segs = _split_bad(segs, sp, step)
    while True:
        n0 = len(segs)
        segs = _merge_pass(segs, sp, step)
        segs = _absorb_short(segs, sp, step)
        for g in segs:
            g.kind = _norm_kind(g, sp)
        if len(segs) == n0:
            break
    if len(segs) == 1 and segs[0].kind in ("arc", "line"):
        g = segs[0]
        cf = fit_circle(g.pts[:-1])
        if cf is not None and cf["max"] <= max(sp.merge_tol, 4 * sp.sigma):
            g.kind = "circle"
            g.circle = {"cx": cf["c"][0], "cy": cf["c"][1], "r": cf["r"], "rms": cf["rms"], "max": cf["max"]}
    return segs


SPLIT_TOL = 3.0  # x merge_tol: a run its own primitive misses by more than this is split


def _fit_err(g: Segment) -> float:
    if g.kind == "arc" and g.arc is not None:
        return g.arc["max"]
    return g.line["max"] if g.line is not None else 0.0


def _make_seg(proto: Segment, pts: np.ndarray, sp: SegParams, step: float) -> Segment:
    line, arc = _fit_segment_prims(pts, sp, step)
    L = float(np.hypot(*np.diff(pts, axis=0).T).sum())
    g = Segment(proto.id, proto.loop_id, proto.i0, proto.i1, pts, L, line, arc, "line", extra=dict(proto.extra, split=True))
    if arc is not None and not is_flat_arc(arc, sp) and arc["max"] < 0.5 * line["max"]:
        g.kind = "arc"
    return g


def _split_bad(segs: list[Segment], sp: SegParams, step: float, depth: int = 3) -> list[Segment]:
    """Safety net for the segmentation: a run that its chosen primitive misses by more than
    SPLIT_TOL x merge_tol (e.g. a small fillet merged with a wobbly line into one poor arc)
    is split where it is farthest from its chord, recursively; the merge pass that follows
    re-joins pieces that belong together."""
    min_pts = max(3, int(round(sp.min_len / step)))
    out = []
    for g in segs:
        if g.kind == "circle" or depth <= 0 or _fit_err(g) <= SPLIT_TOL * sp.merge_tol or len(g.pts) < 2 * min_pts + 2:
            out.append(g)
            continue
        P = g.pts
        a, b = P[0], P[-1]
        d = b - a
        L = float(np.linalg.norm(d))
        if L > 1e-9:
            dist = np.abs((P - a) @ np.array([-d[1], d[0]]) / L)
        else:
            dist = np.linalg.norm(P - a, axis=1)
        dist[:min_pts] = -1
        dist[len(P) - min_pts:] = -1
        k = int(np.argmax(dist))
        if dist[k] < 0:
            out.append(g)
            continue
        A, B = _make_seg(g, P[:k + 1], sp, step), _make_seg(g, P[k:], sp, step)
        out.extend(_split_bad([A, B], sp, step, depth - 1))
    return out


def _merge_pass(segs, sp, step):
    changed = True
    while changed and len(segs) > 1:
        changed = False
        best = None
        n = len(segs)
        for k in range(n if n > 2 else 1):
            a, b = segs[k], segs[(k + 1) % n]
            u = _try_merge(a, b, a.kind, b.kind, sp, step)
            if u is None:
                continue
            err = fit_line(u.pts)["max"] if u.kind == "line" else u.arc["max"]
            if best is None or err < best[0]:
                best = (err, k, u)
        if best is not None:
            _, k, u = best
            segs = _replace_pair(segs, k, u)
            changed = True
    return segs


def _replace_pair(segs, k, u):
    n = len(segs)
    if k == n - 1:  # wrap: last + first
        return [u] + segs[1:-1]
    return segs[:k] + [u] + segs[k + 2:]


ARC_MERGE_REL = 0.03  # adjacent arcs merge if one circle explains both within this fraction of r
CIRCLE_REL = 0.06     # a corner-free loop within this fraction of r (max) ...
CIRCLE_HI_REL = 0.008  # ... and this fraction of r (rms beyond radial harmonics 1-3) is a circle
ABSORB_LEN = 2.0  # segments shorter than this many min_len are absorbed by a neighbour
CORNER_R_W = 2.0  # a short arc tighter than this many stroke widths at a corner is rounding
CORNER_W = 0.6    # ... if the two lines meet within this many stroke widths of it


def _lines_meet(l1: dict, l2: dict):
    p, d = np.array([l1['x1'], l1['y1']]), _line_dir(l1)
    q, f = np.array([l2['x1'], l2['y1']]), _line_dir(l2)
    den = d[0] * f[1] - d[1] * f[0]
    if abs(den) < 1e-9:
        return None
    t = ((q - p)[0] * f[1] - (q - p)[1] * f[0]) / den
    return p + t * d


def _absorb_short(segs: list[Segment], sp: SegParams, step: float) -> list[Segment]:
    """Short leftovers next to a corner or a fillet (a sliver of an arc, the rounded midline
    at a sharp corner, the straight bridge drawn over a stroke gap) are joined to the
    neighbour whose primitive still explains the union within ``merge_tol``; a short piece
    between two lines that meet at a corner is dropped (the weld snap then meets the two
    lines at their intersection)."""
    changed = True
    while changed and len(segs) >= 2:
        changed = False
        n = len(segs)
        order = sorted(range(n), key=lambda k: segs[k].length)
        for k in order:
            g = segs[k]
            if g.length >= ABSORB_LEN * sp.min_len:
                break
            best = None
            for side in ((-1, 1) if n > 2 else (1,)):
                j = (k + side) % n
                nb = segs[j]
                a, b = (nb, g) if side == -1 else (g, nb)
                U = _union_pts(a, b)
                if nb.kind == "line":
                    err, kind = fit_line(U)["max"], "line"
                elif nb.kind in ("arc", "circle"):
                    cf = fit_circle(U)
                    if cf is None:
                        continue
                    err, kind = cf["max"], "arc"
                else:
                    continue
                if err <= sp.merge_tol and (best is None or err < best[0]):
                    pair = (k - 1) % n if side == -1 else k
                    best = (err, pair, (a, b, kind))
            if best is not None:
                a, b, kind = best[2]
                u = _union(a, b, sp, step)
                u.kind = kind if (kind == "line" or u.arc is not None) else "line"
                segs = _replace_pair(segs, best[1], u)
                changed = True
                break
            if n < 3:
                continue
            a, b = segs[k - 1], segs[(k + 1) % n]
            rounding = g.kind == "line" or (g.kind == "arc" and g.arc is not None
                                             and g.arc["r"] < CORNER_R_W * sp.min_r)
            if rounding and a.kind == "line" and b.kind == "line":
                if abs(float(_line_dir(a.line) @ _line_dir(b.line))) < math.cos(math.radians(20.0)):
                    X = _lines_meet(a.line, b.line)
                    corner_tol = max(sp.merge_tol, CORNER_W * sp.min_r)
                    if X is not None and float(np.min(np.linalg.norm(g.pts - X, axis=1))) <= corner_tol:
                        # the midline rounds a sharp corner: drop it, the weld meets the lines
                        segs = segs[:k] + segs[k + 1:]
                        changed = True
                        break
                    # the corner is cut off: a small fillet drawn as a chamfer; keep it as an
                    # arc (refit_fillets makes it tangent to both lines)
                    if g.kind != "arc":
                        cf = fit_circle(g.pts)
                        if cf is not None and sp.min_r <= cf["r"] <= sp.max_r:
                            c, r = cf["c"], cf["r"]
                            ang = np.unwrap(np.arctan2(g.pts[:, 1] - c[1], g.pts[:, 0] - c[0]))
                            tot = ang[-1] - ang[0]
                            aa, ab = math.degrees(ang[0]), math.degrees(ang[-1])
                            a0, a1 = (aa, ab) if tot > 0 else (ab, aa)
                            g.arc = {"cx": c[0], "cy": c[1], "r": r, "a0": norm_deg(a0), "a1": norm_deg(a1),
                                     "rms": cf["rms"], "max": cf["max"], "sweep": abs(math.degrees(tot))}
                            g.kind = "arc"
                            g.extra["chamfer_to_fillet"] = True
    return segs


# ------------------------------------------------------------------ fillet refit

def _fillet_centre_line(p1, d1, p2, d2, c_guess):
    """Centre of a circle tangent to lines (p1, d1) and (p2, d2) on the side of ``c_guess``
    as an affine function of the radius: c(r) = c0 + r v. None for near-parallel lines."""
    n1, n2 = np.array([-d1[1], d1[0]]), np.array([-d2[1], d2[0]])
    s1 = 1.0 if float(n1 @ (c_guess - p1)) >= 0 else -1.0
    s2 = 1.0 if float(n2 @ (c_guess - p2)) >= 0 else -1.0
    A = np.array([n1, n2])
    if abs(float(np.linalg.det(A))) < 0.05:
        return None
    c0 = np.linalg.solve(A, np.array([n1 @ p1, n2 @ p2]))
    v = np.linalg.solve(A, np.array([s1, s2]))
    return c0, v


def refit_fillets(segs: list[Segment], sp: SegParams) -> None:
    """Arcs between two line segments are refitted with one free parameter: the radius of
    the circle tangent to both neighbouring lines (fitted on their own, long, point runs).
    A free 3-parameter fit of a short wobbly arc is far less accurate. In place."""
    n = len(segs)
    if n < 3:
        return
    for k, g in enumerate(segs):
        if g.kind != "arc" or g.arc is None:
            continue
        a, b = segs[k - 1], segs[(k + 1) % n]
        if a.kind != "line" or b.kind != "line":
            continue
        la, lb = fit_line(_trim(a.pts, sp, a)), fit_line(_trim(b.pts, sp, b))
        c_guess = np.array([g.arc["cx"], g.arc["cy"]])
        cl = _fillet_centre_line(la["c"], la["d"], lb["c"], lb["d"], c_guess)
        if cl is None:
            continue
        c0, v = cl
        Q = g.pts
        r = g.arc["r"]
        for _ in range(12):  # Gauss-Newton on sum(|q - c0 - r v| - r)^2
            w = Q - (c0 + r * v)
            dist = np.maximum(np.linalg.norm(w, axis=1), 1e-12)
            res = dist - r
            J = -(w @ v) / dist - 1.0
            den = float(J @ J)
            if den < 1e-12:
                break
            dr = -float(J @ res) / den
            r += dr
            if abs(dr) < 1e-9 * max(r, 1.0):
                break
        if not (sp.min_r <= r <= sp.max_r) or not np.isfinite(r):
            continue
        c = c0 + r * v
        res = np.linalg.norm(Q - c, axis=1) - r
        rms, mx = float(np.sqrt(np.mean(res ** 2))), float(np.abs(res).max())
        if rms > 2.0 * max(g.arc["rms"], 0.25 * sp.sigma):
            continue  # the tangent model does not fit: keep the free arc
        ang = np.unwrap(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))
        tot = ang[-1] - ang[0]
        aa, ab = math.degrees(ang[0]), math.degrees(ang[-1])
        a0, a1 = (aa, ab) if tot > 0 else (ab, aa)
        g.arc = {"cx": float(c[0]), "cy": float(c[1]), "r": float(r), "a0": norm_deg(a0), "a1": norm_deg(a1),
                 "rms": rms, "max": mx, "sweep": abs(math.degrees(tot))}
        g.extra["fillet_refit"] = True


def _trim(P: np.ndarray, sp: SegParams, g: Segment) -> np.ndarray:
    step = g.length / max(len(P) - 1, 1)
    t = int(round(sp.trim / max(step, 1e-9)))
    tt = min(t, (len(P) - 1) // 4)
    return P[tt:len(P) - tt] if len(P) - 2 * tt >= 3 else P
