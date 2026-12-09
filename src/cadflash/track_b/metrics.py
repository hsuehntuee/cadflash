"""Track B metrics.

Loop metrics (every step, against the image): ``coverage`` = fraction of target
centreline pixels within ``tol`` of the rendered entities; ``spurious`` = fraction of
rendered pixels farther than ``tol`` from any ink; ``open_ends`` = fraction of line / arc
end points near another entity's end but not joined to it; primary
``score = coverage - spurious - 0.1 * open_ends`` (a closed outline is part of the goal, so a
snap that closes the last joints may cost a little coverage).

Final metrics (against synthetic ground truth): primitive precision / recall / F1 with a
one-to-one assignment (types agree, end points / centres within 1.5% of the part
diagonal, radii within 3%, lines undirected), mean parameter error, closed-loop rate,
entity count and symmetric Chamfer distance in mm.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from . import geom
from .raster import dist_to, render

ERROR_MAP_SIDE = 256  # long side of the error heatmap payload (the UI scales it up)
POS_TOL = 0.015   # fraction of the part diagonal
RAD_TOL = 0.03    # relative radius tolerance


def loop_tolerances(stroke_px: float) -> tuple[float, float]:
    """(coverage tol, spurious tol) in px."""
    return max(2.0, 0.5 * stroke_px + 1.0), max(2.0, 0.5 * stroke_px + 1.0)


def _roi(target, pad: int):
    roi = getattr(target, "_roi_cache", None)
    if roi is None or roi[0] != pad:
        ys, xs = np.nonzero(target.ink)
        H, W = target.ink.shape
        if len(xs) == 0:
            box = (0, H, 0, W)
        else:
            box = (max(0, ys.min() - pad), min(H, ys.max() + pad + 1), max(0, xs.min() - pad), min(W, xs.max() + pad + 1))
        roi = (pad, box)
        try:
            target._roi_cache = roi
        except AttributeError:
            pass
    return roi[1]


def loop_metrics(target, ents, s: float) -> tuple[dict, dict]:
    """Returns (values, buffers) where buffers hold the masks for the error map."""
    shape = target.ink.shape
    rend = render(ents, shape, s, 1) > 0
    tc, ts = loop_tolerances(target.stroke_px)
    # distances are only needed near the ink: rendered pixels outside the padded ink box are
    # farther than the tolerance from every centreline pixel anyway
    y0, y1, x0, x1 = _roi(target, int(np.ceil(max(tc, ts))) + 4)
    d_r = dist_to(rend[y0:y1, x0:x1])
    cpix = target.centre[y0:y1, x0:x1]
    n_c = max(int(cpix.sum()), 1)
    covered = cpix & (d_r <= tc)
    coverage = covered.sum() / n_c
    n_r = int(rend.sum())
    far = rend & (target.dist_to_ink > ts)
    spurious = far.sum() / n_r if n_r else 0.0
    chamfer = 0.5 * (float(d_r[cpix].mean()) if rend.any() else float("nan"))
    if n_r:
        chamfer += 0.5 * float(target.dist_to_ink[rend].mean())
    vals = {"score": float(coverage - spurious), "coverage": float(coverage), "spurious": float(spurious),
            "chamfer_px": chamfer if math.isfinite(chamfer) else -1.0, "entities": float(len(ents))}
    cov_full = np.zeros(shape, bool)
    cov_full[y0:y1, x0:x1] = covered
    return vals, {"rend": rend, "covered": cov_full, "missing": target.centre & ~cov_full, "far": far}


def entity_key(e) -> tuple:
    """Hashable identity of an entity's geometry (cheaper than the JSON action key)."""
    return (e.op, tuple(sorted(e.params.items())))


OPEN_END_WEIGHT = 0.1  # score penalty when every joint is open by the full join tolerance


def open_end_fraction(ents, exact: float, join_tol: float = 0.0) -> float:
    """Mean relative gap of the line / arc end points: for an end whose nearest partner end is
    within ``join_tol`` but not coincident (within ``exact``) the gap / ``join_tol``, else 0.
    Joints a snap should close count in proportion to their gap; a freshly added, well
    fitted entity opens small gaps only, and dangling ends (the neighbour is not drawn yet)
    do not count. 0 when every joint is closed."""
    pts, owner = [], []
    for i, e in enumerate(ents):
        if e.op in ("line", "arc"):
            for q in geom.endpoints(e):
                pts.append(q)
                owner.append(i)
    if not pts:
        return 0.0
    P = np.array(pts)
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    o = np.array(owner)
    D[o[:, None] == o[None, :]] = np.inf
    dmin = D.min(axis=1)
    if join_tol <= 0:
        return 0.0
    return float(np.mean(np.where((dmin > exact) & (dmin <= join_tol), dmin / join_tol, 0.0)))


class LoopScorer:
    """Incremental version of :func:`loop_metrics` for the closed loop.

    Per entity (cached by geometry) it keeps the exact distance from every target
    centreline pixel to the entity and the flat indices of the pixels the entity covers
    (sampled every half pixel). A step therefore only processes the entities that are new
    or changed; the union over the current list is a few array reductions. Coverage uses
    the analytic distance instead of a distance transform of a 1-px rendering (the two
    differ by under a pixel); spurious and the Chamfer term use the precomputed
    ``target.dist_to_ink``.
    """

    def __init__(self, target, s: float, max_cache: int = 4096, join_tol: float = 0.0):
        self.target = target
        self.s = float(s)
        H, W = target.ink.shape
        self.H, self.W = H, W
        self.tc, self.ts = loop_tolerances(target.stroke_px)
        ys, xs = np.nonzero(target.centre)
        self.cidx = (ys * W + xs).astype(np.int64)
        self.cpts = np.stack([xs * self.s, (H - ys) * self.s], axis=1).astype(np.float64)
        # drawing a stroke over a bridged gap is not spurious
        dti = getattr(target, "dist_to_ink_b", None)
        self.dti = (target.dist_to_ink if dti is None else dti).ravel()
        self.max_cache = max_cache
        self.exact = 1e-6 * max(1.0, math.hypot(H, W) * self.s)
        self.join_tol = float(join_tol)
        self._cache: dict = {}
        self._rgb0 = None
        self._f = min(1.0, ERROR_MAP_SIDE / max(H, W))
        self._small = (max(1, int(round(W * self._f))), max(1, int(round(H * self._f))))
        ink8 = target.ink.view(np.uint8) if target.ink.dtype == bool else target.ink.astype(np.uint8)
        if self._f < 1.0:
            self._ink_small = cv2.resize(ink8 * np.uint8(255), self._small, interpolation=cv2.INTER_AREA) > 0
        else:
            self._ink_small = ink8 > 0

    def _entity(self, e):
        k = entity_key(e)
        hit = self._cache.get(k)
        if hit is not None:
            return hit
        if len(self.cpts):
            d = (geom.point_to_entity_dist(self.cpts, e) / self.s).astype(np.float32)
        else:
            d = np.zeros(0, np.float32)
        q = geom.sample(e, 0.5 * self.s)
        col = np.rint(q[:, 0] / self.s).astype(np.int64)
        row = np.rint(self.H - q[:, 1] / self.s).astype(np.int64)
        ok = (col >= 0) & (col < self.W) & (row >= 0) & (row < self.H)
        idx = np.unique(row[ok] * self.W + col[ok])
        if len(self._cache) >= self.max_cache:
            self._cache.clear()
        self._cache[k] = (d, idx)
        return d, idx

    def evaluate(self, ents) -> tuple[dict, dict]:
        ents = [e for e in ents if e.op in geom.ENTITY_OPS]
        parts = [self._entity(e) for e in ents]
        n_c = len(self.cidx)
        if parts and n_c:
            dmin = parts[0][0] if len(parts) == 1 else np.minimum.reduce([p[0] for p in parts])
        else:
            dmin = np.full(n_c, np.inf, np.float32)
        cov = dmin <= self.tc
        coverage = float(cov.sum()) / max(n_c, 1)
        rend = (np.unique(np.concatenate([p[1] for p in parts])) if len(parts) > 1
                else (parts[0][1] if parts else np.zeros(0, np.int64)))
        n_r = len(rend)
        dr = self.dti[rend]
        far = dr > self.ts
        spurious = float(far.sum()) / n_r if n_r else 0.0
        chamfer = -1.0
        if n_r and n_c:
            chamfer = 0.5 * float(dmin.mean()) + 0.5 * float(dr.mean())
        open_frac = open_end_fraction(ents, self.exact, self.join_tol)
        vals = {"score": coverage - spurious - OPEN_END_WEIGHT * open_frac, "coverage": coverage,
                "spurious": spurious, "open_ends": open_frac, "chamfer_px": chamfer, "entities": float(len(ents))}
        return vals, {"covered": self.cidx[cov], "missing": self.cidx[~cov], "rend": rend, "far": rend[far]}

    def error_image(self, buf) -> np.ndarray:
        """Same colour code as :func:`error_image`, built directly at the payload size."""
        sw, sh = self._small
        if self._rgb0 is None:
            self._rgb0 = _PALETTE[self._ink_small.astype(np.uint8)]
        rgb = self._rgb0.copy()
        f = self._f
        for cls, key in ((2, "covered"), (3, "missing"), (4, "rend"), (5, "far")):
            idx = buf[key]
            if len(idx):
                r = np.minimum((idx // self.W * f).astype(np.int64), sh - 1)
                c = np.minimum((idx % self.W * f).astype(np.int64), sw - 1)
                rgb[r, c] = _PALETTE[cls]
        return rgb


_PALETTE = np.array([(250, 250, 250), (215, 215, 215), (60, 170, 90), (225, 50, 50), (30, 30, 30),
                     (40, 90, 235)], np.uint8)



def error_image(target, buf, max_side: int = ERROR_MAP_SIDE) -> np.ndarray:
    """RGB error map: faint ink, green = explained centreline, red = missing, blue = spurious,
    dark = current entities. Downscaled class by class (any pixel of a class in a cell marks
    the cell, later classes win) so 1-px features survive."""
    H, W = target.ink.shape
    f = min(1.0, max_side / max(H, W))
    size = (max(1, int(round(W * f))), max(1, int(round(H * f))))

    def small(m):
        m8 = m.view(np.uint8) if m.dtype == bool else m.astype(np.uint8)
        if f >= 1.0:
            return m8 > 0
        return cv2.resize(m8 * np.uint8(255), size, interpolation=cv2.INTER_AREA) > 0

    lab = np.zeros((size[1], size[0]), np.uint8)
    for cls, m in ((1, target.ink), (2, buf["covered"]), (3, buf["missing"]), (4, buf["rend"]), (5, buf["far"])):
        lab[small(m)] = cls
    return _PALETTE[lab]


def downscale(img: np.ndarray, max_side: int = 512) -> np.ndarray:
    H, W = img.shape[:2]
    f = max_side / max(H, W)
    if f >= 1:
        return img
    return cv2.resize(img, (max(1, int(round(W * f))), max(1, int(round(H * f)))), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ ground truth

def _pair_err(p, g, dtol: float):
    """Mean position error (mm) if p matches g, else None."""
    if p.op != g.op:
        return None
    a, b = p.params, g.params
    if p.op == "line":
        P, G = geom.endpoints(p), geom.endpoints(g)
        e1 = max(np.linalg.norm(P[0] - G[0]), np.linalg.norm(P[1] - G[1]))
        e2 = max(np.linalg.norm(P[0] - G[1]), np.linalg.norm(P[1] - G[0]))
        if min(e1, e2) > dtol:
            return None
        if e1 <= e2:
            return 0.5 * (np.linalg.norm(P[0] - G[0]) + np.linalg.norm(P[1] - G[1]))
        return 0.5 * (np.linalg.norm(P[0] - G[1]) + np.linalg.norm(P[1] - G[0]))
    dc = math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])
    if dc > dtol or abs(a["r"] - b["r"]) > RAD_TOL * b["r"]:
        return None
    if p.op == "circle":
        return dc
    P, G = geom.endpoints(p), geom.endpoints(g)
    e1 = max(np.linalg.norm(P[0] - G[0]), np.linalg.norm(P[1] - G[1]))
    e2 = max(np.linalg.norm(P[0] - G[1]), np.linalg.norm(P[1] - G[0]))
    if min(e1, e2) > dtol:
        return None
    return (dc + min(e1, e2)) / 2


def _sample_all(ents, step):
    pts = [geom.sample(e, step) for e in ents if e.op in geom.ENTITY_OPS]
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def part_diagonal(ents) -> float:
    x0, y0, x1, y1 = geom.bounds(ents)
    return float(math.hypot(x1 - x0, y1 - y0))


def evaluate(pred, gt, diag: float | None = None) -> dict:
    pred = [e for e in pred if e.op in geom.ENTITY_OPS]
    gt = [e for e in gt if e.op in geom.ENTITY_OPS]
    diag = diag or part_diagonal(gt)
    dtol = POS_TOL * diag
    matched, errs, rerrs = 0, [], []
    if pred and gt:
        C = np.full((len(pred), len(gt)), 1e9)
        for i, p in enumerate(pred):
            for j, g in enumerate(gt):
                e = _pair_err(p, g, dtol)
                if e is not None:
                    C[i, j] = e
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            if C[i, j] < 1e8:
                matched += 1
                errs.append(C[i, j])
                if pred[i].op != "line":
                    rerrs.append(abs(pred[i].params["r"] - gt[j].params["r"]) / gt[j].params["r"])
    prec = matched / len(pred) if pred else 0.0
    rec = matched / len(gt) if gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    loops = geom.chain_loops(pred, 1e-6 * diag) if pred else []
    closed = sum(1 for lp in loops if lp["closed"])
    step = diag / 2000
    P, G = _sample_all(pred, step), _sample_all(gt, step)
    if len(P) and len(G):
        chamfer = 0.5 * (cKDTree(G).query(P)[0].mean() + cKDTree(P).query(G)[0].mean())
    else:
        chamfer = float("nan")
    return {
        "precision": prec, "recall": rec, "f1": f1, "matched": matched,
        "entities": len(pred), "gt_entities": len(gt),
        "mean_pos_err_mm": float(np.mean(errs)) if errs else float("nan"),
        "mean_radius_err_rel": float(np.mean(rerrs)) if rerrs else float("nan"),
        "loops": len(loops), "closed_loops": closed,
        "closed_loop_rate": closed / len(loops) if loops else 0.0,
        "chamfer_mm": float(chamfer), "diag_mm": diag,
    }


def align_similarity(pred, gt, iters: int = 40, trim: float = 0.8) -> tuple[list, dict]:
    """Best similarity transform (scale, rotation, translation) of ``pred`` onto ``gt`` by
    trimmed ICP on sampled points (Umeyama per iteration). Used to score outputs whose frame
    is unknown (e.g. a photo processed without rectification). Returns (pred mapped, info)."""
    pred = [e for e in pred if e.op in geom.ENTITY_OPS]
    gt = [e for e in gt if e.op in geom.ENTITY_OPS]
    if not pred or not gt:
        return pred, {"scale": 1.0, "rotation_deg": 0.0, "t": [0.0, 0.0], "rms": float("nan")}
    diag = part_diagonal(gt)
    G = _sample_all(gt, diag / 800)
    P = _sample_all(pred, part_diagonal(pred) / 800)
    tree = cKDTree(G)
    # initial guess: centroids and RMS spread
    sc = float(np.sqrt(((G - G.mean(0)) ** 2).sum(1).mean()) / max(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()), 1e-12))
    R = np.eye(2)
    t = G.mean(0) - sc * P.mean(0)
    rms = float("nan")
    for _ in range(iters):
        Q = sc * P @ R.T + t
        d, j = tree.query(Q)
        keep = d <= np.quantile(d, trim)
        A, B = P[keep], G[j[keep]]
        ma, mb = A.mean(0), B.mean(0)
        A0, B0 = A - ma, B - mb
        U, S, Vt = np.linalg.svd(B0.T @ A0)
        D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
        R_new = U @ D @ Vt
        sc_new = float(np.trace(np.diag(S) @ D) / max((A0 ** 2).sum(), 1e-12))
        t_new = mb - sc_new * R_new @ ma
        done = np.allclose(R_new, R, atol=1e-10) and abs(sc_new - sc) < 1e-10 * sc
        R, sc, t = R_new, sc_new, t_new
        rms = float(np.sqrt(np.mean(d[keep] ** 2)))
        if done:
            break
    ang = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    fn = lambda q: sc * (R @ q) + t  # noqa: E731
    out = [geom.map_entity(e, fn, sc) for e in pred]
    return out, {"scale": sc, "rotation_deg": ang, "t": [float(t[0]), float(t[1])], "rms": rms}
