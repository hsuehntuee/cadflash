"""Track B metrics.

Loop metrics (every step, against the image): ``coverage`` = fraction of target
centreline pixels within ``tol`` of the rendered entities; ``spurious`` = fraction of
rendered pixels farther than ``tol`` from any ink; primary ``score = coverage - spurious``.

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


_PALETTE = np.array([(250, 250, 250), (215, 215, 215), (60, 170, 90), (225, 50, 50), (30, 30, 30),
                     (40, 90, 235)], np.uint8)


ERROR_MAP_SIDE = 256  # long side of the error heatmap payload (the UI scales it up)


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
