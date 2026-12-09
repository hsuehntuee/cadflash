"""Baselines on the same loops: polyline-only (cv2.approxPolyDP -> lines) and, only when
``potracer`` is importable, Potrace (Beziers, so only entity count / closure / Chamfer)."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .contours import extract_loops
from .geom import line
from .metrics import evaluate


def polyline_baseline(target, s: float, epsilon_px: float | None = None, loops=None) -> list:
    H = target.ink.shape[0]
    eps = epsilon_px if epsilon_px is not None else max(1.0, 0.5 * target.stroke_px)
    loops = loops if loops is not None else extract_loops(target.ink, target.stroke_px, target.gray)
    ents = []
    for lp in loops:
        poly = cv2.approxPolyDP(lp.pts.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :]
        P = np.stack([poly[:, 0] * s, (H - poly[:, 1]) * s], axis=1)
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            ents.append(line(a[0], a[1], b[0], b[1]))
    return ents


def run_polyline_baseline(target, s: float, gt=None, diag=None) -> dict:
    t = time.perf_counter()
    ents = polyline_baseline(target, s)
    ms = (time.perf_counter() - t) * 1000.0
    res = {"name": "polyline", "entities": len(ents), "ms": ms}
    if gt is not None:
        res.update({f"gt_{k}": v for k, v in evaluate(ents, gt, diag).items()})
    return res


def potrace_available() -> bool:
    try:
        import potrace  # noqa: F401  (potracer installs the "potrace" module)

        return True
    except Exception:  # noqa: BLE001
        return False


def run_potrace_baseline(target) -> dict | None:
    if not potrace_available():
        return None
    import potrace

    t = time.perf_counter()
    path = potrace.Bitmap(target.ink).trace()
    n = sum(len(c.segments) for c in path)
    return {"name": "potrace", "entities": n, "curves": len(path), "ms": (time.perf_counter() - t) * 1000.0,
            "note": "Potrace outputs Bezier curves and traces both stroke edges, so F1 is not defined"}


__all__ = ["polyline_baseline", "run_polyline_baseline", "potrace_available", "run_potrace_baseline"]
