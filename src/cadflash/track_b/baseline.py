"""Baselines scored with the same ``metrics.evaluate``:

* polyline: the same stroke loops simplified by ``cv2.approxPolyDP`` into lines only;
* hough: classic detectors on the same preprocessed image, no loop extraction or fitting:
  ``cv2.HoughLinesP`` on the ink skeleton (collinear pieces merged) and
  ``cv2.HoughCircles`` (gradient-alt) on the flattened grey image; lines and circles only;
* potrace: only when ``potracer`` is importable (it is not installed here; the bench says
  so). Potrace outputs Bezier curves along both stroke edges, so only counts are reported.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .contours import extract_loops
from .geom import circle, line
from .metrics import evaluate


def polyline_baseline(target, s: float, epsilon_px: float | None = None, loops=None) -> list:
    H = target.ink.shape[0]
    eps = epsilon_px if epsilon_px is not None else max(1.0, 0.5 * target.stroke_px)
    loops = loops if loops is not None else extract_loops(getattr(target, "loop_ink", target.ink), target.stroke_px,
                                                          target.gray)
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


HOUGH_LINE_DEG = 2.0  # collinear Hough pieces within this angle ...
HOUGH_MERGE_W = 1.5   # ... and this many stroke widths apart are one line


def _skeleton(ink: np.ndarray) -> np.ndarray:
    try:
        from skimage.morphology import skeletonize

        return skeletonize(ink.astype(bool))
    except Exception:  # noqa: BLE001 - fall back to the distance-ridge centreline
        return None


def hough_segments(raw) -> np.ndarray:
    """``cv2.HoughLinesP`` output as an ``(N, 4)`` array of ``x1, y1, x2, y2``.

    OpenCV 4 returns ``(N, 1, 4)`` (or ``None`` when nothing is found); other builds return
    ``(N, 4)``. Both, and ``None``, give the same ``(N, 4)`` result here.
    """
    if raw is None:
        return np.zeros((0, 4), dtype=np.int32)
    return np.asarray(raw).reshape(-1, 4)


def _merge_collinear(segs: np.ndarray, sw: float) -> list[np.ndarray]:
    """Greedy merge of HoughLinesP pieces lying on one line (angle and offset close, gaps
    or overlaps along it allowed up to a few stroke widths)."""
    segs = [s.astype(np.float64) for s in segs]
    segs.sort(key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1]))
    out = []
    used = [False] * len(segs)
    for i, a in enumerate(segs):
        if used[i]:
            continue
        p, q = a[:2], a[2:]
        d = (q - p) / max(np.linalg.norm(q - p), 1e-9)
        n = np.array([-d[1], d[0]])
        lo, hi = 0.0, float((q - p) @ d)
        for j in range(i + 1, len(segs)):
            if used[j]:
                continue
            b = segs[j]
            e = (b[2:] - b[:2]) / max(np.linalg.norm(b[2:] - b[:2]), 1e-9)
            if abs(float(d @ e)) < math.cos(math.radians(HOUGH_LINE_DEG)):
                continue
            if max(abs(float((b[:2] - p) @ n)), abs(float((b[2:] - p) @ n))) > HOUGH_MERGE_W * sw:
                continue
            t0, t1 = sorted((float((b[:2] - p) @ d), float((b[2:] - p) @ d)))
            if t0 > hi + 3 * sw or t1 < lo - 3 * sw:
                continue
            lo, hi = min(lo, t0), max(hi, t1)
            used[j] = True
        out.append(np.r_[p + lo * d, p + hi * d])
    return out


def hough_baseline(target, s: float) -> list:
    """Lines and circles from OpenCV's Hough transforms on the preprocessed target."""
    H, W = target.ink.shape
    sw = float(target.stroke_px)
    sk = _skeleton(target.ink)
    thin = (sk if sk is not None else target.centre).astype(np.uint8) * 255
    min_len = max(10.0, 4.0 * sw)
    raw = cv2.HoughLinesP(thin, 1, np.pi / 360, threshold=max(10, int(min_len * 0.6)),
                          minLineLength=min_len, maxLineGap=max(3.0, 2.0 * sw))
    gray = cv2.GaussianBlur(target.gray, (0, 0), 1.0)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(4.0, 2 * sw), param1=200,
                               param2=0.85, minRadius=int(max(3, 2 * sw)), maxRadius=int(max(H, W) // 2))
    circ = []
    if circles is not None:
        for cx, cy, r in circles[0]:
            # a stroked circle has two edges (r -/+ w/2): keep one circle per centre
            for c in circ:
                if np.hypot(c[0] - cx, c[1] - cy) < sw and abs(c[2] - r) < 1.5 * sw:
                    c[2] = 0.5 * (c[2] + r)
                    break
            else:
                circ.append([float(cx), float(cy), float(r)])
    ents = [circle(cx * s, (H - cy) * s, r * s) for cx, cy, r in circ]
    segs = hough_segments(raw)
    if len(segs):
        for seg in _merge_collinear(segs, sw):
            P = np.array([seg[:2], seg[2:]])
            on_circle = any(np.all(np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r) < 1.5 * sw) for cx, cy, r in circ)
            if on_circle:
                continue
            ents.append(line(P[0, 0] * s, (H - P[0, 1]) * s, P[1, 0] * s, (H - P[1, 1]) * s))
    return ents


def run_hough_baseline(target, s: float, gt=None, diag=None) -> dict:
    t = time.perf_counter()
    ents = hough_baseline(target, s)
    ms = (time.perf_counter() - t) * 1000.0
    res = {"name": "hough", "entities": len(ents), "ms": ms}
    if gt is not None:
        res.update({f"gt_{k}": v for k, v in evaluate(ents, gt, diag).items()})
    return res


def potrace_available() -> bool:
    """True when ``potracer`` (GPL, installs the ``potrace`` module) is installed. Probed with
    ``find_spec``: package code never imports it (decision 0030)."""
    import importlib.util

    try:
        return importlib.util.find_spec("potrace") is not None
    except (ImportError, ValueError):
        return False


# runs in its own process: argv[1] = .npy of the ink (bool), prints {"entities", "curves", "ms"}
_POTRACE_CHILD = ("import json, sys, time; import numpy as np; P = __import__('potrace'); "
                  "ink = np.load(sys.argv[1]); t = time.perf_counter(); path = P.Bitmap(ink).trace(); "
                  "ms = (time.perf_counter() - t) * 1000.0; "
                  "print(json.dumps({'entities': sum(len(c.segments) for c in path), "
                  "'curves': len(path), 'ms': ms}))")


def run_potrace_baseline(target, timeout_s: float = 120.0) -> dict | None:
    """Potrace on ``target.ink`` in a separate Python process (potracer is GPL and is never
    imported into this package, decision 0030). ``ms`` is the tracing time measured in that
    process. None when potracer is not installed or the process fails."""
    if not potrace_available():
        return None
    import json
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(prefix="cadflash_potrace_") as tmp:
        f = Path(tmp) / "ink.npy"
        np.save(f, np.asarray(target.ink, dtype=bool))
        try:
            r = subprocess.run([sys.executable, "-c", _POTRACE_CHILD, str(f)], capture_output=True, text=True,
                               timeout=timeout_s)
            if r.returncode != 0:
                return None
            d = json.loads(r.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None
    return {"name": "potrace", "entities": int(d["entities"]), "curves": int(d["curves"]), "ms": float(d["ms"]),
            "note": "Potrace outputs Bezier curves and traces both stroke edges, so F1 is not defined"}


__all__ = ["polyline_baseline", "run_polyline_baseline", "hough_baseline", "run_hough_baseline",
           "potrace_available", "run_potrace_baseline"]
