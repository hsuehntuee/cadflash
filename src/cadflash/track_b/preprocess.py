"""Image -> ink mask, stroke width and distance fields."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MAX_SIDE = 1024  # working resolution cap (long side, px)


@dataclass
class Target:
    gray: np.ndarray        # flattened grayscale, uint8 (ink dark)
    ink: np.ndarray         # bool mask
    stroke_px: float        # estimated stroke width (px)
    centre: np.ndarray      # bool, ridge of the ink distance transform (approximate centreline)
    dist_to_ink: np.ndarray  # float32, px distance of every pixel to the nearest ink pixel
    scale: float            # working px per input px (<= 1)
    ms: float = 0.0

    @property
    def shape(self):
        return self.ink.shape


def load_image(path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        g = img
    elif img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)
        g = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    else:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.dtype != np.uint8:
        g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return g


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by a large blur of the paper (strokes removed first by a max filter)."""
    h, w = gray.shape
    f = 4  # estimate the paper at 1/4 resolution: same result, ~10x cheaper
    small = cv2.resize(gray, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    small = cv2.dilate(small, np.ones((5, 5), np.uint8))  # removes strokes up to ~16 px wide
    small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), max(h, w) / (24.0 * f))
    paper = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    flat = gray.astype(np.float32) / np.maximum(paper, 1.0) * 255.0
    return np.clip(flat, 0, 255).astype(np.uint8)


def estimate_stroke_width(ink: np.ndarray) -> float:
    """Stroke width = ink area / stroke length, with the stroke length taken as half the
    total boundary length of the ink (each stroke has two edges). Falls back to the
    distance-transform ridge for blobs."""
    ink8 = ink.astype(np.uint8)
    area = float(ink8.sum())
    if area > 0:
        cs, _ = cv2.findContours(ink8, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        per = sum(cv2.arcLength(c, True) for c in cs)
        if per > 0:
            # the contour runs through boundary pixel centres; measured -1 px bias on renders
            return float(max(1.0, area / (0.5 * per) - 1.0))
    return _ridge_width(ink)


def _ridge_width(ink: np.ndarray) -> float:
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ridge = ink & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8)) - 1e-6) & (dt > 0)
    vals = dt[ridge]
    if vals.size == 0:
        return 1.0
    return float(max(1.0, 2.0 * np.median(vals) - 1.0))


def preprocess(img: np.ndarray) -> Target:
    import time

    t0 = time.perf_counter()
    gray = to_gray(img)
    h, w = gray.shape
    scale = 1.0
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        gray = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    flat = flatten_illumination(gray)
    smooth = cv2.GaussianBlur(flat, (0, 0), 0.8)
    thr, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = smooth < thr
    if ink.mean() > 0.35:  # Otsu failed (e.g. almost blank page): fall back to adaptive
        ink = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15) > 0
    ink8 = ink.astype(np.uint8)
    ink8 = cv2.morphologyEx(ink8, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    # drop specks: components smaller than a few stroke widths of area
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink8, connectivity=8)
    sw = estimate_stroke_width(ink8.astype(bool))
    min_area = max(12, int(4 * sw * sw))
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    ink = keep[lab]
    sw = estimate_stroke_width(ink)
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    centre = ink & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8)) - 1e-6) & (dt > 0.5)
    dist_to_ink = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return Target(gray=flat, ink=ink, stroke_px=sw, centre=centre, dist_to_ink=dist_to_ink, scale=scale,
                  ms=(time.perf_counter() - t0) * 1000.0)
