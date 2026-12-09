"""Rasterise Track B entities at the working resolution (OpenCV) and distance fields."""
from __future__ import annotations

import cv2
import numpy as np

from . import geom


def ent_px(e, H: int, s: float, step_px: float = 1.0) -> np.ndarray:
    """Entity polyline in pixel coordinates (col, row), float."""
    pts = geom.sample(e, step_px * s)
    return np.stack([pts[:, 0] / s, H - pts[:, 1] / s], axis=1)


def render(ents, shape, s: float, thickness: int = 1, value: int = 255, img=None, color=None,
           aa: bool = False) -> np.ndarray:
    """Draw entities (mm) into a uint8 image of ``shape`` (H, W[, 3])."""
    H = shape[0]
    out = np.zeros(shape, np.uint8) if img is None else img
    col = value if color is None else color
    for e in ents:
        if e.op not in geom.ENTITY_OPS:
            continue
        q = np.round(ent_px(e, H, s) * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [q], e.op == "circle", col, thickness, cv2.LINE_AA if aa else cv2.LINE_8, shift=4)
    return out


def dist_to(mask: np.ndarray) -> np.ndarray:
    """Distance (px) from every pixel to the nearest nonzero pixel of ``mask``."""
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    return cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
