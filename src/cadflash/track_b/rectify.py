"""Perspective rectification from a paper sheet.

A photo of a drawing usually shows the sheet as a bright quadrilateral on a darker desk.
``find_sheet`` finds that quadrilateral (sub-pixel corners from straight-line fits to its
four edges); ``rectify`` warps it to a fronto-parallel view before preprocessing. With a
known paper size (``a4``, ``a5``, ``letter``) the warp also fixes the scale, so the output
is in true millimetres without ``--mm-per-px``.

Detection is conservative: the sheet must cover at least ``MIN_AREA`` of the image, be
clearly brighter than what surrounds it, and leave some background visible. A scan or a
photo where the paper fills the frame is returned unchanged.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

PAPERS = {"a4": (210.0, 297.0), "a5": (148.0, 210.0), "letter": (215.9, 279.4)}  # portrait w, h (mm)
MIN_AREA = 0.25        # sheet area / image area
MAX_AREA = 0.97        # above this the sheet fills the frame: nothing to rectify
MIN_CONTRAST = 40.0    # grey levels between the sheet and its surroundings
DETECT_SIDE = 640      # detection runs on a copy at most this large
EDGE_MARGIN = 0.012    # fraction of the output size painted white along the rectified border
ASPECT_SNAP = 0.04     # without a paper size, snap the aspect to a known paper within 4%


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        g = img
    elif img.shape[2] == 4:
        g = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    else:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.dtype != np.uint8:
        g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return g


def order_corners(pts) -> np.ndarray:
    """Corners ordered top-left, top-right, bottom-right, bottom-left (image coordinates)."""
    P = np.asarray(pts, np.float64).reshape(4, 2)
    c = P.mean(axis=0)
    ang = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
    P = P[np.argsort(ang)]  # clockwise on screen (y down), starting anywhere
    k = int(np.argmin(P.sum(axis=1)))  # top-left has the smallest x + y
    return np.roll(P, -k, axis=0)


def _fit_edge_lines(contour: np.ndarray, quad: np.ndarray):
    """TLS line per quad edge from the contour points near it (corners excluded)."""
    lines = []
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            return None
        u = d / L
        n = np.array([-u[1], u[0]])
        rel = contour - a
        t = rel @ u
        off = rel @ n
        sel = (t > 0.1 * L) & (t < 0.9 * L) & (np.abs(off) < max(3.0, 0.03 * L))
        Q = contour[sel]
        if len(Q) < 10:
            return None
        c = Q.mean(axis=0)
        w, V = np.linalg.eigh((Q - c).T @ (Q - c))
        lines.append((c, V[:, 1]))
    return lines


def _intersect(l1, l2):
    (p, d), (q, f) = l1, l2
    den = d[0] * f[1] - d[1] * f[0]
    if abs(den) < 1e-9:
        return None
    t = ((q - p)[0] * f[1] - (q - p)[1] * f[0]) / den
    return p + t * d


def find_sheet(image: np.ndarray, min_area: float = MIN_AREA) -> np.ndarray | None:
    """Corners (4 x 2 float, TL, TR, BR, BL, input pixel coordinates) of a bright paper sheet
    on a darker background covering at least ``min_area`` of the image, else None."""
    g = _gray(image)
    H, W = g.shape
    # quick exit: a sheet on a desk leaves a darker image border; a scan does not
    b = max(2, int(round(0.02 * min(H, W))))
    border = np.concatenate([g[:b, ::4].ravel(), g[-b:, ::4].ravel(), g[::4, :b].ravel(), g[::4, -b:].ravel()])
    if float(np.median(border)) > float(np.percentile(g[::4, ::4], 90)) - MIN_CONTRAST:
        return None
    f = min(1.0, DETECT_SIDE / max(H, W))
    small = cv2.resize(g, (max(1, int(round(W * f))), max(1, int(round(H * f)))),
                       interpolation=cv2.INTER_AREA) if f < 1.0 else g
    h, w = small.shape
    blur = cv2.GaussianBlur(small, (0, 0), 2.0)
    thr, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(3, int(round(0.01 * max(h, w))) | 1)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (lab == big).astype(np.uint8)
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    cnt = max(cs, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    area = float(cv2.contourArea(hull))
    if area < min_area * h * w or area > MAX_AREA * h * w:
        return None
    quad = None
    per = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4:
            quad = ap[:, 0, :].astype(np.float64)
            break
    if quad is None or not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
        return None
    # contrast: the sheet must be clearly brighter than a band just outside it
    inside = np.zeros_like(small)
    cv2.fillConvexPoly(inside, quad.astype(np.int32), 1)
    ring = cv2.dilate(inside, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) - inside
    ring[:1, :] = ring[-1:, :] = 0
    ring[:, :1] = ring[:, -1:] = 0
    if ring.sum() < 0.02 * h * w * 0.1:
        return None  # no background visible around the sheet
    if float(small[inside > 0].mean()) - float(small[ring > 0].mean()) < MIN_CONTRAST:
        return None
    quad = order_corners(quad)
    # sub-pixel corners: straight lines through each edge's boundary points, intersected
    pts = cnt[:, 0, :].astype(np.float64)
    lines = _fit_edge_lines(pts, quad)
    if lines is not None:
        ref = [_intersect(lines[k - 1], lines[k]) for k in range(4)]
        if all(r is not None for r in ref):
            ref = np.array(ref)
            if np.abs(ref - quad).max() <= 0.05 * math.hypot(h, w):
                quad = order_corners(ref)
    # boundary pixel centres lie half a pixel inside the sheet edge; map back to input pixels
    c = quad.mean(axis=0)
    v = quad - c
    quad = quad + 0.5 * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return ((quad + 0.5) / f - 0.5).astype(np.float64)


def _edge_lengths(q: np.ndarray):
    top, right = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])
    bottom, left = np.linalg.norm(q[2] - q[3]), np.linalg.norm(q[3] - q[0])
    return float(top), float(right), float(bottom), float(left)


def sheet_aspect(q: np.ndarray, width: int, height: int) -> float:
    """Width / height of the real rectangle seen as quadrilateral ``q`` (TL, TR, BR, BL), by
    the method of Zhang and He ("Whiteboard scanning", 2007): with square pixels and the
    principal point at the image centre the homography gives the focal length and the aspect.
    Falls back to the ratio of mean edge lengths when the view is too close to frontal."""
    u0, v0 = (width - 1) / 2.0, (height - 1) / 2.0
    m1, m2, m4, m3 = (np.array([p[0], p[1], 1.0]) for p in q)  # m1 TL, m2 TR, m3 BL, m4 BR
    top, right, bottom, left = _edge_lengths(q)
    fallback = (0.5 * (top + bottom)) / max(0.5 * (left + right), 1e-9)
    try:
        k2 = np.cross(m1, m4) @ m3 / (np.cross(m2, m4) @ m3)
        k3 = np.cross(m1, m4) @ m2 / (np.cross(m3, m4) @ m2)
        n2, n3 = k2 * m2 - m1, k3 * m3 - m1
        if abs(n2[2]) < 1e-9 or abs(n3[2]) < 1e-9:
            return fallback
        f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0)
               + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)) / (n2[2] * n3[2])
        if not np.isfinite(f2) or f2 <= 0:
            return fallback
        Ai = np.linalg.inv(np.array([[math.sqrt(f2), 0, u0], [0, math.sqrt(f2), v0], [0, 0, 1.0]]))
        a2 = (n2 @ Ai.T @ Ai @ n2) / (n3 @ Ai.T @ Ai @ n3)
        if not np.isfinite(a2) or a2 <= 0:
            return fallback
        return float(math.sqrt(a2))
    except (np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError):
        return fallback


def rectify(image: np.ndarray, corners=None, paper: str | None = None) -> tuple[np.ndarray, dict]:
    """Warp the sheet to a fronto-parallel view. Returns (image, info).

    ``info["applied"]`` says whether anything was done. With ``paper`` the output has a known
    scale ``info["mm_per_px"]`` (orientation chosen from the photo); without it the aspect
    ratio comes from the quadrilateral (snapped to a standard paper aspect when within 4%)
    and ``mm_per_px`` is None.
    """
    if paper is not None and paper.lower() not in PAPERS:
        raise ValueError(f"unknown paper {paper!r}; choose from {sorted(PAPERS)}")
    q = find_sheet(image) if corners is None else order_corners(corners)
    if q is None:
        return image, {"applied": False, "reason": "no sheet found", "paper": paper}
    top, right, bottom, left = _edge_lengths(q)
    wq, hq = max(top, bottom), max(left, right)
    info = {"applied": True, "corners": np.round(q, 2).tolist(), "paper": paper}
    if paper is not None:
        pw, ph = PAPERS[paper.lower()]
        if (wq > hq) != (pw > ph):
            pw, ph = ph, pw  # landscape
        ppm = max(wq / pw, hq / ph)  # keep the resolution of the longer measured side
        out_w, out_h = pw * ppm, ph * ppm
        info.update(mm_per_px=1.0 / ppm, sheet_mm=[pw, ph], orientation="landscape" if pw > ph else "portrait")
    else:
        aspect = sheet_aspect(q, image.shape[1], image.shape[0])
        snapped = None
        for name, (pw, ph) in PAPERS.items():
            for a in (pw / ph, ph / pw):
                if abs(aspect / a - 1.0) <= ASPECT_SNAP and (snapped is None or abs(aspect / a - 1) < snapped[2]):
                    snapped = (name, a, abs(aspect / a - 1))
        if snapped is not None:
            aspect = snapped[1]
            info["aspect_snapped_to"] = snapped[0]
        out_w = max(wq, hq * aspect)
        out_h = out_w / aspect
        info.update(mm_per_px=None, aspect=round(float(aspect), 5))
    W, H = int(math.ceil(out_w)), int(math.ceil(out_h))
    dst = np.array([[-0.5, -0.5], [out_w - 0.5, -0.5], [out_w - 0.5, out_h - 0.5], [-0.5, out_h - 0.5]])
    Hm = cv2.getPerspectiveTransform(q.astype(np.float32), dst.astype(np.float32))
    border = (255,) * (1 if image.ndim == 2 else image.shape[2])
    out = cv2.warpPerspective(image, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=border)
    m = max(2, int(round(EDGE_MARGIN * max(W, H))))
    out[:m] = 255
    out[-m:] = 255
    out[:, :m] = 255
    out[:, -m:] = 255
    info.update(size=[W, H], homography=np.round(Hm, 8).tolist(), edge_margin_px=m)
    return out, info


__all__ = ["PAPERS", "find_sheet", "rectify", "order_corners", "sheet_aspect"]
