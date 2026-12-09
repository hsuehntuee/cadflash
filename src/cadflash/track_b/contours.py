"""Closed stroke loops as sub-pixel centreline point chains, with nesting depth.

Method ("midline level set"): every connected ink ring has an outer boundary and an
inner hole. With ``D_out`` = distance to the paper outside the ring's silhouette and
``D_in`` = distance to the hole, the stroke centreline is the zero level set of
``g = D_out - D_in``. It is extracted with sub-pixel marching squares
(scikit-image when installed, else a 4x upsampled OpenCV contour). The result does not
depend on the stroke-width estimate because both edges are used. A ring with a small
gap is closed morphologically (per component) before extraction. Components with
several holes (touching loops) fall back to offsetting each boundary by half the
stroke width.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

try:  # optional, exact marching squares
    from skimage.measure import find_contours as _sk_find_contours
except Exception:  # noqa: BLE001
    _sk_find_contours = None
try:  # optional, used to find stroke end points for gap bridging
    from skimage.morphology import skeletonize as _sk_skeletonize
except Exception:  # noqa: BLE001
    _sk_skeletonize = None

BRIDGE_MAX_W = 8.0    # bridge stroke gaps up to this many stroke widths ...
BRIDGE_MAX_PX = 30.0  # ... and at least this many px
BRIDGE_DIR_COS = -0.2  # an end must not point away from its partner by more than ~100 deg


@dataclass
class Loop:
    id: int
    pts: np.ndarray      # (n, 2) float px (col, row), closed implicitly (last != first)
    depth: int = 0       # 0 outer, 1 hole, 2 island in a hole, ...
    method: str = "midline"
    area: float = 0.0

    @property
    def bbox(self):
        return (float(self.pts[:, 0].min()), float(self.pts[:, 1].min()),
                float(self.pts[:, 0].max()), float(self.pts[:, 1].max()))

    @property
    def perimeter(self) -> float:
        d = np.diff(np.vstack([self.pts, self.pts[:1]]), axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _dt(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _level_contour(g: np.ndarray) -> np.ndarray | None:
    """Longest closed zero-level contour of g (positive inside). Returns (n,2) (col,row)."""
    if _sk_find_contours is not None:
        cs = _sk_find_contours(g.astype(np.float64), 0.0)
        cs = [c for c in cs if len(c) > 8 and np.allclose(c[0], c[-1])]
        if not cs:
            return None
        c = max(cs, key=len)[:-1]
        return np.ascontiguousarray(c[:, ::-1])
    k = 4
    up = cv2.resize(g.astype(np.float32), (g.shape[1] * k, g.shape[0] * k), interpolation=cv2.INTER_LINEAR)
    cs, _ = cv2.findContours((up >= 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=len)[:, 0, :].astype(np.float64)
    # boundary pixel centres sit ~half an upsampled pixel inside the level set: push them out
    nb = np.roll(c, -2, 0) - np.roll(c, 2, 0)
    nrm = np.stack([nb[:, 1], -nb[:, 0]], 1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    area2 = np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    nrm *= -1 if area2 < 0 else 1
    c = c + 0.5 * nrm
    return (c + 0.5) / k - 0.5


def _component_loops(comp: np.ndarray, sw: float, min_hole: float) -> list[tuple[np.ndarray, str]]:
    """Loops of one ink component (ROI with padding). Returns [(pts, method)]."""
    cs, hier = cv2.findContours(comp.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    outer = [i for i in range(len(cs)) if hier[i][3] < 0]
    if not outer:
        return []
    oi = max(outer, key=lambda i: cv2.contourArea(cs[i]))
    holes = [i for i in range(len(cs)) if hier[i][3] == oi and cv2.contourArea(cs[i]) >= min_hole]
    f_out = np.zeros(comp.shape, np.uint8)
    cv2.drawContours(f_out, cs, oi, 1, -1)
    d_out = _dt(f_out)
    hole_regions = []
    for hi in holes:
        hm = np.zeros(comp.shape, np.uint8)
        cv2.drawContours(hm, cs, hi, 1, -1)
        hole_regions.append((hm > 0) & ~comp)
    res = []
    if len(hole_regions) == 1:
        g = d_out - _dt(~hole_regions[0])
        c = _level_contour(g)
        if c is not None:
            res.append((c, "midline"))
        return res
    if not hole_regions:
        return []
    c = _level_contour(d_out - sw / 2.0)
    if c is not None:
        res.append((c, "offset"))
    for hr in hole_regions:
        c = _level_contour(sw / 2.0 - _dt(~hr))
        if c is not None:
            res.append((c, "offset"))
    return res


def refine_centreline(pts: np.ndarray, gray: np.ndarray, sw: float) -> np.ndarray:
    """Move each centreline point to the ink-weighted centroid of the grayscale profile
    along its normal (uses the anti-aliasing the binary mask throws away)."""
    n = len(pts)
    if n < 8:
        return pts
    k = 3
    tng = np.roll(pts, -k, 0) - np.roll(pts, k, 0)
    tng /= np.maximum(np.linalg.norm(tng, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tng[:, 1], tng[:, 0]], 1)
    half = 0.5 * sw + 1.5
    ts = np.arange(-half, half + 1e-9, 0.25, dtype=np.float32)
    S = pts[:, None, :] + ts[None, :, None] * nrm[:, None, :]
    dark = 255.0 - gray.astype(np.float32)
    vals = cv2.remap(dark, S[:, :, 0].astype(np.float32), S[:, :, 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    kq = max(0, int(0.2 * (vals.shape[1] - 1)))
    base = np.partition(vals, kq, axis=1)[:, kq:kq + 1]  # local paper level (20th percentile)
    wgt = np.maximum(vals - base, 0.0)
    tot = wgt.sum(axis=1)
    off = (wgt * ts[None, :]).sum(axis=1) / np.maximum(tot, 1e-6)
    off = np.where(tot > 1e-3, np.clip(off, -0.5 * sw, 0.5 * sw), 0.0)
    return pts + off[:, None] * nrm


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def stroke_ends(mask: np.ndarray, walk: int = 8) -> list[tuple[np.ndarray, np.ndarray]]:
    """End points of the skeleton of ``mask`` as [(point (col, row), outward unit direction)].
    The direction points from ``walk`` skeleton pixels back towards the end."""
    if _sk_skeletonize is None or not mask.any():
        return []
    sk = _sk_skeletonize(mask.astype(bool))
    nb = cv2.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk
    ys, xs = np.nonzero(sk & (nb == 1))
    H, W = sk.shape
    out = []
    for y, x in zip(ys, xs):
        prev, cur = None, (int(y), int(x))
        for _ in range(walk):
            nxt = None
            for dy, dx in _NB:
                q = (cur[0] + dy, cur[1] + dx)
                if 0 <= q[0] < H and 0 <= q[1] < W and sk[q] and q != prev and q != (int(y), int(x)):
                    nxt = q
                    break
            if nxt is None:
                break
            prev, cur = cur, nxt
        d = np.array([x - cur[1], y - cur[0]], float)
        nrm = float(np.linalg.norm(d))
        if nrm > 0:
            out.append((np.array([float(x), float(y)]), d / nrm))
    return out


def bridge_gaps(mask: np.ndarray, sw: float) -> tuple[np.ndarray, list]:
    """Join stroke ends that face each other across a small gap with a straight stroke.

    Pairs are chosen greedily by a cost of gap length plus a penalty for the ends not
    pointing at each other; an end is used once. Returns (bridged mask, [(p, q), ...])."""
    ends = stroke_ends(mask)
    if len(ends) < 2:
        return mask, []
    dmax = max(BRIDGE_MAX_W * sw, BRIDGE_MAX_PX)
    cands = []
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            (p, dp), (q, dq) = ends[i], ends[j]
            v = q - p
            d = float(np.linalg.norm(v))
            if d < 1e-6 or d > dmax:
                continue
            u = v / d
            ci, cj = float(dp @ u), float(-(dq @ u))
            if ci < BRIDGE_DIR_COS or cj < BRIDGE_DIR_COS:
                continue
            cands.append((d * (2.0 - 0.5 * (ci + cj)), i, j))
    cands.sort()
    used, pairs = set(), []
    out = mask.astype(np.uint8).copy()
    th = max(1, int(round(sw)))
    for _, i, j in cands:
        if i in used or j in used:
            continue
        used.update((i, j))
        p, q = ends[i][0], ends[j][0]
        cv2.line(out, (int(round(p[0])), int(round(p[1]))), (int(round(q[0])), int(round(q[1]))), 1, th, cv2.LINE_8)
        pairs.append((p, q))
    return out.astype(bool), pairs


def extract_loops(ink: np.ndarray, stroke_px: float, gray: np.ndarray | None = None) -> list[Loop]:
    sw = float(stroke_px)
    ink8 = ink.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink8, connectivity=8)
    min_hole = max(12.0, (1.2 * sw) ** 2)
    pad = int(np.ceil(3 * sw)) + 4
    H, W = ink.shape
    loops: list[Loop] = []
    pending = np.zeros(ink.shape, bool)  # big components without a hole (stroke gaps)

    def run(labels, stats_, n_, mask_out):
        for k in range(1, n_):
            x, y, w, h, area = stats_[k]
            if max(w, h) < 3 * sw + 4:
                continue
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
            comp = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), bool)
            comp[pad:pad + y1 - y0, pad:pad + x1 - x0] = labels[y0:y1, x0:x1] == k
            found = _component_loops(comp, sw, min_hole)
            if not found and mask_out is not None:
                mask_out[y0:y1, x0:x1] |= labels[y0:y1, x0:x1] == k
            for pts, method in found:
                pts = pts + np.array([x0 - pad, y0 - pad])
                loops.append(Loop(id=len(loops), pts=pts, method=method,
                                  area=float(abs(cv2.contourArea(pts.astype(np.float32))))))

    run(lab, stats, n, pending)
    if pending.any():  # stroke gaps: bridge facing stroke ends first
        bridged, pairs = bridge_gaps(pending, sw)
        if pairs:
            n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(bridged.astype(np.uint8), connectivity=8)
            still = np.zeros(ink.shape, bool)
            run(lab2, stats2, n2, still)
            pending = still & ink
    ksz = int(np.ceil(sw)) * 2 + 1
    for _ in range(3):  # close gaps among the hole-less components only, growing the kernel
        if not pending.any():
            break
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        closed = cv2.morphologyEx(pending.astype(np.uint8), cv2.MORPH_CLOSE, kern)
        n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        still = np.zeros(ink.shape, bool)
        run(lab2, stats2, n2, still)
        pending = still & ink
        ksz = ksz * 2 - 1
    if gray is not None:
        for lp in loops:
            lp.pts = refine_centreline(lp.pts, gray, sw)
    # nesting depth: how many larger loops contain this loop
    polys = [lp.pts.astype(np.float32).reshape(-1, 1, 2) for lp in loops]
    for lp in loops:
        p = (float(lp.pts[0, 0]), float(lp.pts[0, 1]))
        lp.depth = sum(1 for o, poly in zip(loops, polys)
                       if o is not lp and o.area > lp.area and cv2.pointPolygonTest(poly, p, False) > 0)
    loops.sort(key=lambda lp: (lp.depth, -lp.area))
    for i, lp in enumerate(loops):
        lp.id = i
    return loops
