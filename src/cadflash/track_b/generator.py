"""Procedural flat-part sketches with exact ground truth (no downloads).

``generate(seed, family=None, level=0, size=512)`` returns a :class:`Sample`: a
grayscale uint8 image of dark strokes on light paper plus the ground-truth entity list
(mm, Y up) and loops. Deterministic per (seed, family, level, size).

Degradation levels: 0 clean anti-aliased strokes; 1 blur, noise, rotation up to 3 deg,
stroke-width variation; 2 adds low-frequency hand wobble, small gaps, corner overshoot;
3 adds a lighting gradient, paper texture and a mild perspective (ground truth is mapped
through the same perspective, arcs approximately: centre mapped, radius scaled locally).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import FAMILIES as _FAMILIES
from . import geom
from .geom import arc, circle, line

FAMILIES = list(_FAMILIES)


@dataclass
class Sample:
    image: np.ndarray            # HxW uint8
    entities: list               # ground truth Actions (mm, Y up)
    loops: list                  # list of lists of entity indices
    mm_per_px: float
    family: str
    level: int
    seed: int = 0
    stroke_px: float = 2.5
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------ geometry builders

def _unit(v):
    return v / np.linalg.norm(v)


def filleted_polygon(verts, radii) -> list:
    """Closed CCW polygon with a fillet radius per vertex (0 = sharp). Entities in loop order."""
    V = [np.asarray(v, float) for v in verts]
    n = len(V)
    tangent_pts = []
    arcs = []
    for i in range(n):
        p, v, q = V[i - 1], V[i], V[(i + 1) % n]
        r = radii[i]
        if r <= 0:
            tangent_pts.append((v, v))
            arcs.append(None)
            continue
        d1, d2 = _unit(v - p), _unit(q - v)
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        theta = math.acos(float(np.clip(d1 @ d2, -1, 1)))  # turning angle
        t = r * math.tan(theta / 2)
        T1, T2 = v - d1 * t, v + d2 * t
        left = np.array([-d1[1], d1[0]])
        c = T1 + (left if cross > 0 else -left) * r
        a_1 = math.degrees(math.atan2(T1[1] - c[1], T1[0] - c[0]))
        a_2 = math.degrees(math.atan2(T2[1] - c[1], T2[0] - c[0]))
        arcs.append(arc(c[0], c[1], r, a_1, a_2) if cross > 0 else arc(c[0], c[1], r, a_2, a_1))
        tangent_pts.append((T1, T2))
    ents = []
    for i in range(n):
        if arcs[i] is not None:
            ents.append(arcs[i])
        a = tangent_pts[i][1]
        b = tangent_pts[(i + 1) % n][0]
        if np.linalg.norm(b - a) > 1e-9:
            ents.append(line(a[0], a[1], b[0], b[1]))
    return ents


def stadium(cx, cy, length, height) -> list:
    """Horizontal stadium (two lines + two half circles); length is the overall length."""
    r = height / 2
    hl = length / 2 - r
    return [
        line(cx - hl, cy - r, cx + hl, cy - r),
        arc(cx + hl, cy, r, -90, 90),
        line(cx + hl, cy + r, cx - hl, cy + r),
        arc(cx - hl, cy, r, 90, 270),
    ]


def _rect(cx, cy, w, h, r=0.0):
    v = [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
    return filleted_polygon(v, [r] * 4)


def _fam_rounded_rect_plate_holes(rng):
    W, H = rng.uniform(90, 160), rng.uniform(55, 110)
    rc = rng.uniform(0.1, 0.22) * min(W, H)
    loops = [_rect(0, 0, W, H, rc)]
    hr = rng.uniform(0.035, 0.06) * max(W, H)
    hr = min(hr, rc * 0.7)
    inset = rc
    pattern = rng.integers(0, 3)
    if pattern in (0, 2):
        for sx in (-1, 1):
            for sy in (-1, 1):
                loops.append([circle(sx * (W / 2 - inset), sy * (H / 2 - inset), hr)])
    if pattern in (1, 2):
        loops.append([circle(0, 0, rng.uniform(0.12, 0.2) * min(W, H))])
    return loops


def _fam_stadium_slot(rng):
    L, Hh = rng.uniform(110, 170), rng.uniform(42, 70)
    loops = [stadium(0, 0, L, Hh)]
    hr = rng.uniform(0.2, 0.3) * Hh
    hl = L / 2 - Hh / 2
    loops.append([circle(-hl, 0, hr)])
    loops.append([circle(hl, 0, hr)])
    if rng.random() < 0.6:
        sl = rng.uniform(0.25, 0.4) * L
        sh = rng.uniform(0.25, 0.35) * Hh
        if sl > sh * 1.5 and sl / 2 < hl - hr - sh:
            loops.append(stadium(0, 0, sl, sh))
    return loops


def _fam_l_bracket_filleted(rng):
    W, H = rng.uniform(90, 150), rng.uniform(85, 140)
    a, b = rng.uniform(0.32, 0.45) * W, rng.uniform(0.32, 0.45) * H
    verts = [(0, 0), (W, 0), (W, b), (a, b), (a, H), (0, H)]
    rin = rng.uniform(0.25, 0.45) * min(a, b)
    rout = rng.uniform(0.15, 0.3) * min(a, b)
    radii = [0.0, rout if rng.random() < 0.7 else 0.0, rout, rin, rout, 0.0]
    loops = [filleted_polygon(verts, radii)]
    loops.append([circle((a + W) / 2 + 0.1 * (W - a), b / 2, 0.22 * b)])
    loops.append([circle(a / 2, (b + H) / 2 + 0.1 * (H - b), 0.22 * a)])
    return [[geom.map_entity(e, lambda q: q - np.array([W / 2, H / 2]), 1.0) for e in lp] for lp in loops]


def _fam_flange_ring_bolt_circle(rng):
    R = rng.uniform(55, 80)
    r0 = rng.uniform(0.3, 0.42) * R
    Rb = (R + r0) / 2
    n = int(rng.integers(4, 9))
    rb = min(rng.uniform(0.07, 0.11) * R, (Rb - r0) / 1.8, (R - Rb) / 1.8, math.pi * Rb / n / 2.2)
    phase = rng.uniform(0, 360 / n)
    loops = [[circle(0, 0, R)], [circle(0, 0, r0)]]
    for k in range(n):
        t = math.radians(phase + 360 * k / n)
        loops.append([circle(Rb * math.cos(t), Rb * math.sin(t), rb)])
    return loops


def _fam_polygon_center_hole(rng):
    n = int(rng.integers(5, 9))
    R = rng.uniform(55, 80)
    ph = rng.uniform(0, 360 / n)
    verts = [(R * math.cos(math.radians(ph + 360 * k / n)), R * math.sin(math.radians(ph + 360 * k / n)))
             for k in range(n)]
    loops = [filleted_polygon(verts, [0.0] * n)]
    loops.append([circle(0, 0, rng.uniform(0.25, 0.42) * R * math.cos(math.pi / n))])
    return loops


def _fam_plate_rect_window(rng):
    W, H = rng.uniform(100, 160), rng.uniform(70, 120)
    loops = [_rect(0, 0, W, H, 0.0)]
    ww, wh = rng.uniform(0.3, 0.5) * W, rng.uniform(0.3, 0.5) * H
    wr = rng.uniform(0.2, 0.35) * min(ww, wh) if rng.random() < 0.5 else 0.0
    loops.append(_rect(0, 0, ww, wh, wr))
    if rng.random() < 0.7:
        hr = rng.uniform(0.035, 0.05) * W
        x = (W / 2 + ww / 2) / 2
        loops.append([circle(-x, 0, hr)])
        loops.append([circle(x, 0, hr)])
    return loops


_BUILDERS = {
    "rounded_rect_plate_holes": _fam_rounded_rect_plate_holes,
    "stadium_slot": _fam_stadium_slot,
    "l_bracket_filleted": _fam_l_bracket_filleted,
    "flange_ring_bolt_circle": _fam_flange_ring_bolt_circle,
    "polygon_center_hole": _fam_polygon_center_hole,
    "plate_rect_window": _fam_plate_rect_window,
}


# ------------------------------------------------------------ rendering

def mm_to_px(pts, H: int, s: float) -> np.ndarray:
    pts = np.asarray(pts, float)
    return np.stack([pts[:, 0] / s, H - pts[:, 1] / s], axis=1)


def px_to_mm(pts, H: int, s: float) -> np.ndarray:
    pts = np.asarray(pts, float)
    return np.stack([pts[:, 0] * s, (H - pts[:, 1]) * s], axis=1)


def _render(ents, size, s, widths, ss=4, extend=None):
    """Dark anti-aliased strokes on white, supersampled then area-averaged."""
    big = np.full((size * ss, size * ss), 255, np.uint8)
    for i, e in enumerate(ents):
        pts = geom.sample(e, 0.5 * s)
        if extend is not None and e.op == "line" and i in extend:
            a, b = pts[0], pts[-1]
            d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            e0, e1 = extend[i]
            pts = np.array([a - d * e0 * s, b + d * e1 * s])
        px = mm_to_px(pts, size, s)
        q = np.round(((px + 0.5) * ss - 0.5) * 16).astype(np.int32)
        th = max(1, int(round(widths[i] * ss)))
        cv2.polylines(big, [q.reshape(-1, 1, 2)], e.op == "circle", 0, th, cv2.LINE_AA, shift=4)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


def _smooth_field(rng, size, sigma, amp):
    f = rng.standard_normal((size, size)).astype(np.float32)
    f = cv2.GaussianBlur(f, (0, 0), sigma)
    f /= max(float(np.abs(f).max()), 1e-6)
    return f * amp


def generate(seed: int, family: str | None = None, level: int = 0, size: int = 512,
             sheet: str | None = None, sheet_tilt: float = 30.0) -> Sample:
    """See the module docstring. ``sheet`` (``"a4"``, ``"a5"`` or ``"letter"``) places the
    drawing on a paper sheet of that size, photographed in perspective on a dark desk (see
    :func:`place_on_sheet`); the default ``None`` leaves every existing output unchanged."""
    sample = _generate(seed, family, level, size)
    if sheet is not None:
        sample = place_on_sheet(sample, sheet, tilt=sheet_tilt)
    return sample


def _rot(ax: str, deg: float) -> np.ndarray:
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if ax == "x":
        return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    if ax == "y":
        return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])


def place_on_sheet(sample: Sample, paper: str = "a4", tilt: float = 30.0, seed: int | None = None) -> Sample:
    """Photo of the drawing on a paper sheet: the drawing is pasted (true scale, centred) on a
    white sheet of ``paper`` size, seen by a pinhole camera (square pixels, principal point at
    the image centre, 53 degree field of view) tilted by ``0.6 * tilt`` to ``tilt`` degrees about
    both sheet axes and up to 6 degrees in plane, over a darker, slightly uneven desk. The
    homography is therefore camera-consistent (the sheet's aspect ratio is recoverable).

    Ground truth is given in the sheet frame: millimetres from the sheet's bottom-left corner
    (Y up), the frame ``rectify(..., paper=...)`` recovers. ``meta["sheet"]`` holds the
    corners (TL, TR, BR, BL, photo pixels), the homography (sheet raster -> photo) and the
    sheet raster scale.
    """
    from .rectify import PAPERS

    pw, ph = PAPERS[paper.lower()]
    s = sample.mm_per_px
    size = sample.image.shape[0]
    rng = np.random.default_rng([int(sample.seed if seed is None else seed), int(sample.level), int(size), 4242])
    Ws, Hs = int(round(pw / s)), int(round(ph / s))
    paper_level = 245.0 if sample.level >= 1 else 255.0
    sheet = np.full((Hs, Ws), paper_level, np.float32)
    ox, oy = (Ws - size) // 2, (Hs - size) // 2
    # paste the drawing (cropped if wider than the sheet; the part itself always fits)
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    w = min(size - sx0, Ws - dx0)
    h = min(size - sy0, Hs - dy0)
    patch = sample.image[sy0:sy0 + h, sx0:sx0 + w].astype(np.float32)
    sheet[dy0:dy0 + h, dx0:dx0 + w] = np.minimum(patch * (paper_level / 255.0), paper_level)
    # ground truth: drawing frame -> sheet frame (mm from the sheet's bottom-left corner)
    shift = np.array([ox * s, (Hs - size - oy) * s])
    ents = [geom.map_entity(e, lambda q: q + shift, 1.0) for e in sample.entities]
    # camera: sheet plane z = 0 centred at the origin (raster px units), tilted, at distance D
    S = int(round(1.15 * max(Ws, Hs)))
    f = 1.0 * S
    R = (_rot("z", rng.uniform(-6, 6)) @ _rot("y", rng.choice([-1, 1]) * rng.uniform(0.6, 1.0) * tilt)
         @ _rot("x", rng.choice([-1, 1]) * rng.uniform(0.6, 1.0) * tilt))
    src = np.array([[-0.5, -0.5], [Ws - 0.5, -0.5], [Ws - 0.5, Hs - 0.5], [-0.5, Hs - 0.5]])
    plane = np.c_[src - [Ws / 2.0, Hs / 2.0], np.zeros(4)]

    def project(t):
        cam = plane @ R.T + t
        return f * cam[:, :2] / cam[:, 2:3] + S / 2.0

    t = np.array([0.0, 0.0, 1.2 * f])
    for _ in range(40):  # move the camera so the sheet is centred and fills ~84% of the photo
        q = project(t)
        span = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
        off = 0.5 * (q.min(axis=0) + q.max(axis=0)) - S / 2.0
        t[:2] -= off * t[2] / f
        t[2] *= span / (0.84 * S)
    dst = project(t)
    D = float(t[2])
    Hm = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    gx, gy = np.meshgrid(np.linspace(-1, 1, S), np.linspace(-1, 1, S))
    desk = rng.uniform(45, 85) + 12.0 * (gx * rng.uniform(-1, 1) + gy * rng.uniform(-1, 1))
    desk = desk.astype(np.float32) + _smooth_field(rng, S, 3.0, 6.0)
    warped = cv2.warpPerspective(sheet, Hm, (S, S), flags=cv2.INTER_LINEAR, borderValue=0.0)
    mask = cv2.warpPerspective(np.ones((Hs, Ws), np.float32), Hm, (S, S), flags=cv2.INTER_LINEAR, borderValue=0.0)
    photo = desk * (1.0 - mask) + warped
    if sample.level >= 1:
        photo = cv2.GaussianBlur(photo, (0, 0), 0.6) + rng.normal(0, 3.0, photo.shape).astype(np.float32)
    image = np.clip(np.round(photo), 0, 255).astype(np.uint8)
    meta = dict(sample.meta)
    meta["sheet"] = {"paper": paper.lower(), "corners": dst.tolist(), "homography": Hm.tolist(),
                     "sheet_px": [Ws, Hs], "mm_per_px": float(s), "offset_px": [int(ox), int(oy)],
                     "camera": {"f_px": f, "t_px": t.tolist(), "R": R.tolist()}}
    return Sample(image=image, entities=ents, loops=sample.loops, mm_per_px=float(s), family=sample.family,
                  level=sample.level, seed=sample.seed, stroke_px=sample.stroke_px, meta=meta)


def corner_displacement(sample: Sample) -> float:
    """Largest corner offset of the photographed sheet from a fronto-parallel placement of the
    same area and centre (fraction of the photo size): how strong the perspective is."""
    q = np.array(sample.meta["sheet"]["corners"])
    Ws, Hs = sample.meta["sheet"]["sheet_px"]
    area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    k = math.sqrt(area / (Ws * Hs))
    c = q.mean(axis=0)
    rect = c + k * np.array([[-Ws / 2, -Hs / 2], [Ws / 2, -Hs / 2], [Ws / 2, Hs / 2], [-Ws / 2, Hs / 2]])
    return float(np.linalg.norm(q - rect, axis=1).max()) / sample.image.shape[0]


def _generate(seed: int, family: str | None, level: int, size: int) -> Sample:
    rng = np.random.default_rng([int(seed), int(level), int(size), 7919])
    if family is None:
        family = FAMILIES[int(rng.integers(0, len(FAMILIES)))]
    if family not in _BUILDERS:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    loops_e = _BUILDERS[family](np.random.default_rng([int(seed), 104729, FAMILIES.index(family)]))
    ents, loops = [], []
    for lp in loops_e:
        loops.append(list(range(len(ents), len(ents) + len(lp))))
        ents.extend(lp)

    # scale: part bbox fills ~72% of the image, centred
    x0, y0, x1, y1 = geom.bounds(ents)
    span = max(x1 - x0, y1 - y0)
    s = span / (0.72 * size)
    off = np.array([size * s / 2 - (x0 + x1) / 2, size * s / 2 - (y0 + y1) / 2])
    ents = [geom.map_entity(e, lambda q: q + off, 1.0) for e in ents]
    centre = np.array([size * s / 2, size * s / 2])

    lv = int(level)
    base_w = rng.uniform(2.2, 3.0) if lv == 0 else rng.uniform(2.0, 4.0)
    if lv >= 1:
        ents = geom.rotate_entities(ents, rng.uniform(-3, 3), centre)
        widths = [base_w * rng.uniform(0.8, 1.25) for _ in ents]
    else:
        widths = [base_w] * len(ents)

    extend = None
    if lv >= 2:  # corner overshoot on sharp line-line corners
        extend = {}
        pairs = geom.endpoint_pairs(ents, 1e-6 * size * s)
        for (i, ei), (j, ej), _ in pairs:
            if ents[i].op == "line" and ents[j].op == "line":
                pi, pj = geom.endpoints(ents[i]), geom.endpoints(ents[j])
                di, dj = pi[1] - pi[0], pj[1] - pj[0]
                cosang = abs(di @ dj) / (np.linalg.norm(di) * np.linalg.norm(dj))
                if cosang < 0.94 and rng.random() < 0.5:
                    for k, ek in ((i, ei), (j, ej)):
                        cur = list(extend.get(k, (0.0, 0.0)))
                        cur[ek] = rng.uniform(1.0, 4.0)
                        extend[k] = tuple(cur)
    img = _render(ents, size, s, widths, extend=extend).astype(np.float32)

    if lv >= 2:  # low-frequency hand wobble + small gaps
        amp = rng.uniform(0.8, 1.8)
        dx, dy = _smooth_field(rng, size, size / 12, amp), _smooth_field(rng, size, size / 12, amp)
        gx, gy = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
        img = cv2.remap(img, gx + dx, gy + dy, cv2.INTER_LINEAR, borderValue=255)
        for _ in range(int(rng.integers(1, 4))):
            e = ents[int(rng.integers(0, len(ents)))]
            pts = mm_to_px(geom.sample(e, s), size, s)
            p = pts[int(rng.integers(0, len(pts)))]
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), int(round(base_w * 0.8)), 255, -1)
    meta = {}
    if lv >= 3:  # perspective, lighting gradient, paper texture
        j = 0.02 * size
        src = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
        dst = src + rng.uniform(-j, j, (4, 2)).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, Hm, (size, size), flags=cv2.INTER_LINEAR, borderValue=255)

        def fn(q, Hm=Hm):
            px = mm_to_px(q[None, :], size, s)[0]
            v = Hm @ np.array([px[0], px[1], 1.0])
            return px_to_mm((v[:2] / v[2])[None, :], size, s)[0]

        ents = [geom.map_entity(e, fn) for e in ents]
        meta["perspective"] = Hm.tolist()
        ang = rng.uniform(0, 2 * math.pi)
        gx, gy = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
        grad = 1.0 - rng.uniform(0.15, 0.35) * (0.5 + 0.5 * (gx * math.cos(ang) + gy * math.sin(ang)))
        img = img * grad.astype(np.float32) + _smooth_field(rng, size, 2.0, 6.0)
    if lv >= 1:
        ink = rng.uniform(0, 60)
        img = ink + (img / 255.0) * (255.0 - ink)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.0))
        img = img + rng.normal(0, rng.uniform(4, 10), img.shape).astype(np.float32)
    image = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return Sample(image=image, entities=ents, loops=loops, mm_per_px=float(s), family=family, level=lv,
                  seed=int(seed), stroke_px=float(base_w), meta=meta)
