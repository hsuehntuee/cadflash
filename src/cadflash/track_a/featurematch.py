"""Feature recall and precision of a rebuilt program against the ground truth (decision 0020).

A *feature* is a hole, boss, pocket or fillet of a program:

=========  ======================================================  ==========================
kind       made by                                                 shape
=========  ======================================================  ==========================
hole       ``hole``, or a ``cut`` extrude of a circle              circle
boss       an ``add`` extrude other than the program's first one   circle, or box (rect,
           (the first is the body)                                 polygon)
pocket     a ``cut`` extrude of a rect or polygon                  box
fillet     a ``fillet`` step, or a rect/polygon ``corner_r`` > 0   radius
revolve    a ``revolve`` step (M4, contract K22), add or cut       revolve
=========  ======================================================  ==========================

A revolve's box is the box of its solid (the axis segment grown by its largest radius), reached
and clipped as a cut's or a boss's; its size is its largest radius. :func:`revolve_match` says
whether a ground-truth revolve was found as one revolve of the result: same axis direction, and
the points of the ground truth's slanted profile edges that lie on the ground-truth part's
surface (the cone surfaces the revolve makes; a tool's edge through empty space or material is
not surface), taken at four angles about the axis and mapped into the result's frame, lie within
a tolerance of the result revolve's profile boundary.

Compatible kinds are listed in :data:`COMPATIBLE` (a kind matches only itself; a circular hole
made by a hole step or by a circle cut is the same kind). Each feature is reduced to its axis
(the extrude direction), its box (the prism's bounding box clipped to the part's bounding box;
for a hole or pocket, first clipped to the boxes of the add extrudes made before it, so a cut that
overshoots the material it cuts by any amount is the same cut) and, for a circle, its diameter, for
a fillet, its radius and the footprint of the extrude it rounds. A ground-truth feature is matched
by an unused result feature of a compatible kind and shape whose axis is parallel and whose box
corners, diameter and radius are all within ``max(0.1 mm, 1% of the ground-truth feature's
largest extent)`` (decision 0020). An axis-aligned rectangular box is the same solid along any of
its three axes, so two such boxes match whatever their extrude directions. Matching is greedy,
closest first, one to one.

Both programs are given in their own frames; ``gt_to_result`` (3x3) maps the ground truth's
frame into the result's frame (for the benchmark: ``frame.rotation @ sample.rotation``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.dsl import Action

__all__ = ["Feature", "adds_box", "COMPATIBLE", "TOL_MM", "TOL_FRAC", "program_features", "match_features", "feature_match",
           "revolve_match", "REVOLVE_TOL_MM", "REVOLVE_TOL_FRAC"]

TOL_MM = 0.1
TOL_FRAC = 0.01
COMPATIBLE = {"hole": ("hole",), "boss": ("boss",), "pocket": ("pocket",), "fillet": ("fillet",),
              "revolve": ("revolve",)}
REVOLVE_TOL_MM = 0.25  # revolve_match: a profile point may lie this far from the found profile ...
REVOLVE_TOL_FRAC = 0.02  # ... or this fraction of the ground-truth profile's span, the larger
_AXIS_COS = math.cos(math.radians(0.5))


@dataclass
class Feature:
    kind: str  # hole | boss | pocket | fillet
    shape: str  # circle | box | radius
    axis: np.ndarray  # unit vector
    box: np.ndarray  # (2, 3) lo, hi (clipped to the part)
    size: float = 0.0  # diameter (circle) or radius (fillet)
    step: int = -1
    extra: dict = field(default_factory=dict)

    def extent(self) -> float:
        return float(np.max(self.box[1] - self.box[0])) if self.box is not None else 0.0

    def to_dict(self) -> dict:
        return {"kind": self.kind, "shape": self.shape, "step": self.step,
                "axis": [round(float(x), 6) for x in self.axis],
                "box": [[round(float(x), 4) for x in r] for r in self.box],
                "size": round(float(self.size), 4)}


def _actions(program) -> list[Action]:
    return [a if isinstance(a, Action) else Action.from_dict(a) for a in program]


def _prism_box(plane: str, prof: dict, z0: float, z1: float) -> np.ndarray:
    from .ops import PLANE_AXES
    from .profiles import profile_bounds

    ua, va, na = PLANE_AXES[plane]
    u0, v0, u1, v1 = profile_bounds(prof)
    lo, hi = np.zeros(3), np.zeros(3)
    lo[ua], hi[ua], lo[va], hi[va], lo[na], hi[na] = u0, u1, v0, v1, z0, z1
    return np.array([lo, hi])


def _mapped_box(plane: str, prof: dict, z0: float, z1: float, M: np.ndarray) -> np.ndarray:
    """Bounding box of the prism after mapping by ``M``: of its profile's corners for a rect or
    polygon, and of the cylinder (axis segment grown by the radius across the mapped axis) for a
    circle, so a rotation about the axis does not grow the box of a round feature."""
    from .ops import PLANE_AXES

    ua, va, na = PLANE_AXES[plane]
    big = 1e6
    z0, z1 = max(float(z0), -big), min(float(z1), big)

    def lift(u, v, w):
        p = np.zeros(3)
        p[ua], p[va], p[na] = u, v, w
        return p

    t = prof["type"]
    if t == "circle":
        r = float(prof["r"])
        ends = np.array([lift(prof["cx"], prof["cy"], z0), lift(prof["cx"], prof["cy"], z1)]) @ M.T
        e = np.zeros(3)
        e[na] = 1.0
        a = M @ e
        a = a / max(np.linalg.norm(a), 1e-300)
        grow = r * np.sqrt(np.clip(1.0 - a * a, 0.0, 1.0))
        return np.array([ends.min(axis=0) - grow, ends.max(axis=0) + grow])
    if t == "rect":
        hw, hh = float(prof["w"]) / 2.0, float(prof["h"]) / 2.0
        rot = np.radians(float(prof.get("rot", 0.0) or 0.0))
        c, s_ = np.cos(rot), np.sin(rot)
        pts2 = [(float(prof["cx"]) + c * x - s_ * y, float(prof["cy"]) + s_ * x + c * y)
                for x, y in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
    else:
        pts2 = [(float(u), float(v)) for u, v in prof["points"]]
    pts = np.array([lift(u, v, w) for u, v in pts2 for w in (z0, z1)]) @ M.T
    return np.array([pts.min(axis=0), pts.max(axis=0)])


def _transform_box(box: np.ndarray, M: np.ndarray) -> np.ndarray:
    corners = np.array([[box[i][0], box[j][1], box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    c = corners @ M.T
    return np.array([c.min(axis=0), c.max(axis=0)])


def _clip(box: np.ndarray, part: np.ndarray | None) -> np.ndarray | None:
    if part is None:
        return box
    lo, hi = np.maximum(box[0], part[0]), np.minimum(box[1], part[1])
    if np.any(hi < lo):
        return None
    return np.array([lo, hi])


def _reach(box: np.ndarray, added: list[np.ndarray]) -> np.ndarray | None:
    """Bounding box of ``box`` intersected with the union of the boxes in ``added``, or None."""
    parts = [c for c in (_clip(box, b) for b in added) if c is not None]
    if not parts:
        return None
    return np.array([np.min([c[0] for c in parts], axis=0), np.max([c[1] for c in parts], axis=0)])


def adds_box(program, M=None) -> np.ndarray | None:
    """Bounding box of the program's add extrudes (mapped by ``M``), or None."""
    from .executor import resolve_fillets

    M = np.eye(3) if M is None else np.asarray(M, dtype=np.float64)
    eff = resolve_fillets(_actions(program))
    boxes = [_mapped_box(a.params["plane"], a.params["profile"], float(a.params["z0"]), float(a.params["z1"]), M)
             for a in eff
             if a is not None and a.op == "extrude" and a.params["mode"] == "add"]
    boxes += [_revolve_box(a.params, M) for a in eff if a is not None and a.op == "revolve" and a.params["mode"] == "add"]
    if not boxes:
        return None
    return np.array([np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)])


def program_features(program, part_box=None, M=None) -> list[Feature]:
    """Features of ``program`` (see the module docstring), mapped by ``M`` (3x3, default
    identity) and clipped to ``part_box`` (``[[x0, y0, z0], [x1, y1, z1]]`` in the mapped frame;
    by default the bounding box of the program's add extrudes)."""
    from .executor import resolve_fillets
    from .ops import PLANE_AXES

    acts = _actions(program)
    M = np.eye(3) if M is None else np.asarray(M, dtype=np.float64)
    eff = resolve_fillets(acts)
    part_box = adds_box(acts, M) if part_box is None else np.asarray(part_box, dtype=np.float64)
    big = 1e6
    feats: list[Feature] = []
    first_add = True
    added: list[np.ndarray] = []  # boxes of the add extrudes so far
    for k, a in enumerate(eff):
        if a is None:
            continue
        p = a.params
        if a.op == "revolve":
            axis = M @ _revolve_axis(p)
            box = _revolve_box(p, M)
            rbox = box if p["mode"] == "add" else _reach(box, added)
            if p["mode"] == "add":
                added.append(box)
            cbox = _clip(rbox, part_box) if rbox is not None else None
            if cbox is not None:
                feats.append(Feature("revolve", "revolve", axis, cbox, max(float(q[0]) for q in p["profile"]), k))
            continue
        na = PLANE_AXES[p["plane"]][2]
        e = np.zeros(3)
        e[na] = 1.0
        axis = M @ e
        if a.op == "hole":
            prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
            z0 = -big if p.get("z0") is None else float(p["z0"])
            z1 = big if p.get("z1") is None else float(p["z1"])
            kind, shape, size = "hole", "circle", 2.0 * float(p["r"])
        else:
            prof = p["profile"]
            z0, z1 = float(p["z0"]), float(p["z1"])
            circ = prof["type"] == "circle"
            size = 2.0 * float(prof["r"]) if circ else 0.0
            shape = "circle" if circ else "box"
            if p["mode"] == "add":
                if first_add:
                    first_add = False
                    kind = None  # the body
                else:
                    kind = "boss"
            else:
                kind = "hole" if circ else "pocket"
        box = _mapped_box(p["plane"], prof, z0, z1, M)
        if kind in ("hole", "pocket"):
            # a cut only reaches the material added before it: its box is the box of its overlap
            # with the earlier add extrudes (so an overshoot beyond that material does not count)
            box = _reach(box, added)
        cbox = _clip(box, part_box) if box is not None else None
        if a.op == "extrude" and p["mode"] == "add":
            added.append(_mapped_box(p["plane"], prof, z0, z1, M))
        if cbox is None:
            continue
        if kind is not None:
            f = Feature(kind, shape, axis, cbox, size, k)
            # an axis-aligned box (unrotated rect, no rounded corners, under a signed permutation)
            # is the same solid whichever of its three axes it is extruded along
            f.extra["box_solid"] = bool(shape == "box" and prof["type"] == "rect"
                                        and abs(float(prof.get("rot", 0.0) or 0.0)) % 90.0 < 1e-9
                                        and not float(prof.get("corner_r", 0.0) or 0.0)
                                        and np.allclose(np.abs(M), np.round(np.abs(M)), atol=1e-6))
            feats.append(f)
        cr = float(prof.get("corner_r", 0.0) or 0.0) if a.op == "extrude" else 0.0
        if cr > 0:
            # a fillet: its radius and the footprint of the extrude it rounds
            step = next((j for j, b in enumerate(acts) if b.op == "fillet" and int(b.params["step"]) == k), k)
            feats.append(Feature("fillet", "radius", axis, cbox, cr, step))
    return feats


def _revolve_axis(p: dict) -> np.ndarray:
    e = np.zeros(3)
    e["XYZ".index(p["axis"])] = 1.0
    return e


def _revolve_frame(p: dict):
    """(axis index, the two other axes in PLANE_AXES order, a point on the axis at h = 0)."""
    from .ops import PLANE_AXES, REVOLVE_PLANE

    ua, va, na = PLANE_AXES[REVOLVE_PLANE[p["axis"]]]
    c = np.zeros(3)
    c[ua], c[va] = float(p["cx"]), float(p["cy"])
    return na, ua, va, c


def _revolve_box(p: dict, M: np.ndarray) -> np.ndarray:
    """Bounding box of a revolve's solid after mapping by ``M`` (axis segment grown by r_max)."""
    na, _ua, _va, c = _revolve_frame(p)
    pts = np.asarray(p["profile"], dtype=np.float64)
    rmax = float(pts[:, 0].max())
    e = np.zeros(3)
    e[na] = 1.0
    ends = np.array([c + e * float(pts[:, 1].min()), c + e * float(pts[:, 1].max())]) @ M.T
    a = M @ e
    a = a / max(np.linalg.norm(a), 1e-300)
    grow = rmax * np.sqrt(np.clip(1.0 - a * a, 0.0, 1.0))
    return np.array([ends.min(axis=0) - grow, ends.max(axis=0) + grow])


def _seg_dist(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Distance of 2D points ``P`` (k, 2) to the closed polyline ``pts``."""
    A = pts
    B = np.roll(pts, -1, axis=0)
    D = B - A
    dd = np.maximum(np.einsum("ij,ij->i", D, D), 1e-300)
    W = P[:, None, :] - A[None, :, :]
    t = np.clip(np.einsum("kij,ij->ki", W, D) / dd, 0.0, 1.0)
    R = W - t[:, :, None] * D[None, :, :]
    return np.sqrt(np.einsum("kij,kij->ki", R, R).min(axis=1))


def _in_polys(P: np.ndarray, polys) -> np.ndarray:
    """Even-odd inside test of 2D points against a set of loops."""
    inside = np.zeros(len(P), dtype=bool)
    x, y = P[:, 0], P[:, 1]
    for poly in polys:
        q = np.asarray(poly, dtype=np.float64)
        for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, axis=0)):
            if y0 == y1:
                continue
            cond = (y0 > y) != (y1 > y)
            xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            inside ^= cond & (x < xi)
    return inside


def _surface_sections(solid, p: dict):
    """The sections of ``solid`` through a revolve's axis at 0 and 90 degrees, as loops in
    (signed distance along the section's direction, h)."""
    na, ua, va, c = _revolve_frame(p)
    e = np.zeros(3)
    e[na] = 1.0
    out = []
    for th in (0.0, 0.5 * math.pi):
        d = np.zeros(3)
        d[ua], d[va] = math.cos(th), math.sin(th)
        M = np.stack([d, e, np.cross(d, e)])
        t = -M @ c
        t[1] = 0.0
        out.append(solid.transform(np.hstack([M, t[:, None]])).slice(0.0).to_polygons())
    return out


def _revolve_samples(p: dict, solid=None) -> np.ndarray:
    """3D points on the slanted profile edges of a revolve at four angles about its axis (every
    edge when none is slanted). With ``solid`` (the part the revolve belongs to) only the points
    that lie on its surface are kept (25 per edge tested), when at least three do; else the middle
    half of each edge (five per edge)."""
    na, ua, va, c = _revolve_frame(p)
    pts = np.asarray(p["profile"], dtype=np.float64)
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    slanted = [(a, b) for a, b in edges if abs(b[0] - a[0]) > 1e-9 and abs(b[1] - a[1]) > 1e-9]
    use = slanted or [(a, b) for a, b in edges if not (a[0] == 0 and b[0] == 0)]
    rh = []
    if solid is not None:
        secs = _surface_sections(solid, p)
        span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 1e-9))
        for a, b in use:
            nrm = np.array([b[1] - a[1], a[0] - b[0]])
            nrm /= max(float(np.linalg.norm(nrm)), 1e-300)
            q = a + np.linspace(0.02, 0.98, 25)[:, None] * (b - a)
            on = np.ones(len(q), dtype=bool)
            for loops in secs:
                for sgn in (1.0, -1.0):  # both sides of the axis: angles th and th + 180
                    Q = q * np.array([sgn, 1.0])
                    dn = 1e-3 * span * nrm * np.array([sgn, 1.0])
                    on &= _in_polys(Q + dn, loops) != _in_polys(Q - dn, loops)
            rh += [tuple(x) for x in q[on]]
        if len(rh) < 3:
            rh = []
    if not rh:
        rh = [tuple(a + t * (b - a)) for a, b in use for t in np.linspace(0.25, 0.75, 5)]
    out = []
    for r, h in rh:
        for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            q = c.copy()
            q[ua] += r * math.cos(ang)
            q[va] += r * math.sin(ang)
            q[na] = h
            out.append(q)
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def revolve_match(gt_program, result_program, gt_to_result=None, tol: float | None = None) -> dict:
    """Which ground-truth revolves the result found as one revolve each (see the module docstring).

    Returns ``{"n_gt", "found", "pairs": [[gt step, result step, deviation mm]], "missed": [gt steps],
    "one_op": found == n_gt and n_gt > 0, "result_revolves"}``. ``tol``: default
    ``max(REVOLVE_TOL_MM, REVOLVE_TOL_FRAC * span)`` of each ground-truth profile."""
    M = np.eye(3) if gt_to_result is None else np.asarray(gt_to_result, dtype=np.float64)
    gt = [(i, a) for i, a in enumerate(_actions(gt_program)) if a.op == "revolve"]
    res = [(j, a) for j, a in enumerate(_actions(result_program or [])) if a.op == "revolve"]
    pairs, missed, used = [], [], set()
    solid = None
    if gt:
        try:
            from .mesh_kernel import program_to_manifold

            solid = program_to_manifold(_actions(gt_program))
        except Exception:  # noqa: BLE001 - without the kernel: the middle of the slanted edges
            solid = None
    for i, g in gt:
        P = _revolve_samples(g.params, solid) @ M.T
        ga = M @ _revolve_axis(g.params)
        prof = np.asarray(g.params["profile"], dtype=np.float64)
        span = float(max(np.ptp(prof[:, 0]), np.ptp(prof[:, 1])))
        t = max(REVOLVE_TOL_MM, REVOLVE_TOL_FRAC * span) if tol is None else float(tol)
        best = None
        for j, r in res:
            if j in used:
                continue
            ra = _revolve_axis(r.params)
            if abs(float(ga @ ra)) < _AXIS_COS:
                continue
            na, _ua, _va, c = _revolve_frame(r.params)
            d = P - c
            h = d[:, na].copy()
            d[:, na] = 0.0
            rr = np.linalg.norm(d, axis=1)
            dev = float(_seg_dist(np.stack([rr, h], axis=1), np.asarray(r.params["profile"], dtype=np.float64)).max())
            if dev <= t and (best is None or dev < best[1]):
                best = (j, dev)
        if best is None:
            missed.append(i)
        else:
            used.add(best[0])
            pairs.append([i, best[0], round(best[1], 6)])
    return {"n_gt": len(gt), "found": len(pairs), "pairs": pairs, "missed": missed,
            "one_op": bool(gt) and len(pairs) == len(gt), "result_revolves": len(res)}


def _deviation(g: Feature, r: Feature) -> float | None:
    """Largest deviation (mm) between two features, or None when they cannot match."""
    if r.kind not in COMPATIBLE.get(g.kind, ()):
        return None
    if g.shape != r.shape:
        return None
    if abs(float(g.axis @ r.axis)) < _AXIS_COS and not (g.extra.get("box_solid") and r.extra.get("box_solid")):
        return None
    dev = float(np.max(np.abs(g.box - r.box)))
    if g.shape in ("circle", "radius"):
        dev = max(dev, abs(g.size - r.size))
    return dev


def match_features(gt: list[Feature], result: list[Feature]) -> dict:
    """Greedy one-to-one matching, closest pairs first. Returns recall, precision, the matched
    pairs ``[gt index, result index, deviation]`` and the unmatched ground-truth features."""
    cands = []
    for i, g in enumerate(gt):
        tol = max(TOL_MM, TOL_FRAC * g.extent())
        for j, r in enumerate(result):
            d = _deviation(g, r)
            if d is not None and d <= tol:
                cands.append((d, i, j))
    cands.sort()
    used_g, used_r, pairs = set(), set(), []
    for d, i, j in cands:
        if i in used_g or j in used_r:
            continue
        used_g.add(i)
        used_r.add(j)
        pairs.append([i, j, round(d, 6)])
    n_g, n_r = len(gt), len(result)
    return {
        "n_gt": n_g,
        "n_result": n_r,
        "matched": len(pairs),
        "recall": (len(pairs) / n_g) if n_g else None,
        "precision": (len(pairs) / n_r) if n_r else None,
        "pairs": sorted(pairs),
        "missed": [gt[i].to_dict() for i in range(n_g) if i not in used_g],
    }


def feature_match(gt_program, result_program, gt_to_result=None, part_box=None) -> dict:
    """Feature recall and precision of ``result_program`` against ``gt_program``.

    ``gt_to_result`` maps the ground truth's frame into the result's frame (3x3, default
    identity). ``part_box`` (in the result's frame) clips both; by default the ground truth's
    add-extrude box, mapped."""
    M = np.eye(3) if gt_to_result is None else np.asarray(gt_to_result, dtype=np.float64)
    if part_box is None:
        part_box = adds_box(gt_program, M)
    gt_feats = program_features(gt_program, part_box, M)
    res_feats = program_features(result_program, part_box) if result_program else []
    out = match_features(gt_feats, res_feats)
    out["gt_features"] = [f.to_dict() for f in gt_feats]
    return out
