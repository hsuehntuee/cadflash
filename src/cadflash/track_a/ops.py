"""Track A op table: extrude, hole, fillet, revolve, stop (units: mm).

``revolve`` (M4, contract K22): a closed polyline ``profile`` of 3 to 8 points ``[r, h]`` in the
half-plane ``r >= 0`` turned a full turn about a principal ``axis`` (``"X"``, ``"Y"`` or ``"Z"``)
through the point ``(cx, cy)`` of the plane normal to that axis (coordinates in the order of
``PLANE_AXES`` of that plane: Z -> (x, y), Y -> (x, z), X -> (y, z)); ``h`` is the coordinate along
the axis in the frame of the other operations; ``mode`` add or cut. Either orientation of the
polyline is accepted; it must be simple (no crossing or touching edges) with a non-zero area.
"""
from __future__ import annotations

import math

from ..core.dsl import Action, OpRegistry, OpSpec, ParamSpec

__all__ = ["REGISTRY", "PLANES", "PLANE_AXES", "NORMAL_TO_PLANE", "PROFILE_TYPES", "POLYGON_MIN_POINTS",
           "POLYGON_MAX_POINTS", "validate_profile", "polygon_is_simple", "action_label", "REVOLVE_AXES",
           "REVOLVE_PLANE", "REVOLVE_MIN_POINTS", "REVOLVE_MAX_POINTS", "validate_revolve_profile"]

PLANES = ("XY", "XZ", "YZ")
# plane -> (u axis, v axis, normal axis) as indices into (x, y, z)
PLANE_AXES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}
NORMAL_TO_PLANE = {2: "XY", 1: "XZ", 0: "YZ"}
PROFILE_TYPES = ("rect", "circle", "polygon")
# Polygon profiles (decisions 0017, M2): 3..64 points, simple, counter-clockwise, concave allowed.
# corner_r on a polygon is the morphological opening by a disk of that radius (decision 0021).
POLYGON_MIN_POINTS = 3
POLYGON_MAX_POINTS = 64
# revolve (M4, contract K22): axis name -> the plane normal to it (whose PLANE_AXES order gives cx, cy)
REVOLVE_AXES = ("X", "Y", "Z")
REVOLVE_PLANE = {"X": "YZ", "Y": "XZ", "Z": "XY"}
REVOLVE_MIN_POINTS = 3
REVOLVE_MAX_POINTS = 8

REGISTRY = OpRegistry("a")
REGISTRY.register(OpSpec("extrude", (
    ParamSpec("plane", "enum", choices=PLANES),
    ParamSpec("profile", "profile", choices=PROFILE_TYPES),
    ParamSpec("z0", "float"),
    ParamSpec("z1", "float"),
    ParamSpec("mode", "enum", choices=("add", "cut")),
), "Sketch a profile on a principal plane and extrude it from z0 to z1 along the normal; union or subtract."))
REGISTRY.register(OpSpec("hole", (
    ParamSpec("plane", "enum", choices=PLANES),
    ParamSpec("cx", "float"),
    ParamSpec("cy", "float"),
    ParamSpec("r", "float", lo=0.0),
    ParamSpec("z0", "float", optional=True),
    ParamSpec("z1", "float", optional=True),
), "Circular cut, through all unless z0/z1 are given."))
REGISTRY.register(OpSpec("fillet", (
    ParamSpec("step", "int", lo=0),
    ParamSpec("r", "float", lo=0.0),
), "Round the profile corners of an earlier rect/polygon extrude (vertical-edge fillet)."))
REGISTRY.register(OpSpec("stop", (), "End the episode."))
REGISTRY.register(OpSpec("revolve", (
    ParamSpec("axis", "enum", choices=REVOLVE_AXES),
    ParamSpec("cx", "float"),
    ParamSpec("cy", "float"),
    ParamSpec("profile", "points", lo=REVOLVE_MIN_POINTS, hi=REVOLVE_MAX_POINTS),
    ParamSpec("mode", "enum", choices=("add", "cut")),
), "Turn a closed (r, h) polyline a full turn about a principal axis through (cx, cy); union or subtract."))


def _num(d: dict, k: str, default=None) -> float:
    v = d.get(k, default)
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"profile.{k}: expected a finite number, got {v!r}")
    return float(v)


def _orient(ax, ay, bx, by, cx, cy) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _between(a, b, x) -> bool:
    return (a <= x <= b) if a <= b else (b <= x <= a)


def polygon_is_simple(pts) -> bool:
    """True when the closed polygon has no repeated vertices, no edge that folds back onto its
    neighbour, and no two non-adjacent edges that cross or touch. Exact orientation tests with a
    bounding-box reject; about 10 to 40 us for 6 to 16 points."""
    p = [(float(x), float(y)) for x, y in pts]
    n = len(p)
    if n < 3 or len(set(p)) != n:
        return False
    for i in range(n):
        (ax, ay), (bx, by), (cx, cy) = p[i - 1], p[i], p[(i + 1) % n]
        if _orient(ax, ay, bx, by, cx, cy) == 0 and (bx - ax) * (cx - bx) + (by - ay) * (cy - by) < 0:
            return False  # adjacent edges collinear and pointing back: they overlap
    if n == 3:
        return True
    for i in range(n):
        ax, ay = p[i]
        bx, by = p[(i + 1) % n]
        minx, maxx = (ax, bx) if ax < bx else (bx, ax)
        miny, maxy = (ay, by) if ay < by else (by, ay)
        for j in range(i + 2, n if i else n - 1):
            cx, cy = p[j]
            dx, dy = p[(j + 1) % n]
            if max(cx, dx) < minx or min(cx, dx) > maxx or max(cy, dy) < miny or min(cy, dy) > maxy:
                continue
            o1 = _orient(ax, ay, bx, by, cx, cy)
            o2 = _orient(ax, ay, bx, by, dx, dy)
            o3 = _orient(cx, cy, dx, dy, ax, ay)
            o4 = _orient(cx, cy, dx, dy, bx, by)
            if ((o1 > 0 > o2) or (o1 < 0 < o2)) and ((o3 > 0 > o4) or (o3 < 0 < o4)):
                return False
            if ((o1 == 0 and _between(ax, bx, cx) and _between(ay, by, cy))
                    or (o2 == 0 and _between(ax, bx, dx) and _between(ay, by, dy))
                    or (o3 == 0 and _between(cx, dx, ax) and _between(cy, dy, ay))
                    or (o4 == 0 and _between(cx, dx, bx) and _between(cy, dy, by))):
                return False
    return True


def validate_profile(p: dict) -> None:
    t = p.get("type")
    if t == "rect":
        allowed = {"type", "cx", "cy", "w", "h", "rot", "corner_r"}
        _num(p, "cx"), _num(p, "cy")
        if _num(p, "w") <= 0 or _num(p, "h") <= 0:
            raise ValueError("rect: w and h must be > 0")
        _num(p, "rot", 0.0)
        if _num(p, "corner_r", 0.0) < 0:
            raise ValueError("rect: corner_r must be >= 0")
    elif t == "circle":
        allowed = {"type", "cx", "cy", "r"}
        _num(p, "cx"), _num(p, "cy")
        if _num(p, "r") <= 0:
            raise ValueError("circle: r must be > 0")
    elif t == "polygon":
        allowed = {"type", "points", "corner_r"}
        pts = p.get("points")
        if not isinstance(pts, (list, tuple)) or not POLYGON_MIN_POINTS <= len(pts) <= POLYGON_MAX_POINTS:
            raise ValueError(f"polygon: needs {POLYGON_MIN_POINTS}..{POLYGON_MAX_POINTS} points")
        for pt in pts:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"polygon: bad point {pt!r}")
            for c in pt:
                if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c):
                    raise ValueError(f"polygon: bad coordinate {c!r}")
        area = 0.0
        for i in range(len(pts)):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
            area += x0 * y1 - x1 * y0
        if area <= 0:
            raise ValueError("polygon: points must be counter-clockwise with non-zero area")
        if not polygon_is_simple(pts):
            raise ValueError("polygon: edges must not cross or touch (simple polygon)")
        if _num(p, "corner_r", 0.0) < 0:
            raise ValueError("polygon: corner_r must be >= 0")
    else:
        raise ValueError(f"unknown profile type {t!r}")
    extra = set(p) - allowed
    if extra:
        raise ValueError(f"{t}: unknown profile keys {sorted(extra)}")


def _check_extrude(a: Action) -> None:
    validate_profile(a.params["profile"])
    if not float(a.params["z0"]) < float(a.params["z1"]):
        raise ValueError("extrude: z0 must be < z1")


def _check_hole(a: Action) -> None:
    if float(a.params["r"]) <= 0:
        raise ValueError("hole: r must be > 0")
    z0, z1 = a.params.get("z0"), a.params.get("z1")
    if z0 is not None and z1 is not None and not float(z0) < float(z1):
        raise ValueError("hole: z0 must be < z1")


def validate_revolve_profile(pts) -> None:
    """A revolve profile: 3 to 8 finite points ``[r, h]`` with ``r >= 0``, a simple closed polyline
    (no crossing or touching edges, no repeated point) with a non-zero area. Raises ValueError."""
    if not isinstance(pts, (list, tuple)) or not REVOLVE_MIN_POINTS <= len(pts) <= REVOLVE_MAX_POINTS:
        raise ValueError(f"revolve: the profile needs {REVOLVE_MIN_POINTS}..{REVOLVE_MAX_POINTS} points")
    for pt in pts:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"revolve: bad point {pt!r}")
        for c in pt:
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c):
                raise ValueError(f"revolve: bad coordinate {c!r}")
        if float(pt[0]) < 0:
            raise ValueError("revolve: every radius r must be >= 0")
    area = 0.0
    for i in range(len(pts)):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
        area += float(x0) * float(y1) - float(x1) * float(y0)
    if area == 0:
        raise ValueError("revolve: the profile has no area")
    if not polygon_is_simple(pts):
        raise ValueError("revolve: the profile's edges must not cross or touch (simple polyline)")


def _check_revolve(a: Action) -> None:
    validate_revolve_profile(a.params["profile"])


REGISTRY.add_check("extrude", _check_extrude)
REGISTRY.add_check("hole", _check_hole)
REGISTRY.add_check("revolve", _check_revolve)


def _f(x) -> str:
    return f"{float(x):.1f}"


def action_label(a: Action) -> str:
    """Short human text for the UI, e.g. ``cut circle r=3.0 on XY``."""
    p = a.params
    if a.op == "extrude":
        pr = p["profile"]
        t = pr["type"]
        verb = "add" if p["mode"] == "add" else "cut"
        if t == "rect":
            dims = f"{_f(pr['w'])}x{_f(pr['h'])}"
            if pr.get("rot"):
                dims += f" @{float(pr['rot']):.0f}deg"
            desc = f"rect {dims}"
        elif t == "circle":
            desc = f"circle r={_f(pr['r'])}"
        else:
            desc = f"polygon {len(pr['points'])}pts"
        return f"{verb} {desc} on {p['plane']} [{_f(p['z0'])}..{_f(p['z1'])}]"
    if a.op == "hole":
        depth = "thru" if p.get("z0") is None else f"[{_f(p['z0'])}..{_f(p['z1'])}]"
        return f"hole r={_f(p['r'])} on {p['plane']} {depth}"
    if a.op == "fillet":
        return f"fillet step {int(p['step'])} r={_f(p['r'])}"
    if a.op == "revolve":
        rs = [float(q[0]) for q in p["profile"]]
        hs = [float(q[1]) for q in p["profile"]]
        verb = "add" if p["mode"] == "add" else "cut"
        return (f"{verb} revolve {len(rs)}pts r<={_f(max(rs))} about {p['axis']} at ({_f(p['cx'])}, {_f(p['cy'])}) "
                f"[{_f(min(hs))}..{_f(max(hs))}]")
    return a.op
