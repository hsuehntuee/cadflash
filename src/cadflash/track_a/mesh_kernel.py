"""Exact mesh kernel for Track A programs (manifold3d, optional).

``program_to_manifold(program)`` builds the solid of a program with exact mesh booleans:
each extrude/hole becomes a 2D cross-section extruded along the plane normal and is unioned or
subtracted in program order. The profiles follow the voxel executor's inside tests
(:mod:`cadflash.track_a.profiles`) exactly, up to the tessellation of arcs:

- circle: a regular ``segments``-gon inscribed in the circle;
- rect: rotated by ``rot`` degrees (counter-clockwise) about its centre, corner radius clipped to
  ``min(corner_r, w/2, h/2)``;
- polygon: even-odd filled; ``corner_r`` is the true opening by a disk (decision 0021): the
  cross-section is offset by -corner_r and then by +corner_r with round joins. Convex corners
  become arcs, concave corners stay sharp, parts narrower than 2 * corner_r disappear; when the
  erosion is empty (:func:`cadflash.track_a.profiles.rounding_applies`) the profile stays sharp.

Plane mapping: a sketch point (u, v) at normal position n maps to world coordinates through
``PLANE_AXES`` (XY = (x, y, z), XZ = (x, z, y), YZ = (y, z, x)). The coordinates are mapped
explicitly; for XZ, whose (u, v, n) frame is left-handed, the extrusion is built along -n so the
transform stays a proper rotation.

Revolve (M4, contract K22): the (r, h) profile, oriented counter-clockwise, is turned a full turn
by ``CrossSection.revolve`` with ``segments`` segments (the same vertex angles as a circle
profile's ``segments``-gon, so a rectangle profile touching the axis is exactly a circle prism),
then placed with the plane transform of the plane normal to its axis at ``(cx, cy)``. A cut
revolve's profile edges that lie on the material's bounding box along the axis are grown outward
as for a flush cut extrude.

Through-all holes span the bounding box of everything added so far (the boxes of the add
extrudes and revolves, so the booleans can stay lazy) plus a margin. A hole or cut before any material is a
no-op, as in the voxel executor.

:class:`ExactJudge` (contract K2) compares many programs with one target mesh and caches the
cell states of program prefixes.

manifold3d is imported lazily: this module imports without it and ``HAVE_MANIFOLD`` says
whether it is installed. The kernel supports ``manifold3d>=3,<4`` (decision 0036): on first use
it checks that the installed module has what the kernel needs and, when it does not, raises one
:class:`ManifoldUnsupported` error naming the supported range (``kernel_error()`` gives the
message without raising) instead of failing inside every boolean.

Checked booleans (contract K19): :func:`solid_ok` and :func:`checked_volume`. Every boolean entry
point of this module validates its operands first (finite coordinates, face indices in range,
no error status), so malformed input is refused in Python before it reaches native code.
"""
from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from ..core.dsl import Action
from .executor import resolve_fillets
from .ops import PLANE_AXES, REVOLVE_PLANE

__all__ = [
    "HAVE_MANIFOLD",
    "SUPPORTED_MANIFOLD",
    "ManifoldUnsupported",
    "kernel_error",
    "solid_ok",
    "checked_volume",
    "DEFAULT_SEGMENTS",
    "profile_contour",
    "action_to_manifold",
    "program_to_manifold",
    "program_to_trimesh",
    "manifold_to_trimesh",
    "mesh_to_manifold",
    "volume_iou",
    "rounding_keeps_polygon",
    "polygon_is_simple",
    "ExactJudge",
    "JudgeUnavailable",
]

DEFAULT_SEGMENTS = 96

try:  # pragma: no cover - depends on the environment
    import manifold3d as _m3d

    HAVE_MANIFOLD = True
except ImportError:  # pragma: no cover
    _m3d = None
    HAVE_MANIFOLD = False

_INSTALLED = _m3d  # the module imported above (its version comes from the package metadata)
SUPPORTED_MANIFOLD = "manifold3d>=3,<4"
SUPPORTED_MAJOR = 3


class ManifoldUnsupported(ImportError):
    """The installed manifold3d is not a version the kernel supports (``SUPPORTED_MANIFOLD``)."""


# What the kernel calls on the module, on Manifold and on CrossSection.
_NEEDED_MODULE = ("Manifold", "CrossSection", "Mesh64", "Error", "JoinType")
_NEEDED_MANIFOLD = ("cube", "split_by_plane", "to_mesh64", "status", "is_empty", "volume", "bounding_box",
                    "num_tri", "num_vert", "transform", "translate")
_NEEDED_SECTION = ("extrude", "offset", "is_empty")


def _even_odd_rule(m):
    """The compatibility helper: manifold3d's even-odd fill rule, looked up defensively (``FillRule``
    on the module as in 3.x, or on ``CrossSection``); ``None`` when the module has neither."""
    for owner in (m, getattr(m, "CrossSection", None)):
        rule = getattr(getattr(owner, "FillRule", None), "EvenOdd", None)
        if rule is not None:
            return rule
    return None


def _dist_info_version(m) -> str | None:
    """The version in the name of the ``manifold3d-<version>.dist-info`` folder next to the
    installed module (one directory listing; ``importlib.metadata`` costs about 0.16 s cold)."""
    import os

    try:
        d = os.path.dirname(os.path.abspath(m.__file__))
        for name in sorted(os.listdir(d)):
            low = name.lower()
            if low.startswith("manifold3d-") and low.endswith(".dist-info"):
                return name[len("manifold3d-"):-len(".dist-info")]
    except (AttributeError, TypeError, OSError):
        return None
    return None


def _module_version(m) -> str | None:
    v = getattr(m, "__version__", None)
    if v is None and m is _INSTALLED and m is not None:
        v = _dist_info_version(m)
        if v is None:
            try:
                from importlib.metadata import version

                v = version("manifold3d")
            except Exception:  # noqa: BLE001 - no metadata: the attribute check decides alone
                v = None
    return None if v is None else str(v)


def _compat(m) -> tuple[str | None, object]:
    """``(error message or None, even-odd fill rule)`` of a manifold3d module."""
    ver = _module_version(m)
    missing = [n for n in _NEEDED_MODULE if not hasattr(m, n)]
    if not missing:
        missing += [f"Manifold.{n}" for n in _NEEDED_MANIFOLD if not hasattr(m.Manifold, n)]
        missing += [f"CrossSection.{n}" for n in _NEEDED_SECTION if not hasattr(m.CrossSection, n)]
        if not hasattr(m.Error, "NoError"):
            missing.append("Error.NoError")
        if not hasattr(m.JoinType, "Round"):
            missing.append("JoinType.Round")
    rule = _even_odd_rule(m)
    if rule is None:
        missing.append("the even-odd fill rule")
    major = None
    if ver:
        try:
            major = int(ver.split(".")[0])
        except ValueError:
            major = None
    if not missing and (major is None or major == SUPPORTED_MAJOR):
        return None, rule
    what = f"manifold3d {ver}" if ver else "the installed manifold3d"
    why = f"it lacks {', '.join(missing)}" if missing else f"major version {major} has not been tested"
    return (f"{what} is not supported by the cadflash exact kernel ({why}); "
            f"install a supported version: pip install \"{SUPPORTED_MANIFOLD}\""), None


_COMPAT: dict = {}


def _kernel_state():
    m = _m3d
    if m is None:
        return None, "manifold3d is not installed (pip install manifold3d, or cadflash[mesh])", None
    hit = _COMPAT.get(id(m))
    if hit is None or hit[0] is not m:
        err, rule = _compat(m)
        hit = _COMPAT[id(m)] = (m, err, rule)
    return hit


def kernel_error() -> str | None:
    """Why the exact kernel cannot run (manifold3d missing or unsupported), or ``None``."""
    return _kernel_state()[1]


def _require():
    """The manifold3d module; raises ``ImportError`` when it is missing and one
    :class:`ManifoldUnsupported` (naming ``SUPPORTED_MANIFOLD``) when it is not supported."""
    m, err, _ = _kernel_state()
    if m is None:
        raise ImportError(err)
    if err:
        raise ManifoldUnsupported(err)
    return m


def _even_odd():
    _require()  # raises the one clear error first
    return _kernel_state()[2]


# ---------------------------------------------------------------- checked booleans (contract K19)

def _bbox_finite(solid) -> bool:
    b = np.asarray(solid.bounding_box(), dtype=np.float64).reshape(-1)
    return b.shape == (6,) and bool(np.all(np.isfinite(b))) and bool(np.all(b[3:] >= b[:3]))


def _operand_ok(solid, allow_empty: bool) -> bool:
    """A Manifold with no error status and finite bounds (empty allowed when ``allow_empty``)."""
    if solid is None:
        return False
    try:
        m = _require()
        if not isinstance(solid, m.Manifold) or solid.status() != m.Error.NoError:
            return False
        if solid.is_empty():
            return allow_empty
        return _bbox_finite(solid)
    except Exception:  # noqa: BLE001 - anything unexpected is "not ok"
        return False


def solid_ok(solid) -> bool:
    """Contract K19: ``solid`` is a manifold3d solid that is safe to hand to a boolean: not None,
    status ``NoError``, not empty, finite bounds. Never raises."""
    return _operand_ok(solid, allow_empty=False)


def checked_volume(fn, *, operands=()) -> float | None:
    """Contract K19: run ``fn()`` (a thunk returning a solid or a volume) and return the volume as
    a finite float, or ``None`` instead of raising. ``operands`` (optional) are the solids the thunk
    uses: when one of them is None or invalid (empty solids are allowed) the thunk is not run. A
    solid result must have no error status (an empty result has volume 0).

    What this cannot do: a fault inside native code (an access violation, e.g. when memory runs
    out) ends the process before Python sees it. It prevents what can be known beforehand."""
    try:
        for s in operands:
            if not _operand_ok(s, allow_empty=True):
                return None
        r = fn()
        if r is None:
            return None
        if hasattr(r, "volume"):
            m = _require()
            if not isinstance(r, m.Manifold) or r.status() != m.Error.NoError:
                return None
            v = 0.0 if r.is_empty() else float(r.volume())
        else:
            v = float(r)
    except Exception:  # noqa: BLE001 - the contract: None instead of raising
        return None
    return v if math.isfinite(v) else None


# ---------------------------------------------------------------- 2D profiles (pure numpy)

def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int) -> np.ndarray:
    t = np.linspace(a0, a1, n + 1)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def _dedupe(pts: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    keep = np.ones(len(pts), dtype=bool)
    d = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)
    keep &= d > eps
    if not keep.any():
        return pts[:1]
    return pts[keep]


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def circle_contour(cx: float, cy: float, r: float, segments: int = DEFAULT_SEGMENTS) -> np.ndarray:
    n = max(int(segments), 3)
    t = 2.0 * math.pi * np.arange(n) / n
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def rect_contour(p: dict, segments: int = DEFAULT_SEGMENTS) -> np.ndarray:
    hw, hh = float(p["w"]) / 2.0, float(p["h"]) / 2.0
    r = min(float(p.get("corner_r", 0.0) or 0.0), hw, hh)
    if r <= 0:
        pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
    else:
        q = max(int(math.ceil(segments / 4)), 1)
        ax, ay = hw - r, hh - r
        pts = np.concatenate([
            _arc(ax, -ay, r, -math.pi / 2, 0.0, q),
            _arc(ax, ay, r, 0.0, math.pi / 2, q),
            _arc(-ax, ay, r, math.pi / 2, math.pi, q),
            _arc(-ax, -ay, r, math.pi, 1.5 * math.pi, q),
        ])
        pts = _dedupe(pts)
    rot = math.radians(float(p.get("rot", 0.0) or 0.0))
    if rot:
        c, s = math.cos(rot), math.sin(rot)
        pts = pts @ np.array([[c, s], [-s, c]])
    return pts + np.array([float(p["cx"]), float(p["cy"])])


def _orient(ax, ay, bx, by, cx, cy) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _between(a, b, c) -> bool:
    return min(a, b) <= c <= max(a, b)


def _polygon_is_simple_local(pts) -> bool:
    """No repeated vertices, no edge folding back onto its neighbour, no two non-adjacent edges
    that cross or touch (same rule as ``ops.polygon_is_simple``)."""
    p = [(float(x), float(y)) for x, y in pts]
    n = len(p)
    if n < 3 or len(set(p)) != n:
        return False
    for i in range(n):
        (ax, ay), (bx, by), (cx, cy) = p[i - 1], p[i], p[(i + 1) % n]
        if _orient(ax, ay, bx, by, cx, cy) == 0 and (bx - ax) * (cx - bx) + (by - ay) * (cy - by) < 0:
            return False
    if n == 3:
        return True
    for i in range(n):
        ax, ay = p[i]
        bx, by = p[(i + 1) % n]
        for j in range(i + 2, n if i else n - 1):
            cx, cy = p[j]
            dx, dy = p[(j + 1) % n]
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


try:  # the DSL's own rule when it provides one (decision 0017), so both always agree
    from .ops import polygon_is_simple
except ImportError:  # pragma: no cover - older DSL
    polygon_is_simple = _polygon_is_simple_local


def rounding_keeps_polygon(points, r: float) -> bool:
    """Whether ``corner_r = r`` rounds this polygon (its erosion by ``r`` has positive area); when
    it does not, the profile stays sharp in every implementation (decision 0021)."""
    from .profiles import rounding_applies

    return rounding_applies(points, r)


def profile_contour(profile: dict, segments: int = DEFAULT_SEGMENTS) -> np.ndarray:
    """One closed contour approximating a rect or circle profile, or a sharp polygon (numpy)."""
    t = profile["type"]
    if t == "circle":
        return circle_contour(float(profile["cx"]), float(profile["cy"]), float(profile["r"]), segments)
    if t == "rect":
        return rect_contour(profile, segments)
    if t == "polygon":
        return np.asarray(profile["points"], dtype=np.float64)
    raise ValueError(f"unknown profile type {t!r}")


def _finite_contour(pts) -> np.ndarray:
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.all(np.isfinite(pts)):
        raise ValueError("a profile needs at least 3 finite 2D points")
    return pts


def _cross_section(profile: dict, segments: int):
    m = _require()
    rule = _even_odd()
    t = profile["type"]
    if t == "polygon":
        pts = _finite_contour(profile["points"])
        if _signed_area(pts) < 0:
            pts = pts[::-1].copy()
        cs = m.CrossSection([pts], rule)
        r = float(profile.get("corner_r", 0.0) or 0.0)
        if not math.isfinite(r):
            raise ValueError("corner_r must be finite")
        if r > 0 and rounding_keeps_polygon(pts, r):  # the opening: erode, then dilate
            seg = max(int(segments), 8)
            cs = cs.offset(-r, m.JoinType.Round, 2.0, seg).offset(r, m.JoinType.Round, 2.0, seg)
        return cs
    return m.CrossSection([_finite_contour(profile_contour(profile, segments))], rule)


# ---------------------------------------------------------------- 3D

def _plane_transform(plane: str) -> tuple[np.ndarray, float]:
    """3x4 affine taking local (u, v, w) to world, and the sign s with n = s * w.
    Local z of the extrusion is w = n (right-handed planes) or w = -n (XZ)."""
    ua, va, na = PLANE_AXES[plane]
    M = np.zeros((3, 3))
    M[ua, 0] = 1.0
    M[va, 1] = 1.0
    M[na, 2] = 1.0
    s = 1.0
    if np.linalg.det(M) < 0:
        M[na, 2] = -1.0
        s = -1.0
    return np.hstack([M, np.zeros((3, 1))]), s


def _prism(profile: dict, plane: str, z0: float, z1: float, segments: int):
    """The prism of one profile, or ``None`` when it has no volume. Every operand of a later
    boolean is built here and checked: a non-finite input raises ``ValueError`` before any native
    call, and a prism manifold3d reports as invalid raises too."""
    z0, z1 = float(z0), float(z1)
    if not (math.isfinite(z0) and math.isfinite(z1)):
        raise ValueError("extrusion limits must be finite")
    cs = _cross_section(profile, segments)
    if cs.is_empty() or not z1 > z0:
        return None
    T, s = _plane_transform(plane)
    w0 = z0 if s > 0 else -z1
    solid = cs.extrude(z1 - z0).translate((0.0, 0.0, w0)).transform(T)
    if not _operand_ok(solid, allow_empty=True):
        raise ValueError("manifold3d built an invalid prism for this profile")
    return solid


def _revolve_section(p: dict, extent=None, margin: float = 1.0):
    """The cross-section of a revolve in its local (r, w) frame (w = s * h, see
    :func:`_plane_transform`), counter-clockwise, and the plane's sign ``s``. With ``extent`` (the
    material's box, a cut tool) profile edges on the box's faces along the axis get a strip of
    width ``margin`` outside them (no material there: the result's volume is unchanged)."""
    m = _require()
    rule = _even_odd()
    plane = REVOLVE_PLANE[p["axis"]]
    _, s = _plane_transform(plane)
    pts = _finite_contour(p["profile"]).copy()
    if np.any(pts[:, 0] < 0):
        raise ValueError("revolve: every radius r must be >= 0")
    strips = []
    if extent is not None:
        lo, hi = np.asarray(extent[0], dtype=np.float64), np.asarray(extent[1], dtype=np.float64)
        na = PLANE_AXES[plane][2]
        if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
            tol = 1e-7 * max(1.0, float(np.max(hi - lo)))
            n = len(pts)
            for k in range(n):
                q0, q1 = pts[k], pts[(k + 1) % n]
                for bound, sgn in ((lo[na], -1.0), (hi[na], 1.0)):
                    if abs(q0[1] - bound) <= tol and abs(q1[1] - bound) <= tol and abs(q1[0] - q0[0]) > tol:
                        r0, r1 = sorted((float(q0[0]), float(q1[0])))
                        h0 = bound if sgn > 0 else bound - margin
                        strips.append(np.array([[r0, h0], [r1, h0], [r1, h0 + margin], [r0, h0 + margin]]))
    loops = []
    for q in [pts] + strips:
        q = np.stack([q[:, 0], s * q[:, 1]], axis=1)
        if _signed_area(q) < 0:
            q = q[::-1].copy()
        loops.append(np.ascontiguousarray(q))
    cs = m.CrossSection([loops[0]], rule)
    for q in loops[1:]:
        cs = cs + m.CrossSection([q], rule)
    return cs, s


def _revolve(p: dict, segments: int, extent=None):
    """The solid of a revolve (contract K22), or ``None`` when it has no volume."""
    cx, cy = float(p["cx"]), float(p["cy"])
    if not (math.isfinite(cx) and math.isfinite(cy)):
        raise ValueError("revolve: the axis position must be finite")
    cs, _ = _revolve_section(p, extent)
    if cs.is_empty():
        return None
    T, _ = _plane_transform(REVOLVE_PLANE[p["axis"]])
    solid = cs.revolve(max(int(segments), 3)).translate((cx, cy, 0.0)).transform(T)
    if not _operand_ok(solid, allow_empty=True):
        raise ValueError("manifold3d built an invalid revolve for this profile")
    return None if solid.is_empty() else solid


def _revolve_box(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """World bounding box (lo, hi) of a revolve."""
    from .profiles import revolve_extent

    ua, va, na = PLANE_AXES[REVOLVE_PLANE[p["axis"]]]
    rmax, hmin, hmax = revolve_extent(p["profile"])
    lo, hi = np.empty(3), np.empty(3)
    lo[ua], hi[ua] = float(p["cx"]) - rmax, float(p["cx"]) + rmax
    lo[va], hi[va] = float(p["cy"]) - rmax, float(p["cy"]) + rmax
    lo[na], hi[na] = hmin, hmax
    return lo, hi


def _bbox_range(solid, axis: int) -> tuple[float, float] | None:
    if solid is None or solid.is_empty():
        return None
    b = solid.bounding_box()  # (xmin, ymin, zmin, xmax, ymax, zmax)
    return float(b[axis]), float(b[axis + 3])


def action_to_manifold(action: Action, solid=None, segments: int = DEFAULT_SEGMENTS, *, extent=None):
    """Solid of one extrude/hole/revolve action. A through-all hole spans ``extent`` (``(lo, hi)``,
    the bounding box of everything added so far) along its axis plus a margin, or the bounding box
    of ``solid`` (the part so far) when no extent is given. Returns ``None`` when the action has no
    volume. A revolve's solid is its own (``extent`` is not used: the flush growth of a cut
    revolve happens in :func:`program_to_manifold`)."""
    p = action.params
    if action.op == "revolve":
        return _revolve(p, segments)
    if action.op == "extrude":
        return _prism(p["profile"], p["plane"], float(p["z0"]), float(p["z1"]), segments)
    if action.op == "hole":
        prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
        if p.get("z0") is None or p.get("z1") is None:
            na = PLANE_AXES[p["plane"]][2]
            if extent is not None:
                rng = (float(extent[0][na]), float(extent[1][na]))
            else:
                rng = _bbox_range(solid, na)
            if rng is None:
                return None
            margin = 1.0 + 0.05 * (rng[1] - rng[0])
            z0, z1 = rng[0] - margin, rng[1] + margin
        else:
            z0, z1 = float(p["z0"]), float(p["z1"])
        return _prism(prof, p["plane"], z0, z1, segments)
    raise ValueError(f"op {action.op!r} has no solid")


def _as_actions(program):
    return [a if isinstance(a, Action) else Action.from_dict(a) for a in program]


def _grow_extent(extent, action):
    """Bounding box (lo, hi) of the add extrudes and revolves so far, grown by ``action``'s solid."""
    from .profiles import profile_bounds

    lo = np.full(3, np.inf) if extent is None else extent[0].copy()
    hi = np.full(3, -np.inf) if extent is None else extent[1].copy()
    p = action.params
    if action.op == "revolve":
        rlo, rhi = _revolve_box(p)
        return np.minimum(lo, rlo), np.maximum(hi, rhi)
    ua, va, na = PLANE_AXES[p["plane"]]
    umin, vmin, umax, vmax = profile_bounds(p["profile"])
    for ax, a_lo, a_hi in ((ua, umin, umax), (va, vmin, vmax), (na, float(p["z0"]), float(p["z1"]))):
        lo[ax] = min(lo[ax], a_lo)
        hi[ax] = max(hi[ax], a_hi)
    return lo, hi


def _apply_action(state, a, segments: int):
    """One step of the program: ``state = (solid, extent)``; ``extent`` is None before the first
    add (a hole or cut before any material is a no-op, as in the voxel executor)."""
    solid, extent = state
    if a.op not in ("extrude", "hole", "revolve"):
        raise ValueError(f"unknown op {a.op!r}")
    if a.op in ("extrude", "revolve") and a.params["mode"] == "add":
        part = action_to_manifold(a, solid, segments)
        if part is None:
            return state
        return solid + part, _grow_extent(extent, a)
    if extent is None:
        return state
    if a.op == "revolve":
        part = _revolve(a.params, segments, extent=extent)
    elif a.op == "extrude":
        part = _flush_cut_tool(a, extent, segments)
    else:
        part = action_to_manifold(a, solid, segments, extent=extent)
    return (state if part is None else (solid - part, extent))


def _flush_cut_tool(a, extent, segments: int, margin: float = 1.0):
    """The tool solid of a cut extrude, grown outward wherever one of its faces lies on the
    bounding box of the material (``extent``, the box of every add so far).

    Without this a cut whose face ends exactly on the part's outer face (a cavity cut down from
    the top face) can leave a zero-thickness sheet over the opening: the profile's 2D coordinates
    are quantised by the cross-section code while the add's extrusion limits are not, so the two
    faces miss each other by about 1e-9 mm and the difference keeps both. The growth happens in
    the tool's own 2D section (a strip outside each edge that lies on a side of the box) and in
    its extrusion limits (a limit on the box moves outward). Everything added lies outside
    ``extent``, where there is no material, so the result's volume is unchanged."""
    p = a.params
    z0, z1 = float(p["z0"]), float(p["z1"])
    if not (math.isfinite(z0) and math.isfinite(z1)):
        raise ValueError("extrusion limits must be finite")
    cs = _cross_section(p["profile"], segments)
    if cs.is_empty() or not z1 > z0:
        return None
    lo, hi = np.asarray(extent[0], dtype=np.float64), np.asarray(extent[1], dtype=np.float64)
    if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
        ua, va, na = PLANE_AXES[p["plane"]]
        tol = 1e-7 * max(1.0, float(np.max(hi - lo)))
        if abs(z0 - lo[na]) <= tol:
            z0 -= margin
        if abs(z1 - hi[na]) <= tol:
            z1 += margin
        try:
            pts = _finite_contour(profile_contour(p["profile"], segments))
        except ValueError:
            pts = np.zeros((0, 2))
        m = _require()
        n = len(pts)
        strips = []
        for k in range(n):
            q0, q1 = pts[k], pts[(k + 1) % n]
            for c, ax in ((0, ua), (1, va)):
                o = 1 - c
                for bound, sgn in ((lo[ax], -1.0), (hi[ax], 1.0)):
                    if (abs(q0[c] - bound) <= tol and abs(q1[c] - bound) <= tol
                            and abs(q1[o] - q0[o]) > tol):
                        a0, a1 = sorted((float(q0[o]), float(q1[o])))
                        size = [0.0, 0.0]
                        org = [0.0, 0.0]
                        size[c], org[c] = margin, (bound if sgn > 0 else bound - margin)
                        size[o], org[o] = a1 - a0, a0
                        strips.append(m.CrossSection.square(tuple(size)).translate(tuple(org)))
        for st in strips:
            cs = cs + st
    T, s = _plane_transform(p["plane"])
    w0 = z0 if s > 0 else -z1
    solid = cs.extrude(z1 - z0).translate((0.0, 0.0, w0)).transform(T)
    if not _operand_ok(solid, allow_empty=True):
        raise ValueError("manifold3d built an invalid prism for this profile")
    return solid


def program_to_manifold(program, segments: int = DEFAULT_SEGMENTS):
    """Exact solid of a Track A program as a ``manifold3d.Manifold`` (empty when nothing is added).
    ``program`` is a list of :class:`Action` or action dicts. The booleans are left to manifold3d
    to evaluate (lazily, in one pass) when the solid is first used."""
    m = _require()
    state = (m.Manifold(), None)
    for a in resolve_fillets(_as_actions(program)):
        if a is not None:
            state = _apply_action(state, a, segments)
    return state[0]


def manifold_to_trimesh(solid):
    import trimesh

    mesh = solid.to_mesh64()
    verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def program_to_trimesh(program, segments: int = DEFAULT_SEGMENTS):
    """Exact solid of a program as a watertight ``trimesh.Trimesh``."""
    return manifold_to_trimesh(program_to_manifold(program, segments))


def mesh_to_manifold(mesh):
    """``trimesh.Trimesh`` -> ``manifold3d.Manifold``, or ``None`` when the mesh is empty or not a
    valid oriented 2-manifold. Vertices are merged first (STL files repeat them per face).

    M4 (package S): the result is kept per mesh object while the object lives
    (``stl_io.conversions``), so a run converts its target once; a mesh of more than
    ``stl_io.MERGE_MIN_FACES`` faces has its coplanar triangles merged when the merged solid is
    the same solid (``stl_io.merged_solid``). The search's exact judge works below that size."""
    m = _require()
    if mesh is None:
        return None
    if not hasattr(mesh, "faces"):  # already a Manifold: passed through unless it is invalid
        return mesh if _operand_ok(mesh, allow_empty=True) else None
    if len(mesh.faces) == 0:
        return None
    from . import stl_io

    hit = stl_io.conversions.get(mesh)
    if hit is not None:
        return hit[0]
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    # checked before the native call: finite coordinates, a (n, 3) index array in range
    if (verts.ndim != 2 or verts.shape[1] != 3 or not np.all(np.isfinite(verts)) or faces.ndim != 2
            or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= len(verts)):
        return None
    faces = np.ascontiguousarray(faces, dtype=np.uint32)
    # merge exactly coincident vertices without touching the caller's mesh
    uniq, inv = np.unique(verts, axis=0, return_inverse=True)
    faces = np.ascontiguousarray(inv.reshape(-1)[faces], dtype=np.uint32)
    try:
        solid = m.Manifold(m.Mesh64(vert_properties=np.ascontiguousarray(uniq), tri_verts=faces))
    except Exception:
        solid = None
    if solid is not None and (solid.status() != m.Error.NoError or solid.is_empty()):
        solid = None
    if solid is not None:
        merged = stl_io.merged_solid(m, solid, uniq, faces)
        solid = solid if merged is None else merged
    stl_io.conversions.put(mesh, solid)
    return solid


def _to_solid(x):
    if x is None:
        return None
    if hasattr(x, "faces"):
        return mesh_to_manifold(x)
    if isinstance(x, (list, tuple)):
        return program_to_manifold(x)
    return x


def volume_iou(a, b) -> float:
    """Exact volume IoU of two solids: ``vol(a & b) / vol(a | b)``.

    ``a`` and ``b`` may be Manifolds, trimesh meshes or programs. Raises ``ValueError`` when a
    mesh is not a valid manifold; two empty solids have IoU 1."""
    sa, sb = _to_solid(a), _to_solid(b)
    if not (_operand_ok(sa, allow_empty=True) and _operand_ok(sb, allow_empty=True)):
        raise ValueError("volume_iou needs two valid manifold solids")
    va, vb = float(sa.volume()), float(sb.volume())
    if va <= 0 and vb <= 0:
        return 1.0
    vi = float((sa ^ sb).volume())
    union = va + vb - vi
    return 0.0 if union <= 0 else max(0.0, min(1.0, vi / union))


# ---------------------------------------------------------------- exact judge (contract K2)

class JudgeUnavailable(RuntimeError):
    """The exact judge cannot be used: manifold3d is missing or the target is not a valid
    oriented 2-manifold."""


def _effective_keys(program):
    """The effective actions of a program (fillets folded into their extrudes, stops dropped) and
    the cumulative serialised key of every prefix of them."""
    eff = [a for a in resolve_fillets(_as_actions(program)) if a is not None]
    keys = []
    k = ""
    for a in eff:
        if a.op not in ("extrude", "hole", "revolve"):
            raise ValueError(f"unknown op {a.op!r}")
        k = k + "\x1e" + a.key()
        keys.append(k)
    return eff, keys


def _components(solid, floor: float, keep: int):
    """``[(volume, min, max)]`` of the connected pieces of a solid with volume above ``floor``,
    largest first, at most ``keep``. Pieces of a manifold mesh share no vertices, so they are the
    connected components of the vertex graph; volumes are sums of signed tetrahedra (numpy), which
    is much faster than ``Manifold.decompose`` when a difference holds thousands of slivers."""
    mesh = solid.to_mesh64()
    v = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    f = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
    if not len(f):
        return []
    from .labels import graph_components  # numpy union-find: no scipy import on a cold command

    n, label = graph_components(len(v), np.concatenate([f[:, 0], f[:, 1]]), np.concatenate([f[:, 1], f[:, 2]]))
    tri_label = label[f[:, 0]]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    six = np.einsum("ij,ij->i", a, np.cross(b, c))
    vols = np.bincount(tri_label, weights=six, minlength=n) / 6.0
    order = [int(i) for i in np.argsort(-vols) if vols[i] > floor][:keep]
    out = []
    for i in order:
        pts = v[np.unique(f[tri_label == i])]
        out.append((float(vols[i]), [float(x) for x in pts.min(axis=0)], [float(x) for x in pts.max(axis=0)]))
    return out


DEFAULT_CACHE_VERTICES = 100_000  # about 45 MB of manifold3d solids at ~445 bytes per vertex [E]


def _disjoint(a, b) -> bool:
    """Two boxes ``[lo(3), hi(3)]`` with a gap between them along some axis."""
    return bool(np.any(a[:3] > b[3:]) or np.any(b[:3] > a[3:]))


def _bbox(solid) -> np.ndarray:
    return np.asarray(solid.bounding_box(), dtype=np.float64)


class _Ledger:
    """Vertices of the distinct solids held by the judge's cache. Prefix states that an operation
    left unchanged share their solid, so each solid is counted once (reference-counted)."""

    def __init__(self):
        self._refs: dict = {}
        self.vertices = 0
        self.peak = 0

    def hold(self, s):
        hit = self._refs.get(id(s))
        if hit is None:
            n = int(s.num_vert())
            self._refs[id(s)] = [s, n, 1]
            self.vertices += n
            self.peak = max(self.peak, self.vertices)
        else:
            hit[2] += 1

    def release(self, s):
        hit = self._refs.get(id(s))
        if hit is not None:
            hit[2] -= 1
            if hit[2] <= 0:
                del self._refs[id(s)]
                self.vertices -= hit[1]


class ExactJudge:
    """Exact volume comparison of programs against one target mesh (manifold3d booleans).

    ``ExactJudge(target_mesh)`` converts the target once and splits it into ``cells ** 3`` pieces
    along planes through its bounding box. The state of a program prefix is its solid ``C`` with
    its volume ``V`` and its volume inside the target ``I``. One operation updates them by its
    change alone: an add of prism ``A`` adds ``D = A - C`` (``V += vol(D)``, ``I += vol(D & T)``),
    a cut removes ``R = A & C``; then ``C`` becomes ``C + A`` or ``C - A``. ``D & T`` is taken
    with the target's pieces whose boxes meet ``D`` (one intersection with the whole target when
    the change spans most of it), so a small change pays for the part of the target it touches,
    and a cut that removes nothing costs one boolean and keeps the solid. Two or three booleans per
    operation, against two or three per touched cell in M2, with the same answers.

    States of program prefixes are cached (keyed by the serialised effective prefix, so a fillet
    that changes an earlier extrude is a new prefix from that extrude on): judging a program that
    differs from an earlier one only in its last operations costs only those operations. The cache
    is bounded by vertices as well as entries: ``cache_vertices`` caps the vertices of the distinct
    solids it holds (``None``: no cap), ``cache_size`` its entries; least recently used states go
    first, never the one just stored. ``solid()`` is the cached prefix solid (no second cache).

    ``stats``: ``calls`` (``volumes``/``iou`` calls), ``volume_hits`` (answered from the volume
    cache), ``prefix_hits``, ``ops_applied``, ``cell_booleans`` (native booleans run to apply
    operations: ``solid_booleans`` on the program's solid plus ``target_booleans`` with target
    pieces), ``cache_vertices``, ``peak_cache_vertices``, ``evictions``.

    ``.ok`` is False when manifold3d is missing or unsupported or the target is not a valid
    manifold; every method then raises :class:`JudgeUnavailable` (``.reason`` says why).
    ``iou(program)`` equals ``volume_iou(program_to_manifold(program), mesh_to_manifold(target))``
    up to floating point.
    """

    def __init__(self, target_mesh, *, segments: int = DEFAULT_SEGMENTS, cells: int = 3, cache_size: int = 512,
                 cache_vertices: int | None = DEFAULT_CACHE_VERTICES):
        self.segments = int(segments)
        self.cache_size = max(1, int(cache_size))
        self.cache_vertices = None if cache_vertices is None else int(cache_vertices)
        self._states: OrderedDict = OrderedDict()
        self._volumes: OrderedDict = OrderedDict()
        self._ledger = _Ledger()
        self.stats = {"calls": 0, "volume_hits": 0, "prefix_hits": 0, "ops_applied": 0, "cell_booleans": 0,
                      "solid_booleans": 0, "target_booleans": 0, "cache_vertices": 0, "peak_cache_vertices": 0,
                      "evictions": 0}
        self.ok = False
        self.reason = ""
        self.target_volume = None
        self._target = None
        err = kernel_error()
        if err:
            self.reason = err
            return
        try:
            solid = mesh_to_manifold(target_mesh)
        except Exception as e:  # pragma: no cover - defensive
            solid, self.reason = None, f"{type(e).__name__}: {e}"
        if not solid_ok(solid):
            self.reason = self.reason or "the target is empty or not a valid oriented 2-manifold"
            return
        self._target = solid
        self.target_volume = float(solid.volume())
        self._target_tris = int(solid.num_tri())
        self._split_target(max(1, int(cells)))
        self.ok = True

    # ------------------------------------------------------------ target cells
    def _split_target(self, nc: int):
        b = _bbox(self._target)
        lo, hi = b[:3], b[3:]
        planes = [np.linspace(lo[a], hi[a], nc + 1)[1:-1] for a in range(3)]
        pieces = [self._target]
        for axis in range(3):
            out = []
            for piece in pieces:
                rest = piece
                for pl in planes[axis]:
                    normal = [0.0, 0.0, 0.0]
                    normal[axis] = -1.0
                    below, rest = rest.split_by_plane(normal, -float(pl))
                    out.append(below)
                out.append(rest)
            pieces = out
        # (piece, its box, its triangles) of every non-empty cell
        self._tcells = [(p, _bbox(p), int(p.num_tri())) for p in pieces if not p.is_empty() and p.volume() > 0]

    def _inside(self, D, vol: float) -> float:
        """Volume of ``D`` (of volume ``vol``) inside the target."""
        if vol <= 0:
            return 0.0
        db = _bbox(D)
        hit = [t for t in self._tcells if not _disjoint(db, t[1])]
        if not hit:
            return 0.0
        st = self.stats
        if len(hit) > 4 or sum(t[2] for t in hit) > 0.6 * self._target_tris:
            st["target_booleans"] += 1
            st["cell_booleans"] += 1
            return float((D ^ self._target).volume())
        st["target_booleans"] += len(hit)
        st["cell_booleans"] += len(hit)
        return float(sum((D ^ t[0]).volume() for t in hit))

    # ------------------------------------------------------------ cache
    def _check(self):
        if not self.ok:
            raise JudgeUnavailable(self.reason or "exact judge unavailable")

    def _remember_state(self, key, state):
        old = self._states.pop(key, None)
        if old is not None:
            self._ledger.release(old[0])
        self._states[key] = state
        self._ledger.hold(state[0])
        cap = self.cache_vertices
        while len(self._states) > 1 and (len(self._states) > self.cache_size
                                         or (cap is not None and self._ledger.vertices > cap)):
            _, gone = self._states.popitem(last=False)
            self._ledger.release(gone[0])
            self.stats["evictions"] += 1
        self.stats["cache_vertices"] = self._ledger.vertices
        self.stats["peak_cache_vertices"] = self._ledger.peak

    def clear_cache(self) -> None:
        """Drop every cached state and volume (the target and its cells stay)."""
        self._states.clear()
        self._volumes.clear()
        self._ledger = _Ledger()
        self.stats["cache_vertices"] = 0

    # ------------------------------------------------------------ one operation
    def _step(self, state, a):
        """Apply one effective action to a state ``(solid, V, I, extent)``."""
        C, V, vin, extent = state
        if a.op not in ("extrude", "hole", "revolve"):
            raise ValueError(f"unknown op {a.op!r}")
        add = a.op in ("extrude", "revolve") and a.params["mode"] == "add"
        if not add and extent is None:  # nothing to cut yet
            return state
        if a.op == "revolve" and not add:
            part = _revolve(a.params, self.segments, extent=extent)
        else:
            part = action_to_manifold(a, None, self.segments, extent=extent)
        if part is None:  # no volume: nothing changes (as in program_to_manifold)
            return state
        st = self.stats
        if add:
            if C.is_empty():
                D = C2 = part
            else:
                st["solid_booleans"] += 2
                st["cell_booleans"] += 2
                D, C2 = part - C, C + part
            dv = float(D.volume()) if not D.is_empty() else 0.0
            di = self._inside(D, dv)
            C2.num_tri()  # evaluate now: a cached state must not be a lazy boolean tree
            return C2, V + dv, vin + di, _grow_extent(extent, a)
        if C.is_empty() or _disjoint(_bbox(C), _bbox(part)):
            return state
        st["solid_booleans"] += 1
        st["cell_booleans"] += 1
        R = part ^ C
        rv = float(R.volume()) if not R.is_empty() else 0.0
        if rv <= 0:  # the cut removes nothing: the solid stays
            return state
        ri = self._inside(R, rv)
        st["solid_booleans"] += 1
        st["cell_booleans"] += 1
        C2 = C - part
        C2.num_tri()
        return C2, V - rv, vin - ri, extent

    def _state(self, eff, keys):
        state, start = (_m3d.Manifold(), 0.0, 0.0, None), 0
        for j in range(len(keys) - 1, -1, -1):
            hit = self._states.get(keys[j])
            if hit is not None:
                self._states.move_to_end(keys[j])
                state, start = hit, j + 1
                self.stats["prefix_hits"] += 1
                break
        for j in range(start, len(eff)):
            state = self._step(state, eff[j])
            self.stats["ops_applied"] += 1
            self._remember_state(keys[j], state)
        return state

    def solid(self, program):
        """The program's solid (a ``manifold3d.Manifold``), built on the longest cached prefix."""
        self._check()
        return self._state(*_effective_keys(program))[0]

    # ------------------------------------------------------------ K2
    def volumes(self, program) -> dict:
        """``{"inter", "union", "result", "target"}`` volumes in mm^3."""
        self._check()
        self.stats["calls"] += 1
        eff, keys = _effective_keys(program)
        full = keys[-1] if keys else ""
        hit = self._volumes.get(full)
        if hit is not None:
            self._volumes.move_to_end(full)
            self.stats["volume_hits"] += 1
            return dict(hit)
        _, vr, vi, _ = self._state(eff, keys)
        vr, vi = max(0.0, vr), max(0.0, vi)
        vt = self.target_volume
        out = {"inter": vi, "union": vr + vt - vi, "result": vr, "target": vt}
        self._volumes[full] = out
        while len(self._volumes) > 8 * self.cache_size:
            self._volumes.popitem(last=False)
        return dict(out)

    def iou(self, program) -> float:
        """Exact volume IoU of the program's solid and the target."""
        v = self.volumes(program)
        if v["result"] <= 0 and v["target"] <= 0:
            return 1.0
        return 0.0 if v["union"] <= 0 else max(0.0, min(1.0, v["inter"] / v["union"]))

    def residual_boxes(self, program, max_boxes: int = 8) -> dict:
        """Where the program and the target differ: the connected pieces of target minus result
        (``missing``) and result minus target (``extra``), largest first, at most ``max_boxes``.
        ``missing_frac`` and ``extra_frac`` are the volumes of the two differences over the
        target's volume. Pieces below 1e-9 of the target volume (numerical slivers of coincident
        faces) are not listed."""
        self._check()
        solid = self.solid(program)
        vt = self.target_volume
        floor = 1e-9 * vt
        out = {"missing_frac": 0.0, "extra_frac": 0.0, "boxes": []}
        boxes = []
        for kind, diff in (("missing", self._target - solid), ("extra", solid - self._target)):
            if diff.is_empty():
                continue
            vol = float(diff.volume())
            out[f"{kind}_frac"] = max(0.0, vol) / vt
            if vol <= floor:
                continue
            for pv, lo, hi in _components(diff, floor, max(0, int(max_boxes))):
                boxes.append({"kind": kind, "min": lo, "max": hi, "volume_mm3": pv})
        boxes.sort(key=lambda d: -d["volume_mm3"])
        out["boxes"] = boxes[: max(0, int(max_boxes))]
        return out
