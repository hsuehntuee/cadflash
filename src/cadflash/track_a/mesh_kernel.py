"""Exact mesh kernel for Track A programs (manifold3d, optional).

``program_to_manifold(program)`` builds the solid of a program with exact mesh booleans:
each extrude/hole becomes a 2D cross-section extruded along the plane normal and is unioned or
subtracted in program order. The profiles follow the voxel executor's inside tests
(:mod:`cadflash.track_a.profiles`) exactly, up to the tessellation of arcs:

- circle: a regular ``segments``-gon inscribed in the circle;
- rect: rotated by ``rot`` degrees (counter-clockwise) about its centre, corner radius clipped to
  ``min(corner_r, w/2, h/2)``;
- polygon: even-odd filled; with ``corner_r`` the edges are offset inward by ``corner_r`` (each
  inner vertex is the intersection of its two offset neighbour edges) and the result is the set of
  points within ``corner_r`` of that inner polygon. Convex corners become arcs, concave corners
  stay sharp; if the inner polygon has non-positive area or is not simple the profile stays
  sharp. Like the executor, the rounded polygon is limited to the bounding box of its points.

Plane mapping: a sketch point (u, v) at normal position n maps to world coordinates through
``PLANE_AXES`` (XY = (x, y, z), XZ = (x, z, y), YZ = (y, z, x)). The coordinates are mapped
explicitly; for XZ, whose (u, v, n) frame is left-handed, the extrusion is built along -n so the
transform stays a proper rotation.

Through-all holes span the bounding box of the solid built so far plus a margin. A hole or cut
before any material is a no-op, as in the voxel executor.

manifold3d is imported lazily: this module imports without it and ``HAVE_MANIFOLD`` says
whether the kernel can be used.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.dsl import Action
from .executor import resolve_fillets
from .ops import PLANE_AXES

__all__ = [
    "HAVE_MANIFOLD",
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
]

DEFAULT_SEGMENTS = 96

try:  # pragma: no cover - depends on the environment
    import manifold3d as _m3d

    HAVE_MANIFOLD = True
except ImportError:  # pragma: no cover
    _m3d = None
    HAVE_MANIFOLD = False


def _require():
    if _m3d is None:
        raise ImportError("manifold3d is not installed (pip install manifold3d, or cadflash[mesh])")
    return _m3d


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


def inner_polygon(pts: np.ndarray, r: float) -> np.ndarray:
    """Offset each edge of a CCW polygon inward by ``r`` and intersect neighbouring edges
    (same construction as :func:`cadflash.track_a.profiles._inner_polygon`)."""
    n = len(pts)
    d = np.roll(pts, -1, axis=0) - pts
    L = np.hypot(d[:, 0], d[:, 1])
    L[L == 0] = 1.0
    normals = np.stack([-d[:, 1], d[:, 0]], axis=1) / L[:, None]  # inward for CCW
    out = np.empty_like(pts)
    for i in range(n):
        n0, n1 = normals[i - 1], normals[i]
        m = np.array([n0, n1])
        det = float(np.linalg.det(m))
        if abs(det) < 1e-9:
            out[i] = pts[i] + r * n1
        else:
            out[i] = pts[i] + np.linalg.solve(m, np.array([r, r]))
    return out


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
    """Whether ``corner_r = r`` rounds this polygon. When the inner polygon degenerates
    (non-positive area or self-intersecting) the profile stays sharp, as in the voxel executor."""
    pts = np.asarray(points, dtype=np.float64)
    if _signed_area(pts) < 0:
        pts = pts[::-1].copy()
    inner = inner_polygon(pts, r)
    return _signed_area(inner) > 0 and polygon_is_simple(inner.tolist())


def polygon_contours(p: dict, segments: int = DEFAULT_SEGMENTS):
    """Return ``(contour, corner_r)``: the (possibly inner) polygon and the radius to grow it by
    (0 for a sharp profile)."""
    pts = np.asarray(p["points"], dtype=np.float64)
    if _signed_area(pts) < 0:
        pts = pts[::-1].copy()
    r = float(p.get("corner_r", 0.0) or 0.0)
    if r <= 0 or not rounding_keeps_polygon(pts, r):
        return pts, 0.0
    return inner_polygon(pts, r), r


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


def _cross_section(profile: dict, segments: int):
    m = _require()
    t = profile["type"]
    if t == "polygon":
        contour, r = polygon_contours(profile, segments)
        cs = m.CrossSection([np.ascontiguousarray(contour)], m.FillRule.EvenOdd)
        if r > 0:
            cs = cs.offset(r, m.JoinType.Round, 2.0, int(segments))
            # The executor evaluates a profile only inside the bounding box of its points. For a
            # concave polygon with a radius larger than its short edges the inner-polygon rule can
            # reach past that box; clip so both kernels give the same solid.
            pts = np.asarray(profile["points"], dtype=np.float64)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            b = cs.bounds()
            if b[0] < lo[0] or b[1] < lo[1] or b[2] > hi[0] or b[3] > hi[1]:
                box = m.CrossSection([np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])])
                cs = cs ^ box
        return cs
    return m.CrossSection([np.ascontiguousarray(profile_contour(profile, segments))], m.FillRule.EvenOdd)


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
    cs = _cross_section(profile, segments)
    if cs.is_empty() or not z1 > z0:
        return None
    T, s = _plane_transform(plane)
    w0 = z0 if s > 0 else -z1
    solid = cs.extrude(float(z1 - z0)).translate((0.0, 0.0, float(w0)))
    return solid.transform(T)


def _bbox_range(solid, axis: int) -> tuple[float, float] | None:
    if solid is None or solid.is_empty():
        return None
    b = solid.bounding_box()  # (xmin, ymin, zmin, xmax, ymax, zmax)
    return float(b[axis]), float(b[axis + 3])


def action_to_manifold(action: Action, solid=None, segments: int = DEFAULT_SEGMENTS):
    """Solid of one extrude/hole action (``solid`` is the part so far, used for through-all
    holes). Returns ``None`` when the action has no volume."""
    p = action.params
    if action.op == "extrude":
        return _prism(p["profile"], p["plane"], float(p["z0"]), float(p["z1"]), segments)
    if action.op == "hole":
        prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
        if p.get("z0") is None or p.get("z1") is None:
            rng = _bbox_range(solid, PLANE_AXES[p["plane"]][2])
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


def program_to_manifold(program, segments: int = DEFAULT_SEGMENTS):
    """Exact solid of a Track A program as a ``manifold3d.Manifold`` (empty when nothing is added).
    ``program`` is a list of :class:`Action` or action dicts."""
    m = _require()
    solid = m.Manifold()
    for a in resolve_fillets(_as_actions(program)):
        if a is None:
            continue
        if a.op not in ("extrude", "hole"):
            raise ValueError(f"unknown op {a.op!r}")
        part = action_to_manifold(a, solid, segments)
        if part is None:
            continue
        if a.op == "extrude" and a.params["mode"] == "add":
            solid = solid + part
        elif not solid.is_empty():
            solid = solid - part
    return solid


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
    valid oriented 2-manifold. Vertices are merged first (STL files repeat them per face)."""
    m = _require()
    if mesh is None:
        return None
    if not hasattr(mesh, "faces"):  # already a Manifold
        return mesh
    if len(mesh.faces) == 0:
        return None
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    # merge exactly coincident vertices without touching the caller's mesh
    uniq, inv = np.unique(verts, axis=0, return_inverse=True)
    faces = np.ascontiguousarray(inv.reshape(-1)[faces], dtype=np.uint32)
    try:
        solid = m.Manifold(m.Mesh64(vert_properties=np.ascontiguousarray(uniq), tri_verts=faces))
    except Exception:
        return None
    if solid.status() != m.Error.NoError or solid.is_empty():
        return None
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
    if sa is None or sb is None:
        raise ValueError("volume_iou needs two valid manifold solids")
    va, vb = float(sa.volume()), float(sb.volume())
    if va <= 0 and vb <= 0:
        return 1.0
    vi = float((sa ^ sb).volume())
    union = va + vb - vi
    return 0.0 if union <= 0 else max(0.0, min(1.0, vi / union))
