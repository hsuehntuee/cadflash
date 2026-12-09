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

Through-all holes span the bounding box of everything added so far (the boxes of the add
extrudes, so the booleans can stay lazy) plus a margin. A hole or cut before any material is a
no-op, as in the voxel executor.

:class:`ExactJudge` (contract K2) compares many programs with one target mesh and caches the
cell states of program prefixes.

manifold3d is imported lazily: this module imports without it and ``HAVE_MANIFOLD`` says
whether the kernel can be used.
"""
from __future__ import annotations

import math
from collections import OrderedDict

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


def _cross_section(profile: dict, segments: int):
    m = _require()
    t = profile["type"]
    if t == "polygon":
        pts = np.asarray(profile["points"], dtype=np.float64)
        if _signed_area(pts) < 0:
            pts = pts[::-1].copy()
        cs = m.CrossSection([np.ascontiguousarray(pts)], m.FillRule.EvenOdd)
        r = float(profile.get("corner_r", 0.0) or 0.0)
        if r > 0 and rounding_keeps_polygon(pts, r):  # the opening: erode, then dilate
            seg = max(int(segments), 8)
            cs = cs.offset(-r, m.JoinType.Round, 2.0, seg).offset(r, m.JoinType.Round, 2.0, seg)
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


def action_to_manifold(action: Action, solid=None, segments: int = DEFAULT_SEGMENTS, *, extent=None):
    """Solid of one extrude/hole action. A through-all hole spans ``extent`` (``(lo, hi)``, the
    bounding box of everything added so far) along its axis plus a margin, or the bounding box of
    ``solid`` (the part so far) when no extent is given. Returns ``None`` when the action has no
    volume."""
    p = action.params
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
    """Bounding box (lo, hi) of the add extrudes so far, grown by ``action``'s prism."""
    from .profiles import profile_bounds

    p = action.params
    ua, va, na = PLANE_AXES[p["plane"]]
    umin, vmin, umax, vmax = profile_bounds(p["profile"])
    lo = np.full(3, np.inf) if extent is None else extent[0].copy()
    hi = np.full(3, -np.inf) if extent is None else extent[1].copy()
    for ax, l, h in ((ua, umin, umax), (va, vmin, vmax), (na, float(p["z0"]), float(p["z1"]))):
        lo[ax] = min(lo[ax], l)
        hi[ax] = max(hi[ax], h)
    return lo, hi


def _apply_action(state, a, segments: int):
    """One step of the program: ``state = (solid, extent)``; ``extent`` is None before the first
    add (a hole or cut before any material is a no-op, as in the voxel executor)."""
    solid, extent = state
    if a.op not in ("extrude", "hole"):
        raise ValueError(f"unknown op {a.op!r}")
    if a.op == "extrude" and a.params["mode"] == "add":
        part = action_to_manifold(a, solid, segments)
        if part is None:
            return state
        return solid + part, _grow_extent(extent, a)
    if extent is None:
        return state
    part = action_to_manifold(a, solid, segments, extent=extent)
    return (state if part is None else (solid - part, extent))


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
        if a.op not in ("extrude", "hole"):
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


class ExactJudge:
    """Exact volume comparison of programs against one target mesh (manifold3d booleans).

    ``ExactJudge(target_mesh)`` converts the target once and splits it into ``cells ** 3`` pieces
    along planes through its bounding box (the outer cells reach to infinity, so together they
    cover all of space). A program's solid is kept as its pieces in the same cells: an operation
    changes only the cells its prism's box touches, and each changed cell costs one or two small
    booleans plus one intersection with the target's piece in that cell. The cell states of
    program prefixes are cached (keyed by the serialised effective prefix, so a fillet that
    changes an earlier extrude is a new prefix from that extrude on): judging a program that
    differs from an earlier one only in its last operations costs only those operations.

    ``.ok`` is False when manifold3d is missing or the target is not a valid manifold; every
    method then raises :class:`JudgeUnavailable` (``.reason`` says why).
    ``iou(program)`` equals ``volume_iou(program_to_manifold(program), mesh_to_manifold(target))``
    up to floating point (the cells partition space, so the volumes are sums over cells).
    """

    def __init__(self, target_mesh, *, segments: int = DEFAULT_SEGMENTS, cells: int = 3, cache_size: int = 512):
        self.segments = int(segments)
        self.cache_size = int(cache_size)
        self._states: OrderedDict = OrderedDict()
        self._solids: OrderedDict = OrderedDict()
        self._volumes: OrderedDict = OrderedDict()
        self.stats = {"calls": 0, "prefix_hits": 0, "ops_applied": 0, "cell_booleans": 0}
        self.ok = False
        self.reason = ""
        self.target_volume = None
        self._target = None
        if _m3d is None:
            self.reason = "manifold3d is not installed"
            return
        try:
            solid = mesh_to_manifold(target_mesh)
        except Exception as e:  # pragma: no cover - defensive
            solid, self.reason = None, f"{type(e).__name__}: {e}"
        if solid is None or solid.is_empty():
            self.reason = self.reason or "the target is empty or not a valid oriented 2-manifold"
            return
        self._target = solid
        self.target_volume = float(solid.volume())
        self._split_target(max(1, int(cells)))
        self.ok = True

    # ------------------------------------------------------------ cells
    def _split_target(self, nc: int):
        b = np.asarray(self._target.bounding_box(), dtype=np.float64)
        lo, hi = b[:3], b[3:]
        big = 1e5 + 100.0 * float(np.max(np.abs(b)))
        self._planes = [np.linspace(lo[a], hi[a], nc + 1)[1:-1] for a in range(3)]
        self._edges = [np.concatenate(([-big], self._planes[a], [big])) for a in range(3)]
        pieces = {(): self._target}
        for axis in range(3):
            out = {}
            for key, piece in pieces.items():
                rest = piece
                for i, pl in enumerate(self._planes[axis]):
                    normal = [0.0, 0.0, 0.0]
                    normal[axis] = -1.0
                    below, rest = rest.split_by_plane(normal, -float(pl))
                    out[key + (i,)] = below
                out[key + (len(self._planes[axis]),)] = rest
            pieces = out
        self._tcells = {}
        for key, piece in pieces.items():
            if not piece.is_empty() and piece.volume() > 0:
                self._tcells[key] = piece
        self._boxes = {}

    def _box(self, k):
        box = self._boxes.get(k)
        if box is None:
            lo = [float(self._edges[a][k[a]]) for a in range(3)]
            hi = [float(self._edges[a][k[a] + 1]) for a in range(3)]
            box = _m3d.Manifold.cube((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), False).translate(tuple(lo))
            self._boxes[k] = box
        return box

    def _touched(self, bb):
        rng = []
        for a in range(3):
            e = self._edges[a]
            i0 = max(0, int(np.searchsorted(e, bb[a], "right")) - 1)
            i1 = min(len(e) - 1, int(np.searchsorted(e, bb[a + 3], "left")))
            rng.append(range(i0, i1))
        return [(i, j, k) for i in rng[0] for j in rng[1] for k in rng[2]]

    # ------------------------------------------------------------ helpers
    def _check(self):
        if not self.ok:
            raise JudgeUnavailable(self.reason or "exact judge unavailable")

    def _remember(self, cache: OrderedDict, key, value):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self.cache_size:
            cache.popitem(last=False)

    def _step(self, state, a):
        """Apply one effective action to a cell state ``(cells, V, I, extent)``; ``cells`` maps a
        cell to ``(piece, volume, volume inside the target)``."""
        cells, V, I, extent = state
        add = a.op == "extrude" and a.params["mode"] == "add"
        if a.op not in ("extrude", "hole"):
            raise ValueError(f"unknown op {a.op!r}")
        if not add and extent is None:  # nothing to cut yet
            return state
        part = action_to_manifold(a, None, self.segments, extent=extent)
        if part is None:  # no volume: nothing changes (as in program_to_manifold)
            return state
        bb = np.asarray(part.bounding_box(), dtype=np.float64)
        cells = dict(cells)
        for k in self._touched(bb):
            old = cells.get(k)
            if add:
                piece = part ^ self._box(k)
                if piece.is_empty():
                    continue
                new = piece if old is None else old[0] + piece
            else:
                if old is None:
                    continue
                ob = np.asarray(old[0].bounding_box(), dtype=np.float64)
                if np.any(ob[:3] > bb[3:]) or np.any(bb[:3] > ob[3:]):
                    continue
                new = old[0] - part
            self.stats["cell_booleans"] += 1
            vr = float(new.volume()) if not new.is_empty() else 0.0
            tk = self._tcells.get(k)
            vrt = float((new ^ tk).volume()) if (tk is not None and vr > 0) else 0.0
            ovr, ovrt = (0.0, 0.0) if old is None else (old[1], old[2])
            V += vr - ovr
            I += vrt - ovrt
            if vr > 0:
                cells[k] = (new, vr, vrt)
            else:
                cells.pop(k, None)
        return cells, V, I, (_grow_extent(extent, a) if add else extent)

    def _state(self, eff, keys):
        state, start = ({}, 0.0, 0.0, None), 0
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
            self._remember(self._states, keys[j], state)
        return state

    def solid(self, program):
        """The program's solid (a ``manifold3d.Manifold``), built on the longest cached prefix."""
        self._check()
        eff, keys = _effective_keys(program)
        state, start = (_m3d.Manifold(), None), 0
        for j in range(len(keys) - 1, -1, -1):
            hit = self._solids.get(keys[j])
            if hit is not None:
                self._solids.move_to_end(keys[j])
                state, start = hit, j + 1
                break
        for j in range(start, len(eff)):
            state = _apply_action(state, eff[j], self.segments)
            state[0].num_tri()  # evaluate now: a cached prefix must not be a lazy boolean tree
            self._remember(self._solids, keys[j], state)
        return state[0]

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
            return dict(hit)
        _, vr, vi, _ = self._state(eff, keys)
        vr, vi = max(0.0, vr), max(0.0, vi)
        vt = self.target_volume
        out = {"inter": vi, "union": vr + vt - vi, "result": vr, "target": vt}
        self._remember(self._volumes, full, out)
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
