"""Faces onto mesh planes after the loop (M4 package W, contract K23).

``land_faces(program, mesh, *, hints=None, min_feature, deadline=None, max_judgements=None)``
returns ``(program, log)``. Every axis-normal face of the program that lies within
``min_feature`` of a plane of the mesh with the same outward normal is moved onto that plane,
under the exact guard: a move is kept only when the exact volume IoU of the whole program
against the mesh rises. What moves together:

- **one plane, all faces**: faces of the program that lie on one plane (the same axis and
  offset, any operation) are one group and move together, so a top face made of three
  extrudes stays one face;
- **a wall, both faces**: the two opposite faces of one operation on one axis (the two sides of
  a rect, the two ends of an extrude) that are at most ``WALL_FACTOR * min_feature`` apart and
  both have a mesh plane within reach are tried as one move first. A wall placed a fraction of a
  millimetre off is moved whole, so it keeps its thickness. Then each group on its own.

A face is a value of an action: ``z0`` and ``z1`` of an extrude or a blind hole, the two sides of
an unrotated rect on each in-plane axis (``cx +- w/2``, ``cy +- h/2``), and the axis-parallel
edges of a polygon (both end points move). Its outward normal follows from the mode: an add's
``z1`` face looks along ``+axis``, a cut's ``z1`` face (the floor of a pocket seen from below) along
``-axis``. Circles, rotated rects, slanted polygon edges and fillets do not move.

Mesh planes are the groups of mesh triangles whose normal lies within the plane tolerance of an
axis, split by orientation and by offset (gap tolerance ``1e-3`` of the diagonal, wider on a noisy
mesh: ``hints["noise"]``), at their area-weighted offset; groups below ``1e-4`` of the surface
area are not planes. The landed value is the plane's offset rounded to ``round_to`` (0.01 mm, the
grid the snap pins hint values to); a face closer than ``min_move`` (0.006 mm) to its plane is
already on it.

**Exact guard.** The IoU of a candidate program is computed from the current one by booleans
inside the box where the two can differ (the boxes of the changed actions before and after the
move): ``V' = V - |S & B| + |S' & B|``, ``I' = I - |S & T & B| + |S' & T & B|``. Each candidate is one
judgement. Candidates are tried largest first (face area times distance), passes repeat while a
pass moved something. ``iou_after`` in the log is computed on the whole solids again, and the
input program is returned when it is not at least ``iou_before``.

**Work limit.** ``max_judgements`` (default ``JUDGE_BASE + JUDGE_PER_OP * len(program)``) bounds the
judgements; the search stops on that count, never on time. ``deadline`` (absolute
``time.perf_counter()``) is only an outer stop, checked before each judgement. ``log["stopped"]``
is ``"work"``, ``"clock"`` or None.

``log``: ``moved`` (one entry per accepted move: the faces with their action index, name, old and
new value, ``pair`` for a wall), ``judgements``, ``iou_before``, ``iou_after``, ``candidates``,
``stopped``, ``planes`` (mesh planes found). Switches: ``pairs=False`` (no wall moves),
``groups=False`` (each face on its own instead of all faces of one plane), ``round_to=None``.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..core.dsl import Action

__all__ = ["land_faces", "mesh_planes", "program_faces", "JUDGE_BASE", "JUDGE_PER_OP", "WALL_FACTOR"]

JUDGE_BASE = 16
JUDGE_PER_OP = 4
WALL_FACTOR = 2.5
MIN_MOVE = 0.006
ROUND_TO = 0.01
GAIN_EPS = 1e-9
LOOP_TOL = 0.1  # simplification tolerance of a refined outline, fraction of min_feature
LOOP_GAIN = 1e-4  # an outline with more points must raise the exact IoU by this much
LOOP_REACH = 2.0  # an outline and a section loop correspond within this many min_feature


# ---------------------------------------------------------------- mesh planes

def mesh_planes(mesh, hints=None) -> dict:
    """``{axis: [(offset, orientation, area), ...]}``: the axis-normal planes of a triangle mesh,
    one entry per orientation (+1 or -1) and offset group, sorted by offset."""
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    out = {0: [], 1: [], 2: []}
    if not len(F):
        return out
    T = V[F]
    cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a2 = np.linalg.norm(cr, axis=1)
    ok = a2 > 0
    N = cr / np.where(ok, a2, 1.0)[:, None]
    area = 0.5 * a2
    total = float(area.sum()) or 1.0
    C = T.mean(axis=1)
    lo, hi = V.min(axis=0), V.max(axis=0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    noise = ((hints or {}).get("noise") or {}) if isinstance(hints, dict) else {}
    deg = max(1.0, min(12.0, 2.5 * float(noise.get("normal_deg", 0.0) or 0.0)))
    tol = max(1e-3 * diag, 3.0 * float(noise.get("offset_mm", 0.0) or 0.0))
    cos_p = math.cos(math.radians(deg))
    for ax in range(3):
        for sgn in (1, -1):
            m = np.flatnonzero(ok & (N[:, ax] * sgn >= cos_p))
            if not len(m):
                continue
            off = C[m, ax]
            order = np.argsort(off, kind="stable")
            off, w = off[order], area[m][order]
            cut = np.flatnonzero(np.diff(off) > tol) + 1
            for s, e in zip(np.r_[0, cut], np.r_[cut, len(off)]):
                ga = float(w[s:e].sum())
                if ga < 1e-4 * total:
                    continue
                out[ax].append((float(np.dot(w[s:e], off[s:e]) / ga), sgn, ga))
        out[ax].sort(key=lambda p: (p[0], p[1]))
    return out


# ---------------------------------------------------------------- program faces

def _plane_axes(plane: str):
    from .ops import PLANE_AXES

    return PLANE_AXES[plane]


def program_faces(program) -> list[dict]:
    """The movable axis-normal faces of a program: ``{"i", "name", "axis", "value", "normal",
    "area", "partner"}``. ``name`` says which numbers move (``z0``, ``z1``, ``u0``, ``u1``,
    ``v0``, ``v1`` of a rect, ``e<k>`` for edge ``k`` of a polygon); ``normal`` is the outward
    normal along the axis (+1 or -1); ``area`` is the face's area in mm^2 (an estimate for
    polygons: the edge length times the extrusion length); ``partner`` names the opposite face of
    the same action on the same axis (rect sides, extrude ends), or None."""
    out = []
    for i, a in enumerate(program):
        if a.op not in ("extrude", "hole"):
            continue
        p = a.params
        ua, va, na = _plane_axes(p["plane"])
        add = a.op == "extrude" and p.get("mode") == "add"
        s = 1 if add else -1
        if a.op == "hole":
            if p.get("z0") is None or p.get("z1") is None:
                continue
            z0, z1 = float(p["z0"]), float(p["z1"])
            ar = math.pi * float(p["r"]) ** 2
            out.append({"i": i, "name": "z0", "axis": na, "value": z0, "normal": -s, "area": ar, "partner": "z1"})
            out.append({"i": i, "name": "z1", "axis": na, "value": z1, "normal": s, "area": ar, "partner": "z0"})
            continue
        prof = p["profile"]
        z0, z1 = float(p["z0"]), float(p["z1"])
        depth = abs(z1 - z0)
        ar = _profile_area(prof)
        out.append({"i": i, "name": "z0", "axis": na, "value": z0, "normal": -s, "area": ar, "partner": "z1"})
        out.append({"i": i, "name": "z1", "axis": na, "value": z1, "normal": s, "area": ar, "partner": "z0"})
        t = prof["type"]
        if t == "rect" and not float(prof.get("rot", 0.0) or 0.0):
            cx, cy = float(prof["cx"]), float(prof["cy"])
            hw, hh = float(prof["w"]) / 2, float(prof["h"]) / 2
            for nm, ax, val, nrm, side in (("u0", ua, cx - hw, -s, 2 * hh), ("u1", ua, cx + hw, s, 2 * hh),
                                           ("v0", va, cy - hh, -s, 2 * hw), ("v1", va, cy + hh, s, 2 * hw)):
                partner = {"u0": "u1", "u1": "u0", "v0": "v1", "v1": "v0"}[nm]
                out.append({"i": i, "name": nm, "axis": ax, "value": val, "normal": nrm, "area": side * depth,
                            "partner": partner})
        elif t == "polygon":
            pts = [(float(x), float(y)) for x, y in prof["points"]]
            n = len(pts)
            sa = sum(pts[k][0] * pts[(k + 1) % n][1] - pts[(k + 1) % n][0] * pts[k][1] for k in range(n))
            ccw = 1 if sa > 0 else -1
            for k in range(n):
                (u0, v0), (u1, v1) = pts[k], pts[(k + 1) % n]
                if u0 == u1 and v0 != v1:
                    # outward normal of a ccw edge (du, dv) is (dv, -du): along +u when dv > 0
                    nrm = (1 if v1 > v0 else -1) * ccw * s
                    out.append({"i": i, "name": f"e{k}", "axis": ua, "value": u0, "normal": nrm,
                                "area": abs(v1 - v0) * depth, "partner": None})
                elif v0 == v1 and u0 != u1:
                    nrm = (-1 if u1 > u0 else 1) * ccw * s
                    out.append({"i": i, "name": f"e{k}", "axis": va, "value": v0, "normal": nrm,
                                "area": abs(u1 - u0) * depth, "partner": None})
    return out


def _profile_area(prof: dict) -> float:
    """Area of a profile in mm^2 (corner radii ignored: an estimate for ordering moves)."""
    t = prof.get("type")
    if t == "rect":
        return float(prof["w"]) * float(prof["h"])
    if t == "circle":
        return math.pi * float(prof["r"]) ** 2
    if t == "polygon":
        from .profiles import polygon_area

        return abs(float(polygon_area(prof["points"])))
    return 0.0


def _r4(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r4(v) for v in x]
    return x


def _set_face(a: Action, name: str, value: float) -> Action:
    """``a`` with face ``name`` (see :func:`program_faces`) at ``value``."""
    p = dict(a.params)
    if name in ("z0", "z1"):
        p[name] = value
        return Action(a.op, _r4(p))
    prof = dict(p["profile"])
    if name[0] in "uv":
        cx, cy = float(prof["cx"]), float(prof["cy"])
        hw, hh = float(prof["w"]) / 2, float(prof["h"]) / 2
        lo, hi = (cx - hw, cx + hw) if name[0] == "u" else (cy - hh, cy + hh)
        if name[1] == "0":
            lo = value
        else:
            hi = value
        if name[0] == "u":
            prof["cx"], prof["w"] = (lo + hi) / 2, hi - lo
        else:
            prof["cy"], prof["h"] = (lo + hi) / 2, hi - lo
    else:
        k = int(name[1:])
        pts = [list(map(float, q)) for q in prof["points"]]
        n = len(pts)
        j = (k + 1) % n
        c = 0 if pts[k][0] == pts[j][0] else 1
        pts[k][c] = value
        pts[j][c] = value
        prof["points"] = pts
    p["profile"] = prof
    return Action(a.op, _r4(p))


def _box(a: Action):
    """World box (lo, hi) of an extrude or blind hole."""
    from .profiles import profile_bounds

    p = a.params
    ua, va, na = _plane_axes(p["plane"])
    if a.op == "hole":
        r = float(p["r"])
        umin, vmin, umax, vmax = float(p["cx"]) - r, float(p["cy"]) - r, float(p["cx"]) + r, float(p["cy"]) + r
    else:
        umin, vmin, umax, vmax = profile_bounds(p["profile"])
    lo, hi = np.zeros(3), np.zeros(3)
    lo[ua], hi[ua], lo[va], hi[va] = umin, umax, vmin, vmax
    z = sorted((float(p["z0"]), float(p["z1"])))
    lo[na], hi[na] = z
    return lo, hi


# ---------------------------------------------------------------- exact guard

class _Exact:
    """Exact IoU of programs against one target, a candidate judged inside the box where it
    differs from the current program."""

    def __init__(self, mesh):
        from .mesh_kernel import mesh_to_manifold

        self.T = mesh_to_manifold(mesh)
        self.ok = self.T is not None and not self.T.is_empty()
        self.VT = float(self.T.volume()) if self.ok else 0.0
        self.judgements = 0
        self._crop_t: dict = {}

    def solid(self, program):
        from .mesh_kernel import program_to_manifold

        return program_to_manifold(program)

    def iou_of(self, S) -> tuple[float, float, float]:
        V = float(S.volume())
        Iv = float((S ^ self.T).volume()) if V > 0 else 0.0
        U = V + self.VT - Iv
        return (Iv / U if U > 0 else 1.0), V, Iv

    def _cube(self, lo, hi):
        import manifold3d as m3

        return m3.Manifold.cube(tuple(float(x) for x in hi - lo)).translate(tuple(float(x) for x in lo))

    def judge(self, S, V, Iv, program2, lo, hi) -> tuple[float, float, float, object]:
        """(IoU, V, I, solid) of ``program2``, which differs from the program of ``S`` only in the
        box ``lo..hi``."""
        self.judgements += 1
        S2 = self.solid(program2)
        B = self._cube(lo, hi)
        key = tuple(np.round(np.concatenate([lo, hi]), 9))
        TB = self._crop_t.get(key)
        if TB is None:
            TB = self.T ^ B
            if len(self._crop_t) > 64:
                self._crop_t.clear()
            self._crop_t[key] = TB
        SB, S2B = S ^ B, S2 ^ B
        V2 = V - float(SB.volume()) + float(S2B.volume())
        I2 = Iv - float((SB ^ TB).volume()) + float((S2B ^ TB).volume())
        U = V2 + self.VT - I2
        return (I2 / U if U > 0 else 1.0), V2, I2, S2


# ---------------------------------------------------------------- landing

def _as_actions(program) -> list:
    return [a if isinstance(a, Action) else Action.from_dict(a) for a in program]


def _valid(a: Action) -> bool:
    from .ops import REGISTRY

    try:
        REGISTRY.validate(a)
        return True
    except ValueError:
        return False


def _target(planes, axis, value, normals, reach, min_move):
    """The nearest mesh plane of ``axis`` within ``reach`` of ``value`` whose orientation is one
    of ``normals``: its offset, or None (also when the face is already on it)."""
    best = None
    for off, sgn, _ in planes.get(axis, ()):
        if sgn not in normals:
            continue
        d = abs(off - value)
        if d <= reach and (best is None or d < best[0] or (d == best[0] and off < best[1])):
            best = (d, off)
    if best is None or best[0] < min_move:
        return None
    return best[1]


def _seg_dist(X: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distance of each point of ``X`` (m, 2) to the nearest of the segments ``A[k] -> B[k]``."""
    best = np.full(len(X), np.inf)
    D = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", D, D), 1e-300)
    for s in range(0, len(X), 2048):
        x = X[s:s + 2048]
        t = np.clip(((x[:, None, :] - A[None]) * D[None]).sum(-1) / L2[None], 0.0, 1.0)
        q = A[None] + t[..., None] * D[None]
        best[s:s + 2048] = np.sqrt(((x[:, None, :] - q) ** 2).sum(-1).min(axis=1))
    return best


def _hausdorff(P: np.ndarray, Q: np.ndarray) -> float:
    """Symmetric Hausdorff distance between two closed polylines (vertex to edge, both ways)."""
    d1 = _seg_dist(P, Q, np.roll(Q, -1, axis=0)).max()
    d2 = _seg_dist(Q, P, np.roll(P, -1, axis=0)).max()
    return float(max(d1, d2))


def _corners(L: np.ndarray, deg: float = 0.5) -> np.ndarray:
    """Vertices of a closed polyline where the direction turns by more than ``deg``."""
    d = np.roll(L, -1, axis=0) - L
    n = np.linalg.norm(d, axis=1)
    keep = n > 1e-9
    L, d = L[keep], d[keep] / n[keep][:, None]
    prev = np.roll(d, 1, axis=0)
    cross = prev[:, 0] * d[:, 1] - prev[:, 1] * d[:, 0]
    dot = np.einsum("ij,ij->i", prev, d)
    return L[np.abs(np.degrees(np.arctan2(cross, dot))) > deg]


def _loop_candidates(prog, mesh, mf: float, tol_frac: float) -> list:
    """Polygon extrudes whose outline is a loop of the mesh's section through the middle of the
    extrusion (within ``mf`` both ways, around material for an add and around a hole for a cut),
    each with that loop simplified at ``tol_frac * mf``: ``[(estimate, index, action)]``."""
    from .fitting import simplify_loop
    from .mesh_hints import section_loops

    lo_b = np.asarray(mesh.vertices, dtype=np.float64).min(axis=0)
    hi_b = np.asarray(mesh.vertices, dtype=np.float64).max(axis=0)
    cache: dict = {}
    out = []
    reach = LOOP_REACH * mf
    for i, a in enumerate(prog):
        if a.op != "extrude" or a.params["profile"]["type"] not in ("polygon", "circle"):
            continue
        p = a.params
        circle = p["profile"]["type"] == "circle"
        ua, va, na = _plane_axes(p["plane"])
        z0, z1 = sorted((float(p["z0"]), float(p["z1"])))
        lo, hi = max(z0, float(lo_b[na])), min(z1, float(hi_b[na]))
        if hi - lo <= 2.0 * MIN_MOVE:
            continue
        zm = round(0.5 * (lo + hi), 6)
        key = (na, zm)
        if key not in cache:
            loops = []
            for L in section_loops(mesh, na, zm):
                x, y = L[:, 0], L[:, 1]
                ar = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
                if ar != 0:
                    loops.append((L, 1 if ar > 0 else -1, L.min(axis=0), L.max(axis=0)))
            cache[key] = loops
        if circle:
            c = p["profile"]
            ang = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
            P = np.stack([float(c["cx"]) + float(c["r"]) * np.cos(ang), float(c["cy"]) + float(c["r"]) * np.sin(ang)], 1)
        else:
            P = np.asarray(p["profile"]["points"], dtype=np.float64)
        pmin, pmax = P.min(axis=0), P.max(axis=0)
        want = 1 if p["mode"] == "add" else -1
        best = None
        for L, sgn, lmin, lmax in cache[key]:
            if sgn != want or np.any(np.abs(lmin - pmin) > reach) or np.any(np.abs(lmax - pmax) > reach):
                continue
            h = _hausdorff(P, L)
            if h <= reach and (best is None or h < best[0]):
                best = (h, L)
        if best is None:
            continue
        if circle:
            # a circle becomes a polygon only where the mesh's outline is a polygon itself (a
            # coarsely faceted cylinder): every corner of the loop is kept
            pts = simplify_loop(best[1], 1e-3, max_points=64)
            if pts is None or len(pts) > 64 or len(_corners(best[1])) > len(pts):
                continue
            prof = {"type": "polygon", "points": pts}
        else:
            pts = simplify_loop(best[1], max(1e-3, tol_frac * mf), max_points=64)
            if pts is None or len(pts) < 3:
                continue
            prof = dict(p["profile"], points=pts)
        b = Action(a.op, _r4(dict(p, profile=prof)))
        if b.params == a.params or not _valid(b):
            continue
        out.append((best[0] * (hi - lo) * float(np.max(pmax - pmin)), i, b))
    out.sort(key=lambda c: (-round(c[0], 9), c[1]))
    return out


def land_faces(program, mesh, *, hints=None, min_feature, deadline=None, max_judgements=None,
               pairs: bool = True, groups: bool = True, round_to: float | None = ROUND_TO,
               min_move: float = MIN_MOVE, loops: bool = True, loop_tol: float = LOOP_TOL,
               loop_gain: float = LOOP_GAIN):
    """Move program faces onto mesh planes under the exact guard (module docstring)."""
    prog = [a for a in _as_actions(program or [])]
    log = {"moved": [], "judgements": 0, "iou_before": None, "iou_after": None, "candidates": 0,
           "stopped": None, "planes": 0}
    if not prog or mesh is None or min_feature is None or float(min_feature) <= 0:
        return list(program or []), log
    mf = float(min_feature)
    limit = JUDGE_BASE + JUDGE_PER_OP * len(prog) if max_judgements is None else max(0, int(max_judgements))
    log["max_judgements"] = limit
    try:
        from .mesh_kernel import HAVE_MANIFOLD
    except ImportError:
        return list(program), log
    if not HAVE_MANIFOLD:
        return list(program), log
    planes = mesh_planes(mesh, hints)
    log["planes"] = sum(len(v) for v in planes.values())
    X = _Exact(mesh)
    if not X.ok:
        return list(program), log
    S = X.solid(prog)
    iou0, V, Iv = X.iou_of(S)
    log["iou_before"] = round(iou0, 9)
    iou = iou0

    def rounded(x):
        if round_to:
            return round(round(x / round_to) * round_to, 6)
        return x

    def candidates():
        faces = program_faces(prog)
        by_plane: dict = {}
        for f in faces:
            key = (f["axis"], round(f["value"], 6)) if groups else (f["axis"], round(f["value"], 6), f["i"], f["name"])
            by_plane.setdefault(key, []).append(f)
        moves = []  # (estimate, sort key, [(face, new value)], pair flag)
        target_of = {}
        for key, fs in by_plane.items():
            ax, val = key[0], key[1]
            normals = {f["normal"] for f in fs}
            off = _target(planes, ax, val, normals, mf, min_move)
            if off is None:
                continue
            new = rounded(off)
            if abs(new - val) < 1e-9:
                continue
            # only the faces whose orientation matches the plane's move
            sg = {s for o, s, _ in planes[ax] if abs(o - off) < 1e-12}
            mv = [f for f in fs if f["normal"] in sg]
            target_of[key] = (new, mv)
            est = sum(f["area"] for f in mv) * abs(new - val)
            moves.append((est, (0, ax, val), [(f, new) for f in mv], False))
        if pairs:
            seen = set()
            for f in faces:
                if f["partner"] is None or (f["i"], f["name"]) in seen:
                    continue
                g = next((h for h in faces if h["i"] == f["i"] and h["name"] == f["partner"]), None)
                if g is None:
                    continue
                seen.update({(f["i"], f["name"]), (g["i"], g["name"])})
                if abs(g["value"] - f["value"]) > WALL_FACTOR * mf:
                    continue
                kf = (f["axis"], round(f["value"], 6)) if groups else (f["axis"], round(f["value"], 6), f["i"], f["name"])
                kg = (g["axis"], round(g["value"], 6)) if groups else (g["axis"], round(g["value"], 6), g["i"], g["name"])
                if kf not in target_of or kg not in target_of or kf == kg:
                    continue
                (nf, mf_), (ng, mg) = target_of[kf], target_of[kg]
                if not any(h is f for h in mf_) or not any(h is g for h in mg):
                    continue
                est = sum(h["area"] * abs(nf - h["value"]) for h in mf_) + sum(h["area"] * abs(ng - h["value"]) for h in mg)
                moves.append((est, (-1, f["axis"], f["i"], f["name"]), [(h, nf) for h in mf_] + [(h, ng) for h in mg],
                              True))
        moves.sort(key=lambda m: (not m[3], -round(m[0], 9), m[1]))
        return moves

    stopped = None
    noise = ((hints or {}).get("noise") or {}) if isinstance(hints, dict) else {}
    if loops and float(noise.get("normal_deg", 0.0) or 0.0) <= 0.3:
        # polygon outlines from the mesh's own section, finer than the loop's first reading
        for est, i, b in _loop_candidates(prog, mesh, mf, loop_tol):
            log["candidates"] += 1
            if X.judgements >= limit:
                stopped = "work"
                break
            if deadline is not None and time.perf_counter() > deadline:
                stopped = "clock"
                break
            a = prog[i]
            new = list(prog)
            new[i] = b
            (alo, ahi), (blo, bhi) = _box(a), _box(b)
            lo, hi = np.minimum(alo, blo), np.maximum(ahi, bhi)
            pad = 1e-3 * max(1.0, float(np.max(hi - lo)))
            iou2, V2, I2, S2 = X.judge(S, V, Iv, new, lo - pad, hi + pad)
            if iou2 > iou + loop_gain:
                log["moved"].append({"loop": {"i": i, "from": a.params["profile"]["type"],
                                              "points_from": len(a.params["profile"].get("points") or ()),
                                              "points_to": len(b.params["profile"]["points"])},
                                     "pair": False, "iou": round(iou2, 9)})
                prog, S, V, Iv, iou = new, S2, V2, I2, iou2
    for _ in range(0 if stopped else 8):  # passes
        moved_any = False
        cands = candidates()
        log["candidates"] += len(cands)
        for est, _, change, pair in cands:
            if X.judgements >= limit:
                stopped = "work"
                break
            if deadline is not None and time.perf_counter() > deadline:
                stopped = "clock"
                break
            new = list(prog)
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            ok = True
            for f, val in change:
                a = new[f["i"]]
                if abs(_face_value(a, f["name"]) - f["value"]) > 1e-9:
                    ok = False  # an earlier move of this pass changed the face
                    break
                b = _set_face(a, f["name"], val)
                if not _valid(b):
                    ok = False
                    break
                for x in (a, b):
                    blo, bhi = _box(x)
                    lo, hi = np.minimum(lo, blo), np.maximum(hi, bhi)
                new[f["i"]] = b
            if not ok:
                continue
            pad = 1e-3 * max(1.0, float(np.max(hi - lo)))
            iou2, V2, I2, S2 = X.judge(S, V, Iv, new, lo - pad, hi + pad)
            if iou2 > iou + GAIN_EPS:
                log["moved"].append({"faces": [{"i": f["i"], "name": f["name"], "axis": int(f["axis"]),
                                                "from": round(f["value"], 6), "to": round(val, 6)}
                                               for f, val in change],
                                     "pair": bool(pair), "iou": round(iou2, 9)})
                prog, S, V, Iv, iou = new, S2, V2, I2, iou2
                moved_any = True
        if stopped or not moved_any:
            break
    log["judgements"] = X.judgements
    log["stopped"] = stopped
    if not log["moved"]:
        log["iou_after"] = log["iou_before"]
        return list(program), log
    iou1, _, _ = X.iou_of(X.solid(prog))
    log["iou_after"] = round(iou1, 9)
    if iou1 < iou0:
        log["reverted"] = True
        log["iou_after"] = log["iou_before"]
        return list(program), log
    return prog, log


def _face_value(a: Action, name: str) -> float:
    p = a.params
    if name in ("z0", "z1"):
        return float(p[name])
    prof = p["profile"]
    if name[0] in "uv":
        c = float(prof["cx"] if name[0] == "u" else prof["cy"])
        h = float(prof["w"] if name[0] == "u" else prof["h"]) / 2
        return c - h if name[1] == "0" else c + h
    k = int(name[1:])
    pts = prof["points"]
    j = (k + 1) % len(pts)
    c = 0 if float(pts[k][0]) == float(pts[j][0]) else 1
    return float(pts[k][c])
