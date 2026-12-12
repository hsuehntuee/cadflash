"""MeshToCadEnv: the Track A environment (target voxel grid -> program of CAD ops).

``MeshToCadEnv.from_mesh`` is the mesh front end: robust loading and repair, pose alignment
(decision 0009), voxelisation, and mesh hints (decision 0008), each stage timed separately.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.dsl import Action
from ..core.env import Metrics, StepResult
from ..core.events import voxels_pair_payload, voxels_payload
from .executor import VoxelExecutor
from .metrics import iou as iou_fn
from .ops import PLANE_AXES, REGISTRY
from .stl_io import Mesh

__all__ = ["Observation", "MeshToCadEnv", "PreparedMesh", "snap_program", "load_mesh", "hint_pins", "preferred_pins",
           "prepare_mesh", "split_bodies", "exact_iou", "residual_regions", "default_min_feature",
           "TARGET_MESH_MAX_FACES", "PIN_TOL_MM", "FRAME_CONVENTION", "SUCCESS_IOU"]

TARGET_MESH_MAX_FACES = 50_000  # decision 0011: larger inputs get no target_mesh payload
PIN_TOL_MM = 0.02  # a value this close to a mesh hint is pinned to it by snap_program
FRAME_CONVENTION = "p_aligned = rotation @ p_input"
SUCCESS_IOU = 0.97  # exact IoU at or above which a run is ``converged`` (decision 0024, contract K14)
# finish stages under a deadline (decision 0039): what must stay for the stages after the clean-up
# (parameter table, export, read-back, cleanliness report), what the clean-up needs, and the
# longest the cosmetic snap may take in any case
FINISH_RESERVE_S = 0.6
CLEANUP_RESERVE_S = 0.6
# the snap is bounded by work, not by time (M4, contract K21): at most this many candidate values
# scored on voxels, and at most this many scored exactly when the snap is redone under the exact guard
SNAP_MAX_TRIES = 64  # (at most 33 were needed on the 23 dev files of real_v0 in M4)
SNAP_MAX_EXACT = 4  # (each costs one exact solid of the program; M3 bounded the snap by 0.25 s instead)
# exact judgements face landing (contract K23) may make, when it takes the limit: this base plus
# this per operation, at most the maximum, and at most FACE_LAND_TRIANGLE_JUDGEMENTS divided by the
# target's triangles (one judgement is a boolean against the target: about 0.6 s on a noisy part of
# 19k triangles in M4 [measured under load]). A count: the stage's own default may be larger
FACE_LAND_JUDGE_BASE, FACE_LAND_JUDGE_PER_OP, FACE_LAND_MAX_JUDGEMENTS = 16, 2, 48
FACE_LAND_TRIANGLE_JUDGEMENTS = 40_000
# prefix grids the voxel executor keeps: bounded in bytes, so a 160^3 run does not hold 400 MB
EXECUTOR_CACHE_BYTES = 120e6
EXECUTOR_CACHE_MIN, EXECUTOR_CACHE_MAX = 24, 96


def face_land_allowance(n_ops: int, triangles: int) -> int:
    """Exact judgements face landing may make (contract K23): ``FACE_LAND_JUDGE_BASE`` plus
    ``FACE_LAND_JUDGE_PER_OP`` per operation, at most ``FACE_LAND_MAX_JUDGEMENTS`` and at most
    ``FACE_LAND_TRIANGLE_JUDGEMENTS / triangles`` (at least 1). Counts only: the same on every machine."""
    n = min(FACE_LAND_MAX_JUDGEMENTS, FACE_LAND_JUDGE_BASE + FACE_LAND_JUDGE_PER_OP * max(0, int(n_ops)))
    return int(max(1, min(n, FACE_LAND_TRIANGLE_JUDGEMENTS // max(1, int(triangles)))))


def _accepts(fn, name: str) -> bool:
    """True when ``fn`` takes keyword ``name`` (or ``**kwargs``)."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


@dataclass
class Observation:
    target: np.ndarray
    current: np.ndarray
    missing: np.ndarray
    extra: np.ndarray
    program: list
    step: int
    banned: set
    origin: np.ndarray
    pitch: float
    executor: VoxelExecutor | None = None
    iou: float = 0.0
    extra_info: dict = field(default_factory=dict)
    union_voxels: int | None = None  # target | current, for this observation only


def _round_params(params, q, rot_q: float = 0.5, pins: dict | None = None, path: tuple = ()):
    """Round numbers to the grid ``q`` (mm; ``None`` keeps them) except pinned ones, which take the
    pinned value. ``pins`` maps parameter paths such as ``("z1",)``, ``("profile", "cx")`` or
    ``("profile", "points", 2, 0)`` to values."""
    pins = pins or {}

    def num(v, key):
        if key in pins:
            return pins[key]
        if q is None:
            return v
        return round(round(float(v) / q) * q, 4)

    out = {}
    for k, v in params.items():
        key = path + (k,)
        if k in ("plane", "mode", "type", "step"):
            out[k] = v
        elif k == "profile" and isinstance(v, (list, tuple)):  # a revolve profile [[r, h], ...] (M4, contract K22)
            out[k] = [[num(c, key + (i, j)) for j, c in enumerate(pt)] for i, pt in enumerate(v)]  # revolve
        elif k == "profile":
            out[k] = _round_params(v, q, rot_q, pins, key)
        elif k == "points":
            out[k] = [[num(c, key + (i, j)) for j, c in enumerate(pt)] for i, pt in enumerate(v)]
        elif k == "rot":
            out[k] = v if q is None else round(round(float(v) / rot_q) * rot_q, 4)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = num(v, key)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _hint_list(d, axis) -> list:
    if not isinstance(d, dict):
        return []
    v = d.get(axis, d.get(str(axis)))
    return [float(x) for x in v] if v else []


def _r2(x: float) -> float:
    """Round to 0.01 mm, halves away from zero as written in decimal (3.175 -> 3.18)."""
    return round(x + math.copysign(1e-9, x), 2) + 0.0  # + 0.0 turns -0.0 into 0.0


def _nearest(value: float, cands, tol: float):
    best, bd = None, tol
    for c in cands:
        d = abs(float(value) - c)
        if d <= bd:
            best, bd = c, d
    return best


def hint_pins(action: Action, hints: dict | None, program=None, tol: float = PIN_TOL_MM) -> dict:
    """Parameters of ``action`` that lie within ``tol`` mm of a mesh hint (decision 0008), mapped to
    the hint value rounded to 0.01 mm. Matched: ``z0``/``z1`` against plane offsets of the plane's
    normal axis; circle and hole ``cx``/``cy``/``r`` against cylinders of that axis (``cu``/``cv``/``r``);
    rect edges ``cx -+ w/2``, ``cy -+ h/2`` (unrotated rects) and polygon coordinates against plane
    offsets of the in-plane axes; ``corner_r`` and fillet ``r`` against cylinder radii."""
    if not hints or action.op == "stop":
        return {}
    pins: dict = {}
    planes = hints.get("planes") or {}
    cyls = [c for c in (hints.get("cylinders") or []) if isinstance(c, dict)]

    def pin(key, value, cands):
        h = _nearest(value, cands, tol)
        if h is not None:
            pins[key] = _r2(h)
        return h

    def cyl_vals(axis, name):
        return [float(c[name]) for c in cyls if int(c.get("axis", -1)) == axis and name in c]

    p = action.params
    if action.op == "fillet":
        step = p.get("step")
        if program is not None and isinstance(step, int) and 0 <= step < len(program):
            ref = program[step]
            if ref.op == "extrude" and ref.params.get("plane") in PLANE_AXES:
                pin(("r",), p["r"], cyl_vals(PLANE_AXES[ref.params["plane"]][2], "r"))
        return pins
    if action.op == "revolve":  # revolve (M4): axis on hint cylinders, radii on their radii, heights on planes
        from .ops import REVOLVE_PLANE  # revolve

        na_revolve = PLANE_AXES[REVOLVE_PLANE[p["axis"]]][2]  # revolve
        pin(("cx",), p["cx"], cyl_vals(na_revolve, "cu"))  # revolve
        pin(("cy",), p["cy"], cyl_vals(na_revolve, "cv"))  # revolve
        for j_revolve, (r_revolve, h_revolve) in enumerate(p["profile"]):  # revolve
            pin(("profile", j_revolve, 0), r_revolve, cyl_vals(na_revolve, "r"))  # revolve
            pin(("profile", j_revolve, 1), h_revolve, _hint_list(planes, na_revolve))  # revolve
        return pins  # revolve
    plane = p.get("plane")
    if plane not in PLANE_AXES:
        return pins
    ua, va, na = PLANE_AXES[plane]
    for k in ("z0", "z1"):
        if isinstance(p.get(k), (int, float)) and not isinstance(p.get(k), bool):
            pin((k,), p[k], _hint_list(planes, na))
    if action.op == "hole":
        pin(("cx",), p["cx"], cyl_vals(na, "cu"))
        pin(("cy",), p["cy"], cyl_vals(na, "cv"))
        pin(("r",), p["r"], cyl_vals(na, "r"))
        return pins
    prof = p.get("profile")
    if action.op != "extrude" or not isinstance(prof, dict):
        return pins
    t = prof.get("type")
    if t == "circle":
        pin(("profile", "cx"), prof["cx"], cyl_vals(na, "cu"))
        pin(("profile", "cy"), prof["cy"], cyl_vals(na, "cv"))
        pin(("profile", "r"), prof["r"], cyl_vals(na, "r"))
    elif t == "rect":
        if abs(float(prof.get("rot", 0.0) or 0.0)) % 180.0 < 1e-9:
            for c, s_, ax in (("cx", "w", ua), ("cy", "h", va)):
                lo = _nearest(prof[c] - prof[s_] / 2.0, _hint_list(planes, ax), tol)
                hi = _nearest(prof[c] + prof[s_] / 2.0, _hint_list(planes, ax), tol)
                if lo is not None and hi is not None and hi > lo:
                    lo, hi = _r2(lo), _r2(hi)
                    pins[("profile", c)] = round((lo + hi) / 2.0, 4)
                    pins[("profile", s_)] = round(hi - lo, 4)
        if prof.get("corner_r"):
            pin(("profile", "corner_r"), prof["corner_r"], cyl_vals(na, "r"))
    elif t == "polygon":
        pu, pv = _hint_list(planes, ua), _hint_list(planes, va)
        for i, pt in enumerate(prof.get("points") or []):
            pin(("profile", "points", i, 0), pt[0], pu)
            pin(("profile", "points", i, 1), pt[1], pv)
        if prof.get("corner_r"):
            pin(("profile", "corner_r"), prof["corner_r"], cyl_vals(na, "r"))
    return pins


PREFERRED_TOL_MM = 0.5  # a value within min(0.5 mm, 5 %) of a profile's preferred value may take it
PREFERRED_TOL_FRAC = 0.05


def _near_preferred(value: float, cands) -> float | None:
    best, bd = None, None
    for c in cands or ():
        try:
            c = float(c)
        except (TypeError, ValueError):
            continue
        if not c > 0:
            continue
        d = abs(abs(float(value)) - c)
        if d <= min(PREFERRED_TOL_MM, PREFERRED_TOL_FRAC * c) and (bd is None or d < bd):
            best, bd = c, d
    return best


def preferred_pins(action: Action, preferred: dict | None, pins: dict | None = None) -> dict:
    """Parameters of ``action`` close to a preferred value of a personal profile (contract K8:
    ``{"diameter", "depth", "fillet_r", "length"}``), mapped to that value: hole and circle
    diameters, extrude depths (``z1`` moves, or ``z0`` when ``z1`` is pinned), rect sides, corner and
    fillet radii. Values in ``pins`` (mesh hints) are left alone: measured geometry wins over habit.
    The result is a candidate for :func:`snap_program`, which keeps it only within its IoU budget."""
    if not preferred or action.op == "stop":
        return {}
    pins = pins or {}
    diam, depth = preferred.get("diameter"), preferred.get("depth")
    fr, length = preferred.get("fillet_r"), preferred.get("length")
    out: dict = {}

    def put(key, val):
        if key not in pins and val is not None:
            out[key] = round(float(val), 4)

    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    p = action.params
    if action.op == "fillet":
        c = _near_preferred(p.get("r", 0.0), fr)
        put(("r",), c)
        return out
    if action.op == "hole":
        c = _near_preferred(2.0 * float(p["r"]), diam)
        put(("r",), None if c is None else c / 2.0)
    prof = p.get("profile") if action.op == "extrude" else None
    if num(p.get("z0")) and num(p.get("z1")):
        z0, z1 = pins.get(("z0",), p["z0"]), pins.get(("z1",), p["z1"])
        c = _near_preferred(z1 - z0, depth)
        if c is not None:
            sgn = 1.0 if z1 >= z0 else -1.0
            if ("z1",) not in pins:
                put(("z1",), z0 + sgn * c)
            elif ("z0",) not in pins:
                put(("z0",), z1 - sgn * c)
    if isinstance(prof, dict):
        t = prof.get("type")
        if t == "circle":
            c = _near_preferred(2.0 * float(prof["r"]), diam)
            put(("profile", "r"), None if c is None else c / 2.0)
        elif t == "rect":
            for k in ("w", "h"):
                put(("profile", k), _near_preferred(prof[k], length))
        if t in ("rect", "polygon") and prof.get("corner_r"):
            put(("profile", "corner_r"), _near_preferred(prof["corner_r"], fr))
    return out


def snap_program(program, executor: VoxelExecutor, target, budget: float = 0.002, grids=(1.0, 0.5, 0.1),
                 hints: dict | None = None, preferred: dict | None = None, score=None, deadline: float | None = None,
                 max_tries: int | None = None, stats: dict | None = None):
    """Round each action's numbers to the coarsest grid in ``grids`` (mm) such that the IoU
    against ``target`` never falls more than ``budget`` below the unsnapped program's IoU.
    Actions are snapped one at a time, in program order; an action that cannot be snapped
    within the budget keeps its exact values.

    With mesh ``hints``, a value within ``PIN_TOL_MM`` of a hint is pinned (see :func:`hint_pins`):
    it takes the hint value rounded to 0.01 mm and is never moved to the coarse grid. When no grid
    passes the budget, the pinned values alone are still applied if they pass.

    With ``preferred`` (a personal profile's preferred values, contract K8) each grid is first tried
    with the values of :func:`preferred_pins` substituted, under the same budget.

    ``score`` (a callable program -> IoU, e.g. ``ExactJudge.iou``) replaces the voxel IoU against
    ``target`` as the guard: at 128^3 a 0.3 mm move on a 1 mm wall is invisible in voxels.

    ``max_tries`` (work, deterministic): at most this many candidate values are scored; once they
    are used up the remaining actions keep their values (the snap is cosmetic). ``deadline``
    (absolute ``time.perf_counter()``, the outer limit of contract K18): no action is tried after
    it. ``stats`` (a dict) receives ``tries`` (candidates scored), ``by`` (``"work"`` or
    ``"clock"`` when a limit stopped the snap, else ``None``). A candidate equal to the action is
    taken without a score (it cannot change the IoU)."""
    window = None
    if score is None:
        window = _WindowScore(executor, target, program)
        score = window.score
    base = score(program)
    prog = list(program)
    st = stats if stats is not None else {}
    st["tries"], st["by"] = 0, None
    for i, a in enumerate(prog):
        if a.op == "stop":
            continue
        if max_tries is not None and st["tries"] >= max_tries:
            st["by"] = "work"
            break
        if deadline is not None and time.perf_counter() > deadline:  # outer limit (K18)
            st["by"] = "clock"
            break
        pins = hint_pins(a, hints, prog) if hints else {}
        pref = preferred_pins(a, preferred, pins) if preferred else {}
        tries = []
        for q in tuple(grids if a.op != "revolve" else (0.1,)) + ((None,) if (pins or pref) else ()):  # revolve: 0.1 mm
            if pref:
                tries.append((q, {**pref, **pins}))
            if q is not None or pins:
                tries.append((q, pins))
        for q, pp in tries:
            cand = Action(a.op, _round_params(a.params, q, pins=pp))
            if cand == a:  # already on this grid: nothing to judge
                break
            try:
                REGISTRY.validate(cand)
            except ValueError:
                continue
            if max_tries is not None and st["tries"] >= max_tries:
                st["by"] = "work"
                break
            trial = prog[:i] + [cand] + prog[i + 1 :]
            st["tries"] += 1
            if score(trial) >= base - budget:
                prog = trial
                if window is not None:
                    window.accept(trial)
                break
    return prog


class _WindowScore:
    """Voxel IoU of programs that differ from a current one in a few actions, computed only in the
    box where they differ (``VoxelExecutor.execute_window``): each final voxel depends on the
    actions whose region holds it, so changing an action changes nothing outside the union of its
    old and new regions. The snap tries every action on three grids; replaying the whole program
    on the whole grid for each try cost seconds on long programs at 128^3 and 160^3 (M2). Falls
    back to the full replay when a window cannot be formed."""

    def __init__(self, executor, target, program):
        from .executor import resolve_fillets

        self._resolve = resolve_fillets
        self.ex = executor
        self.target = np.asarray(target, dtype=bool)
        self.n_t = int(np.count_nonzero(self.target))
        self.accept(list(program))

    def accept(self, program) -> None:
        program = list(program)
        last, self._last = getattr(self, "_last", None), None
        if last is not None and last[0] == program:  # patch the window the score was computed in
            _, win, new, self.inter, self.vol = last
            self.grid = np.array(self.grid, copy=True)
            self.grid[win] = new
        else:
            self.grid = self.ex.execute(program)
            self.inter = int(np.count_nonzero(self.grid & self.target))
            self.vol = int(np.count_nonzero(self.grid))
        self.prog = program
        self.eff = self._resolve(program)

    def _iou(self, inter, vol) -> float:
        union = vol + self.n_t - inter
        return inter / union if union else 1.0

    def _full(self, program) -> float:
        return float(iou_fn(self.ex.execute(program), self.target))

    def score(self, program) -> float:
        program = list(program)
        if program == self.prog:
            return self._iou(self.inter, self.vol)
        if len(program) != len(self.prog) or not hasattr(self.ex, "execute_window"):
            return self._full(program)
        try:
            eff = self._resolve(program)
            lo, hi = None, None
            for x, y in zip(eff, self.eff):
                if x == y:
                    continue
                for act in (x, y):
                    if act is None or act.op not in ("extrude", "hole", "revolve"):  # revolve: region too
                        continue
                    reg = self.ex.region(act)
                    if reg is None:
                        continue
                    a = np.array([s.start for s in reg[0]])
                    b = np.array([s.stop for s in reg[0]])
                    lo = a if lo is None else np.minimum(lo, a)
                    hi = b if hi is None else np.maximum(hi, b)
            if lo is None:  # no voxel centre in any changed region: the grid is the same
                return self._iou(self.inter, self.vol)
            win = tuple(slice(int(s), int(e)) for s, e in zip(lo, hi))
            new = self.ex.execute_window(program, win)
        except Exception:
            return self._full(program)
        old, t = self.grid[win], self.target[win]
        inter = self.inter - int(np.count_nonzero(old & t)) + int(np.count_nonzero(new & t))
        vol = self.vol - int(np.count_nonzero(old)) + int(np.count_nonzero(new))
        self._last = (program, win, new, inter, vol)
        return self._iou(inter, vol)


def _merge_vertices(v: np.ndarray, f: np.ndarray, quantum: float = 1e-8):
    """Merge vertices that agree to ``quantum`` mm (as trimesh's default merge does). Groups come from
    a 1-D unique of a 64-bit mix of the quantised coordinates, verified exactly (a lexsort of the
    three coordinates is the fallback on a hash collision). Returns ``(vertices, faces)``."""
    if len(v) == 0:
        return v, f
    if float(np.abs(v).max()) / quantum > 4e18:  # would overflow int64: merge on a coarser quantum
        return _merge_vertices(v, f, quantum=float(np.abs(v).max()) / 4e18)
    q = np.round(v / quantum).astype(np.int64)
    with np.errstate(over="ignore"):
        h = (q[:, 0] * np.int64(-7046029254386353131) + q[:, 1] * np.int64(4354685564936845319)
             + q[:, 2] * np.int64(-4658895280553007687))
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    if not np.array_equal(q[first][inv], q):  # hash collision: exact grouping instead
        order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
        qs = q[order]
        new = np.empty(len(q), bool)
        new[0] = True
        new[1:] = (qs[1:] != qs[:-1]).any(axis=1)
        inv = np.empty(len(q), np.int64)
        inv[order] = np.cumsum(new) - 1
        first = order[new]
    return v[first], inv[f]


def _compact(v: np.ndarray, f: np.ndarray):
    """Drop unreferenced vertices (no sort)."""
    used = np.bincount(f.reshape(-1), minlength=len(v)) > 0
    if used.all():
        return v, f
    remap = np.cumsum(used) - 1
    return v[used], remap[f]


def _edge_stats(f: np.ndarray, nv: int) -> tuple[bool, bool]:
    """(watertight, winding consistent) from one pass over the edges: watertight when every
    undirected edge is used by exactly two faces; consistent when no directed edge repeats."""
    if len(f) == 0:
        return False, True
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]).astype(np.int64)
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]]).astype(np.int64)
    directed = np.sort(a * nv + b)
    consistent = not bool((directed[1:] == directed[:-1]).any())
    und = np.sort(np.minimum(a, b) * nv + np.maximum(a, b))
    starts = np.flatnonzero(np.concatenate([[True], und[1:] != und[:-1]]))
    counts = np.diff(np.concatenate([starts, [len(und)]]))
    return bool((counts == 2).all()), consistent


def _signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def _display_name(x) -> str:
    """File name of a path (never the folder: traces and summaries are public), or the type name."""
    if isinstance(x, (str, Path)):
        return Path(x).name
    return type(x).__name__


def load_mesh(path_or_mesh, fill: bool = True):
    """Load a mesh (STL with numpy, see :mod:`cadflash.track_a.stl_io`; other formats through trimesh,
    scenes concatenated; or a mesh object with ``vertices`` and ``faces``) and clean it: merge vertices, drop
    degenerate and duplicate faces and unused vertices, make the winding consistent and outward,
    and close holes when the mesh is not watertight (``voxelize.cap_holes``, then
    ``trimesh.repair.fill_holes`` on whatever is left). Returns ``(mesh, info)``; ``info["repair"]``
    lists what was done and ``info["load_ms"]`` (reading) / ``info["repair_ms"]`` (the rest) the times.
    The cleaning works on plain arrays and the result is a :class:`cadflash.track_a.stl_io.Mesh`;
    trimesh is imported only to fix an inconsistent winding or for its hole filling."""
    from .stl_io import load as load_file

    t0 = time.perf_counter()
    name = _display_name(path_or_mesh)
    if isinstance(path_or_mesh, (str, Path)):
        loaded = load_file(path_or_mesh)
    elif hasattr(path_or_mesh, "vertices") and hasattr(path_or_mesh, "faces"):
        loaded = path_or_mesh
    else:
        raise ValueError(f"{name}: not a mesh ({type(path_or_mesh).__name__})")
    v = np.array(loaded.vertices, dtype=np.float64)
    f = np.array(loaded.faces, dtype=np.int64).reshape(-1, 3)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    rep: dict = {"faces_in": int(len(f)), "vertices_in": int(len(v))}
    if len(v) and not np.isfinite(v).all():
        keep = np.isfinite(v).all(axis=1)[f].all(axis=1)
        f = f[keep]
        rep["nonfinite_faces_removed"] = int((~keep).sum())
    v, f = _compact(v, f)
    n_ref = len(v)
    v, f = _merge_vertices(v, f)
    rep["vertices_merged"] = int(n_ref - len(v))
    # degenerate: repeated corner or (near) zero area
    t = v[f]
    area2 = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    scale = float(np.ptp(v, axis=0).max()) if len(v) else 0.0
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]) & (area2 > 1e-12 * max(scale, 1e-9) ** 2)
    rep["degenerate_removed"] = int((~ok).sum())
    f = f[ok]
    # duplicates: same three vertices, either winding (keep the first)
    if len(f):
        fs = np.sort(f, axis=1)
        nv = len(v)
        if nv < 2_000_000:  # one int64 key per face
            _, first = np.unique((fs[:, 0] * nv + fs[:, 1]) * nv + fs[:, 2], return_index=True)
        else:
            _, first = np.unique(fs, axis=0, return_index=True)
        rep["duplicates_removed"] = int(len(f) - len(first))
        if len(first) < len(f):
            f = f[np.sort(first)]
    else:
        rep["duplicates_removed"] = 0
    if len(f) == 0:
        raise ValueError(f"{name}: the mesh has no usable faces")
    v, f = _compact(v, f)
    watertight, consistent = _edge_stats(f, len(v))
    if not consistent:
        import trimesh

        m = trimesh.Trimesh(v, f, process=False)
        trimesh.repair.fix_winding(m)
        v, f = np.asarray(m.vertices), np.asarray(m.faces)
        rep["winding_fixed"] = True
        watertight, consistent = _edge_stats(f, len(v))
    rep["watertight_in"] = watertight
    if not watertight and fill:
        from .voxelize import cap_holes

        nf = len(f)
        # our plane-aware loop triangulation first (rebuilds flat pieces exactly, any loop size);
        # trimesh's fill_holes (triangles and quads only) as a second try on what is left
        v, f, n_loops = cap_holes(v, f)
        if n_loops:
            rep["loops_capped"] = int(n_loops)
        watertight, consistent = _edge_stats(f, len(v))
        if not watertight:
            import trimesh

            m = trimesh.Trimesh(v, f, process=False)
            trimesh.repair.fill_holes(m)
            v, f = np.asarray(m.vertices), np.asarray(m.faces)
            rep["trimesh_fill_holes"] = True
            watertight, consistent = _edge_stats(f, len(v))
        rep["faces_added"] = int(len(f) - nf)
    if watertight and consistent and _signed_volume(v, f) < 0:
        f = f[:, ::-1].copy()
        rep["inverted"] = True
    rep["watertight"] = watertight
    rep["faces"] = int(len(f))
    mesh = Mesh(v, f)
    repair_ms = (time.perf_counter() - t1) * 1000.0
    return mesh, {"repair": rep, "load_ms": load_ms, "repair_ms": repair_ms}


# ---------------------------------------------------------------- input preparation (M2)

def _vertex_components(nv: int, f: np.ndarray) -> np.ndarray:
    """Component label per vertex of the graph of face edges (labels 0..n-1). Unused vertices get
    labels of their own (they are not referenced by any face)."""
    a = np.concatenate([f[:, 0], f[:, 1]])
    b = np.concatenate([f[:, 1], f[:, 2]])
    try:
        from .labels import graph_components
    except ImportError:  # pragma: no cover - labels.py is part of the tree since M2
        graph_components = None
    if graph_components is not None:
        return np.asarray(graph_components(nv, a, b)[1], dtype=np.int64)
    parent = np.arange(nv)  # min-label propagation with pointer jumping
    while True:
        m = np.minimum(parent[a], parent[b])
        new = parent.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        if np.array_equal(new, parent):
            break
        parent = new
    return np.unique(parent, return_inverse=True)[1].reshape(-1)


def split_bodies(mesh) -> list[dict]:
    """Connected bodies of a cleaned mesh, largest volume first: ``[{"vertices", "faces", "volume",
    "triangles"}]``. A closed shell with negative volume (the inside wall of a hollow part, stored
    as its own component) is a cavity and stays with the smallest body whose box contains it."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    if len(f) == 0:
        return []
    # connected components of the vertex graph (numpy union-find of labels.py; M2's min-label
    # propagation needed one pass per graph diameter step: 7.8 s on a 220k-triangle part)
    lab_v = _vertex_components(len(v), f)
    used, lab_f = np.unique(lab_v[f[:, 0]], return_inverse=True)  # labels of components with faces
    lab_f = lab_f.reshape(-1)
    n = len(used)
    remap = np.full(int(lab_v.max()) + 1, -1, dtype=np.int64)
    remap[used] = np.arange(n)
    lab_v = remap[lab_v]
    on = lab_v >= 0
    v_on, lab_on = v[on], lab_v[on]
    t = v[f]
    vol6 = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    vols = np.bincount(lab_f, weights=vol6, minlength=n) / 6.0
    comps = []
    if n == 1:
        groups = [np.arange(len(f))]
    else:
        order = np.argsort(lab_f, kind="stable")
        groups = np.split(order, np.cumsum(np.bincount(lab_f, minlength=n))[:-1])
    lo_v = np.full((n, 3), np.inf)
    hi_v = np.full((n, 3), -np.inf)
    if n == 1:
        lo_v[0], hi_v[0] = v_on.min(axis=0), v_on.max(axis=0)
    else:
        for c in range(3):
            np.minimum.at(lo_v[:, c], lab_on, v_on[:, c])
            np.maximum.at(hi_v[:, c], lab_on, v_on[:, c])
    for k in range(n):
        comps.append({"faces_idx": groups[k], "volume": float(vols[k]), "lo": lo_v[k], "hi": hi_v[k]})
    if not any(c["volume"] > 0 for c in comps):
        for c in comps:  # an inside-out file: judge by magnitude
            c["volume"] = abs(c["volume"])
    solids = [c for c in comps if c["volume"] > 0]
    for c in comps:
        if c["volume"] > 0:
            continue
        hosts = [h for h in solids if np.all(h["lo"] <= c["lo"] + 1e-9) and np.all(h["hi"] >= c["hi"] - 1e-9)]
        if hosts:
            h = min(hosts, key=lambda h: h["volume"])
            h["faces_idx"] = np.concatenate([h["faces_idx"], c["faces_idx"]])
            h["volume"] += c["volume"]
        else:
            solids.append(c)
    out = []
    for c in sorted(solids, key=lambda c: -abs(c["volume"])):
        fk = np.sort(c["faces_idx"])
        used, inv = np.unique(f[fk], return_inverse=True)
        out.append({"vertices": v[used], "faces": inv.reshape(-1, 3), "volume": float(c["volume"]),
                    "triangles": int(len(fk))})
    return out


def default_min_feature(bounds) -> float:
    """Decision 0025: ``max(0.4 mm, 0.4 % of the bounding-box diagonal)``; the cleanliness module's
    function when it exists."""
    try:
        from .cleanliness import default_min_feature as dmf
    except ImportError:
        dmf = None
    if dmf is not None:
        return float(dmf(np.asarray(bounds).tolist()))
    b = np.asarray(bounds, dtype=np.float64)
    return float(max(0.4, 0.004 * float(np.linalg.norm(b[1] - b[0]))))


@dataclass
class PreparedMesh:
    """A loaded, repaired, aligned mesh with its hints: everything of the front end that does not
    depend on the voxel resolution, so passes at several resolutions share it.

    ``mesh`` is the search target (the converted bodies); ``score_mesh`` is the whole file as
    loaded, in the same frame, when it differs from ``mesh`` (bodies left out or debris dropped,
    decision 0038), else None: the accepted IoU is always against the whole file."""
    mesh: object
    hints: dict | None
    rotation: np.ndarray
    aligned: bool
    align_info: dict
    info: dict
    timings: dict
    cache: dict = field(default_factory=dict)  # exact target solid, judge, ...
    score_mesh: object = None

    @property
    def whole_mesh(self):
        """The whole file in the aligned frame (what the result is scored against)."""
        return self.mesh if self.score_mesh is None else self.score_mesh


MAX_BODIES = 8  # decision 0038: at most this many bodies are one target; more -> the largest, ``partial``
DEBRIS_FRAC = 0.5  # a body whose largest box side is below this times min_feature is debris


def _concat_bodies(bodies) -> Mesh:
    vs, fs, off = [], [], 0
    for b in bodies:
        vs.append(b["vertices"])
        fs.append(np.asarray(b["faces"]) + off)
        off += len(b["vertices"])
    return Mesh(np.concatenate(vs), np.concatenate(fs))


def _choose_bodies(mesh, body, min_feature=None, max_bodies: int = MAX_BODIES):
    """``(converted mesh, bodies info, whole mesh or None)`` for ``body`` in ``"whole"``,
    ``"largest"`` or an index (contract K17). ``info``: ``n`` (bodies of the file), ``converted``,
    ``mode``, ``dropped_small`` (debris: largest box side under ``DEBRIS_FRAC * min_feature``, left
    out of the search target but never out of the score), volumes and triangle counts."""
    bodies = split_bodies(mesh)
    n = len(bodies)
    if body == "whole":
        if min_feature is None:
            min_feature = default_min_feature(np.asarray(mesh.bounds))
        lim = DEBRIS_FRAC * float(min_feature)
        size = [float(np.ptp(b["vertices"], axis=0).max()) for b in bodies]
        keep = [b for b, s in zip(bodies, size) if s >= lim] or bodies[:1]  # never drop everything
        dropped = n - len(keep)
        keep = keep[:max_bodies]
        info = {"n": n, "converted": len(keep), "mode": "whole", "dropped_small": dropped}
        sel = None if len(keep) == n else keep
    else:
        k = 0 if body == "largest" else int(body)
        if not 0 <= k < max(n, 1):
            raise ValueError(f"body index {k} out of range: the mesh has {n} bodies")
        info = {"n": n, "converted": min(n, 1), "mode": "largest" if body == "largest" else "index",
                "dropped_small": 0, "selected": k}
        sel = [bodies[k]] if n > 1 else None
    info["volumes_mm3"] = [round(b["volume"], 3) for b in bodies[:32]]
    info["triangles"] = [b["triangles"] for b in bodies[:32]]
    if sel is None:
        return mesh, info, None
    return (Mesh(sel[0]["vertices"], sel[0]["faces"]) if len(sel) == 1 else _concat_bodies(sel)), info, mesh


def prepare_mesh(path, align: bool = True, hints: bool = True, canonical: bool = False, scale: float = 1.0,
                 body="all", loaded=None, min_feature: float | None = None,
                 max_bodies: int = MAX_BODIES) -> PreparedMesh:
    """Front end up to (not including) voxelisation: load and repair (``load_mesh``), scale, pick
    the bodies, align (``align_mesh``), canonical pose (``canonical_pose``, with ``canonical=True``)
    and mesh hints. ``loaded`` = ``(mesh, load_info)`` reuses a loaded mesh.

    ``body`` (contract K17): ``"all"`` keeps the whole mesh without looking at its bodies (M1);
    ``"whole"`` keeps the whole file as one target, up to ``max_bodies`` bodies (the largest; debris
    far below ``min_feature`` is left out of the target) and records ``info["bodies"]``;
    ``"largest"`` the largest body; an int that body of :func:`split_bodies`. When bodies are left
    out, ``score_mesh`` keeps the whole file in the same frame."""
    mesh, linfo = loaded if loaded is not None else load_mesh(path)
    rep = linfo["repair"]
    t = time.perf_counter()
    scale = float(scale or 1.0)
    if scale != 1.0:
        mesh = Mesh(np.asarray(mesh.vertices, dtype=np.float64) * scale, np.asarray(mesh.faces))
    bodies_info, whole = None, None
    if body != "all":
        mesh, bodies_info, whole = _choose_bodies(mesh, body, min_feature, max_bodies)
    body_ms = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    if align:
        from .align import align_mesh, apply_rotation

        R, ainfo = align_mesh(mesh)
        if canonical:
            from .align import canonical_pose

            P, cinfo = canonical_pose(apply_rotation(mesh, R))
            R = P @ R
            ainfo = dict(ainfo, canonical=cinfo)
            from .align import rotation_angle_deg

            ainfo["angle_deg"] = rotation_angle_deg(R)
        mesh = apply_rotation(mesh, R)
        if whole is not None:
            whole = apply_rotation(whole, R)
    else:
        R, ainfo = np.eye(3), {"method": "none", "angle_deg": 0.0}
    align_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    mesh_hints, hints_note = None, None
    if hints:
        try:
            from .mesh_hints import extract_hints
        except ImportError:
            extract_hints = None
            hints_note = "mesh_hints module not available"
        if extract_hints is not None:
            try:
                mesh_hints = extract_hints(mesh)
            except Exception as e:  # hints are optional: never fail the run on them
                hints_note = f"extract_hints failed: {type(e).__name__}: {e}"
    hints_ms = (time.perf_counter() - t) * 1000.0
    timings = {"load_ms": linfo["load_ms"], "repair_ms": linfo["repair_ms"] + body_ms, "align_ms": align_ms,
               "hints_ms": hints_ms}
    align_rec = {"rotation": np.asarray(R).tolist(), "aligned": bool(align), "method": ainfo.get("method"),
                 "angle_deg": round(float(ainfo.get("angle_deg", 0.0)), 6)}
    for k in ("planar_area_frac", "warning"):
        if k in ainfo:
            align_rec[k] = ainfo[k]
    if "canonical" in ainfo:
        align_rec["canonical"] = {k: ainfo["canonical"][k] for k in ("order", "signs", "decided")}
    info = {
        "kind": "mesh",
        "path": None if not isinstance(path, (str, Path)) else Path(path).name,
        "triangles": int(len(mesh.faces)),
        "watertight": bool(rep["watertight"]),
        "bounds": np.asarray(mesh.bounds).tolist(),
        "repair": rep,
        "align": align_rec,
    }
    if scale != 1.0:
        info["scale"] = scale
    if bodies_info is not None:
        info["bodies"] = bodies_info
    if hints_note:
        info["hints_note"] = hints_note
    return PreparedMesh(mesh=mesh, hints=mesh_hints, rotation=np.asarray(R, dtype=np.float64), aligned=bool(align),
                        align_info=dict(ainfo), info=info, timings=timings, score_mesh=whole)


def _light_mesh_of_solid(solid) -> Mesh:
    m = solid.to_mesh64()
    return Mesh(np.asarray(m.vert_properties, dtype=np.float64)[:, :3],
                np.asarray(m.tri_verts, dtype=np.int64).reshape(-1, 3))


def exact_iou(program, mesh, cache: dict | None = None) -> tuple[float | None, str, object]:
    """IoU of ``program`` against ``mesh`` and how it was measured (decision 0024, contract K14):
    exact manifold3d booleans (``"exact"``) when the target is a valid manifold, else 128^3 voxels
    of both in one shared frame (``"voxel128"``). Returns ``(iou, method, None)``; ``(None, "none",
    None)`` when nothing can be measured. ``cache`` (a dict) keeps the target solid between calls on
    the same mesh.

    ``mesh_kernel.ExactJudge.iou`` gives the same number (it sums the same booleans over cells) and
    pays off over many calls on related programs; for the one call per pass made here the plain
    ``volume_iou`` is several times cheaper, so acceptance uses it and the judge is used for the
    residual regions (:func:`residual_regions`)."""
    cache = cache if cache is not None else {}
    try:
        from . import mesh_kernel as mk
    except ImportError:  # pragma: no cover
        mk = None
    if mk is not None and getattr(mk, "HAVE_MANIFOLD", False):
        if "target_solid" not in cache:
            cache["target_solid"] = mk.mesh_to_manifold(mesh)
        target = cache["target_solid"]
        solid = mk.program_to_manifold(program)
        if target is not None:
            return float(mk.volume_iou(solid, target)), "exact", None
        from .metrics import mesh_volume_iou

        iou, method = mesh_volume_iou(_light_mesh_of_solid(solid), mesh, res=128)
        return float(iou), "voxel128" if method != "exact" else "exact", None
    # no exact kernel: voxelise both at 128^3 in one frame (the program through the voxel executor)
    from .executor import grid_frame
    from .voxelize import voxelize_mesh

    b = np.asarray(mesh.bounds)
    try:
        ex = VoxelExecutor(*grid_frame(b[0], b[1], res=128))
        g = ex.execute(list(program))
        t = voxelize_mesh(mesh, origin=ex.origin, pitch=ex.pitch, shape=g.shape)[0]
    except Exception:
        return None, "none", None
    return float(iou_fn(g, t)), "voxel128", None


def _voxel_residual(grid, target, origin, pitch, max_boxes: int = 8) -> dict:
    """Contract K6 from voxels: missing and extra fractions of the target volume and the largest
    connected missing / extra regions as boxes (mm)."""
    from . import labels

    n_t = max(int(np.count_nonzero(target)), 1)
    out = {"missing_frac": 0.0, "extra_frac": 0.0, "boxes": [], "method": "voxel"}
    cand = []
    v1 = float(pitch) ** 3
    for kind, m in (("missing", target & ~grid), ("extra", grid & ~target)):
        out[f"{kind}_frac"] = round(int(np.count_nonzero(m)) / n_t, 6)
        if not m.any():
            continue
        lab, n = labels.label(m)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        objs = labels.find_objects(lab, n)
        for k in np.argsort(-sizes)[:max_boxes]:
            sl = objs[k]
            lo = np.asarray(origin) + np.array([x.start for x in sl]) * pitch
            hi = np.asarray(origin) + np.array([x.stop for x in sl]) * pitch
            cand.append({"kind": kind, "min": [round(float(x), 3) for x in lo], "max": [round(float(x), 3) for x in hi],
                         "volume_mm3": round(float(sizes[k]) * v1, 3)})
    out["boxes"] = sorted(cand, key=lambda b: -b["volume_mm3"])[:max_boxes]
    return out


def _exact_residual(program, mesh, cache: dict, max_boxes: int = 8) -> dict | None:
    """Contract K6 with plain manifold3d booleans and the target solid kept in ``cache``: the same
    numbers as ``ExactJudge.residual_boxes`` (missing = target - result, extra = result - target,
    connected pieces largest first) without building a judge for one call. None when the exact
    kernel, its component helper or a valid target solid is missing."""
    try:
        from . import mesh_kernel as mk
    except ImportError:  # pragma: no cover
        return None
    comps = getattr(mk, "_components", None)
    if mesh is None or comps is None or not getattr(mk, "HAVE_MANIFOLD", False):
        return None
    if "target_solid" not in cache:
        cache["target_solid"] = mk.mesh_to_manifold(mesh)
    target = cache["target_solid"]
    if target is None:
        return None
    solid = mk.program_to_manifold(list(program))
    vt = float(target.volume())
    if vt <= 0:
        return None
    floor = 1e-9 * vt
    out = {"missing_frac": 0.0, "extra_frac": 0.0, "boxes": []}
    boxes = []
    for kind, diff in (("missing", target - solid), ("extra", solid - target)):
        if diff.is_empty():
            continue
        vol = float(diff.volume())
        out[f"{kind}_frac"] = max(0.0, vol) / vt
        if vol <= floor:
            continue
        for pv, lo, hi in comps(diff, floor, max(0, int(max_boxes))):
            boxes.append({"kind": kind, "min": lo, "max": hi, "volume_mm3": pv})
    boxes.sort(key=lambda d: -d["volume_mm3"])
    out["boxes"] = boxes[: max(0, int(max_boxes))]
    out["method"] = "exact"
    return jsonable_tree(out)


def residual_regions(env, program=None, cache: dict | None = None, exact: bool = True) -> dict | None:
    """Contract K6 for the final program of ``env``: ``mesh_kernel.ExactJudge.residual_boxes``
    (exact, ``method: "exact"``) when the judge exists and the target is a valid manifold, else the
    voxel estimate of :func:`_voxel_residual` (``method: "voxel"``; also with ``exact=False``)."""
    program = env.program() if program is None else program
    cache = env.target_cache if cache is None else cache
    ExactJudge = None
    if exact and env.mesh is not None:
        try:
            plain = _exact_residual(program, env.mesh, cache)
        except Exception:
            plain = None
        if plain is not None:
            return plain
    if exact:
        try:
            from .mesh_kernel import ExactJudge
        except ImportError:
            ExactJudge = None
    if ExactJudge is not None and env.mesh is not None:
        judge = cache.get("judge")
        if judge is None:
            try:
                judge = ExactJudge(env.mesh)
            except Exception:
                judge = False
            cache["judge"] = judge
        if judge and getattr(judge, "ok", False):
            try:
                return dict(jsonable_tree(judge.residual_boxes(program, max_boxes=8)), method="exact")
            except Exception:
                pass
    try:
        return _voxel_residual(np.asarray(env.executor.execute(list(program))), np.asarray(env.target), env.origin,
                               env.pitch)
    except Exception:
        return None


def jsonable_tree(x):
    """Plain JSON types for logs from other packages (Actions, numpy values, tuples, paths)."""
    if isinstance(x, Action):
        return x.to_dict()
    if isinstance(x, dict):
        return {str(k): jsonable_tree(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable_tree(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable_tree(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, Path):
        return x.name
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)


class _Blocked:
    """Context manager: ``import NAME`` raises ImportError inside (``sys.modules[NAME] = None``),
    unless the module is already loaded."""

    def __init__(self, name: str):
        self.name = name
        self.active = False

    def __enter__(self):
        import sys

        if self.name not in sys.modules:
            sys.modules[self.name] = None
            self.active = True
        return self

    def __exit__(self, *exc):
        import sys

        if self.active and sys.modules.get(self.name, 0) is None:
            del sys.modules[self.name]
        return False


DEFAULT_FINISH = {"cleanup": True, "min_feature": None, "simplify_budget": 1e-3, "preferred": None,
                  "exact": True}


class MeshToCadEnv:
    track = "a"
    primary = "iou"

    def __init__(self, target, origin, pitch, input_info: dict | None = None, config: dict | None = None,
                 iou_done: float = 0.985, log=None, snap: bool = True, finish_options: dict | None = None):
        self.target = np.asarray(target, dtype=bool)
        self.target.flags.writeable = False
        self.origin = np.asarray(origin, dtype=np.float64)
        self.pitch = float(pitch)
        nvox = max(int(self.target.size), 1)
        cache = int(min(EXECUTOR_CACHE_MAX, max(EXECUTOR_CACHE_MIN, EXECUTOR_CACHE_BYTES // nvox)))
        self.executor = VoxelExecutor(self.target.shape, self.origin, self.pitch, cache_size=cache)
        self.input_info = dict(input_info or {"kind": "grid"})
        self.config = dict(config or {})
        self.config.setdefault("res", int(self.target.shape[0]))
        self.config.setdefault("iou_done", iou_done)
        self.iou_done = float(iou_done)
        self.log = log
        self.snap = snap
        self.n_target = int(np.count_nonzero(self.target))
        self.final_info: dict = {}
        self.mesh = None  # the input mesh in the aligned frame (from_mesh only): the search target
        self.score_mesh = None  # the whole file in that frame when bodies were left out of ``mesh``
        self.mesh_hints: dict | None = None
        self.rotation = np.eye(3)  # p_aligned = rotation @ p_input
        self.aligned = False
        self.align_info: dict = {}
        self.finish_options = dict(DEFAULT_FINISH, **(finish_options or {}))
        self.finish_info: dict = {}  # what finish() did: raw program, clean-up log, params, exact IoU, timings
        self.target_cache: dict = {}  # exact target solid / judge, shared by the passes of one input
        self.reset()

    # ------------------------------------------------------------ construction
    @classmethod
    def from_mesh(cls, path, res: int = 64, align: bool = True, hints: bool = True, canonical: bool = False,
                  scale: float = 1.0, body="all", **kw) -> "MeshToCadEnv":
        """Build the env from a mesh file (STL natively, other formats through trimesh) or a mesh
        object (``vertices``, ``faces``).

        Stages, each timed into ``input_info["timings"]``: load (read + clean), repair (hole
        filling), align (``align_mesh``, skipped with ``align=False``; then ``canonical_pose`` with
        ``canonical=True``), voxelize (fast Z parity for watertight meshes, robust otherwise), hints
        (``mesh_hints.extract_hints`` when that module exists). ``env.mesh`` is the cleaned mesh in
        the aligned frame. ``scale`` multiplies the input; ``body`` as in :func:`prepare_mesh`."""
        prep = prepare_mesh(path, align=align, hints=hints, canonical=canonical, scale=scale, body=body)
        return cls.from_prepared(prep, res=res, **kw)

    @classmethod
    def from_prepared(cls, prep: PreparedMesh, res: int = 64, **kw) -> "MeshToCadEnv":
        """Voxelise a :class:`PreparedMesh` at ``res`` and build the env (one pass of ``--res auto``)."""
        from .voxelize import voxelize_mesh

        mesh = prep.mesh
        t = time.perf_counter()
        vinfo: dict = {}
        grid, origin, pitch = voxelize_mesh(mesh, res=res, mode="auto" if prep.info["watertight"] else "robust",
                                            info=vinfo)
        vox_ms = (time.perf_counter() - t) * 1000.0
        info = copy.deepcopy(prep.info)
        timings = dict(prep.timings)
        timings["voxelize_ms"] = vox_ms
        info["voxelize_ms"] = round(vox_ms, 3)
        info["voxelize"] = vinfo
        info["timings"] = {k: round(timings[k], 3) for k in ("load_ms", "repair_ms", "align_ms", "voxelize_ms",
                                                              "hints_ms")}
        env = cls(grid, origin, pitch, input_info=info, **kw)
        env.mesh = mesh
        env.score_mesh = prep.score_mesh
        env.mesh_hints = prep.hints
        env.rotation = np.asarray(prep.rotation, dtype=np.float64)
        env.aligned = bool(prep.aligned)
        env.align_info = dict(prep.align_info)
        env.target_cache = prep.cache
        if prep.align_info.get("warning"):
            env._log("warning", "align: " + prep.align_info["warning"])
        return env

    def frame(self) -> dict:
        """The output frame (decision 0009)."""
        fr = {"rotation": np.asarray(self.rotation).tolist(), "aligned": bool(self.aligned),
              "convention": FRAME_CONVENTION}
        scale = self.input_info.get("scale")
        if scale not in (None, 1.0):
            fr["scale"] = float(scale)
            fr["convention"] = "p_aligned = rotation @ (scale * p_input)"
        return fr

    # ------------------------------------------------------------ Env protocol
    def reset(self):
        empty = self.executor.empty()
        empty.flags.writeable = False
        self._stack = [{"program": [], "grid": empty, "values": None}]
        self.banned: set = set()
        self._steps = 0
        return self.observe()

    @property
    def current(self) -> np.ndarray:
        return self._stack[-1]["grid"]

    def observe(self) -> Observation:
        cur = self.current
        missing = self.target & ~cur
        extra = cur & ~self.target
        values = self._values(self._stack[-1])
        return Observation(
            target=self.target, current=cur, missing=missing, extra=extra,
            program=list(self._stack[-1]["program"]), step=self._steps, banned=set(self.banned),
            origin=self.origin, pitch=self.pitch, executor=self.executor,
            iou=values["iou"], union_voxels=self.n_target + values["extra_voxels"],
            extra_info={"mesh_hints": self.mesh_hints},
        )

    def step(self, action: Action) -> StepResult:
        self._steps += 1
        top = self._stack[-1]
        prog = top["program"] + [action]
        ok, info = True, {}
        try:
            REGISTRY.validate(action)
            if action.op == "fillet":
                grid = self.executor.execute(prog)
            else:
                grid = self.executor.apply(top["grid"], action)
                grid.flags.writeable = False
            changed = int(np.count_nonzero(grid != top["grid"]))
            info["changed_voxels"] = changed
            if changed == 0:
                ok, info["reason"] = False, "action changes no voxel"
        except ValueError as e:
            ok, info["reason"] = False, str(e)
        if not ok:
            grid, prog = top["grid"], list(top["program"])
        self._stack.append({"program": prog, "grid": grid, "values": None})
        return StepResult(ok, voxels_payload(grid, self.origin, self.pitch), info)

    def undo(self) -> None:
        if len(self._stack) > 1:
            self._stack.pop()

    def ban(self, action: Action) -> None:
        self.banned.add(action.key())

    def _values(self, entry) -> dict:
        if entry["values"] is None:
            g = entry["grid"]
            inter = int(np.count_nonzero(g & self.target))
            vol = int(np.count_nonzero(g))
            union = vol + self.n_target - inter
            entry["values"] = {
                "iou": inter / union if union else 1.0,
                "missing_voxels": self.n_target - inter,
                "extra_voxels": vol - inter,
                "missing_frac": (self.n_target - inter) / max(self.n_target, 1),
                "extra_frac": (vol - inter) / max(self.n_target, 1),
                "program_len": len(entry["program"]),
            }
        return entry["values"]

    def metrics(self) -> Metrics:
        top = self._stack[-1]
        vals = dict(self._values(top))
        prev = self._values(self._stack[-2]) if len(self._stack) > 1 else vals
        delta = {k: vals[k] - prev[k] for k in vals}
        missing = self.target & ~top["grid"]
        extra = top["grid"] & ~self.target
        vals.update(self.final_info)
        return Metrics(vals, delta, voxels_pair_payload(missing, extra, self.origin, self.pitch), self.primary)

    def done(self, m: Metrics) -> bool:
        return m.values[self.primary] >= self.iou_done

    def start_payload(self) -> dict:
        inp = dict(self.input_info)
        inp.setdefault("align", {"rotation": np.asarray(self.rotation).tolist(), "aligned": bool(self.aligned),
                                 "method": "none"})
        out = {
            "input": inp,
            "config": self.config,
            "target": voxels_payload(self.target, self.origin, self.pitch),
            "units": "mm",
        }
        if self.mesh is not None and 0 < len(self.mesh.faces) <= TARGET_MESH_MAX_FACES:
            from .voxelize import mesh_payload

            out["target_mesh"] = mesh_payload(self.mesh)
        return out

    def program(self) -> list[Action]:
        return list(self._stack[-1]["program"])

    def _log(self, level: str, msg: str) -> None:
        if self.log is not None:
            self.log(level, msg)

    def exact_of(self, program) -> tuple[float | None, str]:
        """``exact_iou(program, self.mesh)`` as ``(iou, method)``, memoised per program: the pass
        measures the loop's program, and the snap check and the acceptance ask again for the same
        programs."""
        key = json.dumps([a.to_dict() for a in program], sort_keys=True)
        memo = self.__dict__.setdefault("_exact_memo", {})
        if key not in memo:
            iou, method, _ = exact_iou(list(program), self.mesh, self.target_cache)
            memo[key] = (None if iou is None else float(iou), method)
        return memo[key]

    def release(self) -> None:
        """Drop what only the loop needs (the undo stack below the current state, the executor's
        prefix grids): a finished pass waiting to be compared holds its program and one grid."""
        self._stack = self._stack[-1:]
        cache = getattr(self.executor, "_cache", None)
        if hasattr(cache, "clear"):
            cache.clear()

    def _push(self, program) -> None:
        grid = self.executor.execute(program)
        grid.flags.writeable = False
        self._stack.append({"program": list(program), "grid": grid, "values": None})

    def finish(self, out_dir) -> dict:
        """Called by the loop at the end of an episode. With ``finish_options["defer"]`` (the passes
        of ``--res auto``) only the exact IoU of the loop's program is measured and nothing is
        written: the finish stages run once, on the pass that is kept, through
        :meth:`complete_finish`. Otherwise :meth:`complete_finish` now."""
        if self.finish_options.get("defer"):
            return self.measure_only()
        return self.complete_finish(out_dir, deadline=self.finish_options.get("deadline"))

    def measure_only(self) -> dict:
        """The exact IoU of the loop's program against the target (no snap, no clean-up, no files):
        what a pass is judged by. Sets ``final_info`` and ``finish_info["deferred"]``; returns {}."""
        t = time.perf_counter()
        vox = self._values(self._stack[-1])["iou"]
        final: dict = {}
        if self.mesh is not None and self.finish_options.get("exact", True) and self.program():
            try:
                ex, method = self.exact_of(self.program())
            except Exception as e:
                ex, method = None, "none"
                self._log("warning", f"exact IoU failed ({type(e).__name__}: {e})")
            if ex is not None:
                final.update(exact_iou=round(float(ex), 6), iou_method=method)
        self.final_info = final
        ms = (time.perf_counter() - t) * 1000.0
        if final:  # one program solid and one boolean against this target: the finish stages' unit
            self.boolean_s = ms / 1000.0
        self.finish_info = {"deferred": True, "voxel_iou": float(vox), "timings": {"measure_ms": ms}}
        return {}

    def complete_finish(self, out_dir, deadline: float | None = None) -> dict:
        """Snap -> clean-up -> annotations and parameters -> export -> exact acceptance -> frame.json.

        Each stage of another package is optional (guarded import) and a stage that raises is
        skipped and logged, never losing the program. Writes ``program_raw.json`` (the program
        before clean-up), the files of ``export.export_program`` (without STEP: that runs outside
        the timed path, see ``cli.run_mesh2cad``), ``params.json`` when a parameter table exists and
        ``frame.json``. Returns the outputs as file names (relative to ``out_dir``). What was done
        is in ``self.finish_info``; ``metrics()`` afterwards carries ``exact_iou`` and ``iou_method``.

        ``deadline`` (absolute ``time.perf_counter()``, decision 0039): the stages degrade in a fixed
        order instead of being cut in the middle: the cosmetic snap first (skipped unless
        ``FINISH_RESERVE_S`` plus ``CLEANUP_RESERVE_S`` are left, and bounded by ``SNAP_MAX_TRIES``
        counted tries), then face landing (``face_land_allowance`` judgements), then
        the clean-up (skipped unless ``FINISH_RESERVE_S`` is left, else given the deadline minus that
        reserve). The parameter table, the export and the acceptance always run.
        ``finish_info["budget_cut"]`` lists the stages that were cut."""
        import inspect

        from ..core.dsl import program_to_json

        opts = self.finish_options
        fi: dict = {"timings": {}, "budget_cut": []}
        self.finish_info = fi
        tm = fi["timings"]
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        mesh = self.mesh

        def left() -> float:
            return math.inf if deadline is None else deadline - time.perf_counter()

        # what the stages after the clean-up need: a fixed part plus two booleans against the target
        # (the acceptance read-back and the residual), in this target's measured cost
        boolean_s = float(getattr(self, "boolean_s", 0.0) or 0.0)
        rest_s = FINISH_RESERVE_S + 2.0 * boolean_s

        # ---- snap (cosmetic: the first stage to go when time is short)
        t = time.perf_counter()
        prog = self.program()
        snap_ok = self.snap and prog and left() > rest_s + CLEANUP_RESERVE_S + boolean_s
        if self.snap and prog and not snap_ok:
            fi["budget_cut"].append("snap")
            self._log("info", "snap skipped: the time budget is nearly used up")
        if snap_ok:
            # the snap is bounded by counted tries (SNAP_MAX_TRIES voxel scores, SNAP_MAX_EXACT exact
            # ones); the run's deadline is the outer limit and is reported when it acts
            snap_deadline = None if deadline is None else deadline - rest_s - CLEANUP_RESERVE_S - boolean_s
            before = self._values(self._stack[-1])["iou"]
            sst: dict = {}
            snapped = snap_program(prog, self.executor, self.target, hints=self.mesh_hints,
                                   preferred=opts.get("preferred"), deadline=snap_deadline,
                                   max_tries=opts.get("snap_max_tries", SNAP_MAX_TRIES), stats=sst)
            fi["snap"] = {"tries": sst.get("tries", 0), "by": sst.get("by")}
            # the voxel guard cannot see sub-voxel moves: when the mesh is known, the exact judge
            # checks the result, and the snap is redone under the exact guard if it lost more
            # than its budget or took a converged program below SUCCESS_IOU (rounding is cosmetic:
            # it must not change the run's status); the program as the loop left it is kept if
            # even that fails
            check = None
            if mesh is not None and opts.get("exact", True) and snapped != prog:
                if self.exact_of(prog)[1] == "exact":  # measured by the pass already (memo)
                    def check(p):
                        return self.exact_of(p)[0]
            if check is not None:
                try:
                    e_raw, e_snap = check(prog), check(snapped)
                    budget = min(0.002, e_raw - SUCCESS_IOU) if e_raw >= SUCCESS_IOU else 0.002
                    if e_snap >= e_raw - budget:
                        fi["snap_guard"] = "voxel (exact check passed)"
                    elif snap_deadline is not None and time.perf_counter() >= snap_deadline:  # outer limit
                        snapped = prog  # no time to redo: rounding is cosmetic
                        fi["snap_guard"] = "exact (reverted: no time to redo)"
                        fi["snap"]["by"] = "clock"
                        self._log("info", f"voxel-guarded snap lost exact IoU {e_raw:.4f} -> {e_snap:.4f}; "
                                          f"kept the loop's values")
                    else:
                        # plain booleans with the cached target solid (memoised per program): an
                        # ExactJudge is built for many related calls and costs more than this redo
                        score = check
                        est: dict = {}
                        redo = snap_program(prog, self.executor, self.target, budget=budget,
                                            hints=self.mesh_hints, preferred=opts.get("preferred"), score=score,
                                            deadline=snap_deadline,
                                            max_tries=opts.get("snap_max_exact", SNAP_MAX_EXACT), stats=est)
                        fi["snap"]["exact_tries"] = est.get("tries", 0)
                        if est.get("by") and fi["snap"]["by"] != "clock":
                            fi["snap"]["by"] = est["by"]
                        e_redo = score(redo)
                        self._log("info", f"voxel-guarded snap lost exact IoU {e_raw:.4f} -> {e_snap:.4f}; "
                                          f"snapped again under the exact guard (budget {budget:.4f}): "
                                          f"{e_redo:.4f}")
                        snapped = redo if e_redo >= score(prog) - budget - 1e-12 else prog
                        fi["snap_guard"] = "exact"
                except Exception as e:  # the judge is optional
                    self._log("warning", f"exact snap check skipped ({type(e).__name__}: {e})")
            if fi["snap"]["by"] == "clock":
                fi["budget_cut"].append("snap")
            self._push(snapped)
            after = self._values(self._stack[-1])["iou"]
            pinned = " (values on mesh hints pinned to 0.01 mm)" if self.mesh_hints else ""
            self._log("info", f"snapped parameters to a 1.0/0.5/0.1 mm grid{pinned}: IoU {before:.4f} -> {after:.4f}")
        tm["snap_ms"] = (time.perf_counter() - t) * 1000.0
        raw = self.program()
        (out / "program_raw.json").write_text(program_to_json(raw), encoding="utf-8")
        fi["program_raw"] = raw

        # ---- clean-up (package E, contract K4)
        t = time.perf_counter()
        bounds = np.asarray(mesh.bounds) if mesh is not None else np.stack(
            [self.origin, self.origin + np.asarray(self.target.shape) * self.pitch])
        min_feature = opts.get("min_feature")
        if min_feature is None:
            min_feature = default_min_feature(bounds)
        fi["min_feature"] = float(min_feature)
        # ---- faces onto mesh planes (M4 package W, contract K23). The module is optional: without
        # ``track_a/face_land.py`` nothing happens here. The exact guard is inside ``land_faces``;
        # an error is logged and the program is kept.
        if opts.get("face_land", True) and raw and mesh is not None:
            try:
                from .face_land import land_faces
            except ImportError:
                land_faces = None
            if land_faces is not None and left() <= rest_s + CLEANUP_RESERVE_S:  # outer limit (K18)
                fi["budget_cut"].append("face_land")
                self._log("info", "face landing skipped: the time budget is nearly used up")
            elif land_faces is not None:
                try:
                    lkw: dict = {}
                    if deadline is not None and _accepts(land_faces, "deadline"):
                        lkw["deadline"] = deadline - rest_s - CLEANUP_RESERVE_S
                    if _accepts(land_faces, "max_judgements"):  # counted allowance (K23, K21)
                        lkw["max_judgements"] = int(opts.get("face_land_max_judgements", face_land_allowance(
                            len(raw), len(mesh.faces))))
                    tl = time.perf_counter()
                    landed, llog = land_faces(raw, mesh, hints=self.mesh_hints, min_feature=float(min_feature),
                                              **lkw)
                    tm["face_land_ms"] = (time.perf_counter() - tl) * 1000.0
                    landed = [a if isinstance(a, Action) else Action.from_dict(a) for a in landed]
                    for a in landed:
                        REGISTRY.validate(a)
                    if landed != raw:
                        self._push(landed)
                        raw = landed
                    fi["face_land"] = jsonable_tree(llog)
                    if isinstance(llog, dict) and (llog.get("deadline") or "clock" in (
                            llog.get("stopped"), llog.get("budget_by"), llog.get("by"))):
                        fi["budget_cut"].append("face_land")  # the clock stopped it (reported, K18)
                except Exception as e:  # the stage never loses the program
                    fi["face_land_error"] = f"{type(e).__name__}: {e}"
                    self._log("warning", f"face landing skipped ({type(e).__name__}: {e})")
        cleanup_ok = left() > rest_s
        if opts.get("cleanup") and raw and not cleanup_ok:
            fi["budget_cut"].append("cleanup")
            fi["cleanup_note"] = "skipped: the time budget is used up"
            self._log("info", "clean-up skipped: the time budget is used up")
        elif opts.get("cleanup") and raw:
            try:
                from .simplify import cleanup_program
            except ImportError:
                cleanup_program = None
                fi["cleanup_note"] = "simplify module not available"
            if cleanup_program is not None:
                try:
                    # the clean-up stops on its own counted work (``max_evals``, M4); the run's
                    # deadline is its outer limit (contract K18)
                    ckw: dict = {}
                    if deadline is not None:
                        ckw["deadline"] = deadline - rest_s
                    if opts.get("cleanup_max_evals", "auto") != "auto" and _accepts(cleanup_program, "max_evals"):
                        ckw["max_evals"] = opts["cleanup_max_evals"]
                    new, clog = cleanup_program(raw, mesh, min_feature=float(min_feature),
                                                simplify_budget=float(opts.get("simplify_budget", 1e-3)),
                                                hints=self.mesh_hints, preferred=opts.get("preferred"),
                                                voxel_ctx=(self.target, self.origin, self.pitch), **ckw)
                    new = [a if isinstance(a, Action) else Action.from_dict(a) for a in new]
                    for a in new:
                        REGISTRY.validate(a)
                    if new != raw:
                        self._push(new)
                    fi["cleanup"] = jsonable_tree(clog)
                    if (clog or {}).get("deadline") or (clog or {}).get("by") == "clock":
                        fi["budget_cut"].append("cleanup")  # the clock stopped it (reported, K18)
                    ia_ = (clog or {}).get("iou_after")
                    if ((clog or {}).get("guard") == "exact" and isinstance(ia_, (int, float)) and new != raw
                            and not (clog or {}).get("deadline")):
                        # the clean-up measured its result against the same target: no second boolean
                        key = json.dumps([a.to_dict() for a in new], sort_keys=True)
                        self.__dict__.setdefault("_exact_memo", {}).setdefault(key, (float(ia_), "exact"))
                    ob, oa = len(raw), len(new)
                    ib, ia = (clog or {}).get("iou_before"), (clog or {}).get("iou_after")
                    iou_txt = f", IoU {ib:.4f} -> {ia:.4f} ({(clog or {}).get('guard', '?')} guard)" if (
                        isinstance(ib, (int, float)) and isinstance(ia, (int, float))) else ""
                    self._log("info", f"clean-up: {ob} -> {oa} operations{iou_txt}")
                except Exception as e:  # the pass never loses the program
                    fi["cleanup_error"] = f"{type(e).__name__}: {e}"
                    self._log("warning", f"clean-up skipped ({type(e).__name__}: {e})")
        elif not opts.get("cleanup"):
            fi["cleanup_note"] = "skipped (--no-cleanup)"
        tm["cleanup_ms"] = (time.perf_counter() - t) * 1000.0
        prog = self.program()

        # ---- annotations and parameter table (package E, contract K5)
        t = time.perf_counter()
        table = None
        if prog:
            try:
                from .annotate import annotate
                from .params import build_param_table
            except ImportError:
                annotate = build_param_table = None
            if build_param_table is not None:
                try:
                    table = build_param_table(prog, annotate(prog))
                    fi["annotations_ok"] = True
                except Exception as e:
                    fi["params_error"] = f"{type(e).__name__}: {e}"
                    self._log("warning", f"parameter table skipped ({type(e).__name__}: {e})")
                    table = None
        fi["params_table"] = table
        tm["params_ms"] = (time.perf_counter() - t) * 1000.0

        # ---- export (package D, contract K3), without STEP
        t = time.perf_counter()
        from .export import export_program

        grid = self.current
        sig = inspect.signature(export_program).parameters
        if "step" in sig:
            kw = {"step": False}
            if "params" in sig and table is not None:
                kw["params"] = table
            outputs = dict(export_program(prog, grid, self.origin, self.pitch, out, log=self._log, **kw) or {})
        else:  # M1 export: keep CadQuery out of this (timed) call; STEP is written later
            def quiet(level, msg):
                if "cadquery is not installed" not in msg:
                    self._log(level, msg)

            with _Blocked("cadquery"):
                outputs = dict(export_program(prog, grid, self.origin, self.pitch, out, log=quiet) or {})
        if table is not None and "params" not in outputs:
            (out / "params.json").write_text(json.dumps(jsonable_tree(table), indent=1), encoding="utf-8")
            outputs["params"] = out / "params.json"
        tm["export_ms"] = (time.perf_counter() - t) * 1000.0

        # ---- exact acceptance (decision 0024)
        t = time.perf_counter()
        vox = self._values(self._stack[-1])["iou"]
        # (M1 also put a voxel Chamfer distance here: nobody read it, and it cost 70 to 190 ms per pass
        # plus the scipy.spatial import inside the timed path, so M2 drops it)
        final: dict = {}
        if mesh is not None and opts.get("exact", True):
            try:
                ex, method = self.exact_of(prog)
            except Exception as e:
                ex, method = None, "none"
                self._log("warning", f"exact IoU failed ({type(e).__name__}: {e})")
            if ex is not None:
                final.update(exact_iou=round(float(ex), 6), iou_method=method)
                self._log("info", f"exact IoU {ex:.4f} ({method}); the loop's voxel IoU at "
                                  f"{self.target.shape[0]}^3 is {vox:.4f}")
        fi["voxel_iou"] = float(vox)
        tm["exact_ms"] = (time.perf_counter() - t) * 1000.0
        self.final_info = final
        (out / "frame.json").write_text(json.dumps(self.frame(), indent=1), encoding="utf-8")
        outputs["frame"] = out / "frame.json"
        outputs["program_raw"] = out / "program_raw.json"
        # file names only: traces and summaries are public (no folder of the machine in them)
        return {k: Path(v).name for k, v in outputs.items()}
