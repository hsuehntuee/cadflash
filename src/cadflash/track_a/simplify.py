"""Clean-up pass after the search loop (decision 0026, contract K4).

``cleanup_program(program, target_mesh, ...)`` edits a finished Track A program under an exact
accuracy guard and returns ``(program, log)``. Stages, in order:

1. **merge**: ``stop`` actions are dropped; coaxial cylindrical cuts of equal radius whose ranges
   touch or overlap become one hole; extrudes with the same plane, mode and profile whose slabs
   touch become one; an add that a later identical cut removes (or the reverse) is removed with
   its partner; several additions whose union, filled to its bounding box, differs from the part
   only by holes and boxes are replaced by one block plus those cuts (``block``).
2. **drop**: ablation, smallest effect first, then pairs (at most ``MAX_DROP_EVALS`` exact
   evaluations).
3. **unify**: plane offsets along one axis closer than ``min_feature`` are set to one value (a mesh
   hint when one backs it, else the value of the larger operation); radii and depths equal within
   ``TIDY_TOL`` become one value.
4. **small**: sliver and tiny operations (decision 0025) that survived are removed while the
   stage's total IoU loss stays within ``simplify_budget``; each one is listed in
   ``log["removed_small"]``. ``min_feature=0`` turns this stage off.
5. **order**: additions move before cuts where the solid is provably unchanged; fillets follow
   their extrude (their ``step`` indices are rewritten whenever operations move or disappear).
6. **tidy**: numbers within ``TIDY_TOL`` of a multiple of ``GRID`` mm, or of a preferred value,
   are set to it.

Guard. The exact volume IoU of the kernel solid against ``target_mesh``
(``mesh_kernel.ExactJudge`` when it exists, else this module's own prefix-cached evaluation of
``mesh_kernel`` booleans). Stages 1, 2, 3, 5 and 6 together may lower it by at most
``LOSSLESS_TOL``; stage 4 by at most ``simplify_budget``. When the target is not a valid
manifold (or manifold3d is missing) the voxel IoU on ``voxel_ctx`` (or on a 128^3 voxelisation of
the target) is used and ``log["guard"] == "voxel"``.

Cost. Exact booleans cost milliseconds each, so the pass spends them only where needed:

- candidate removals are screened first with the voxel executor (a coarse grid of at most 96^3);
- a change that is identical by construction (a merge or a reorder whose operations cannot touch
  the operations they move past, checked on bounding boxes) is applied without an evaluation;
- nothing is evaluated when nothing changes: then ``iou_before`` and ``iou_after`` are ``None``
  (the caller already knows the exact IoU of its own program) unless ``judge`` is given;
- when anything changed the final program is evaluated once more and, should the guard not hold
  (it always should), the pass falls back to the last stage snapshot that passes.

The function never raises and never returns an invalid program: a stage that raises is skipped and
logged, and an input that does not validate is returned unchanged with a log entry.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np

from ..core.dsl import Action
from .executor import VoxelExecutor, resolve_fillets
from .ops import NORMAL_TO_PLANE, PLANE_AXES, REGISTRY, action_label
from .profiles import profile_bounds

__all__ = ["cleanup_program", "default_min_feature", "LOSSLESS_TOL", "TIDY_TOL", "GRID", "MAX_DROP_EVALS",
           "STAGES", "program_valid"]

LOSSLESS_TOL = 1e-4  # total IoU loss allowed for stages 1, 2, 3, 5, 6
TIDY_TOL = 0.02  # mm: equal radii/depths, tidy numbers
GRID = 0.5  # mm: tidy numbers snap to multiples of this
MAX_DROP_EVALS = 40  # exact evaluations in the drop stage
MAX_TIDY_EVALS = 12
TIME_BUDGET_MS = 1500.0  # no new evaluation is started after this (the final check always runs)
SCREEN_TOL = 6e-4  # voxel IoU loss under which an exact evaluation is worth trying
LONG_PROGRAM = 10  # programs at least this long get exact checks for every modest effect
LONG_SCREEN_TOL = 0.02
TINY_FRAC = 2e-4  # decision 0025: own effect below 0.02% of the part volume
SCREEN_MAX_RES = 96
STAGES = ("merge", "drop", "unify", "small", "order", "tidy")
STAGE_SHARE = {"merge": 0.25, "drop": 0.35, "unify": 0.6, "small": 0.5}  # of the time left (others: all of it)
DIRT_CHECKED = ("unify", "tidy")  # stages that move faces: they may not add slivers or near-coincident faces
COINCIDENT_EPS = 1e-6  # mm: faces closer than this are one face
_INF = math.inf


def default_min_feature(bounds) -> float:
    """``max(0.4, 0.004 * diagonal)`` of ``bounds = [[x0, y0, z0], [x1, y1, z1]]`` (decision 0025)."""
    b = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
    return float(max(0.4, 0.004 * float(np.linalg.norm(b[1] - b[0]))))


# ====================================================================== program items
# Internally a program is a list of items ``(id, Action)``. A fillet's ``step`` holds the *id* of
# its extrude, so operations can move or disappear without renumbering by hand; ``_emit`` turns
# items back into a program with index steps.

Item = tuple  # (id, Action)


def _as_action(a) -> Action:
    return a if isinstance(a, Action) else Action.from_dict(a)


def _to_items(program: list[Action]) -> list[Item]:
    return [(i, a) for i, a in enumerate(program)]


def _emit(items: list[Item]) -> list[Action]:
    pos = {iid: k for k, (iid, _) in enumerate(items)}
    out = []
    for k, (iid, a) in enumerate(items):
        if a.op == "fillet":
            ref = int(a.params["step"])
            if ref not in pos or pos[ref] >= k:
                raise ValueError(f"fillet {iid}: its extrude {ref} is missing or not before it")
            p = dict(a.params)
            p["step"] = pos[ref]
            out.append(Action("fillet", p))
        else:
            out.append(a)
    return out


def program_valid(program: list[Action]) -> str | None:
    """``None`` when every action passes ``ops.REGISTRY`` and the fillets resolve, else the reason."""
    try:
        for a in program:
            REGISTRY.validate(a)
        resolve_fillets(program)
    except Exception as e:  # noqa: BLE001 - any failure is a reason
        return f"{type(e).__name__}: {e}"
    return None


def _remove_ids(items, ids) -> list[Item]:
    """Remove the items with these ids and the fillets attached to them."""
    ids = set(ids)
    drop = set(ids)
    for iid, a in items:
        if a.op == "fillet" and int(a.params["step"]) in ids:
            drop.add(iid)
    return [(iid, a) for iid, a in items if iid not in drop]


def _replace(items, iid, action) -> list[Item]:
    return [(i, action if i == iid else a) for i, a in items]


def _effective(items) -> dict:
    """id -> effective Action (fillet radius written into the profile); fillets/stops excluded."""
    eff = {}
    for iid, a in items:
        if a.op in ("extrude", "hole"):
            eff[iid] = a
    for iid, a in items:
        if a.op == "fillet":
            ref = int(a.params["step"])
            if ref in eff and eff[ref].op == "extrude":
                p = copy.deepcopy(eff[ref].params)
                p["profile"]["corner_r"] = float(a.params["r"])
                eff[ref] = Action("extrude", p)
    return eff


def _is_add(a: Action) -> bool:
    return a.op == "extrude" and a.params.get("mode") == "add"


def _is_cut(a: Action) -> bool:
    return a.op == "hole" or (a.op == "extrude" and a.params.get("mode") == "cut")


# ====================================================================== geometry helpers

def _box(a: Action) -> tuple[np.ndarray, np.ndarray]:
    """World bounding box of an extrude/hole prism; through-all holes are infinite along the axis."""
    p = a.params
    ua, va, na = PLANE_AXES[p["plane"]]
    if a.op == "extrude":
        umin, vmin, umax, vmax = profile_bounds(p["profile"])
        z0, z1 = float(p["z0"]), float(p["z1"])
    else:
        cx, cy, r = float(p["cx"]), float(p["cy"]), float(p["r"])
        umin, vmin, umax, vmax = cx - r, cy - r, cx + r, cy + r
        if p.get("z0") is None or p.get("z1") is None:
            z0, z1 = -_INF, _INF
        else:
            z0, z1 = float(p["z0"]), float(p["z1"])
    lo, hi = np.empty(3), np.empty(3)
    lo[ua], hi[ua] = umin, umax
    lo[va], hi[va] = vmin, vmax
    lo[na], hi[na] = z0, z1
    return lo, hi


def _boxes_overlap(a, b, eps: float = 1e-7) -> bool:
    (alo, ahi), (blo, bhi) = a, b
    return bool(np.all(alo < bhi - eps) and np.all(blo < ahi - eps))


def _prism_volume(a: Action) -> float:
    """Approximate own volume of an extrude/hole prism (profile area x depth); inf for through holes."""
    p = a.params
    if a.op == "hole":
        if p.get("z0") is None or p.get("z1") is None:
            return _INF
        return math.pi * float(p["r"]) ** 2 * (float(p["z1"]) - float(p["z0"]))
    pr = p["profile"]
    t = pr["type"]
    if t == "circle":
        area = math.pi * float(pr["r"]) ** 2
    elif t == "rect":
        area = float(pr["w"]) * float(pr["h"])
    else:
        pts = np.asarray(pr["points"], dtype=np.float64)
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
    return area * (float(p["z1"]) - float(p["z0"]))


def _cyl(a: Action):
    """(plane, cx, cy, r, z0, z1) of a cylindrical cut (hole or circle cut extrude without rounding), else None.
    Through-all holes have z0 = -inf, z1 = inf."""
    p = a.params
    if a.op == "hole":
        if p.get("z0") is None or p.get("z1") is None:
            z0, z1 = -_INF, _INF
        else:
            z0, z1 = float(p["z0"]), float(p["z1"])
        return p["plane"], float(p["cx"]), float(p["cy"]), float(p["r"]), z0, z1
    if a.op == "extrude" and p.get("mode") == "cut" and p["profile"]["type"] == "circle":
        pr = p["profile"]
        return p["plane"], float(pr["cx"]), float(pr["cy"]), float(pr["r"]), float(p["z0"]), float(p["z1"])
    return None


def _num_equal(a, b, tol: float = 1e-9) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) | set(b)
        for k in keys:
            va, vb = a.get(k), b.get(k)
            if k in ("rot", "corner_r"):
                va, vb = va or 0.0, vb or 0.0
            if not _num_equal(va, vb, tol):
                return False
        return True
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_num_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) <= tol
    return a == b


def _hint_planes(hints, axis: int) -> list[float]:
    if not hints:
        return []
    planes = hints.get("planes") or {}
    vals = planes.get(axis, planes.get(str(axis), [])) or []
    return [float(v) for v in vals]


def _hint_radii(hints) -> list[float]:
    if not hints:
        return []
    return [float(c["r"]) for c in (hints.get("cylinders") or []) if isinstance(c, dict) and "r" in c]


# ====================================================================== the guard

class _Guard:
    """IoU against the target: exact (manifold3d) when the target is a valid manifold, else voxel.

    Exact solids come from this class's own prefix-cached evaluation of the ``mesh_kernel``
    booleans for the first ``OWN_EVALS`` evaluations (building a ``mesh_kernel.ExactJudge`` costs
    more than a few evaluations, and most passes need none); after that, or from the start when the
    caller passes its own judge, ``ExactJudge`` is used when it exists. Both compute
    ``volume_iou(program_to_manifold(p), mesh_to_manifold(target))``. Nothing is built before it
    is needed."""

    OWN_EVALS = 10**9

    def __init__(self, target_mesh, voxel_ctx, judge=None):
        self.evals = 0
        self.eval_ms = 0.0
        self._judge = judge if (judge is not None and getattr(judge, "ok", False)) else None
        self._target = None
        self._vt = 0.0
        self._cache: dict = {}
        self._iou_cache: dict = {}
        self._vex = None
        self._vtarget = None
        self._target_mesh = target_mesh
        self._voxel_ctx = voxel_ctx
        self._mode = None
        try:
            from . import mesh_kernel as mk
        except ImportError:  # pragma: no cover
            mk = None
        self._mk = mk

    @property
    def mode(self) -> str:
        if self._mode is None:
            mk = self._mk
            if self._judge is not None:
                self._mode = "exact"
            elif mk is not None and getattr(mk, "HAVE_MANIFOLD", False) and self._target_mesh is not None:
                try:
                    tm = mk.mesh_to_manifold(self._target_mesh)
                except Exception:  # noqa: BLE001
                    tm = None
                if tm is not None and not tm.is_empty():
                    self._target = tm
                    self._vt = float(tm.volume())
                    self._mode = "exact"
            if self._mode is None:
                self._setup_voxel(self._target_mesh, self._voxel_ctx)
                self._mode = "voxel"
        return self._mode

    def _maybe_judge(self):
        if self._judge is None and self.evals > self.OWN_EVALS:
            J = getattr(self._mk, "ExactJudge", None)
            if J is not None:
                try:
                    j = J(self._target_mesh)
                    self._judge = j if getattr(j, "ok", False) else False
                except Exception:  # noqa: BLE001
                    self._judge = False
            else:
                self._judge = False
        return self._judge or None

    def _setup_voxel(self, target_mesh, voxel_ctx):
        if voxel_ctx is not None:
            grid, origin, pitch = voxel_ctx
            grid = np.asarray(grid, dtype=bool)
            self._vtarget = grid
            self._vex = VoxelExecutor(grid.shape, origin, float(pitch))
            return
        if target_mesh is None:
            raise ValueError("no target: neither a mesh nor a voxel grid")
        from .voxelize import voxelize_mesh

        grid, origin, pitch = voxelize_mesh(target_mesh, res=128)
        self._vtarget = grid
        self._vex = VoxelExecutor(grid.shape, origin, float(pitch))

    # ---------------------------------------------------------- exact solids
    def solid(self, program: list[Action]):
        """Exact solid of a program (exact mode only), built on the longest cached prefix."""
        if self._judge and hasattr(self._judge, "solid"):
            return self._judge.solid(program)
        mk = self._mk
        m = mk._require()
        eff = resolve_fillets(program)
        keys = []
        k: tuple = ()
        for a in eff:
            k = (hash(k), a.key() if a is not None else "-")
            keys.append(k)
        step = getattr(mk, "_apply_action", None)  # the kernel's own step: same through-hole extent
        state, start = (m.Manifold(), None), 0
        for n in range(len(keys), 0, -1):
            hit = self._cache.get(keys[n - 1])
            if hit is not None:
                state, start = hit, n
                break
        for n in range(start, len(eff)):
            a = eff[n]
            if a is not None:
                if step is not None:
                    state = step(state, a, mk.DEFAULT_SEGMENTS)
                else:  # pragma: no cover - an older kernel without extents
                    solid = state[0]
                    part = mk.action_to_manifold(a, solid)
                    if part is not None:
                        if a.op == "extrude" and a.params["mode"] == "add":
                            solid = solid + part
                        elif not solid.is_empty():
                            solid = solid - part
                    state = (solid, None)
            self._cache[keys[n]] = state
        if len(self._cache) > 512:
            self._cache.clear()
        return state[0]

    def iou(self, program: list[Action]) -> float:
        k = tuple(a.key() for a in program)
        hit = self._iou_cache.get(k)
        if hit is not None:
            return hit
        t = time.perf_counter()
        self.evals += 1
        if self.mode == "exact":
            judge = self._maybe_judge()
            if judge is not None:
                v = float(judge.iou(program))
            else:
                s = self.solid(program)
                vs = float(s.volume())
                vi = float((s ^ self._target).volume()) if vs > 0 else 0.0
                union = vs + self._vt - vi
                v = 1.0 if union <= 0 else max(0.0, min(1.0, vi / union))
        else:
            g = self._vex.execute(program)
            inter = int(np.count_nonzero(g & self._vtarget))
            union = int(np.count_nonzero(g | self._vtarget))
            v = 1.0 if union == 0 else inter / union
        self.eval_ms += (time.perf_counter() - t) * 1000.0
        self._iou_cache[k] = v
        return v

    def effect(self, prog_a: list[Action], prog_b: list[Action]) -> tuple[float, list | None]:
        """Volume (mm^3) of the symmetric difference of two programs' solids and its bounding box."""
        if self.mode == "exact":
            sa, sb = self.solid(prog_a), self.solid(prog_b)
            d = (sa - sb) + (sb - sa)
            vol = float(d.volume())
            if d.is_empty():
                return vol, None
            b = d.bounding_box()
            return vol, [[float(b[0]), float(b[1]), float(b[2])], [float(b[3]), float(b[4]), float(b[5])]]
        ga, gb = self._vex.execute(prog_a), self._vex.execute(prog_b)
        diff = ga ^ gb
        n = int(np.count_nonzero(diff))
        if n == 0:
            return 0.0, None
        idx = np.argwhere(diff)
        o, p = self._vex.origin, self._vex.pitch
        return n * p ** 3, [(o + idx.min(0) * p).tolist(), (o + (idx.max(0) + 1) * p).tolist()]

    def target_solid(self):
        if self._target is None:
            t = getattr(self._judge, "_target", None) if self._judge else None
            self._target = t if t is not None else self._mk.mesh_to_manifold(self._target_mesh)
        return self._target

    def extra_pieces(self, program: list[Action]) -> list[tuple]:
        """Connected pieces of (program solid minus target): ``(lo, hi, volume)`` (exact mode)."""
        diff = self.solid(program) - self.target_solid()
        out = []
        if diff.is_empty():
            return out
        for piece in diff.decompose():
            b = piece.bounding_box()
            out.append((np.array(b[:3], dtype=np.float64), np.array(b[3:], dtype=np.float64), float(piece.volume())))
        return out

    def part_volume(self, program: list[Action]) -> float:
        if self.mode == "exact":
            return float(self.solid(program).volume())
        return float(np.count_nonzero(self._vex.execute(program))) * self._vex.pitch ** 3


class _Screen:
    """Fast voxel estimates on a coarse grid (at most ``SCREEN_MAX_RES`` per side).

    With ``voxel_ctx`` the caller's target grid is used (block-averaged when it is finer), and
    :meth:`loss` estimates the IoU loss against the target. Without it the grid covers the
    target's bounding box and holds no target (voxelising the mesh would cost more than the whole
    pass); :meth:`loss` is then the fraction of the part's voxels that change, an upper bound of
    the loss for a program that matches its target."""

    def __init__(self, target_mesh, voxel_ctx, program=None):
        self.ex = None
        self.target = None
        self._last_ref = None
        if voxel_ctx is not None:
            grid, origin, pitch = voxel_ctx
            grid = np.asarray(grid, dtype=bool)
            f = int(math.ceil(max(grid.shape) / SCREEN_MAX_RES))
            if f > 1:
                shp = tuple(s // f for s in grid.shape)
                g = grid[: shp[0] * f, : shp[1] * f, : shp[2] * f]
                g = g.reshape(shp[0], f, shp[1], f, shp[2], f).mean(axis=(1, 3, 5)) >= 0.5
                grid, pitch = g, float(pitch) * f
            self.target = grid
            self.n_target = int(np.count_nonzero(grid))
            self.ex = VoxelExecutor(grid.shape, origin, float(pitch))
            return
        lo = hi = None
        if target_mesh is not None and len(getattr(target_mesh, "faces", [])):
            lo, hi = np.asarray(target_mesh.bounds, dtype=np.float64)
        if program:
            boxes = [_box(a) for a in resolve_fillets(program) if a is not None and _is_add(a)]
            if boxes:
                plo = np.min([b[0] for b in boxes], axis=0)
                phi = np.max([b[1] for b in boxes], axis=0)
                lo = plo if lo is None else np.minimum(lo, plo)
                hi = phi if hi is None else np.maximum(hi, phi)
        if lo is None or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)) or np.max(hi - lo) <= 0:
            return
        from .executor import grid_frame

        shape, origin, pitch = grid_frame(lo, hi, res=64)
        self.ex = VoxelExecutor(shape, origin, pitch)

    @property
    def ok(self) -> bool:
        return self.ex is not None

    def grid(self, program):
        return self.ex.execute(program)

    def iou(self, program) -> float:
        g = self.ex.execute(program)
        inter = int(np.count_nonzero(g & self.target))
        union = self.n_target + int(np.count_nonzero(g)) - inter
        return 1.0 if union == 0 else inter / union

    def _ref_stats(self, ref_program):
        """``(grid, voxels, voxels inside the target)`` of a program, remembered for the last one."""
        k = tuple(id(a) if a.op != "fillet" else ("f", a.params["step"], a.params["r"]) for a in ref_program)
        hit = self._last_ref
        if hit is not None and hit[0] == k:
            return hit[2]
        g = self.ex.execute(ref_program)
        n = int(np.count_nonzero(g))
        inter = int(np.count_nonzero(g & self.target)) if self.target is not None else 0
        self._last_ref = (k, ref_program, (g, n, inter))  # the program is kept so ids stay unique
        return self._last_ref[2]

    def _window(self, removed):
        win = None
        for a in removed:
            reg = self.ex.region(a)
            if reg is None:
                continue
            b = [(x.start, x.stop) for x in reg[0]]
            win = b if win is None else [(min(p0, q0), max(p1, q1)) for (p0, p1), (q0, q1) in zip(win, b)]
        return None if win is None else tuple(slice(a, b) for a, b in win)

    def removal_change(self, new_program, ref_program, removed):
        """``(old, new, window, ref_stats)``: the voxels of ``ref_program`` and of ``new_program`` (=
        ``ref_program`` without the extrude/hole actions ``removed``, in their effective forms)
        inside the window those actions cover; nothing outside it can change. ``None`` when the
        removed actions cover no voxel (identical grids)."""
        W = self._window(removed)
        if W is None:
            return None
        stats = self._ref_stats(ref_program)
        return stats[0][W], self.ex.execute_window(new_program, W), W, stats

    def removal_voxels(self, new_program, ref_program, removed) -> int:
        """Number of voxels that change when ``removed`` is taken out (see :meth:`removal_change`)."""
        ch = self.removal_change(new_program, ref_program, removed)
        return 0 if ch is None else int(np.count_nonzero(ch[0] ^ ch[1]))

    def removal_loss(self, new_program, ref_program, removed) -> float:
        """:meth:`loss` of a removal, computed on the window of :meth:`removal_change` only."""
        ch = self.removal_change(new_program, ref_program, removed)
        if ch is None:
            return 0.0
        old, new, W, (_, n_ref, i_ref) = ch
        n_new = n_ref - int(np.count_nonzero(old)) + int(np.count_nonzero(new))
        if self.target is None:
            return int(np.count_nonzero(old ^ new)) / max(n_ref, 1)
        t = self.target[W]
        i_new = i_ref - int(np.count_nonzero(old & t)) + int(np.count_nonzero(new & t))
        u_ref = self.n_target + n_ref - i_ref
        u_new = self.n_target + n_new - i_new
        return (1.0 if u_ref == 0 else i_ref / u_ref) - (1.0 if u_new == 0 else i_new / u_new)

    def loss(self, new_program, ref_program) -> float:
        """Estimated IoU loss of ``new_program`` relative to ``ref_program``."""
        if self.target is not None:
            return self.iou(ref_program) - self.iou(new_program)
        g0, g1 = self.ex.execute(ref_program), self.ex.execute(new_program)
        return int(np.count_nonzero(g0 ^ g1)) / max(int(np.count_nonzero(g0)), 1)


# ====================================================================== pass state

class _State:
    def __init__(self, items, guard: _Guard, screen: _Screen, min_feature: float, budget: float,
                 hints, preferred, log):
        self.items = items
        self.guard = guard
        self.screen = screen
        self.min_feature = min_feature
        self.budget = budget
        self.hints = hints
        self.preferred = preferred or {}
        self.log = log
        self.target_mesh = None
        self.base = None  # exact (or voxel) IoU of the input, computed lazily
        self.cur = None  # IoU of self.items when known
        self.lossless_loss = 0.0  # net loss of stages 1, 2, 3, 5, 6
        self.small_loss = 0.0  # net loss of stage 4
        self.next_id = 0
        self.unproven = False
        self.deadline = None  # perf_counter time after which no evaluation is started
        self.timed_out = False  # True once the stage's time is spent (logged once per stage)
        self.stage = None
        self._dirt_cache = None  # (items, proxy dirt of those items)

    def program(self, items=None) -> list[Action]:
        return _emit(self.items if items is None else items)

    def ensure_base(self):
        if self.base is None:
            self.base = self.guard.iou(self.log["_input_program"])
        if self.cur is None:
            self.cur = self.guard.iou(self.program())
        return self.base

    def dirt_grows(self, new_items, stage: str) -> bool:
        """True when a change of the geometry stages (unify, tidy) would add a sliver or a pair of
        near-coincident faces (decision 0025's defects, estimated on the operations): the pass must
        never make the program dirtier."""
        if stage not in DIRT_CHECKED or self.min_feature <= 0:
            return False
        if self._dirt_cache is None or self._dirt_cache[0] is not self.items:
            self._dirt_cache = (self.items, _proxy_dirt(self.items, self.min_feature))
        return _proxy_dirt(new_items, self.min_feature) > self._dirt_cache[1]

    def try_change(self, new_items, stage: str, ops, note: str, *, small: bool = False) -> bool:
        """Evaluate ``new_items`` and keep them if the guard holds."""
        if self.out_of_time():
            return False
        try:
            prog = _emit(new_items)
        except ValueError:
            return False
        if program_valid(prog) is not None:
            return False
        if self.dirt_grows(new_items, stage):
            return False
        self.ensure_base()
        before = self.cur
        after = self.guard.iou(prog)
        loss = before - after
        if small:
            ok = self.small_loss + loss <= self.budget + 1e-12
        else:
            ok = self.lossless_loss + loss <= LOSSLESS_TOL + 1e-12
        if not ok:
            return False
        if small:
            self.small_loss += loss
        else:
            self.lossless_loss += loss
        self.items = new_items
        self.cur = after
        self.log["changes"].append({"stage": stage, "ops": sorted(int(o) for o in ops), "iou_before": before,
                                    "iou_after": after, "note": note})
        return True

    def apply_proven(self, new_items, stage: str, ops, note: str) -> bool:
        """Keep a change that leaves the solid identical by construction (no evaluation)."""
        try:
            prog = _emit(new_items)
        except ValueError:
            return False
        if program_valid(prog) is not None or self.dirt_grows(new_items, stage):
            return False
        self.items = new_items
        self.unproven = True
        self.log["changes"].append({"stage": stage, "ops": sorted(int(o) for o in ops), "iou_before": self.cur,
                                    "iou_after": self.cur, "note": note + " (identical solid by construction)"})
        return True

    def out_of_time(self) -> bool:
        """True once the time budget is spent, or would be by one more evaluation of the average
        cost: no new evaluations are started (logged once)."""
        if self.deadline is None:
            return False
        g = self.guard
        expected = (g.eval_ms / g.evals) / 1000.0 if g.evals else 0.0  # an evaluation started now ends then
        if time.perf_counter() + expected < self.deadline:
            return False
        if not self.timed_out:
            self.timed_out = True
            self.log["changes"].append({"stage": "budget", "ops": [], "iou_before": None, "iou_after": None,
                                        "note": f"time budget reached in stage {self.stage}: no further "
                                                "candidates evaluated in it"})
        return True

    def new_id(self) -> int:
        self.next_id += 1
        return self.next_id - 1


# ====================================================================== stage 1: merge

def _stage_merge(st: _State) -> None:
    # stop actions carry no geometry
    if any(a.op == "stop" for _, a in st.items):
        ids = [iid for iid, a in st.items if a.op == "stop"]
        st.apply_proven([(i, a) for i, a in st.items if a.op != "stop"], "merge", ids, "removed stop")
    changed = True
    rounds = 0
    while changed and rounds < 50:
        rounds += 1
        changed = _merge_cylinders(st) or _merge_slabs(st) or _cancel_pairs(st)
    _block_fill(st)


def _between_conflict(items, i, j, box, kinds) -> bool:
    """Whether an operation strictly between positions i and j of kind in ``kinds`` ("add"/"cut")
    has a box overlapping ``box``."""
    eff = _effective(items)
    for k in range(i + 1, j):
        iid, a = items[k]
        if iid not in eff:
            continue
        e = eff[iid]
        kind = "add" if _is_add(e) else "cut"
        if kind in kinds and _boxes_overlap(_box(e), box):
            return True
    return False


def _merge_cylinders(st: _State) -> bool:
    items = st.items
    eff = _effective(items)
    for i in range(len(items)):
        ai = eff.get(items[i][0])
        ci = _cyl(ai) if ai is not None else None
        if ci is None:
            continue
        for j in range(i + 1, len(items)):
            aj = eff.get(items[j][0])
            cj = _cyl(aj) if aj is not None else None
            if cj is None or cj[0] != ci[0]:
                continue
            if abs(ci[1] - cj[1]) > 1e-6 or abs(ci[2] - cj[2]) > 1e-6 or abs(ci[3] - cj[3]) > 1e-6:
                continue
            if cj[4] > ci[5] + 1e-6 or ci[4] > cj[5] + 1e-6:
                continue  # ranges neither touch nor overlap
            z0, z1 = min(ci[4], cj[4]), max(ci[5], cj[5])
            plane, cx, cy, r = ci[0], ci[1], ci[2], ci[3]
            if math.isinf(z0) or math.isinf(z1) or ai.op == "hole" or aj.op == "hole":
                p = {"plane": plane, "cx": cx, "cy": cy, "r": r}
                if not (math.isinf(z0) or math.isinf(z1)):
                    p["z0"], p["z1"] = z0, z1
                merged = Action("hole", p)
            else:
                p = copy.deepcopy(ai.params)
                p["z0"], p["z1"] = z0, z1
                merged = Action("extrude", p)
            new = _remove_ids(_replace(items, items[i][0], merged), [items[j][0]])
            note = f"merged coaxial cuts {items[i][0]} and {items[j][0]}"
            if not _between_conflict(items, i, j, _box(merged), ("add",)):
                if st.apply_proven(new, "merge", [items[i][0], items[j][0]], note):
                    return True
            elif st.try_change(new, "merge", [items[i][0], items[j][0]], note):
                return True
    return False


def _merge_slabs(st: _State) -> bool:
    items = st.items
    eff = _effective(items)
    for i in range(len(items)):
        ai = eff.get(items[i][0])
        if ai is None or ai.op != "extrude":
            continue
        for j in range(i + 1, len(items)):
            aj = eff.get(items[j][0])
            if aj is None or aj.op != "extrude":
                continue
            pi, pj = ai.params, aj.params
            if pi["plane"] != pj["plane"] or pi["mode"] != pj["mode"]:
                continue
            if not _num_equal(pi["profile"], pj["profile"], 1e-9):
                continue
            if float(pj["z0"]) > float(pi["z1"]) + 1e-6 or float(pi["z0"]) > float(pj["z1"]) + 1e-6:
                continue
            p = copy.deepcopy(items[i][1].params)
            p["z0"] = min(float(pi["z0"]), float(pj["z0"]))
            p["z1"] = max(float(pi["z1"]), float(pj["z1"]))
            merged = Action("extrude", p)
            new = _remove_ids(_replace(items, items[i][0], merged), [items[j][0]])
            note = f"merged slabs {items[i][0]} and {items[j][0]}"
            other = ("cut",) if pi["mode"] == "add" else ("add",)
            if not _between_conflict(items, i, j, _box(aj), other):
                if st.apply_proven(new, "merge", [items[i][0], items[j][0]], note):
                    return True
            elif st.try_change(new, "merge", [items[i][0], items[j][0]], note):
                return True
    return False


def _same_prism(a: Action, b: Action) -> bool:
    ca, cb = _cyl(a), _cyl(b)
    if a.op == "hole" or b.op == "hole":
        if ca is None or cb is None:
            return False
        return ca[0] == cb[0] and all(abs(x - y) <= 1e-6 or (math.isinf(x) and x == y) for x, y in zip(ca[1:], cb[1:]))
    if a.op == "extrude" and b.op == "extrude":
        return (a.params["plane"] == b.params["plane"] and _num_equal(a.params["profile"], b.params["profile"])
                and abs(float(a.params["z0"]) - float(b.params["z0"])) <= 1e-9
                and abs(float(a.params["z1"]) - float(b.params["z1"])) <= 1e-9)
    return False


def _cancel_pairs(st: _State) -> bool:
    items = st.items
    eff = _effective(items)
    order = [iid for iid, _ in items if iid in eff]
    for x in range(len(order)):
        ai = eff[order[x]]
        for y in range(x + 1, len(order)):
            aj = eff[order[y]]
            if _is_add(ai) == _is_add(aj) or not _same_prism(ai, aj):
                continue
            if ai.op == "hole" and (ai.params.get("z0") is None):
                continue  # a through hole has no fixed prism
            new = _remove_ids(items, [order[x], order[y]])
            if not any(iid in eff for iid, _ in new):
                continue
            note = f"removed {order[x]} and {order[y]}: one undoes the other"
            box = _box(ai)
            # add then identical cut: safe when no other addition before the cut touches the prism
            pos_j = [k for k, (iid, _) in enumerate(items) if iid == order[y]][0]
            safe = _is_add(ai) and not any(
                _is_add(eff[iid]) and iid != order[x] and _boxes_overlap(_box(eff[iid]), box)
                for iid, _ in items[:pos_j] if iid in eff)
            if safe:
                if st.apply_proven(new, "merge", [order[x], order[y]], note):
                    return True
            elif st.try_change(new, "merge", [order[x], order[y]], note):
                return True
    return False


# ---------------------------------------------------------------------- block fill

def _block_fill(st: _State) -> None:
    """Replace three or more additions by one block plus fitted cuts when that is shorter."""
    items = st.items
    eff = _effective(items)
    adds = [iid for iid, a in items if iid in eff and _is_add(eff[iid])]
    if len(adds) < 3 or st.guard.mode != "exact" or st.out_of_time():
        return
    lo = np.min([_box(eff[i])[0] for i in adds], axis=0)
    hi = np.max([_box(eff[i])[1] for i in adds], axis=0)
    big = max(adds, key=lambda i: _prism_volume(eff[i]))
    plane = eff[big].params["plane"]
    ua, va, na = PLANE_AXES[plane]
    block = Action("extrude", {"plane": plane, "profile": {
        "type": "rect", "cx": float((lo[ua] + hi[ua]) / 2), "cy": float((lo[va] + hi[va]) / 2),
        "w": float(hi[ua] - lo[ua]), "h": float(hi[va] - lo[va])}, "z0": float(lo[na]), "z1": float(hi[na]),
        "mode": "add"})
    bid = st.new_id()
    rest = [(iid, a) for iid, a in items if not (iid in eff and _is_add(eff[iid]))
            and not (a.op == "fillet" and int(a.params["step"]) in adds)]
    trial = [(bid, block)] + rest
    try:
        cur_prog = st.program()
        trial_prog = _emit(trial)
    except ValueError:
        return
    if program_valid(trial_prog) is not None:
        return
    # holes the target has (concave cylinders of the mesh hints) that no remaining cut makes
    hints = st.hints
    if hints is None and st.target_mesh is not None:
        try:
            from .mesh_hints import extract_hints

            hints = st.hints = extract_hints(st.target_mesh)
        except Exception:  # noqa: BLE001 - no hints, no hole proposals
            hints = None
    span = float(np.max(hi - lo))
    holes = []
    existing = [c for c in (_cyl(a) for _, a in rest) if c is not None]
    for h in (hints or {}).get("cylinders") or []:
        try:
            axis, cu, cv, r = int(h["axis"]), float(h["cu"]), float(h["cv"]), float(h["r"])
            n0, n1 = float(h["n0"]), float(h["n1"])
        except (KeyError, TypeError, ValueError):
            continue
        if not h.get("concave") or float(h.get("area_frac", 1.0)) < 0.5 or r <= 0:
            continue
        plane = NORMAL_TO_PLANE[axis]
        tol = max(0.05 * r, 1e-3 * span)
        if any(c[0] == plane and abs(c[1] - cu) <= tol and abs(c[2] - cv) <= tol and abs(c[3] - r) <= tol
               for c in existing):
            continue
        p = {"plane": plane, "cx": cu, "cy": cv, "r": r}
        if not (n0 <= lo[axis] + 1e-3 * span and n1 >= hi[axis] - 1e-3 * span):
            p["z0"], p["z1"] = n0, n1
        holes.append(Action("hole", p))
    holes = _merge_fitted(holes, lo, hi)
    if len(holes) + 1 >= len(adds):
        return
    base = [(bid, block)] + [(st.new_id(), h) for h in holes]
    try:
        trial_prog = _emit(base + rest)
    except ValueError:
        return
    # what is still in excess of the target must be boxes or cylinders
    pieces = st.guard.extra_pieces(trial_prog)
    vpart = max(st.guard.part_volume(cur_prog), 1e-9)
    cuts = []
    for lo_c, hi_c, vc in sorted(pieces, key=lambda t: -t[2]):
        if vc < 2e-4 * vpart:
            continue
        f = _fit_cut(lo_c, hi_c, vc)
        if f is None or len(holes) + len(cuts) + 2 >= len(adds) or _min_dim(f, f) < st.min_feature:
            return  # not explained by a cut, too many cuts, or the cut would be a sliver
        cuts.append(f)
    cuts = _merge_fitted(cuts, lo, hi)
    if len(holes) + len(cuts) + 1 >= len(adds):
        return
    new = base + [(st.new_id(), c) for c in cuts] + rest
    st.try_change(new, "merge", adds, f"block: {len(adds)} additions -> 1 block and {len(holes) + len(cuts)} cuts")


def _fit_cut(lo, hi, vol):
    """A rect cut or a hole that fills a piece's bounding box (exactly or as a cylinder)."""
    d = hi - lo
    if np.any(d <= 0):
        return None
    fill = vol / float(np.prod(d))
    if fill >= 0.97:
        a = int(np.argmin(d))
        plane = NORMAL_TO_PLANE[a]
        ua, va, na = PLANE_AXES[plane]
        return Action("extrude", {"plane": plane, "profile": {
            "type": "rect", "cx": float((lo[ua] + hi[ua]) / 2), "cy": float((lo[va] + hi[va]) / 2),
            "w": float(d[ua]), "h": float(d[va])}, "z0": float(lo[na]), "z1": float(hi[na]), "mode": "cut"})
    best = None
    for a in range(3):
        plane = NORMAL_TO_PLANE[a]
        ua, va, na = PLANE_AXES[plane]
        su, sv = d[ua], d[va]
        if abs(su - sv) > 0.12 * max(su, sv):
            continue
        r = (su + sv) / 4.0
        cyl_fill = vol / (math.pi * r * r * d[na])
        if not 0.6 <= cyl_fill <= 1.05:
            continue
        score = abs(1.0 - cyl_fill)
        if best is None or score < best[0]:
            best = (score, Action("hole", {"plane": plane, "cx": float((lo[ua] + hi[ua]) / 2),
                                           "cy": float((lo[va] + hi[va]) / 2), "r": float(r),
                                           "z0": float(lo[na]), "z1": float(hi[na])}))
    return None if best is None else best[1]


def _merge_fitted(cuts, plo, phi):
    """Coaxial fitted holes of equal radius become one; a hole spanning the part becomes through-all."""
    out = []
    for c in cuts:
        merged = False
        if c.op == "hole":
            for k, o in enumerate(out):
                if o.op != "hole" or o.params["plane"] != c.params["plane"]:
                    continue
                tol = 0.05 * max(float(o.params["r"]), float(c.params["r"]))
                if (abs(o.params["cx"] - c.params["cx"]) <= tol and abs(o.params["cy"] - c.params["cy"]) <= tol
                        and abs(o.params["r"] - c.params["r"]) <= tol):
                    p = dict(o.params)
                    p["cx"] = (o.params["cx"] + c.params["cx"]) / 2
                    p["cy"] = (o.params["cy"] + c.params["cy"]) / 2
                    p["r"] = (o.params["r"] + c.params["r"]) / 2
                    z0 = min(o.params.get("z0", -_INF), c.params.get("z0", -_INF))
                    z1 = max(o.params.get("z1", _INF), c.params.get("z1", _INF))
                    p.pop("z0", None)
                    p.pop("z1", None)
                    if not (math.isinf(z0) or math.isinf(z1)):
                        p["z0"], p["z1"] = z0, z1
                    out[k] = Action("hole", p)
                    merged = True
                    break
        if not merged:
            out.append(c)
    res = []
    for c in out:
        if c.op == "hole" and c.params.get("z0") is not None:
            na = PLANE_AXES[c.params["plane"]][2]
            tol = 1e-3 * float(np.max(phi - plo))
            if c.params["z0"] <= plo[na] + tol and c.params["z1"] >= phi[na] - tol:
                p = {k: v for k, v in c.params.items() if k not in ("z0", "z1")}
                c = Action("hole", p)
        res.append(c)
    return res


# ====================================================================== stage 2: drop

def _structural_noop_cut(items, k) -> bool:
    """A cut whose box touches no earlier addition removes nothing."""
    eff = _effective(items)
    iid, a = items[k]
    if iid not in eff or not _is_cut(eff[iid]):
        return False
    box = _box(eff[iid])
    return not any(_is_add(eff[j]) and _boxes_overlap(_box(eff[j]), box) for j, _ in items[:k] if j in eff)


def _removed_eff(items, ids) -> list[Action]:
    """Effective extrude/hole actions whose voxels can change when the items ``ids`` are removed
    (a fillet's removal changes its extrude)."""
    eff = _effective(items)
    byid = dict(items)
    out = []
    for i in ids:
        a = byid.get(i)
        if a is None:
            continue
        j = int(a.params["step"]) if a.op == "fillet" else i
        if j in eff:
            out.append(eff[j])
    return out


def _drop_loss(st: _State, new_items, ids, ref_prog) -> float:
    return st.screen.removal_loss(_emit(new_items), ref_prog, _removed_eff(st.items, ids))


def _stage_drop(st: _State) -> None:
    evals = 0
    # cuts that touch nothing: identical solid without them
    k = 0
    while k < len(st.items):
        if _structural_noop_cut(st.items, k):
            iid = st.items[k][0]
            new = _remove_ids(st.items, [iid])
            if any(_is_add(a) for _, a in new) and st.apply_proven(new, "drop", [iid], f"removed {iid}: cuts nothing"):
                continue
        k += 1
    if not st.screen.ok or len(st.items) <= 1:
        return
    prog = st.program()
    losses = {}
    for iid, a in st.items:
        if a.op not in ("extrude", "hole", "fillet"):
            continue
        new = _remove_ids(st.items, [iid])
        if not any(_is_add(x) for _, x in new):
            continue
        try:
            losses[iid] = _drop_loss(st, new, [iid], prog)
        except ValueError:
            continue
    # Long programs (where the loop chased small gains) get exact evaluations for every operation
    # with a modest estimated effect: on thin parts the coarse screen cannot tell.
    tol = LONG_SCREEN_TOL if len(st.items) >= LONG_PROGRAM else SCREEN_TOL
    for _, iid in sorted((l, iid) for iid, l in losses.items() if l <= tol):
        if evals >= MAX_DROP_EVALS or st.out_of_time():
            break
        if iid not in {i for i, _ in st.items}:
            continue
        new = _remove_ids(st.items, [iid])
        try:
            if _drop_loss(st, new, [iid], st.program()) > tol:
                continue
        except ValueError:
            continue
        evals += 1
        st.try_change(new, "drop", [iid], f"removed {iid}: no effect on the accuracy")
    # pairs that only matter together: small individual effect, overlapping boxes
    present = {i for i, _ in st.items}
    eff = _effective(st.items)

    def box_of(i):
        a = dict(st.items)[i]
        return _box(eff[int(a.params["step"])] if a.op == "fillet" else eff[i])

    cand = sorted((l, iid) for iid, l in losses.items() if iid in present and l <= 0.05)[:10]
    pairs = []
    for x in range(len(cand)):
        for y in range(x + 1, len(cand)):
            a, b = cand[x][1], cand[y][1]
            if _boxes_overlap(box_of(a), box_of(b), eps=-1e-6):
                pairs.append((cand[x][0] + cand[y][0], a, b))
    pairs.sort()
    screened = 0
    for _, a, b in pairs:
        if evals >= MAX_DROP_EVALS or screened >= 40 or st.out_of_time():
            break
        present = {i for i, _ in st.items}
        if a not in present or b not in present:
            continue
        new = _remove_ids(st.items, [a, b])
        if not any(_is_add(x) for _, x in new):
            continue
        screened += 1
        try:
            if _drop_loss(st, new, [a, b], st.program()) > tol:
                continue
        except ValueError:
            continue
        evals += 1
        st.try_change(new, "drop", [a, b], f"removed {a} and {b} together: no effect on the accuracy")


# ====================================================================== stage 3: unify

def _faces(items):
    """Faces along world axes: list of (axis, value, id, key) with key naming the number to set."""
    eff = _effective(items)
    out = []
    for iid, a in items:
        if iid not in eff:
            continue
        e = eff[iid]
        p = e.params
        ua, va, na = PLANE_AXES[p["plane"]]
        if e.op == "extrude":
            out.append((na, float(p["z0"]), iid, ("z0",)))
            out.append((na, float(p["z1"]), iid, ("z1",)))
            pr = p["profile"]
            if pr["type"] == "rect" and not float(pr.get("rot", 0.0) or 0.0):
                cx, cy, w, h = float(pr["cx"]), float(pr["cy"]), float(pr["w"]), float(pr["h"])
                out += [(ua, cx - w / 2, iid, ("u0",)), (ua, cx + w / 2, iid, ("u1",)),
                        (va, cy - h / 2, iid, ("v0",)), (va, cy + h / 2, iid, ("v1",))]
            elif pr["type"] == "polygon":
                # a face only where an edge is parallel to the axis (both ends share the coordinate)
                pts = [(float(q[0]), float(q[1])) for q in pr["points"]]
                edges = list(zip(pts, pts[1:] + pts[:1]))
                us = sorted({a[0] for a, b in edges if a[0] == b[0]})
                vs = sorted({a[1] for a, b in edges if a[1] == b[1]})
                out += [(ua, u, iid, ("pu", u)) for u in us] + [(va, v, iid, ("pv", v)) for v in vs]
        elif e.op == "hole" and p.get("z0") is not None and p.get("z1") is not None:
            out.append((na, float(p["z0"]), iid, ("z0",)))
            out.append((na, float(p["z1"]), iid, ("z1",)))
    return out


def _set_faces(action: Action, sets: dict) -> Action | None:
    """Set faces of one action: ``sets`` maps keys of :func:`_faces` to new values."""
    p = copy.deepcopy(action.params)
    if "z0" in [k[0] for k in sets] or "z1" in [k[0] for k in sets]:
        for k, v in sets.items():
            if k[0] in ("z0", "z1"):
                p[k[0]] = float(v)
    pr = p.get("profile")
    if pr is not None and pr["type"] == "rect":
        cx, cy, w, h = float(pr["cx"]), float(pr["cy"]), float(pr["w"]), float(pr["h"])
        u0, u1, v0, v1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        u0 = sets.get(("u0",), u0)
        u1 = sets.get(("u1",), u1)
        v0 = sets.get(("v0",), v0)
        v1 = sets.get(("v1",), v1)
        if any(k[0] in ("u0", "u1", "v0", "v1") for k in sets):
            pr["cx"], pr["w"] = (u0 + u1) / 2, u1 - u0
            pr["cy"], pr["h"] = (v0 + v1) / 2, v1 - v0
    elif pr is not None and pr["type"] == "polygon":
        for k, v in sets.items():
            if k[0] in ("pu", "pv"):
                c = 0 if k[0] == "pu" else 1
                for q in pr["points"]:
                    if abs(float(q[c]) - k[1]) <= 1e-12:
                        q[c] = float(v)
    a = Action(action.op, p)
    try:
        REGISTRY.validate(a)
    except ValueError:
        return None
    return a


def _stage_unify(st: _State) -> None:
    mf = st.min_feature
    if mf > 0:
        faces = _faces(st.items)
        eff = _effective(st.items)
        vol = {iid: _prism_volume(a) for iid, a in eff.items()}
        for axis in range(3):
            fs = sorted((f for f in faces if f[0] == axis), key=lambda f: f[1])
            clusters, cur = [], []
            for f in fs:
                if cur and f[1] - cur[0][1] >= mf:
                    clusters.append(cur)
                    cur = []
                cur.append(f)
            if cur:
                clusters.append(cur)
            for cl in clusters:
                vals = [f[1] for f in cl]
                if max(vals) - min(vals) <= 1e-9 or len({f[2] for f in cl}) < 2:
                    continue
                ids = [f[2] for f in cl]
                if len(ids) != len(set(ids)):
                    continue  # two faces of one operation: a sliver, left to stage 4
                hint = [h for h in _hint_planes(st.hints, axis) if min(vals) - TIDY_TOL <= h <= max(vals) + TIDY_TOL]
                if hint:
                    target = min(hint, key=lambda h: min(abs(h - v) for v in vals))
                else:
                    target = max(cl, key=lambda f: (vol.get(f[2], 0.0), -f[2]))[1]
                _apply_face_sets(st, cl, target, f"faces along {'xyz'[axis]} near {target:.3f} set to one value")
    _unify_radii(st)
    _unify_depths(st)
    # faces that now coincide can make slabs touch or holes line up: merge again
    n0 = len(st.log["changes"])
    rounds = 0
    while rounds < 50 and (_merge_cylinders(st) or _merge_slabs(st)):
        rounds += 1
    for c in st.log["changes"][n0:]:
        c["note"] += " (after unify)"


def _apply_face_sets(st, faces, target, note) -> bool:
    by_id: dict = {}
    for _, v, iid, key in faces:
        if abs(v - target) > 1e-12:
            by_id.setdefault(iid, {})[key] = target
    if not by_id:
        return False
    new = list(st.items)
    for k, (iid, a) in enumerate(new):
        if iid in by_id:
            if a.op not in ("extrude", "hole"):
                return False
            na = _set_faces(a, by_id[iid])
            if na is None:
                return False
            new[k] = (iid, na)
    return st.try_change(new, "unify", list(by_id), note)


def _radius_of(a: Action):
    if a.op == "hole":
        return float(a.params["r"])
    if a.op == "extrude" and a.params["profile"]["type"] == "circle":
        return float(a.params["profile"]["r"])
    return None


def _with_radius(a: Action, r: float) -> Action:
    p = copy.deepcopy(a.params)
    if a.op == "hole":
        p["r"] = float(r)
    else:
        p["profile"]["r"] = float(r)
    return Action(a.op, p)


def _clusters_1d(vals: list[tuple[float, int]], tol: float):
    vals = sorted(vals)
    out, cur = [], []
    for v, iid in vals:
        if cur and v - cur[0][0] > tol:
            out.append(cur)
            cur = []
        cur.append((v, iid))
    if cur:
        out.append(cur)
    return out


def _unify_radii(st: _State) -> None:
    rs = [(r, iid) for iid, a in st.items for r in [_radius_of(a)] if r is not None]
    pref_d = [float(x) for x in (st.preferred.get("diameter") or [])]
    hint_r = _hint_radii(st.hints)
    for cl in _clusters_1d(rs, TIDY_TOL):
        vals = [v for v, _ in cl]
        if len(cl) < 2 or max(vals) - min(vals) <= 1e-9:
            continue
        cands = [d / 2 for d in pref_d if min(vals) - TIDY_TOL <= d / 2 <= max(vals) + TIDY_TOL]
        cands += [h for h in hint_r if min(vals) - TIDY_TOL <= h <= max(vals) + TIDY_TOL]
        if cands:
            target = min(cands, key=lambda c: sum(abs(c - v) for v in vals))
        else:
            counts: dict = {}
            for v in vals:
                counts[round(v, 9)] = counts.get(round(v, 9), 0) + 1
            target = max(counts, key=lambda v: (counts[v], v))
        ids = {iid for _, iid in cl}
        new = [(iid, _with_radius(a, target) if iid in ids else a) for iid, a in st.items]
        st.try_change(new, "unify", ids, f"{len(ids)} radii set to {target:.4f}")


def _depth_items(items):
    """Bounded cylindrical cuts and blind cut extrudes: (depth, id)."""
    out = []
    for iid, a in items:
        if a.op == "hole" and a.params.get("z0") is not None and a.params.get("z1") is not None:
            out.append((float(a.params["z1"]) - float(a.params["z0"]), iid))
        elif a.op == "extrude" and a.params["mode"] == "cut":
            out.append((float(a.params["z1"]) - float(a.params["z0"]), iid))
    return out


def _stage_set_depth(items, iid, depth, faces_by_axis) -> Action | None:
    a = dict(items)[iid]
    p = copy.deepcopy(a.params)
    na = PLANE_AXES[p["plane"]][2]
    others = [v for (ax, v, j, _) in faces_by_axis if ax == na and j != iid]
    z0, z1 = float(p["z0"]), float(p["z1"])
    on1 = any(abs(v - z1) <= 1e-6 for v in others)
    on0 = any(abs(v - z0) <= 1e-6 for v in others)
    if on1 or not on0:
        p["z0"] = z1 - depth
    else:
        p["z1"] = z0 + depth
    na_ = Action(a.op, p)
    try:
        REGISTRY.validate(na_)
    except ValueError:
        return None
    return na_


def _unify_depths(st: _State) -> None:
    faces = _faces(st.items)
    for cl in _clusters_1d(_depth_items(st.items), TIDY_TOL):
        vals = [v for v, _ in cl]
        if len(cl) < 2 or max(vals) - min(vals) <= 1e-9:
            continue
        pref = [float(x) for x in (st.preferred.get("depth") or [])
                if min(vals) - TIDY_TOL <= float(x) <= max(vals) + TIDY_TOL]
        if pref:
            target = min(pref, key=lambda c: sum(abs(c - v) for v in vals))
        else:
            counts: dict = {}
            for v in vals:
                counts[round(v, 9)] = counts.get(round(v, 9), 0) + 1
            target = max(counts, key=lambda v: (counts[v], v))
        new = list(st.items)
        ids = []
        ok = True
        for k, (iid, a) in enumerate(new):
            if iid in {i for _, i in cl}:
                na = _stage_set_depth(st.items, iid, target, faces)
                if na is None:
                    ok = False
                    break
                new[k] = (iid, na)
                ids.append(iid)
        if ok:
            st.try_change(new, "unify", ids, f"{len(ids)} depths set to {target:.4f}")


def _proxy_dirt(items, mf: float) -> int:
    """Slivers plus pairs of operations with parallel faces closer than ``mf`` (and further apart
    than ``COINCIDENT_EPS``) that overlap in projection: an estimate, on the operations alone, of
    the ``sliver_ops`` and ``near_coincident`` counts of ``cleanliness.cleanliness_report``."""
    eff = _effective(items)
    n = 0
    for iid, a in items:
        ref = eff.get(int(a.params["step"])) if a.op == "fillet" else eff.get(iid)
        if ref is not None and a.op in ("extrude", "hole", "fillet") and _min_dim(a, ref) < mf:
            n += 1
    boxes = {}
    for iid, e in eff.items():
        lo, hi = _box(e)
        boxes[iid] = (np.maximum(lo, -1e12), np.minimum(hi, 1e12))
    pairs = set()
    faces = _faces(items)
    for axis in range(3):
        fs = sorted((f for f in faces if f[0] == axis), key=lambda f: f[1])
        others = [x for x in range(3) if x != axis]
        for i, (_, v, a_id, _) in enumerate(fs):
            for _, w, b_id, _ in fs[i + 1:]:
                if w - v >= mf:
                    break
                if b_id == a_id or w - v <= COINCIDENT_EPS:
                    continue
                (alo, ahi), (blo, bhi) = boxes[a_id], boxes[b_id]
                if all(alo[o] <= bhi[o] + mf and blo[o] <= ahi[o] + mf for o in others):
                    pairs.add((min(a_id, b_id), max(a_id, b_id)))
    return n + len(pairs)


# ====================================================================== stage 4: small features

def _min_dim(a: Action, eff: Action) -> float:
    p = eff.params
    if a.op == "fillet":
        return float(a.params["r"])
    if eff.op == "hole":
        d = 2 * float(p["r"])
        if p.get("z0") is not None and p.get("z1") is not None:
            d = min(d, float(p["z1"]) - float(p["z0"]))
        return d
    pr = p["profile"]
    t = pr["type"]
    depth = float(p["z1"]) - float(p["z0"])
    if t == "rect":
        return min(depth, float(pr["w"]), float(pr["h"]))
    if t == "circle":
        return min(depth, 2 * float(pr["r"]))
    pts = np.asarray(pr["points"], dtype=np.float64)
    return min(depth, _polygon_min_width(pts))


def _polygon_min_width(pts: np.ndarray) -> float:
    """Smallest width of a polygon over the directions of its edge normals (rotating calipers on
    the vertices; for concave polygons a lower bound of nothing, an upper bound of the thinnest arm)."""
    n = len(pts)
    best = float(np.max(pts.max(0) - pts.min(0)))
    for i in range(n):
        d = pts[(i + 1) % n] - pts[i]
        L = float(np.hypot(*d))
        if L <= 0:
            continue
        nrm = np.array([-d[1], d[0]]) / L
        proj = pts @ nrm
        best = min(best, float(proj.max() - proj.min()))
    return best


def _stage_small(st: _State) -> None:
    mf = st.min_feature
    if mf <= 0 or not st.items:
        return
    eff = _effective(st.items)
    cands = []
    prog = st.program()
    part_vol = None
    g0 = st.screen.grid(prog) if st.screen.ok else None
    n_part = int(np.count_nonzero(g0)) if g0 is not None else 0
    for iid, a in st.items:
        if a.op not in ("extrude", "hole", "fillet"):
            continue
        ref = eff.get(int(a.params["step"])) if a.op == "fillet" else eff.get(iid)
        if ref is None:
            continue
        sliver = _min_dim(a, ref) < mf
        tiny = False
        key = 0.0
        if g0 is not None:
            new = _remove_ids(st.items, [iid])
            try:
                nd = st.screen.removal_voxels(_emit(new), prog, _removed_eff(st.items, [iid]))
            except ValueError:
                continue
            key = nd
            tiny = nd <= max(2, 10 * TINY_FRAC * n_part)  # coarse: confirmed exactly below
        if sliver or tiny:
            cands.append((key, iid, sliver))
    cands.sort()
    for _, iid, sliver in cands:
        if iid not in {i for i, _ in st.items}:
            continue
        new = _remove_ids(st.items, [iid])
        if not any(_is_add(x) for _, x in new):
            continue
        try:
            new_prog = _emit(new)
        except ValueError:
            continue
        cur_prog = st.program()
        vol = bbox = None
        if st.out_of_time():
            break
        if not sliver:  # tiny: confirm the own effect is below 0.02 % of the part volume
            if part_vol is None:
                part_vol = max(st.guard.part_volume(cur_prog), 1e-12)
            vol, bbox = st.guard.effect(cur_prog, new_prog)
            if vol >= TINY_FRAC * part_vol:
                continue
        a = dict(st.items)[iid]
        label = action_label(a)
        if st.try_change(new, "small", [iid], f"removed {'sliver' if sliver else 'tiny'} {label}", small=True):
            if vol is None:
                vol, bbox = st.guard.effect(cur_prog, new_prog)
            st.log["removed_small"].append({"op": int(iid), "label": label, "volume_mm3": float(vol),
                                            "bbox": bbox, "action": a.to_dict(),
                                            "reason": "sliver" if sliver else "tiny"})


# ====================================================================== stage 5: order

def _stage_order(st: _State) -> None:
    items = st.items
    eff = _effective(items)
    units = []  # [ [items of one op + its fillets] ]
    fillets: dict = {}
    for iid, a in items:
        if a.op == "fillet":
            fillets.setdefault(int(a.params["step"]), []).append((iid, a))
    for iid, a in items:
        if a.op == "fillet":
            continue
        units.append([(iid, a)] + fillets.get(iid, []))
    # bubble each addition earlier past cuts that cannot touch it
    moved = []
    for k in range(len(units)):
        head = units[k][0]
        if head[0] not in eff or not _is_add(eff[head[0]]):
            continue
        box = _box(eff[head[0]])
        j = k
        while j > 0:
            prev = units[j - 1][0]
            if prev[0] not in eff or _is_add(eff[prev[0]]):
                break
            if _boxes_overlap(_box(eff[prev[0]]), box, eps=-1e-7):
                break
            units[j - 1], units[j] = units[j], units[j - 1]
            j -= 1
        if j != k:
            moved.append(head[0])
    new = [it for u in units for it in u]
    if [i for i, _ in new] != [i for i, _ in items]:
        note = f"additions {moved} moved before cuts that do not touch them" if moved else "fillets follow their extrude"
        st.apply_proven(new, "order", moved or [i for i, a in items if a.op == "fillet"], note)


# ====================================================================== stage 6: tidy

def _tidy_value(v: float, prefs=()) -> float | None:
    best = None
    for c in prefs:
        if abs(v - c) <= TIDY_TOL + 1e-12 and abs(v - c) > 1e-9:
            if best is None or abs(v - c) < abs(v - best):
                best = c
    if best is not None:
        return float(best)
    g = round(v / GRID) * GRID
    if abs(v - g) <= TIDY_TOL + 1e-12 and abs(v - g) > 1e-9:
        return float(g)
    return None


def _tidy_action(a: Action, preferred: dict) -> Action:
    p = copy.deepcopy(a.params)
    pd = [float(x) / 2 for x in (preferred.get("diameter") or [])]
    pf = [float(x) for x in (preferred.get("fillet_r") or [])]
    pl = [float(x) for x in (preferred.get("length") or [])]
    pdep = [float(x) for x in (preferred.get("depth") or [])]

    def t(v, prefs=()):
        nv = _tidy_value(float(v), prefs)
        return v if nv is None else nv

    if a.op == "fillet":
        p["r"] = t(p["r"], pf)
    elif a.op == "hole":
        p["cx"], p["cy"] = t(p["cx"]), t(p["cy"])
        p["r"] = t(p["r"], pd)
        if p.get("z0") is not None and p.get("z1") is not None:
            p["z0"], p["z1"] = t(p["z0"]), t(p["z1"])
            d = float(p["z1"]) - float(p["z0"])
            nd = _tidy_value(d, pdep)
            if nd is not None and pdep:
                p["z0"] = float(p["z1"]) - nd
    elif a.op == "extrude":
        pr = p["profile"]
        p["z0"], p["z1"] = t(p["z0"]), t(p["z1"])
        if pr["type"] == "rect":
            pr["cx"], pr["cy"] = t(pr["cx"]), t(pr["cy"])
            pr["w"], pr["h"] = t(pr["w"], pl), t(pr["h"], pl)
            if pr.get("corner_r"):
                pr["corner_r"] = t(pr["corner_r"], pf)
        elif pr["type"] == "circle":
            pr["cx"], pr["cy"] = t(pr["cx"]), t(pr["cy"])
            pr["r"] = t(pr["r"], pd)
        else:
            pr["points"] = [[t(x), t(y)] for x, y in pr["points"]]
            if pr.get("corner_r"):
                pr["corner_r"] = t(pr["corner_r"], pf)
    return Action(a.op, p)


def _stage_tidy(st: _State) -> None:
    changed = []
    new = []
    for iid, a in st.items:
        if a.op == "stop":
            new.append((iid, a))
            continue
        na = _tidy_action(a, st.preferred)
        if na.key() != a.key():
            try:
                REGISTRY.validate(na)
            except ValueError:
                na = a
        if na.key() != a.key():
            changed.append(iid)
        new.append((iid, na))
    if not changed:
        return
    if st.try_change(new, "tidy", changed, f"{len(changed)} operations: numbers set to round values"):
        return
    for n_eval, iid in enumerate(changed):
        if n_eval >= MAX_TIDY_EVALS:
            break
        one = [(i, na if i == iid else a) for (i, a), (_, na) in zip(st.items, new)]
        st.try_change(one, "tidy", [iid], f"operation {iid}: numbers set to round values")


# ====================================================================== the pass

_STAGE_FUNCS = (("merge", _stage_merge), ("drop", _stage_drop), ("unify", _stage_unify),
                ("small", _stage_small), ("order", _stage_order), ("tidy", _stage_tidy))


def cleanup_program(program, target_mesh, *, min_feature: float | None = None, simplify_budget: float = 1e-3,
                    hints: dict | None = None, preferred: dict | None = None, voxel_ctx=None, judge=None,
                    stages=STAGES, time_budget_ms: float | None = TIME_BUDGET_MS):
    """Clean a finished program under an accuracy guard (decision 0026, contract K4).

    ``program``: list of :class:`Action` (or action dicts); ``target_mesh``: the target in the
    program's frame; ``min_feature``: ``None`` = ``max(0.4, 0.004 * bbox diagonal)`` of the target,
    0 turns stage 4 off; ``simplify_budget``: IoU loss allowed to stage 4; ``hints``: mesh hints
    (``mesh_hints.extract_hints``); ``preferred``: ``{"diameter": [...], "depth": [...],
    "fillet_r": [...], "length": [...]}``; ``voxel_ctx``: ``(target_grid, origin, pitch)``, used for
    the voxel screen and, when the target is not a valid manifold, for the guard; ``judge``: an
    optional ``mesh_kernel.ExactJudge`` of the same target to share its caches; ``stages``: the
    stages to run (default all six); ``time_budget_ms``: no new candidate is evaluated after this
    (``None``: no limit); the final check of the result is always made.

    Returns ``(program, log)``; ``log`` has ``changes``, ``removed_small``, ``iou_before``,
    ``iou_after``, ``ops_before``, ``ops_after``, ``program_before``, ``guard`` (``"exact"`` or
    ``"voxel"``), ``ms``, ``evals`` and ``min_feature``. Never raises.
    """
    t0 = time.perf_counter()
    log: dict[str, Any] = {"changes": [], "removed_small": [], "iou_before": None, "iou_after": None,
                           "ops_before": 0, "ops_after": 0, "program_before": [], "guard": None, "ms": 0.0,
                           "evals": 0, "min_feature": None}
    try:
        prog_in = [_as_action(a) for a in program]
    except Exception as e:  # noqa: BLE001
        log["changes"].append({"stage": "input", "ops": [], "iou_before": None, "iou_after": None,
                               "note": f"not a program ({type(e).__name__}: {e}); returned unchanged"})
        log["ms"] = (time.perf_counter() - t0) * 1000.0
        return list(program) if isinstance(program, (list, tuple)) else program, log
    log["ops_before"] = log["ops_after"] = len(prog_in)
    log["program_before"] = [a.to_dict() for a in prog_in]
    out = list(prog_in)
    try:
        out = _run(prog_in, target_mesh, log, min_feature, simplify_budget, hints, preferred, voxel_ctx, judge,
                   stages, None if time_budget_ms is None else t0 + float(time_budget_ms) / 1000.0)
    except Exception as e:  # noqa: BLE001 - the pass never loses the program
        log["changes"].append({"stage": "pass", "ops": [], "iou_before": None, "iou_after": None,
                               "note": f"clean-up failed ({type(e).__name__}: {e}); program returned unchanged"})
        out = list(prog_in)
    if program_valid(out) is not None:
        out = list(prog_in)
    log.pop("_input_program", None)
    log["ops_after"] = len(out)
    log["ms"] = (time.perf_counter() - t0) * 1000.0
    return out, log


def _run(prog_in, target_mesh, log, min_feature, budget, hints, preferred, voxel_ctx, judge, stages, deadline=None):
    log["_input_program"] = prog_in
    bad = program_valid(prog_in)
    if bad is not None:
        log["changes"].append({"stage": "input", "ops": [], "iou_before": None, "iou_after": None,
                               "note": f"input program is not valid ({bad}); returned unchanged"})
        return list(prog_in)
    if not prog_in:
        return []
    guard = _Guard(target_mesh, voxel_ctx, judge)
    log["guard"] = guard.mode
    if min_feature is None:
        if target_mesh is not None and len(getattr(target_mesh, "faces", [])):
            min_feature = default_min_feature(np.asarray(target_mesh.bounds))
        elif voxel_ctx is not None:
            g, o, p = voxel_ctx
            min_feature = default_min_feature([o, np.asarray(o) + np.asarray(np.shape(g)) * float(p)])
        else:
            min_feature = 0.4
    min_feature = max(0.0, float(min_feature))
    log["min_feature"] = min_feature
    screen = _Screen(target_mesh, voxel_ctx, prog_in)
    st = _State(_to_items(prog_in), guard, screen, min_feature, max(0.0, float(budget)), hints, preferred, log)
    st.next_id = len(prog_in)
    st.deadline = deadline
    st.target_mesh = target_mesh
    if judge is not None and getattr(judge, "ok", False):
        st.ensure_base()
    snapshots = [(None, list(st.items), 0.0, 0.0)]
    for name, fn in _STAGE_FUNCS:
        if name not in stages:
            continue
        before = (list(st.items), st.cur, st.lossless_loss, st.small_loss, len(log["changes"]),
                  len(log["removed_small"]))
        if deadline is not None:  # each stage may spend a share of what is left, so later stages get time
            now = time.perf_counter()
            st.deadline = min(deadline, now + STAGE_SHARE.get(name, 1.0) * max(0.0, deadline - now))
            st.timed_out = False
        st.stage = name
        try:
            fn(st)
        except Exception as e:  # noqa: BLE001 - skip the stage, keep the program
            st.items, st.cur, st.lossless_loss, st.small_loss = before[0], before[1], before[2], before[3]
            del log["changes"][before[4]:]
            del log["removed_small"][before[5]:]
            log["changes"].append({"stage": name, "ops": [], "iou_before": None, "iou_after": None,
                                   "note": f"stage skipped ({type(e).__name__}: {e})"})
        snapshots.append((name, list(st.items), st.lossless_loss, st.small_loss))
    out = st.program()
    if st.base is not None:  # something was evaluated: check the final program once more
        base = st.ensure_base()
        final = guard.iou(out)
        allowed = LOSSLESS_TOL + max(0.0, st.small_loss) + 1e-9
        if base - final > allowed:
            # should not happen: a change applied without an evaluation was not identical after all
            for name, items, _, small in reversed(snapshots):
                prog = _emit(items)
                v = guard.iou(prog)
                if base - v <= LOSSLESS_TOL + max(0.0, small) + 1e-9:
                    log["changes"].append({"stage": "guard", "ops": [], "iou_before": final, "iou_after": v,
                                           "note": f"final check failed; reverted to the program after "
                                                   f"stage {name or 'input'}"})
                    out, final = prog, v
                    break
            else:
                out, final = list(prog_in), base
        log["iou_before"] = base
        log["iou_after"] = final
    log["evals"] = guard.evals
    return out


# ====================================================================== measurement (not used by the pass)

def _bench_part(tag: str, mesh, cache_dir, repeats: int = 3) -> dict:
    """Run the pipeline without clean-up once (cached in ``cache_dir/tag/prog.json``), then time the
    pass on its program and score both programs (exact IoU as the guard defines it, ``dirt``)."""
    import json
    import statistics
    from pathlib import Path

    import trimesh

    from . import mesh_kernel as mk
    from .cli import run_mesh2cad
    from .metrics import mesh_volume_iou
    from .voxelize import voxelize_mesh

    d = Path(cache_dir) / tag
    d.mkdir(parents=True, exist_ok=True)
    pj = d / "prog.json"
    if not pj.exists():
        mesh.export(str(d / "in.stl"))
        res = run_mesh2cad(str(d / "in.stl"), str(d / "run"), step=False, cleanup=False)
        frame = d / "run" / "frame.json"
        rot = json.loads(frame.read_text(encoding="utf-8"))["rotation"] if frame.exists() else np.eye(3).tolist()
        prog = [a.to_dict() if isinstance(a, Action) else a for a in res.get("program") or []]
        pj.write_text(json.dumps({"program": prog, "rotation": rot, "res_used": res.get("res_used"),
                                  "status": res.get("status")}), encoding="utf-8")
    data = json.loads(pj.read_text(encoding="utf-8"))
    prog = [Action.from_dict(a) for a in data["program"]]
    tgt = trimesh.Trimesh(vertices=np.asarray(mesh.vertices) @ np.asarray(data["rotation"], float).T,
                          faces=mesh.faces, process=False)
    row: dict = {"part": tag, "status": data.get("status"), "ops_before": len(prog)}
    if not prog:
        row["error"] = "no program"
        return row
    vc = voxelize_mesh(tgt, res=int(data.get("res_used") or 64))
    try:
        from .mesh_hints import extract_hints

        hints = extract_hints(tgt)
    except Exception:  # noqa: BLE001 - hints are optional
        hints = None
    ms = []
    for _ in range(repeats):
        t = time.perf_counter()
        out, log = cleanup_program(prog, tgt, voxel_ctx=vc, hints=hints)
        ms.append((time.perf_counter() - t) * 1000.0)
    tm = mk.mesh_to_manifold(tgt)

    def score(p):
        if tm is not None:
            return mk.volume_iou(mk.program_to_manifold(p), tm), "exact"
        return mesh_volume_iou(mk.program_to_trimesh(p), tgt)

    (ib, method), (ia, _) = score(prog), score(out)
    row.update(ops_after=len(out), iou_before=ib, iou_after=ia, iou_method=method, ms=statistics.median(ms),
               guard=log["guard"], removed_small=len(log["removed_small"]), evals=log.get("evals"),
               stages=sorted({c["stage"] for c in log["changes"]}))
    try:
        from .cleanliness import cleanliness_report

        row["dirt_before"] = cleanliness_report(prog, tgt)["dirt"]
        row["dirt_after"] = cleanliness_report(out, tgt)["dirt"]
    except ImportError:
        pass
    except Exception as e:  # noqa: BLE001
        row["dirt_error"] = f"{type(e).__name__}: {e}"
    return row


def _bench_main(argv=None) -> int:
    """``python -m cadflash.track_a.simplify {gen|ood|real} OUT.json``: the measurements of
    docs/results/m2-E-cleanup.md (generated seeds 0-7 clean, the ``dev`` probe parts of
    bench/ood_parts_dev.py, the ``dev`` real files of bench/real_split.json from ``CADFLASH_REAL_STL``
    or ``<repo>/../cadflash-data/real_stl``). Raw programs are cached under
    ``cadflash_out/e_cleanup/m``."""
    import argparse
    import json
    import os
    import statistics
    import sys
    from pathlib import Path

    ap = argparse.ArgumentParser(prog="python -m cadflash.track_a.simplify")
    ap.add_argument("set", choices=("gen", "ood", "real"))
    ap.add_argument("out_json")
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    cache = root / "cadflash_out" / "e_cleanup" / "m"
    rows = []
    if args.set == "gen":
        from .generator import FAMILIES
        from .meshgen import make_mesh_sample

        parts = [(f"{fam}-{s}", lambda fam=fam, s=s: make_mesh_sample(s, fam, "clean").mesh)
                 for fam in FAMILIES for s in range(8)]
    elif args.set == "ood":
        from .mesh_kernel import manifold_to_trimesh

        sys.path.insert(0, str(root / "bench"))
        from ood_parts_dev import PARTS  # noqa: E402

        parts = [(f"ood-{name}", lambda b=build: manifold_to_trimesh(b())) for name, _, build, _ in PARTS]
    else:
        import trimesh

        split = json.loads((root / "bench" / "real_split.json").read_text(encoding="utf-8"))
        folder = Path(os.environ.get("CADFLASH_REAL_STL") or root.parent / "cadflash-data" / "real_stl")
        parts = [(n, lambda n=n: trimesh.load(str(folder / f"{n}.stl"), force="mesh")) for n in split["dev"]]
    for tag, load in parts:
        rows.append(_bench_part(tag, load(), cache))
        print(json.dumps(rows[-1], default=str), flush=True)
    ok = [r for r in rows if "ms" in r]
    ms = [r["ms"] for r in ok]
    summ = {"n": len(rows), "n_ok": len(ok), "median_ms": statistics.median(ms),
            "p90_ms": float(np.percentile(ms, 90)), "max_ms": max(ms),
            "median_ops_before": statistics.median(r["ops_before"] for r in ok),
            "median_ops_after": statistics.median(r["ops_after"] for r in ok),
            "sum_ops_before": sum(r["ops_before"] for r in ok), "sum_ops_after": sum(r["ops_after"] for r in ok),
            "parts_ge20_before": sum(r["ops_before"] >= 20 for r in ok),
            "parts_ge20_after": sum(r["ops_after"] >= 20 for r in ok),
            "parts_fewer_ops": sum(r["ops_after"] < r["ops_before"] for r in ok),
            "max_iou_drop": max(r["iou_before"] - r["iou_after"] for r in ok),
            "mean_iou_before": float(np.mean([r["iou_before"] for r in ok])),
            "mean_iou_after": float(np.mean([r["iou_after"] for r in ok])),
            "guards": sorted({r["guard"] for r in ok})}
    dd = [r for r in ok if "dirt_before" in r]
    if dd:
        summ.update(dirt_before=sum(r["dirt_before"] for r in dd), dirt_after=sum(r["dirt_after"] for r in dd),
                    dirt_increased=sum(r["dirt_after"] > r["dirt_before"] for r in dd),
                    clean_before=sum(r["dirt_before"] == 0 for r in dd),
                    clean_after=sum(r["dirt_after"] == 0 for r in dd))
    print(json.dumps(summ, indent=1))
    Path(args.out_json).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1, default=str),
                                   encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_bench_main())
