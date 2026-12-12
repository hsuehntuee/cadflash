"""Clean-up pass after the search loop (decision 0026, contract K4).

``cleanup_program(program, target_mesh, ...)`` edits a finished Track A program under an exact
accuracy guard and returns ``(program, log)``. Stages, in order (bodies and unify come before drop:
the dirt of real results is extra bodies and near-coincident faces, so they get the time first):

1. **merge**: ``stop`` actions are dropped; coaxial cylindrical cuts of equal radius whose ranges
   touch or overlap become one hole; extrudes with the same plane, mode and profile whose slabs
   touch become one; an add that a later identical cut removes (or the reverse) is removed with
   its partner; several additions whose union, filled to its bounding box, differs from the part
   only by holes and boxes are replaced by one block plus those cuts (``block``; tried at the start
   of the drop stage, so that unify and bodies get the time first).
2. **bodies**: connected bodies of the result beyond the target's own count (decision 0038: a body
   the target has is not extra) are joined to the rest (a face of the addition that makes the body
   is moved into the neighbouring body) or removed (the additions that only make it are dropped,
   the addition that makes it is shortened, or a cut next to it is lengthened over it).
3. **unify**: parallel faces of different operations that overlap in projection and are closer than
   ``min_feature`` (decision 0025's near-coincident pairs) are set to one value: a mesh hint when
   one backs it, else the value of the larger operation, then the other values of the cluster;
   radii and depths equal within ``TIDY_TOL`` become one value. All clusters are first tried as one
   change (halved when refused), then one by one. Polygon edges parallel to an axis within
   ``AXIS_EDGE_TOL`` count as faces (the cleanliness report counts them as parallel). The number of
   exact evaluations follows the program's length (``UNIFY_EVALS_PER_OP``).
4. **drop**: ablation, smallest effect first, then pairs (at most ``MAX_DROP_EVALS`` exact
   evaluations).
5. **small**: sliver and tiny operations (decision 0025) that survived are removed;
   each one is listed in ``log["removed_small"]``. ``min_feature=0`` turns this stage off.
6. **order**: additions move before cuts where the solid is provably unchanged; fillets follow
   their extrude (their ``step`` indices are rewritten whenever operations move or disappear).
7. **tidy**: numbers within ``TIDY_TOL`` of a multiple of ``GRID`` mm, or of a preferred value,
   are set to it.

Guard. The exact volume IoU of the kernel solid against ``target_mesh``
(``mesh_kernel.ExactJudge`` when it exists, else this module's own prefix-cached evaluation of
``mesh_kernel`` booleans). The whole pass may lower it by at most ``simplify_budget`` (default
1e-3), and a program at or above ``SUCCESS_IOU`` never drops below it. Within that, merge, drop,
order and tidy (and the radius and depth unification) together may lower it by at most
``LOSSLESS_TOL``; unify, bodies and small remove dirt and share the rest. A stage whose changes
would add a connected body is undone. When the target is not a valid manifold (or manifold3d is
missing) the voxel IoU on ``voxel_ctx`` (or on a 128^3 voxelisation of the target) is used and
``log["guard"] == "voxel"``.

Cost. Exact booleans cost milliseconds each, so the pass spends them only where needed:

- candidate removals are screened first with the voxel executor (a coarse grid of at most 96^3);
- a change that is identical by construction (a merge or a reorder whose operations cannot touch
  the operations they move past, checked on bounding boxes) is applied without an evaluation;
- a face move of the unify stage is first bounded without evaluating the program: changing the
  operands of unions and differences by volumes ``d_k`` changes the solid by at most ``sum d_k``,
  so the IoU drops by at most ``2 * sum d_k / volume(target)`` (``_Guard.bound``); a move whose
  bound fits the budget left is kept without an evaluation;
- a change of a few faces is evaluated locally (``_Guard._local_parts``): only the operations that
  meet a box around the change are built, clipped to it, and intersected with the target clipped
  to it; the IoU follows from the known volumes of the last evaluated program;
- nothing is evaluated when nothing changes: then ``iou_before`` and ``iou_after`` are ``None``
  (the caller already knows the exact IoU of its own program) unless ``judge`` is given;
- when anything changed the final program is evaluated once more (when time is left) and, should
  the guard not hold (it always should), the pass falls back to the last stage snapshot that passes;
- bodies: a stage whose changes add a body (counted on the solid, zero-thickness shells left out)
  is undone from its last changes back; once per pass the result is counted the way the written
  ``model.stl`` reads back (``_Guard.written_bodies``), and a result with more bodies than its input
  falls back to the program before the order stage, else to the input.

Work (M4, contract K21). The pass is bounded by counted work, never by elapsed time, so the same
input gives the same program on a fast and on a slow machine: ``max_evals`` (default ``"auto"``:
:func:`auto_eval_budget`, a base plus a share per operation and per defect estimated on the
operations, at most ``EVAL_BUDGET_MAX``) counts the guard's work (``_Guard.work``: exact or voxel
evaluations, body counts, effects, bounds and written read-backs, cached answers free). Each stage
may spend a share of what is left (``STAGE_SHARE``; drop, order and tidy together at most
``COSMETIC_SHARE``); the bodies stage gets ``BODY_STAGE_EVALS`` more once it sees an extra body.
The clock is only the outer limit: ``deadline`` (an absolute ``time.perf_counter()`` value, the
run's deadline, contract K18) and ``time_budget_ms`` (a limit of the pass's own, default none):
no evaluation is started that would end after either, and when one of them acts the log says so
(``log["deadline"] = True`` for the caller's deadline, ``log["by"] = "clock"``). ``log["by"]`` is
``"work"`` when only the count stopped a stage.

Kernel safety. Every exact boolean runs on validated operands (``mesh_kernel.solid_ok`` and
``checked_volume`` when the kernel provides them, a local check otherwise): an empty, missing or
invalid solid skips the stage with a note instead of reaching manifold3d.

The function never raises and never returns an invalid program: a stage that raises is skipped and
logged, and an input that does not validate is returned unchanged with a log entry.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np

from ..core.dsl import FLOAT_DP, Action
from .executor import VoxelExecutor, resolve_fillets
from .ops import NORMAL_TO_PLANE, PLANE_AXES, REGISTRY, action_label
from .profiles import profile_bounds

__all__ = ["cleanup_program", "default_min_feature", "LOSSLESS_TOL", "TIDY_TOL", "GRID", "MAX_DROP_EVALS",
           "STAGES", "program_valid", "solid_ok", "auto_eval_budget", "SUCCESS_IOU"]

LOSSLESS_TOL = 1e-4  # total IoU loss allowed for stages merge, drop, order, tidy
WRITE_MARGIN = 1e-5  # IoU kept in reserve for the difference between the guard and the scored, written result
SUCCESS_IOU = 0.97  # a program at or above this never drops below it (decision 0035, item 3)
TIDY_TOL = 0.02  # mm: equal radii/depths, tidy numbers
GRID = 0.5  # mm: tidy numbers snap to multiples of this
MAX_DROP_EVALS = 40  # exact evaluations in the drop stage
MAX_TIDY_EVALS = 12
# the pass's own budget in units of guard work (``_Guard.work``), not in milliseconds (M4, K21)
# (calibrated on the 23 dev files of real_v0 in M4: one unit cost 10 to 80 ms there, median about
# 35 ms on the reference laptop under load [E]; the M3 time budget was 60 ms + 5 ms per operation +
# 150 ms per defect, at most 1150 ms; small generated parts get a floor of a few evaluations)
EVAL_BUDGET_MAX = 24  # upper end of the automatic budget
EVAL_BUDGET_BASE = 8  # automatic budget: this plus ...
EVAL_BUDGET_PER_OP = 0.5  # ... this per operation plus ...
EVAL_BUDGET_PER_DIRT = 5  # ... this per defect seen on the operations (near faces, slivers), at most EVAL_BUDGET_MAX
UNIFY_EVALS_PER_OP = 1.0  # exact evaluations of the unify stage per operation (at least UNIFY_MIN_EVALS)
UNIFY_MIN_EVALS = 4
LOCAL_MAX_SHARE = 0.25  # local evaluation only for change boxes up to this share of the part's box
UNIFY_BATCH_DEPTH = 3
OVERLAP_MIN_TRIES = 4  # moves of _unify_overlaps tried at least (else half the program's length)
OVERLAP_DEPTH = 1.05  # of min_feature: how deep a face is moved into another addition (_unify_overlaps)
MICRO_GAP = 2e-3  # mm: faces this close are unified first, in one batch (rounding of the search's numbers)  # levels of halving when a batch of unifications is refused
BODY_STAGE_EVALS = 6  # guard work the bodies stage may spend once it sees an extra body
MAX_BODY_UNDO = 4  # body counts spent undoing the last changes of a stage that added a body
BODY_MAX_TRIALS = 24  # exact evaluations of the bodies stage
SCREEN_TOL = 6e-4  # voxel IoU loss under which an exact evaluation is worth trying
LONG_PROGRAM = 10  # programs at least this long get exact checks for every modest effect
LONG_SCREEN_TOL = 0.02
TINY_FRAC = 2e-4  # decision 0025: own effect below 0.02% of the part volume
SCREEN_MAX_RES = 96
STAGES = ("merge", "bodies", "unify", "drop", "small", "order", "tidy")
COSMETIC_STAGES = ("drop", "order", "tidy")  # shorter or tidier programs, no dirt removed on real results
STAGES_WORK_SHARE = 0.8  # of the pass's work for the stages (the final checks are not bounded by it)
COSMETIC_SHARE = 0.3  # of the pass's work, at most, for the cosmetic stages together
DIRT_STAGES = ("unify", "bodies", "small")  # share the simplify budget; the others are lossless
STAGE_SHARE = {"merge": 0.15, "bodies": 0.4, "unify": 0.7, "drop": 0.35, "small": 0.5}  # of the work left
DIRT_CHECKED = ("unify", "tidy")  # stages that move faces: they may not add slivers or near-coincident faces
COINCIDENT_EPS = 1e-6  # mm: faces closer than this are one face
_INF = math.inf


def auto_eval_budget(n_ops: int, dirt: int = 0) -> int:
    """The automatic work budget of the pass (units of ``_Guard.work``) for a program of ``n_ops``
    operations with ``dirt`` defects estimated on its operations (``_proxy_dirt``): a clean program
    gets little work, a dirty one the work to remove its dirt. A count, so the pass does the same
    on any machine."""
    w = EVAL_BUDGET_BASE + EVAL_BUDGET_PER_OP * max(0, int(n_ops)) + EVAL_BUDGET_PER_DIRT * max(0, int(dirt))
    return int(min(EVAL_BUDGET_MAX, math.floor(w + 1e-9)))


# ====================================================================== kernel safety

class _KernelSkip(RuntimeError):
    """An exact boolean was refused because an operand is missing, empty where it may not be, or
    not a valid manifold; the stage that asked for it is skipped with this note."""


def _stl_readback(vertices: np.ndarray, faces: np.ndarray):
    """The mesh a reader gets from the binary STL of ``(vertices, faces)``: coordinates rounded to
    float32, one vertex per triangle corner, then vertices merged within 1e-8 mm (what
    ``trimesh.load`` does by default). numpy only: importing trimesh would cost seconds in a cold
    command. A test compares it with ``trimesh.load`` on the bytes of the file."""
    from .env import _merge_vertices
    from .stl_io import Mesh

    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64).reshape(-1, 3)]
    soup = tri.astype(np.float32).astype(np.float64).reshape(-1, 3)
    return Mesh(*_merge_vertices(soup, np.arange(len(soup), dtype=np.int64).reshape(-1, 3)))


def _local_solid_ok(solid) -> bool:
    """A Manifold that can safely enter a boolean: not None, status ``NoError``, finite volume."""
    if solid is None:
        return False
    try:
        st = solid.status()
        name = getattr(st, "name", str(st))
        if "NoError" not in str(name):
            return False
        v = float(solid.volume())
    except Exception:  # noqa: BLE001 - anything odd is not ok
        return False
    return math.isfinite(v) and v >= 0.0


def _kernel_helpers():
    """``(solid_ok, checked_volume)``: package D's (contract K19) when importable, else local."""
    try:
        from .mesh_kernel import checked_volume as cv
        from .mesh_kernel import solid_ok as ok
        return ok, cv
    except ImportError:
        return _local_solid_ok, None


def solid_ok(solid) -> bool:
    """Whether ``solid`` may enter an exact boolean (the kernel's check, or a local one)."""
    ok, _ = _kernel_helpers()
    try:
        return bool(ok(solid)) and _local_solid_ok(solid)
    except Exception:  # noqa: BLE001
        return False


def _checked(fn, *operands, what: str = "boolean") -> float:
    """Volume returned by the boolean thunk ``fn`` after every operand is validated. Raises
    :class:`_KernelSkip` (never lets the native call run) when an operand is not valid, and when
    the kernel's ``checked_volume`` refuses it."""
    for k, s in enumerate(operands):
        if s is None:
            raise _KernelSkip(f"{what}: operand {k} is missing; boolean not run")
        if not (_is_empty(s) and _local_solid_ok(s)) and not solid_ok(s):  # empty operands are allowed
            raise _KernelSkip(f"{what}: operand {k} is invalid; boolean not run")
    _, cv = _kernel_helpers()
    if cv is not None:
        v = cv(fn)
        if v is None:
            raise _KernelSkip(f"{what}: refused by the kernel's checked_volume")
        return float(v)
    v = float(fn())
    if not math.isfinite(v):
        raise _KernelSkip(f"{what}: non-finite volume")
    return v


def _is_empty(s) -> bool:
    try:
        return bool(s.is_empty())
    except Exception:  # noqa: BLE001
        return False


def default_min_feature(bounds) -> float:
    """``max(0.4, 0.004 * diagonal)`` of ``bounds = [[x0, y0, z0], [x1, y1, z1]]`` (decision 0025)."""
    b = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
    return float(max(0.4, 0.004 * float(np.linalg.norm(b[1] - b[0]))))


# ====================================================================== program items
# Internally a program is a list of items ``(id, Action)``. A fillet's ``step`` holds the *id* of
# its extrude, so operations can move or disappear without renumbering by hand; ``_emit`` turns
# items back into a program with index steps.

Item = tuple  # (id, Action)


_MEMO: dict = {}  # memo of one pass (cleared by cleanup_program): Action keys and validity, by object


def _akey(a: Action) -> str:
    """``a.key()``, memoised per object for the pass (actions are never changed in place here)."""
    k = ("k", id(a))
    hit = _MEMO.get(k)
    if hit is None or hit[0] is not a:
        hit = _MEMO[k] = (a, a.key())
    return hit[1]


def _validate(a: Action) -> None:
    """``REGISTRY.validate(a)``, memoised per object for the pass."""
    k = ("v", id(a))
    hit = _MEMO.get(k)
    if hit is not None and hit[0] is a:
        return
    REGISTRY.validate(a)
    _MEMO[k] = (a, True)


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
            _validate(a)
        resolve_fillets(program)
    except Exception as e:  # noqa: BLE001 - any failure is a reason
        return f"{type(e).__name__}: {e}"
    return None


def _same_items(a, b) -> bool:
    """The same operations (ids and action objects) in the same order."""
    return len(a) == len(b) and all(x[0] == y[0] and x[1] is y[1] for x, y in zip(a, b))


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
    if a.op == "revolve":  # revolve (M4, contract K22): the box of its solid
        from .mesh_kernel import _revolve_box  # revolve

        return _revolve_box(p)  # revolve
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


def _change_box(old_items, new_items) -> tuple[np.ndarray, np.ndarray] | None:
    """A world box outside which the solids of two programs agree, or ``None`` when it cannot be
    given this way. The solid is a sequence of unions and differences of operand prisms, so when the
    operations keep their order it changes only inside the operands that changed, appeared or
    disappeared (a through-all hole spans the material present at its step whatever the extent, so
    a changed addition does not change what a later hole removes). Infinite along the axis of a
    changed through-all hole (the caller clips the box to the solids)."""
    old_eff, new_eff = _effective(old_items), _effective(new_items)
    common = [i for i in old_eff if i in new_eff]
    if common != [i for i in new_eff if i in old_eff]:
        return None  # the order changed
    lo, hi = np.full(3, _INF), np.full(3, -_INF)
    any_change = False
    for i in sorted(set(old_eff) | set(new_eff)):  # stated order (M4, K21): item ids
        a, b = old_eff.get(i), new_eff.get(i)
        if a is not None and b is not None and _akey(a) == _akey(b):
            continue
        any_change = True
        try:
            for blo, bhi in _op_diff_boxes(a, b):
                lo, hi = np.minimum(lo, blo), np.maximum(hi, bhi)
        except Exception:  # noqa: BLE001 - an unknown profile: no box
            return None
    if not any_change:
        return lo, hi  # an empty box (lo > hi): the solids agree everywhere
    return lo, hi


def _op_diff_boxes(a: Action | None, b: Action | None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Boxes that together contain the symmetric difference of the prisms of two versions of one
    operation (``None`` = absent): thin slabs when only some faces moved (a cap, rect sides, or
    polygon vertices with their edges), else both whole boxes."""
    if a is None or b is None:
        return [_box(x) for x in (a, b) if x is not None]
    pa, pb = a.params, b.params
    whole = [_box(a), _box(b)]
    if a.op != "extrude" or b.op != "extrude" or pa["plane"] != pb["plane"]:
        return whole
    ua, va, na = PLANE_AXES[pa["plane"]]
    fa, fb = pa["profile"], pb["profile"]
    za, zb = (float(pa["z0"]), float(pa["z1"])), (float(pb["z0"]), float(pb["z1"]))
    out = []
    if _num_equal(fa, fb, 0.0):  # caps moved
        lo_a, hi_a = _box(a)
        lo_b, hi_b = _box(b)
        lo, hi = np.minimum(lo_a, lo_b), np.maximum(hi_a, hi_b)
        for e in (0, 1):
            if za[e] != zb[e]:
                slo, shi = lo.copy(), hi.copy()
                slo[na], shi[na] = min(za[e], zb[e]), max(za[e], zb[e])
                out.append((slo, shi))
        return out
    if za != zb:
        return whole
    z0, z1 = min(za[0], zb[0]), max(za[1], zb[1])

    def box2(u0, v0, u1, v1):
        lo, hi = np.empty(3), np.empty(3)
        lo[ua], hi[ua], lo[va], hi[va], lo[na], hi[na] = u0, u1, v0, v1, z0, z1
        return lo, hi

    if fa["type"] == fb["type"] == "rect" and not float(fa.get("rot", 0.0) or 0.0) \
            and not float(fb.get("rot", 0.0) or 0.0) \
            and float(fa.get("corner_r", 0.0) or 0.0) == float(fb.get("corner_r", 0.0) or 0.0) == 0.0:
        sa = (float(fa["cx"]) - float(fa["w"]) / 2, float(fa["cx"]) + float(fa["w"]) / 2,
              float(fa["cy"]) - float(fa["h"]) / 2, float(fa["cy"]) + float(fa["h"]) / 2)
        sb = (float(fb["cx"]) - float(fb["w"]) / 2, float(fb["cx"]) + float(fb["w"]) / 2,
              float(fb["cy"]) - float(fb["h"]) / 2, float(fb["cy"]) + float(fb["h"]) / 2)
        u0, u1 = min(sa[0], sb[0]), max(sa[1], sb[1])
        v0, v1 = min(sa[2], sb[2]), max(sa[3], sb[3])
        for k in (0, 1):  # sides along u
            if sa[k] != sb[k]:
                out.append(box2(min(sa[k], sb[k]), v0, max(sa[k], sb[k]), v1))
        for k in (2, 3):
            if sa[k] != sb[k]:
                out.append(box2(u0, min(sa[k], sb[k]), u1, max(sa[k], sb[k])))
        return out
    if fa["type"] == fb["type"] == "polygon" and len(fa["points"]) == len(fb["points"]):
        qa = np.asarray(fa["points"], dtype=np.float64)
        qb = np.asarray(fb["points"], dtype=np.float64)
        moved = np.nonzero(np.any(qa != qb, axis=1))[0]
        n = len(qa)
        idx = sorted({int(i + d) % n for i in moved for d in (-1, 0, 1)})
        if not idx:
            return out
        pts = np.concatenate([qa[idx], qb[idx]])
        lo2, hi2 = pts.min(axis=0), pts.max(axis=0)
        return [box2(lo2[0], lo2[1], hi2[0], hi2[1])]
    return whole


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
        self.work = 0  # evaluations, body counts, effects, bounds, read-backs: the pass's counted work
        self.eval_ms = 0.0
        self._judge = judge if (judge is not None and getattr(judge, "ok", False)) else None
        self._target = None
        self._vt = 0.0
        self._cache: dict = {}
        self._iou_cache: dict = {}
        self._parts: dict = {}  # program key -> volume of its solid inside the target (exact mode)
        self.local_evals = 0  # evaluations done locally (:meth:`_local_parts`)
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
                if tm is not None and solid_ok(tm) and not tm.is_empty():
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
            k = (hash(k), _akey(a) if a is not None else "-")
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

    def iou(self, program: list[Action], ref: list[Action] | None = None, box=None) -> float:
        """IoU of ``program`` against the target. With ``ref`` (a program evaluated before) and
        ``box = (lo, hi)`` (a world box outside which the two solids are known to agree), the exact
        IoU is computed locally (:meth:`_local_parts`); the result is the same number up to
        floating-point rounding."""
        k = tuple(_akey(a) for a in program)
        hit = self._iou_cache.get(k)
        if hit is not None:
            return hit
        t = time.perf_counter()
        self.evals += 1
        self.work += 1
        if self.mode == "exact":
            judge = self._maybe_judge()
            if judge is not None:
                v = float(judge.iou(program))
            else:
                parts = None
                if ref is not None and box is not None:
                    parts = self._local_parts(program, ref, box)
                if parts is not None:
                    self.local_evals += 1
                    vi, vs = parts
                    if vs <= 1e-12 * max(1.0, self._vt):
                        raise _KernelSkip("program solid is empty; IoU not evaluated")
                else:
                    s = self.solid(program)
                    if s is None or not _local_solid_ok(s) or _is_empty(s) or not solid_ok(s):
                        kind = "missing" if s is None else ("empty" if _local_solid_ok(s) and _is_empty(s)
                                                            else "invalid")
                        raise _KernelSkip(f"program solid is {kind}; IoU not evaluated")
                    vs = float(s.volume())
                    T = self._target
                    vi = _checked(lambda: (s ^ T).volume(), s, T, what="intersection with the target")
                vi = max(0.0, min(vi, vs, self._vt))
                self._parts[k] = (vi, vs)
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

    def _local_parts(self, program: list[Action], ref: list[Action], box) -> tuple[float, float] | None:
        """``(vol(S & T), vol(S))`` of the solid ``S`` of ``program`` from the known values of the
        solid ``R`` of ``ref``, when ``S`` and ``R`` agree outside the box ``B = box``:
        ``vol(S & T) = vol(R & T) - vol(R & B & T) + vol(S & B & T)`` and likewise for ``vol(S)``.
        ``S & B`` is built from the operations whose prisms meet ``B`` only, each clipped to ``B``
        (unions and differences commute with the clipping, and an operation outside ``B`` changes
        nothing inside it), so neither whole solid is built and the target is only cut by ``B``.
        Through-all holes span the extent of every addition of both programs (they remove the
        same material as with the kernel's running extent, which always contains the material).
        ``None`` when it does not apply (then the caller evaluates the whole solid)."""
        known = self._parts.get(tuple(_akey(a) for a in ref))
        if known is None:
            return None
        vi_ref, vs_ref = known
        mk = self._mk
        fn = getattr(mk, "action_to_manifold", None)
        if fn is None:
            return None
        try:
            eff_new = [a for a in resolve_fillets(program) if a is not None]
            eff_ref = [a for a in resolve_fillets(ref) if a is not None]
            ext_lo, ext_hi = np.full(3, _INF), np.full(3, -_INF)
            for a in eff_new + eff_ref:
                if _is_add(a):
                    blo, bhi = _box(a)
                    ext_lo, ext_hi = np.minimum(ext_lo, blo), np.maximum(ext_hi, bhi)
            if not (np.all(np.isfinite(ext_lo)) and np.all(np.isfinite(ext_hi))):
                return None
            lo = np.maximum(np.asarray(box[0], dtype=np.float64), ext_lo)
            hi = np.minimum(np.asarray(box[1], dtype=np.float64), ext_hi)
            if np.any(hi <= lo):
                return float(vi_ref), float(vs_ref)  # no material can differ: the solids agree
            if float(np.prod(hi - lo)) > LOCAL_MAX_SHARE * float(np.prod(ext_hi - ext_lo)):
                return None  # a box this large costs about as much as the whole solid
            pad = 1e-6 * max(1.0, float(np.max(np.abs(np.concatenate([ext_lo, ext_hi])))))
            lo, hi = lo - pad, hi + pad
            m = mk._require()
            B = m.Manifold.cube((hi - lo).tolist()).translate(lo.tolist())
            extent = (ext_lo, ext_hi)
            seg = getattr(mk, "DEFAULT_SEGMENTS", 64)

            def inside(eff):
                out = []
                for a in eff:
                    alo, ahi = _box(a)
                    if not (np.any(alo > hi) or np.any(ahi < lo)):  # else nothing of it lies in B
                        out.append(a)
                return out

            def local(eff, state):
                for a in eff:
                    part = fn(a, None, seg, extent=extent)
                    if part is not None:
                        part = part ^ B
                        state = state + part if _is_add(a) else state - part
                return state

            in_ref, in_new = inside(eff_ref), inside(eff_new)
            n = 0  # the common prefix is built once (manifold3d evaluates a shared node once)
            while n < min(len(in_ref), len(in_new)) and _akey(in_ref[n]) == _akey(in_new[n]):
                n += 1
            prefix = local(in_ref[:n], m.Manifold())
            T = self._target
            tb = T ^ B
            out = []
            for eff in (in_ref[n:], in_new[n:]):
                piece = local(eff, prefix)
                v_in = _checked(lambda: (piece ^ tb).volume(), piece, T, what="local intersection")
                v_all = _checked(lambda: piece.volume(), piece, what="local volume")
                out.append((v_in, v_all))
        except (_KernelSkip, ValueError):
            return None
        (a_in, a_all), (b_in, b_all) = out
        return float(vi_ref) - a_in + b_in, float(vs_ref) - a_all + b_all

    def effect(self, prog_a: list[Action], prog_b: list[Action]) -> tuple[float, list | None]:
        """Volume (mm^3) of the symmetric difference of two programs' solids and its bounding box."""
        self.work += 1
        if self.mode == "exact":
            sa, sb = self.solid(prog_a), self.solid(prog_b)
            _checked(lambda: 0.0, sa, sb, what="effect of a removal")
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
        if not solid_ok(self._target) or _is_empty(self._target):
            raise _KernelSkip("target solid is missing, empty or invalid")
        return self._target

    def target_volume(self) -> float:
        if self.mode == "exact":
            return float(self.target_solid().volume())
        return float(np.count_nonzero(self._vtarget)) * self._vex.pitch ** 3

    def target_bodies(self) -> int:
        """Connected bodies of the target (decision 0038: a body the target has is not extra)."""
        if getattr(self, "_n_target_bodies", None) is None:
            self._n_target_bodies = len(self.target_solid().decompose())
        return self._n_target_bodies

    def components(self, program: list[Action]) -> list:
        """Connected bodies of a program's solid (exact mode), largest first; pieces of no volume
        (zero-thickness shells the booleans leave) are not counted."""
        self.work += 1
        s = self.solid(program)
        if s is None or not _local_solid_ok(s):
            raise _KernelSkip("program solid is " + ("missing" if s is None else "invalid") + "; bodies not counted")
        if s.is_empty():
            raise _KernelSkip("program solid is empty; bodies not counted")
        tiny = 1e-9 * max(1.0, abs(float(s.volume())))  # zero-thickness shells are not bodies
        return sorted((c for c in s.decompose() if abs(float(c.volume())) > tiny), key=lambda c: -float(c.volume()))

    def written(self, program: list[Action]) -> tuple[int, float]:
        """``(bodies, IoU)`` of a program's result as the written ``model.stl`` shows it, read back
        the way ``trimesh`` defaults read it (the way results are scored, decisions 0024 and 0025;
        done with numpy in :func:`_stl_readback`, because importing trimesh costs seconds in a cold
        command, decision 0043): the
        exporter's mesh (``export._exact_solid_mesh`` when importable, else the kernel solid built
        in one pass) as float32 STL. Faces that coincide exactly can read back other than the
        kernel solid: zero-thickness shells survive the trip or not depending on the order and
        evaluation of the booleans, and merged vertices can change the volume, so this, not the
        guard's own solid, is what the final check of the pass compares."""
        key = ("written",) + tuple(_akey(a) for a in program)
        hit = self._iou_cache.get(key)
        if hit is not None:
            return hit
        self.work += 1
        try:
            from .export import _exact_solid_mesh
        except ImportError:  # pragma: no cover - an older exporter
            _exact_solid_mesh = None
        if _exact_solid_mesh is not None:
            got = _exact_solid_mesh(program)
            if got is None:
                return 0, 0.0
            v, f = np.asarray(got[0], dtype=np.float64), np.asarray(got[1], dtype=np.int64).reshape(-1, 3)
        else:  # pragma: no cover
            s = self._mk.program_to_manifold(program)
            if not _local_solid_ok(s):
                raise _KernelSkip("program solid is invalid; the written result not checked")
            if s.is_empty():
                return 0, 0.0
            mesh = s.to_mesh64()
            v = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
            f = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
        if not len(f):
            return 0, 0.0
        back = self._mk.mesh_to_manifold(_stl_readback(v, f))
        if back is None or not _local_solid_ok(back):
            raise _KernelSkip("the written result does not read back as a manifold")
        T = self.target_solid()
        vb = float(back.volume())
        vi = _checked(lambda: (back ^ T).volume(), back, T, what="written result with the target")
        union = vb + self._vt - vi
        out = (len(back.decompose()), 1.0 if union <= 0 else max(0.0, min(1.0, vi / union)))
        self._iou_cache[key] = out
        return out

    def written_bodies(self, program: list[Action]) -> int:
        """Connected bodies of the written result (:meth:`written`)."""
        return self.written(program)[0]

    def bound(self, old_actions: list, new_actions: list) -> float | None:
        """Upper bound of the IoU loss when the operands ``old_actions`` (effective extrude/hole
        actions, ``None`` for absent) become ``new_actions`` and nothing else changes: each union or
        difference is 1-Lipschitz in the volume of the symmetric difference of an operand, so the
        solid changes by at most ``d = sum |P_k xor P_k'|``, and with ``I <= U`` and ``U >=
        volume(target)`` the IoU drops by at most ``2 d / volume(target)``. ``None`` when it cannot be
        bounded this way (voxel guard, through-all holes, a kernel without ``action_to_manifold``)."""
        if self.mode != "exact":
            return None
        mk = self._mk
        fn = getattr(mk, "action_to_manifold", None)
        if fn is None:
            return None
        self.work += 1
        d = 0.0
        for a, b in zip(old_actions, new_actions):
            if a is not None and b is not None and _akey(a) == _akey(b):
                continue
            d2 = _prism_change_2d(mk, a, b)
            if d2 is not None:  # the same prism moved: a 2D boolean of the profiles is enough
                d += d2
                continue
            parts = []
            for x in (a, b):
                if x is None:
                    parts.append(None)
                    continue
                if x.op == "hole" and (x.params.get("z0") is None or x.params.get("z1") is None):
                    return None
                try:
                    parts.append(fn(x))
                except Exception:  # noqa: BLE001
                    return None
            pa, pb = parts
            if pa is None and pb is None:
                continue
            if pa is None or pb is None:
                one = pa if pb is None else pb
                if not solid_ok(one):
                    return None
                d += float(one.volume())
                continue
            if not (solid_ok(pa) and solid_ok(pb)):
                return None
            d += _checked(lambda: (pa - pb).volume(), pa, pb, what="bound") + \
                _checked(lambda: (pb - pa).volume(), pa, pb, what="bound")
        vt = self.target_volume()
        if vt <= 0:
            return None
        return 2.0 * d / vt

    def extra_pieces(self, program: list[Action]) -> list[tuple]:
        """Connected pieces of (program solid minus target): ``(lo, hi, volume)`` (exact mode)."""
        self.work += 1
        s, t = self.solid(program), self.target_solid()
        _checked(lambda: 0.0, s, t, what="pieces outside the target")
        diff = s - t
        out = []
        if diff.is_empty():
            return out
        for piece in diff.decompose():
            b = piece.bounding_box()
            out.append((np.array(b[:3], dtype=np.float64), np.array(b[3:], dtype=np.float64), float(piece.volume())))
        return out

    def part_volume(self, program: list[Action]) -> float:
        if self.mode == "exact":
            s = self.solid(program)
            if s is None or not _local_solid_ok(s):
                raise _KernelSkip("program solid is missing or invalid; volume not measured")
            return float(s.volume())
        return float(np.count_nonzero(self._vex.execute(program))) * self._vex.pitch ** 3


def _prism_change_2d(mk, a, b) -> float | None:
    """Upper bound of the volume of ``P(a) xor P(b)`` for two extrudes on one plane (or two bounded
    holes on one axis), from 2D booleans of their profiles: with profiles ``A``, ``B`` and slabs
    ``[a0, a1]``, ``[b0, b1]``, the symmetric difference of the prisms is at most
    ``|A xor B| * max depth + max(|A|, |B|) * (|a0 - b0| + |a1 - b1|)``. ``None`` when it does not
    apply (then the 3D booleans decide)."""
    cs_fn = getattr(mk, "_cross_section", None)
    if cs_fn is None or a is None or b is None or a.op != b.op or a.params.get("plane") != b.params.get("plane"):
        return None
    pa, pb = a.params, b.params
    if a.op == "hole":
        if pa.get("z0") is None or pa.get("z1") is None or pb.get("z0") is None or pb.get("z1") is None:
            return None
        A = {"type": "circle", "cx": pa["cx"], "cy": pa["cy"], "r": pa["r"]}
        B = {"type": "circle", "cx": pb["cx"], "cy": pb["cy"], "r": pb["r"]}
    elif a.op == "extrude" and pa.get("mode") == pb.get("mode"):
        A, B = pa["profile"], pb["profile"]
    else:
        return None
    try:
        seg = int(getattr(mk, "DEFAULT_SEGMENTS", 96))
        ca = cs_fn(A, seg)
        if _num_equal(A, B, 0.0):
            cb, sym = ca, 0.0
        else:
            cb = cs_fn(B, seg)
            sym = float((ca - cb).area()) + float((cb - ca).area())
        a0, a1, b0, b1 = (float(pa["z0"]), float(pa["z1"]), float(pb["z0"]), float(pb["z1"]))
        area = max(float(ca.area()), float(cb.area()))
    except Exception:  # noqa: BLE001 - fall back to the 3D booleans
        return None
    v = sym * max(a1 - a0, b1 - b0) + area * (abs(a0 - b0) + abs(a1 - b1))
    return v if math.isfinite(v) and v >= 0 else None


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
                u = np.ascontiguousarray(grid[: shp[0] * f, : shp[1] * f, : shp[2] * f]).view(np.uint8)
                acc = np.zeros(shp, dtype=np.uint16)
                for i in range(f):  # block sums by strided views (several times faster than a float mean)
                    for j in range(f):
                        for k in range(f):
                            acc += u[i::f, j::f, k::f]
                grid, pitch = 2 * acc >= f ** 3, float(pitch) * f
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
        self._screen = screen  # a _Screen, or a callable that builds one when first needed
        self.min_feature = min_feature
        self.budget = budget
        self.hints = hints
        self.preferred = preferred or {}
        self.log = log
        self.target_mesh = None
        self.base = None  # exact (or voxel) IoU of the input, computed lazily
        self.cur = None  # IoU of self.items when known (None after a change kept on a bound)
        self.lossless_loss = 0.0  # net loss (upper bound) of the lossless stages
        self.small_loss = 0.0  # net loss (upper bound) of the dirt stages (unify, bodies, small)
        self.next_id = 0
        self.unproven = False
        self.limit = None  # guard work (``_Guard.work``) at which the current stage stops
        self.pass_limit = None  # the pass's whole work budget (the bodies stage may extend to it)
        self.clock_limit = None  # perf_counter time of the pass's own time limit (``time_budget_ms``)
        self.hard_deadline = None  # the caller's deadline (contract K18)
        self.timed_out = False  # True once the stage's work (or time) is spent (logged once per stage)
        self.stage = None
        self._dirt_cache = None  # (items, proxy dirt of those items)
        self.bodies_of = None  # (items, bodies) counted at the end of the last stage that changed the solid
        self.change_snaps: list = []  # state before each change of the current stage (see :meth:`snap`)
        self.input_items = items  # the items of the input program
        self.known = None  # the last items whose exact IoU was evaluated (reference of local evaluations)
        self.final_program = None  # set by the final check when it falls back
        self.geom_changed = False  # a change of this stage was evaluated or bounded (not identical)

    @property
    def screen(self) -> "_Screen":
        if not isinstance(self._screen, _Screen):
            self._screen = self._screen()
        return self._screen

    def program(self, items=None) -> list[Action]:
        return _emit(self.items if items is None else items)

    def cap(self) -> float:
        """Total IoU loss the pass may still have: ``budget``, and never below ``SUCCESS_IOU`` for a
        program that starts at or above it, both less ``WRITE_MARGIN`` (the written float32 result is
        scored, not this guard's solid)."""
        c = self.budget
        if self.base is not None and self.base >= SUCCESS_IOU:
            c = min(c, self.base - SUCCESS_IOU)
        return max(0.0, c - WRITE_MARGIN)

    def _eval(self, items) -> float:
        """Guard IoU of ``items``, locally from the last evaluated items when that applies."""
        prog = _emit(items)
        box = None if self.known is None else _change_box(self.known, items)
        if box is None:
            return self.guard.iou(prog)
        return self.guard.iou(prog, _emit(self.known), box)

    def ensure_base(self):
        if self.base is None:
            self.base = self.guard.iou(self.log["_input_program"])
            self.known = self.input_items
        if self.cur is None:
            self.cur = self._eval(self.items)
            self.known = self.items
            # the bounds spent since the last evaluation are replaced by the exact loss
            self.small_loss = (self.base - self.cur) - self.lossless_loss
        return self.base

    def _fits(self, loss: float, dirt: bool) -> bool:
        total = self.lossless_loss + self.small_loss + loss
        if total > self.cap() + 1e-12:
            return False
        return dirt or self.lossless_loss + loss <= LOSSLESS_TOL + 1e-12

    def dirt_grows(self, new_items, stage: str) -> bool:
        """True when a change of the geometry stages (unify, tidy) would add a sliver or a pair of
        near-coincident faces (decision 0025's defects, estimated on the operations): the pass must
        never make the program dirtier."""
        if stage not in DIRT_CHECKED or self.min_feature <= 0:
            return False
        if self._dirt_cache is None or self._dirt_cache[0] is not self.items:
            self._dirt_cache = (self.items, _proxy_dirt(self.items, self.min_feature))
        return _proxy_dirt(new_items, self.min_feature) > self._dirt_cache[1]

    def snap(self) -> None:
        """Remember the state before a change of the geometry, so that the stage can be undone from
        that change on (:meth:`restore`) instead of as a whole."""
        self.change_snaps.append((self.items, self.cur, self.lossless_loss, self.small_loss, self.known,
                                  self.unproven, len(self.log["changes"]), len(self.log["removed_small"])))

    def restore(self, k: int) -> None:
        """Undo the changes of the current stage from its ``k``-th on."""
        (self.items, self.cur, self.lossless_loss, self.small_loss, self.known, self.unproven, nc,
         nr) = self.change_snaps[k]
        del self.log["changes"][nc:]
        del self.log["removed_small"][nr:]
        del self.change_snaps[k:]

    def try_change(self, new_items, stage: str, ops, note: str, *, small: bool | None = None) -> bool:
        """Evaluate ``new_items`` and keep them if the guard holds. ``small``: the change spends the
        dirt stages' budget (default: when ``stage`` is one of ``DIRT_STAGES``)."""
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
        small = (stage in DIRT_STAGES) if small is None else bool(small)
        self.ensure_base()
        before = self.cur
        try:
            after = self._eval(new_items)
        except _KernelSkip:
            return False  # this candidate's solid cannot be evaluated (e.g. empty): not taken
        loss = before - after
        if not self._fits(loss, small):
            return False
        self.snap()
        if small:
            self.small_loss += loss
        else:
            self.lossless_loss += loss
        self.items = new_items
        self.known = new_items
        self.cur = after
        self.geom_changed = True
        self.log["changes"].append({"stage": stage, "ops": sorted(int(o) for o in ops), "iou_before": before,
                                    "iou_after": after, "note": note})
        return True

    def apply_proven(self, new_items, stage: str, ops, note: str, *, topology: bool = True) -> bool:
        """Keep a change that leaves the solid identical by construction (no evaluation)."""
        try:
            prog = _emit(new_items)
        except ValueError:
            return False
        if program_valid(prog) is not None or self.dirt_grows(new_items, stage):
            return False
        self.snap()
        self.items = new_items
        self.unproven = True
        if topology:  # same point set, but bodies that only touch may split: counted at the stage's end
            self.geom_changed = True
        self.log["changes"].append({"stage": stage, "ops": sorted(int(o) for o in ops), "iou_before": self.cur,
                                    "iou_after": self.cur, "note": note + " (identical solid by construction)"})
        return True

    def try_bounded(self, new_items, stage: str, ops, note: str) -> bool:
        """Keep a change of a dirt stage on an upper bound of its IoU loss (:meth:`_Guard.bound`)
        when the bound fits the budget left; otherwise evaluate it (:meth:`try_change`)."""
        if self.out_of_time():
            return False
        try:
            prog = _emit(new_items)
        except ValueError:
            return False
        if program_valid(prog) is not None or self.dirt_grows(new_items, stage):
            return False
        old_eff, new_eff = _effective(self.items), _effective(new_items)
        ids = sorted(set(old_eff) | set(new_eff))
        b = self.guard.bound([old_eff.get(i) for i in ids], [new_eff.get(i) for i in ids])
        if b is not None:
            if self.base is None:
                self.base = self.guard.iou(self.log["_input_program"])
                self.known = self.input_items
                if [_akey(a) for a in self.program()] == [_akey(a) for a in self.log["_input_program"]]:
                    self.cur = self.base
            if self._fits(b, True):
                self.snap()
                self.small_loss += b
                self.items = new_items
                self.cur = None
                self.unproven = True
                self.geom_changed = True
                self.log["changes"].append({"stage": stage, "ops": sorted(int(o) for o in ops), "iou_before": None,
                                            "iou_after": None, "note": f"{note} (bounded: loss <= {b:.2e})"})
                return True
        return self.try_change(new_items, stage, ops, note, small=True)

    def past_hard_deadline(self) -> bool:
        """The caller's deadline has passed (outer limit, contract K18; reported as a clock stop)."""
        if self.hard_deadline is not None and time.perf_counter() >= self.hard_deadline:
            self.clock_stop(deadline=True)
            return True
        return False

    def clock_stop(self, deadline: bool) -> None:
        """Record that the clock stopped something: ``by = "clock"`` (and ``deadline`` when it was
        the caller's deadline rather than the pass's own ``time_budget_ms``)."""
        self.log["by"] = "clock"
        if deadline:
            self.log["deadline"] = True

    def out_of_time(self) -> bool:
        """True once the stage's counted work is spent (one more unit would pass ``limit``), or, as
        the outer limit, once the caller's deadline or the pass's own time limit would be passed
        by one more evaluation of the average cost: no new evaluations are started (logged once
        per stage)."""
        g = self.guard
        by = None
        if self.hard_deadline is not None or self.clock_limit is not None:  # outer limits (K18)
            now = time.perf_counter() + ((g.eval_ms / g.evals) / 1000.0 if g.evals else 0.0)
            if self.hard_deadline is not None and now >= self.hard_deadline:
                by = "deadline"
            elif self.clock_limit is not None and now >= self.clock_limit:
                by = "clock"
        if by is None and self.limit is not None and g.work + 1 > self.limit + 1e-9:
            by = "work"
        if by is None:
            return False
        if by == "work":
            self.log["by"] = self.log.get("by") or "work"
        else:
            self.clock_stop(deadline=by == "deadline")
        if not self.timed_out:
            self.timed_out = True
            what = "work budget" if by == "work" else "time budget"
            self.log["changes"].append({"stage": "budget", "ops": [], "iou_before": None, "iou_after": None,
                                        "note": f"{what} reached in stage {self.stage}: no further "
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
        st.apply_proven([(i, a) for i, a in st.items if a.op != "stop"], "merge", ids, "removed stop", topology=False)
    changed = True
    rounds = 0
    while changed and rounds < 50:
        rounds += 1
        changed = _merge_cylinders(st) or _merge_slabs(st) or _cancel_pairs(st)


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
    # cheap first: on the voxel screen, the material the block adds must fall into few enough pieces
    # to be cut away again; only then the exact pieces (a boolean with the target) are worth computing
    if st.screen.ok and st.screen.target is not None and \
            _screen_pieces(st, trial_prog, cur_prog) + len(holes) + 1 >= len(adds):
        return
    if st.out_of_time():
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


def _screen_pieces(st: _State, trial_prog, cur_prog) -> int:
    """Connected pieces (above 0.02% of the part's voxels) of ``trial_prog`` outside the target on
    the voxel screen (the exact rule of the block stage, on voxels); 0 when scipy is missing (the
    exact check decides then)."""
    try:
        from scipy import ndimage
    except ImportError:  # pragma: no cover
        return 0
    g_cur = st.screen.grid(cur_prog)
    extra = st.screen.grid(trial_prog) & ~st.screen.target
    lab, n = ndimage.label(extra)
    if not n:
        return 0
    sizes = np.bincount(lab.ravel())[1:]
    return int(np.count_nonzero(sizes >= max(2, TINY_FRAC * int(np.count_nonzero(g_cur)))))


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
    _block_fill(st)  # a shorter program, like the removals below: after the dirt stages had their time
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
        if st.out_of_time():
            return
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
    for _, iid in sorted((loss, iid) for iid, loss in losses.items() if loss <= tol):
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

    cand = sorted((loss, iid) for iid, loss in losses.items() if iid in present and loss <= 0.05)[:10]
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
                out += [(ax, v, iid, key) for ax, v, key in _polygon_axis_faces(pr["points"], ua, va)]
        elif e.op == "hole" and p.get("z0") is not None and p.get("z1") is not None:
            out.append((na, float(p["z0"]), iid, ("z0",)))
            out.append((na, float(p["z1"]), iid, ("z1",)))
    return out


AXIS_EDGE_TOL = 4e-5  # |du| / length below which a polygon edge is a face along u (cleanliness counts
# faces as parallel when 1 - |cos| < 1e-9, i.e. below about 4.5e-5)


def _polygon_axis_faces(points, ua: int, va: int) -> list[tuple[int, float, tuple]]:
    """Faces of a polygon profile along its plane's axes: ``(world axis, value, key)`` for every
    edge parallel to an axis (within ``AXIS_EDGE_TOL``), edges on one line merged; ``key`` is
    ``("pu" | "pv", point indices)`` and setting it moves those points' coordinate."""
    pts = [(float(q[0]), float(q[1])) for q in points]
    n = len(pts)
    out = []
    for c, (name, ax) in enumerate((("pu", ua), ("pv", va))):
        groups: list = []  # [value, set of indices]
        for k in range(n):
            a, b = pts[k], pts[(k + 1) % n]
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if length <= 0 or abs(a[c] - b[c]) > AXIS_EDGE_TOL * length:
                continue
            v = 0.5 * (a[c] + b[c])
            for g in groups:
                if abs(g[0] - v) <= COINCIDENT_EPS:
                    g[1].update((k, (k + 1) % n))
                    break
            else:
                groups.append([v, {k, (k + 1) % n}])
        for v, idx in sorted(groups, key=lambda g: g[0]):
            vals = [pts[i][c] for i in idx]
            if max(vals) - min(vals) <= 1e-12:
                v = vals[0]  # an exact face keeps its exact value
            out.append((ax, v, (name, tuple(sorted(idx)))))
    return out


def _written(v: float) -> float:
    """``v`` as a program file stores it (``FLOAT_DP`` decimals)."""
    return round(float(v), FLOAT_DP)


def _rect_side_values(lo: float, hi: float, keep_lo: bool, keep_hi: bool) -> tuple[float, float]:
    """``(centre, size)`` of a rect side pair ``lo``, ``hi`` such that the written centre and size
    give the written sides exactly: a size of an odd number of grid steps (``10**-FLOAT_DP``) puts
    a side half a step off the grid, i.e. a near-coincident face where the sides were meant to meet
    another face, so the side not kept moves out by one step (outwards: a side that touched
    another face keeps touching it, it does not open a gap)."""
    q = 10.0 ** -FLOAT_DP
    a, b = _written(lo), _written(hi)
    if round((b - a) / q) % 2:
        if keep_lo and not keep_hi:
            b += q
        else:
            a -= q
    return _written((a + b) / 2), _written(b - a)


def _set_faces(action: Action, sets: dict) -> Action | None:
    """Set faces of one action: ``sets`` maps keys of :func:`_faces` to new values. Values are
    stored as a program file writes them (``FLOAT_DP`` decimals), and a rect keeps its moved sides
    exact after that rounding (:func:`_rect_side_values`)."""
    sets = {k: _written(v) for k, v in sets.items()}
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
        if any(k[0] in ("u0", "u1") for k in sets):
            pr["cx"], pr["w"] = _rect_side_values(u0, u1, ("u0",) in sets, ("u1",) in sets)
        if any(k[0] in ("v0", "v1") for k in sets):
            pr["cy"], pr["h"] = _rect_side_values(v0, v1, ("v0",) in sets, ("v1",) in sets)
    elif pr is not None and pr["type"] == "polygon":
        pr["points"] = [[float(q[0]), float(q[1])] for q in pr["points"]]
        for k, v in sets.items():
            if k[0] in ("pu", "pv"):
                c = 0 if k[0] == "pu" else 1
                if isinstance(k[1], tuple):  # point indices (:func:`_polygon_axis_faces`)
                    for i in k[1]:
                        pr["points"][i][c] = float(v)
                    continue
                for q in pr["points"]:
                    if abs(float(q[c]) - k[1]) <= 1e-12:
                        q[c] = float(v)
    a = Action(action.op, p)
    try:
        REGISTRY.validate(a)
    except ValueError:
        return None
    return a


def _op_boxes(items) -> dict:
    """id -> finite bounding box of the effective extrude/hole prism."""
    out = {}
    for iid, e in _effective(items).items():
        lo, hi = _box(e)
        out[iid] = (np.maximum(lo, -1e12), np.minimum(hi, 1e12))
    return out


def _near_clusters(items, mf: float) -> list[tuple[int, list, int]]:
    """Clusters of near-coincident faces: ``(axis, faces, pairs)`` with ``faces`` entries of
    :func:`_faces`. Two faces of different operations are linked when they are parallel, closer than
    ``mf`` and further apart than ``COINCIDENT_EPS``, and their operations overlap in projection
    (within ``mf``) -- the rule of decision 0025 estimated on the operations. Clusters with the
    most linked pairs come first."""
    faces = _faces(items)
    boxes = _op_boxes(items)
    out = []
    for axis in range(3):
        fs = sorted((f for f in faces if f[0] == axis), key=lambda f: f[1])
        others = [x for x in range(3) if x != axis]
        parent = list(range(len(fs)))

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        linked = set()
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                gap = fs[j][1] - fs[i][1]
                if gap >= mf:
                    break
                a_id, b_id = fs[i][2], fs[j][2]
                if a_id == b_id or gap <= COINCIDENT_EPS or a_id not in boxes or b_id not in boxes:
                    continue
                (alo, ahi), (blo, bhi) = boxes[a_id], boxes[b_id]
                if not all(alo[o] <= bhi[o] + mf and blo[o] <= ahi[o] + mf for o in others):
                    continue
                parent[find(i)] = find(j)
                linked.add((min(a_id, b_id), max(a_id, b_id)))
        if not linked:
            continue
        groups: dict = {}
        for k in range(len(fs)):
            groups.setdefault(find(k), []).append(fs[k])
        for cl in groups.values():
            if len(cl) < 2:
                continue
            ids = {f[2] for f in cl}
            n = sum(1 for p in linked if p[0] in ids and p[1] in ids)
            if n:
                out.append((axis, cl, n))
    out.sort(key=lambda t: (-t[2], t[0], t[1][0][1]))
    return out


def _unify_targets(st: _State, axis: int, cl: list, vol: dict) -> list[float]:
    """Values to try for one cluster, best first: a mesh hint inside it, the value of the largest
    operation, then the other values by the volume of the operations that hold them."""
    vals = [f[1] for f in cl]
    lo, hi = min(vals), max(vals)
    out: list[float] = []
    hint = [h for h in _hint_planes(st.hints, axis) if lo - TIDY_TOL <= h <= hi + TIDY_TOL]
    if hint:
        out.append(min(hint, key=lambda h: min(abs(h - v) for v in vals)))
    weight: dict = {}
    for f in cl:
        k = round(f[1], 9)
        weight[k] = weight.get(k, 0.0) + vol.get(f[2], 0.0)
    for k in sorted(weight, key=lambda k: (-weight[k], k)):
        v = next(f[1] for f in cl if round(f[1], 9) == k)
        if all(abs(v - o) > 1e-12 for o in out):
            out.append(v)
    return out


def _unify_faces(st: _State) -> None:
    """Near-coincident faces set to one value, cluster by cluster; whole clusters first, then the
    single pairs of a cluster that cannot move as a whole. Spends at most
    ``max(UNIFY_MIN_EVALS, UNIFY_EVALS_PER_OP * operations)`` exact evaluations (changes kept on a
    bound cost none)."""
    mf = st.min_feature
    n_ops = sum(1 for _, a in st.items if a.op in ("extrude", "hole", "fillet"))
    max_evals = max(UNIFY_MIN_EVALS, int(round(UNIFY_EVALS_PER_OP * n_ops)))
    ev0 = st.guard.evals
    tried: set = set()
    _unify_micro(st)
    _snap_vertices(st)
    clusters = _near_clusters(st.items, mf)
    if len(clusters) > 1:
        vol = {iid: _prism_volume(a) for iid, a in _effective(st.items).items()}
        picks = []
        for axis, cl, _n in clusters:
            if len({f[2] for f in cl}) == len(cl):
                targets = _unify_targets(st, axis, cl, vol)
                if targets:
                    picks.append((axis, cl, targets[0]))
        _unify_batch(st, picks)
    _unify_overlaps(st, max(OVERLAP_MIN_TRIES, n_ops // 2))
    for _round in range(3 * max(1, n_ops)):
        if st.out_of_time() or st.guard.evals - ev0 >= max_evals:
            return
        clusters = _near_clusters(st.items, mf)
        eff = _effective(st.items)
        vol = {iid: _prism_volume(a) for iid, a in eff.items()}
        progressed = False
        for axis, cl, _n in clusters:
            ids = [f[2] for f in cl]
            if len(ids) != len(set(ids)):
                continue  # two faces of one operation: a sliver, left to the small stage
            key = (axis, tuple(sorted((f[2], round(f[1], 9)) for f in cl)))
            if key in tried:
                continue
            tried.add(key)
            for target in _unify_targets(st, axis, cl, vol)[:3]:
                if st.out_of_time() or st.guard.evals - ev0 >= max_evals:
                    return
                if _apply_face_sets(st, cl, target, f"faces along {'xyz'[axis]} near {target:.3f} set to one value"):
                    progressed = True
                    break
            else:
                progressed = _unify_pairs(st, axis, cl, ev0, max_evals) or progressed
            if progressed:
                break  # faces moved: recompute the clusters
        if not progressed:
            return


def _unify_micro(st: _State) -> None:
    """Faces of a near cluster closer than ``MICRO_GAP`` to each other (rounding of the search's
    numbers, a rect side half a grid step off) set to one value: the value of the largest
    operation among them, in one batch. Such moves change the solid by almost nothing, so their
    bound fits and they cost no evaluation."""
    clusters = _near_clusters(st.items, st.min_feature)
    if not clusters:
        return
    vol = {iid: _prism_volume(a) for iid, a in _effective(st.items).items()}
    picks = []
    for axis, cl, _n in clusters:
        group: list = []
        for f in sorted(cl, key=lambda f: f[1]) + [None]:
            if f is not None and (not group or f[1] - group[-1][1] <= MICRO_GAP):
                group.append(f)
                continue
            ids = [g[2] for g in group]
            if len(group) > 1 and len(set(ids)) == len(ids) and group[-1][1] - group[0][1] > COINCIDENT_EPS:
                on_grid = [g for g in group if abs(_written(g[1]) - g[1]) <= 1e-9] or group
                target = _written(max(on_grid, key=lambda g: (vol.get(g[2], 0.0), -g[2]))[1])
                picks.append((axis, group, target))
            group = [f] if f is not None else []
    _unify_batch(st, picks)


def _unify_overlaps(st: _State, max_tries: int) -> None:
    """Two additions where a face of one lies inside the other, closer than ``min_feature`` to the
    other's opposite face, make a near-coincident pair, and making those faces meet exactly would
    split the solid (:func:`_makes_touch`). The face is moved through the other addition instead:
    flush with its far face (the same orientation: one face), else ``OVERLAP_DEPTH * min_feature``
    past the near face. Inside the other's material the solid does not change, which the exact
    evaluation confirms. At most ``max_tries`` changes are tried."""
    mf = st.min_feature
    tried: set = set()
    for _round in range(max_tries):
        if st.out_of_time():
            return
        eff = _effective(st.items)
        adds = {i: _box(a) for i, a in eff.items() if _is_add(a)}
        faces = _faces(st.items)
        found = None
        for i, (alo, ahi) in adds.items():
            for j, (blo, bhi) in adds.items():
                if i == j:
                    continue
                for ax in range(3):
                    others = [o for o in range(3) if o != ax]
                    if not all(alo[o] < bhi[o] - 1e-9 and blo[o] < ahi[o] - 1e-9 for o in others):
                        continue
                    # (face value of i, the near face of j, the far face of j, inward sign)
                    for v, near, far, sgn in ((ahi[ax], blo[ax], bhi[ax], 1.0), (alo[ax], bhi[ax], blo[ax], -1.0)):
                        d = sgn * (v - near)  # how far i's face is inside j
                        if not (COINCIDENT_EPS < d < mf and sgn * (far - v) > 0):
                            continue
                        if not (alo[ax] < near < ahi[ax]):
                            continue  # i must reach across j's near face
                        fs = [f for f in faces if f[2] == i and f[0] == ax and abs(f[1] - v) <= 1e-9]
                        for new_v in (_written(far), _written(near + sgn * OVERLAP_DEPTH * mf)):
                            if sgn * (far - new_v) < 0 or (i, ax, new_v) in tried or not fs:
                                continue
                            found = (i, j, ax, new_v, fs)
                            break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        if found is None:
            return
        i, j, ax, new_v, fs = found
        tried.add((i, ax, new_v))
        got = _face_sets(st.items, fs, new_v)
        if got is not None and st.try_change(got[0], "unify", got[1], f"face of {i} along {'xyz'[ax]} moved "
                                             f"through {j} (to {new_v:.3f}): the two no longer have near faces",
                                             small=True):
            eff = _effective(st.items)
            (alo, ahi), (blo, bhi) = _box(eff[i]), _box(eff[j])
            if np.all(alo >= blo - 1e-9) and np.all(ahi <= bhi + 1e-9):  # i now inside j: likely redundant
                st.try_change(_remove_ids(st.items, [i]), "unify", [i], f"removed {i}: inside {j} after the move",
                              small=True)


def _snap_vertices(st: _State) -> None:
    """Polygon profiles on one plane whose vertices lie within ``MICRO_GAP`` of each other (a
    profile the search found twice, with rounding differences): the vertices of the smaller
    operation are set to the larger one's, so their slanted edges become one face instead of a
    near-coincident pair. One change, bounded or evaluated."""
    eff = _effective(st.items)
    polys = [(iid, a) for iid, a in eff.items() if a.op == "extrude" and a.params["profile"]["type"] == "polygon"]
    if len(polys) < 2:
        return
    vol = {iid: _prism_volume(a) for iid, a in polys}
    moved: dict = {}  # id -> new points
    for x in range(len(polys)):
        for y in range(x + 1, len(polys)):
            (i, a), (j, b) = polys[x], polys[y]
            if a.params["plane"] != b.params["plane"]:
                continue
            big, small = (i, j) if (vol[i], -i) >= (vol[j], -j) else (j, i)
            if small in moved or big in moved:
                continue
            ref = np.asarray(eff[big].params["profile"]["points"], dtype=np.float64)
            pts = np.asarray(eff[small].params["profile"]["points"], dtype=np.float64)
            dist = np.linalg.norm(pts[:, None, :] - ref[None, :, :], axis=2)
            k = np.argmin(dist, axis=1)
            near = (dist[np.arange(len(pts)), k] <= MICRO_GAP) & (dist[np.arange(len(pts)), k] > 1e-9)
            if not near.any():
                continue
            new = pts.copy()
            new[near] = ref[k[near]]
            moved[small] = new.tolist()
    if not moved:
        return
    new_items = list(st.items)
    for n, (iid, a) in enumerate(new_items):
        if iid in moved and a.op == "extrude":
            p = copy.deepcopy(a.params)
            p["profile"]["points"] = moved[iid]
            na = Action(a.op, p)
            try:
                REGISTRY.validate(na)
            except ValueError:
                return
            new_items[n] = (iid, na)
    st.try_bounded(new_items, "unify", sorted(moved), f"vertices of {len(moved)} polygon(s) set to those of a "
                                                         "nearly identical profile")


def _unify_pairs(st: _State, axis: int, cl: list, ev0: int, max_evals: int) -> bool:
    """One operation's faces of a cluster moved onto another operation's value (both directions)."""
    by_id: dict = {}
    for f in cl:
        by_id.setdefault(f[2], []).append(f)
    ids = sorted(by_id)
    for a in ids:
        for b in ids:
            if a == b:
                continue
            target = by_id[b][0][1]
            if all(abs(f[1] - target) <= 1e-12 for f in by_id[a]):
                continue
            if st.out_of_time() or st.guard.evals - ev0 >= max_evals:
                return False
            if _apply_face_sets(st, by_id[a], target, f"faces of {a} along {'xyz'[axis]} set to {target:.3f} "
                                                       f"(the value of {b})"):
                return True
    return False


def _stage_unify(st: _State) -> None:
    if st.min_feature > 0:
        _unify_faces(st)
    _unify_radii(st)
    _unify_depths(st)
    # faces that now coincide can make slabs touch or holes line up: merge again
    n0 = len(st.log["changes"])
    rounds = 0
    while rounds < 50 and (_merge_cylinders(st) or _merge_slabs(st)):
        rounds += 1
    for c in st.log["changes"][n0:]:
        c["note"] += " (after unify)"


def _face_sets(items, faces, target):
    """``(new items, ids)`` with ``faces`` (entries of :func:`_faces`) set to ``target``, or ``None``."""
    by_id: dict = {}
    for _, v, iid, key in faces:
        if abs(v - target) > 1e-12:
            by_id.setdefault(iid, {})[key] = target
    if not by_id:
        return None
    new = list(items)
    for k, (iid, a) in enumerate(new):
        if iid in by_id:
            if a.op not in ("extrude", "hole"):
                return None
            na = _set_faces(a, by_id[iid])
            if na is None:
                return None
            new[k] = (iid, na)
    return new, list(by_id)


def _makes_touch(old_items, new_items, ids) -> bool:
    """True when a change of the operations ``ids`` turns two additions that overlapped into two
    that only touch (a face of one exactly on the opposite face of the other, their boxes
    overlapping across): manifold3d keeps such solids apart, so the result would gain a body."""
    old_eff, new_eff = _effective(old_items), _effective(new_items)
    adds_new = {i: _box(a) for i, a in new_eff.items() if _is_add(a)}
    adds_old = {i: _box(a) for i, a in old_eff.items() if _is_add(a)}
    for i in ids:
        if i not in adds_new or i not in adds_old:
            continue
        for j, (blo, bhi) in adds_new.items():
            if j == i or j not in adds_old:
                continue
            alo, ahi = adds_new[i]
            olo, ohi = adds_old[i]
            plo, phi = adds_old[j]
            for ax in range(3):
                others = [o for o in range(3) if o != ax]
                if not all(alo[o] < bhi[o] - 1e-9 and blo[o] < ahi[o] - 1e-9 for o in others):
                    continue
                for new_gap, old_gap in ((blo[ax] - ahi[ax], plo[ax] - ohi[ax]), (alo[ax] - bhi[ax], olo[ax] - phi[ax])):
                    if abs(new_gap) <= 1e-9 and old_gap < -1e-9:
                        return True
    return False


def _apply_face_sets(st, faces, target, note) -> bool:
    got = _face_sets(st.items, faces, target)
    if got is None or _makes_touch(st.items, got[0], got[1]):
        return False
    return st.try_bounded(got[0], "unify", got[1], note)


def _unify_batch(st: _State, picks: list, depth: int = 0) -> None:
    """Many clusters unified in one change (one bound or one evaluation instead of one per
    cluster); when the change is refused, the two halves are tried apart (``UNIFY_BATCH_DEPTH``
    levels), and what is left goes to the cluster-by-cluster loop. A batch that gives the solid more
    bodies is undone by the stage's body check (:func:`_undo_new_bodies`)."""
    if not picks or st.out_of_time():
        return
    new, ids, used = st.items, set(), []
    for axis, cl, target in picks:
        got = _face_sets(new, cl, target)
        if got is not None and not _makes_touch(new, got[0], got[1]):
            new = got[0]
            ids.update(got[1])
            used.append((axis, target))
    if not used:
        return
    note = (f"{len(used)} groups of near faces set to one value each "
            f"({', '.join(f'{chr(120 + ax)} = {v:.3f}' for ax, v in used[:6])}{', ...' if len(used) > 6 else ''})")
    if len(used) == 1:
        note = f"faces along {'xyz'[used[0][0]]} near {used[0][1]:.3f} set to one value"
    if st.try_bounded(new, "unify", sorted(ids), note):
        return
    if len(picks) == 1 or depth >= UNIFY_BATCH_DEPTH:
        return
    half = len(picks) // 2
    _unify_batch(st, picks[:half], depth + 1)
    _unify_batch(st, picks[half:], depth + 1)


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
        st.try_change(new, "unify", ids, f"{len(ids)} radii set to {target:.4f}", small=False)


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
            st.try_change(new, "unify", ids, f"{len(ids)} depths set to {target:.4f}", small=False)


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


# ====================================================================== stage 4: bodies

def _settable_faces(a: Action) -> list[tuple[int, float, int, tuple]]:
    """Faces of an extrude or bounded hole that :func:`_set_faces` can move:
    ``(world axis, value, outward sign, key)``."""
    p = a.params
    ua, va, na = PLANE_AXES[p["plane"]]
    out = []
    if a.op == "hole" and (p.get("z0") is None or p.get("z1") is None):
        return out
    out += [(na, float(p["z0"]), -1, ("z0",)), (na, float(p["z1"]), 1, ("z1",))]
    if a.op != "extrude":
        return out
    pr = p["profile"]
    if pr["type"] == "rect" and not float(pr.get("rot", 0.0) or 0.0):
        cx, cy, w, h = float(pr["cx"]), float(pr["cy"]), float(pr["w"]), float(pr["h"])
        out += [(ua, cx - w / 2, -1, ("u0",)), (ua, cx + w / 2, 1, ("u1",)),
                (va, cy - h / 2, -1, ("v0",)), (va, cy + h / 2, 1, ("v1",))]
    elif pr["type"] == "polygon":
        us = [float(q[0]) for q in pr["points"]]
        vs = [float(q[1]) for q in pr["points"]]
        out += [(ua, min(us), -1, ("pu", min(us))), (ua, max(us), 1, ("pu", max(us))),
                (va, min(vs), -1, ("pv", min(vs))), (va, max(vs), 1, ("pv", max(vs)))]
    return out


def _bbox(solid) -> tuple[np.ndarray, np.ndarray]:
    b = solid.bounding_box()
    return np.array(b[:3], dtype=np.float64), np.array(b[3:], dtype=np.float64)


def _box_solid(m, lo, hi):
    size = np.maximum(np.asarray(hi, float) - np.asarray(lo, float), 0.0)
    return m.Manifold.cube(size.tolist()).translate(np.asarray(lo, float).tolist())


def _body_candidates(st: _State, comp, others: list) -> list[tuple[float, list, str, list]]:
    """Changes that may join the body ``comp`` to one of ``others`` or remove it, cheapest first:
    ``(rank, new items, note, ops)``."""
    m = st.guard._mk._require()
    mf = max(st.min_feature, 1e-3)
    clo, chi = _bbox(comp)
    tol = 1e-6 * max(1.0, float(np.max(np.abs(np.concatenate([clo, chi]))))) + 1e-6
    eff = _effective(st.items)
    byid = dict(st.items)
    boxes = {iid: _box(e) for iid, e in eff.items()}

    def touches(lo, hi, grow):
        return bool(np.all(lo <= chi + grow) and np.all(clo <= hi + grow))

    makers = [iid for iid, e in eff.items() if _is_add(e)  # additions with volume inside the body's box
              and bool(np.all(np.minimum(boxes[iid][1], chi) - np.maximum(boxes[iid][0], clo) > tol))]
    other_boxes = [(_bbox(o), o) for o in others]
    cands: list = []
    # 1. join: a face of an addition that makes the body moves into a neighbouring body
    for iid in makers:
        a = byid[iid]
        for ax, v, s, key in _settable_faces(eff[iid]):
            lo, hi = boxes[iid]
            plo, phi = np.maximum(lo, clo), np.minimum(hi, chi)
            if np.any(phi[[x for x in range(3) if x != ax]] - plo[[x for x in range(3) if x != ax]] <= 0):
                continue
            plo, phi = plo.copy(), phi.copy()
            reach = 4.0 * mf  # the probe: the face's footprint on the body, swept outwards
            plo[ax], phi[ax] = (v, v + reach) if s > 0 else (v - reach, v)
            for (dlo, dhi), d in other_boxes:
                if np.any(dlo > phi + tol) or np.any(plo > dhi + tol):
                    continue
                probe = _box_solid(m, plo, phi)
                if not (solid_ok(probe) and solid_ok(d)):
                    continue
                hit = probe ^ d
                hv = float(hit.volume())
                if hv <= 0:
                    continue
                hlo, hhi = _bbox(hit)
                c, far = (hlo[ax], hhi[ax]) if s > 0 else (hhi[ax], hlo[ax])
                gap = (c - v) * s
                if gap > mf:
                    continue  # bodies further apart than min_feature are not joined (a bridge nobody drew)
                cover = hv / max(float(probe.volume()), 1e-12)
                opts = []
                if abs(far - (v + s * reach)) > tol and abs(far - c) > tol:
                    opts.append(far)  # onto the neighbour's far face: no new face near another
                pen = min(mf, 0.5 * abs(far - c))
                if pen > 1e-9:
                    opts.append(c + s * pen)
                for k, new_v in enumerate(opts):
                    na = _set_faces(a, {key: new_v})
                    if na is None:
                        continue
                    dist = (new_v - v) * s
                    cands.append((k - cover + dist / reach, _replace(st.items, iid, na),
                                  f"joined a body to its neighbour: face {key[0]} of {iid} moved by {dist:.3f}",
                                  [iid]))
    # 1b. join: an addition of a neighbour grows under or beside the body, up to the body's far side
    #     (a body that touches its neighbour only along an edge has no face to move into it)
    for (dlo, dhi), _d in other_boxes:
        if not touches(dlo, dhi, tol):
            continue
        for iid, e in eff.items():
            if iid in makers or not _is_add(e):
                continue
            lo, hi = boxes[iid]
            if not (np.all(lo <= dhi + tol) and np.all(dlo <= hi + tol)):
                continue
            for ax, v, s, key in _settable_faces(e):
                rest = [x for x in range(3) if x != ax]
                if np.any(np.minimum(hi, chi)[rest] - np.maximum(lo, clo)[rest] < -tol):
                    continue
                near_side, far = (clo[ax], chi[ax]) if s > 0 else (chi[ax], clo[ax])
                if (near_side - v) * s < -tol or (near_side - v) * s > tol or (far - v) * s > 4 * mf:
                    continue
                na = _set_faces(byid[iid], {key: far})
                if na is not None:
                    cands.append((1.5 + abs(far - v) / (4 * mf), _replace(st.items, iid, na),
                                  f"joined a body to its neighbour: face {key[0]} of {iid} moved under it to "
                                  f"{far:.3f}", [iid]))
    # 2. remove: the additions that only make the body
    inside = [iid for iid in makers if np.all(boxes[iid][0] >= clo - tol) and np.all(boxes[iid][1] <= chi + tol)]
    if inside and len(inside) < len([1 for e in eff.values() if _is_add(e)]):
        cands.append((10.0, _remove_ids(st.items, inside), f"removed a body: operations {inside}", inside))
    # 3. shorten an addition that makes the body at one of its ends
    for iid in makers:
        if iid in inside:
            continue
        lo, hi = boxes[iid]
        for ax, v, s, key in _settable_faces(eff[iid]):
            if s > 0 and chi[ax] >= hi[ax] - tol and clo[ax] > lo[ax] + tol:
                new_v = clo[ax]
            elif s < 0 and clo[ax] <= lo[ax] + tol and chi[ax] < hi[ax] - tol:
                new_v = chi[ax]
            else:
                continue
            na = _set_faces(byid[iid], {key: new_v})
            if na is not None:
                cands.append((20.0 + abs(new_v - v) / mf, _replace(st.items, iid, na),
                              f"removed a body: face {key[0]} of {iid} moved to {new_v:.3f}", [iid]))
    # 4. lengthen a cut next to the body over it
    for iid, e in eff.items():
        if not _is_cut(e) or iid not in boxes or not touches(*boxes[iid], tol + 1e-3):
            continue
        lo, hi = boxes[iid]
        for ax, v, s, key in _settable_faces(e):
            rest = [x for x in range(3) if x != ax]
            if np.any(np.minimum(hi, chi)[rest] - np.maximum(lo, clo)[rest] <= 0):
                continue
            far = chi[ax] if s > 0 else clo[ax]
            dist = (far - v) * s
            if dist <= tol or dist > 4 * mf:
                continue
            new_v = far + s * min(1e-3, 0.1 * mf)
            na = _set_faces(byid[iid], {key: new_v})
            if na is not None:
                cands.append((30.0 + dist / mf, _replace(st.items, iid, na),
                              f"removed a body: cut {iid} lengthened over it ({key[0]} to {new_v:.3f})", [iid]))
    cands.sort(key=lambda c: c[0])
    return cands


def _stage_bodies(st: _State) -> None:
    """Join or remove bodies of the result that the target does not have (decision 0038)."""
    g = st.guard
    if g.mode != "exact" or not st.items:
        return
    n_t = g.target_bodies()
    if st.limit is not None and st.pass_limit is not None:
        # extra bodies are not in the estimate the work budget was made from: once one is seen, the
        # stage may spend BODY_STAGE_EVALS more (within the pass's whole budget)
        try:
            n_now = len(g.components(st.program()))
            st.bodies_of = (st.items, n_now)
            extra = n_now > n_t
        except _KernelSkip:
            extra = False
        if extra:
            st.limit = max(st.limit, min(st.pass_limit, g.work + BODY_STAGE_EVALS))
            st.timed_out = False
    if st.bodies_of is not None and _same_items(st.bodies_of[0], st.items) and st.bodies_of[1] is not None \
            and st.bodies_of[1] <= n_t:
        return  # counted at the end of the last stage: no body to join or remove
    trials = 0
    for _round in range(8):
        comps = g.components(st.program())
        if len(comps) <= n_t or st.out_of_time():
            return
        done = False
        for comp in sorted(comps[n_t:], key=lambda c: float(c.volume())):
            others = [c for c in comps if c is not comp]
            for _, new, note, ops in _body_candidates(st, comp, others):
                if trials >= BODY_MAX_TRIALS or st.out_of_time():
                    return
                try:
                    prog = _emit(new)
                except ValueError:
                    continue
                if program_valid(prog) is not None:
                    continue
                trials += 1
                if len(g.components(prog)) >= len(comps):
                    continue
                if st.try_change(new, "bodies", ops, note, small=True):
                    done = True
                    break
            if done:
                break
        if not done:
            return


# ====================================================================== stage 5: small features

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
    k = ("w", pts.tobytes())
    hit = _MEMO.get(k)
    if hit is None:
        hit = _MEMO[k] = (None, _polygon_min_width_raw(pts))
    return hit[1]


def _polygon_min_width_raw(pts: np.ndarray) -> float:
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
        if g0 is not None and st.out_of_time():
            g0 = None  # no time left to screen the rest: slivers only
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


# ====================================================================== stage 6: order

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


# ====================================================================== stage 7: tidy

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
            # only coordinates of faces (levels with an edge parallel to the axis): moving the end of a
            # slanted edge turns that edge and can lay it next to another face
            pts = [(float(x), float(y)) for x, y in pr["points"]]
            n = len(pts)
            flat = [{pts[j][c] for j in range(n) if pts[j][c] == pts[(j + 1) % n][c]} for c in (0, 1)]
            pr["points"] = [[t(x) if x in flat[0] else x, t(y) if y in flat[1] else y] for x, y in pts]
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
        if _akey(na) != _akey(a):
            try:
                REGISTRY.validate(na)
            except ValueError:
                na = a
        if _akey(na) != _akey(a):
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

_STAGE_FUNCS = (("merge", _stage_merge), ("bodies", _stage_bodies), ("unify", _stage_unify),
                ("drop", _stage_drop), ("small", _stage_small), ("order", _stage_order), ("tidy", _stage_tidy))


def cleanup_program(program, target_mesh, *, min_feature: float | None = None, simplify_budget: float = 1e-3,
                    hints: dict | None = None, preferred: dict | None = None, voxel_ctx=None, judge=None,
                    stages=STAGES, max_evals: int | str | None = "auto", deadline: float | None = None,
                    time_budget_ms: float | None = None):
    """Clean a finished program under an accuracy guard (decision 0026, contract K4).

    ``program``: list of :class:`Action` (or action dicts); ``target_mesh``: the target in the
    program's frame; ``min_feature``: ``None`` = ``max(0.4, 0.004 * bbox diagonal)`` of the target,
    0 turns the small stage off; ``simplify_budget``: IoU loss allowed to the whole pass (a program
    at or above ``SUCCESS_IOU`` never drops below it); ``hints``: mesh hints
    (``mesh_hints.extract_hints``); ``preferred``: ``{"diameter": [...], "depth": [...],
    "fillet_r": [...], "length": [...]}``; ``voxel_ctx``: ``(target_grid, origin, pitch)``, used for
    the voxel screen and, when the target is not a valid manifold, for the guard; ``judge``: an
    optional ``mesh_kernel.ExactJudge`` of the same target to share its caches; ``stages``: the
    stages to run (default all of ``STAGES``); ``max_evals``: the pass's work budget in units of
    guard work (``"auto"``: :func:`auto_eval_budget` of the program's length and dirt; ``None``: no
    limit of its own); ``deadline``: an absolute ``time.perf_counter()`` value (the run's deadline,
    contract K18): nothing is started that would end after it, and once it is reached the best
    program so far is returned with ``log["deadline"] = True``; ``time_budget_ms``: an outer time
    limit of the pass's own (default none; like the deadline, but the final checks still run).

    Returns ``(program, log)``; ``log`` has ``changes``, ``removed_small``, ``iou_before``,
    ``iou_after``, ``ops_before``, ``ops_after``, ``program_before``, ``guard`` (``"exact"`` or
    ``"voxel"``), ``ms``, ``evals``, ``work`` (guard work spent), ``min_feature``, ``budget_evals``
    (the pass's work budget), ``budget_ms`` (its own time limit, if any), ``deadline`` (True when
    the caller's deadline stopped the pass), ``by`` (``"work"`` when only the work budget stopped a
    stage, ``"clock"`` when a time limit did, else ``None``), ``stage_ms`` (time per stage),
    ``stage_work`` (work per stage),
    ``bodies_before``/``bodies_after`` (connected bodies of the solid, when counted) and
    ``target_bodies``. Never raises.
    """
    t0 = time.perf_counter()
    log: dict[str, Any] = {"changes": [], "removed_small": [], "iou_before": None, "iou_after": None,
                           "ops_before": 0, "ops_after": 0, "program_before": [], "guard": None, "ms": 0.0,
                           "evals": 0, "work": 0, "min_feature": None, "budget_evals": None, "budget_ms": None,
                           "deadline": False, "by": None, "stage_ms": {}, "stage_work": {},
                           "bodies_before": None, "bodies_after": None, "target_bodies": None}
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
    try:  # revolve (M4, plan V item 4): a rectangular revolve becomes a hole or a round extrusion
        from .revolve_proposals import rect_revolve_rewrite  # revolve

        prog_in, revolve_notes = rect_revolve_rewrite(prog_in)  # revolve
        log["changes"].extend(revolve_notes)  # revolve
        out = list(prog_in)  # revolve
    except Exception:  # noqa: BLE001 - revolve: the rule never loses the program
        prog_in = [_as_action(a) for a in program]  # revolve: the program as it was given
    try:
        hard = None if deadline is None else float(deadline)
        if hard is not None and not math.isfinite(hard):
            hard = None
    except (TypeError, ValueError):
        hard = None
    if max_evals == "auto":
        own_w: int | None = auto_eval_budget(sum(1 for a in prog_in if a.op != "stop"),
                                             _input_dirt(prog_in, target_mesh, voxel_ctx, min_feature))
    else:
        own_w = None if max_evals is None else max(0, int(max_evals))
    log["budget_evals"] = own_w
    own_ms = None if time_budget_ms is None else max(0.0, float(time_budget_ms))
    log["budget_ms"] = own_ms
    clock_limit = None if own_ms is None else t0 + own_ms / 1000.0
    if hard is not None and time.perf_counter() >= hard:  # outer limit (K18)
        log["deadline"] = True
        log["by"] = "clock"
        log["changes"].append({"stage": "budget", "ops": [], "iou_before": None, "iou_after": None,
                               "note": "deadline already reached: program returned unchanged"})
    else:
        _MEMO.clear()
        try:
            out = _run(prog_in, target_mesh, log, min_feature, simplify_budget, hints, preferred, voxel_ctx, judge,
                       stages, own_w, hard, clock_limit)
        except Exception as e:  # noqa: BLE001 - the pass never loses the program
            log["changes"].append({"stage": "pass", "ops": [], "iou_before": None, "iou_after": None,
                                   "note": f"clean-up failed ({type(e).__name__}: {e}); program returned unchanged"})
            out = list(prog_in)
        finally:
            _MEMO.clear()
    if program_valid(out) is not None:
        out = list(prog_in)
    if hard is not None and time.perf_counter() >= hard:  # the deadline passed during the pass: it may have acted
        log["deadline"] = True
        log["by"] = "clock"
    log.pop("_input_program", None)
    log["ops_after"] = len(out)
    log["ms"] = (time.perf_counter() - t0) * 1000.0
    return out, log


def _resolve_min_feature(target_mesh, voxel_ctx, min_feature) -> float:
    if min_feature is None:
        if target_mesh is not None and len(getattr(target_mesh, "faces", [])):
            min_feature = default_min_feature(np.asarray(target_mesh.bounds))
        elif voxel_ctx is not None:
            g, o, p = voxel_ctx
            min_feature = default_min_feature([o, np.asarray(o) + np.asarray(np.shape(g)) * float(p)])
        else:
            min_feature = 0.4
    return max(0.0, float(min_feature))


def _input_dirt(prog_in, target_mesh, voxel_ctx, min_feature) -> int:
    """Defects of the input estimated on its operations (for the automatic time budget); 0 when
    they cannot be estimated."""
    try:
        if program_valid(prog_in) is not None:
            return 0
        mf = _resolve_min_feature(target_mesh, voxel_ctx, min_feature)
        return _proxy_dirt(_to_items([a for a in prog_in if a.op != "stop"]), mf) if mf > 0 else 0
    except Exception:  # noqa: BLE001 - an estimate only
        return 0


def _count_bodies(st: _State, items) -> int | None:
    """Connected bodies of the solid of ``items`` (exact guard only), ``None`` when not countable."""
    if st.guard.mode != "exact":
        return None
    try:
        return len(st.guard.components(_emit(items)))
    except (_KernelSkip, ValueError):
        return None


def _written_check(st: _State, out: list[Action], prog_in: list[Action], log: dict, hard_deadline,
                   snapshots=()) -> list[Action]:
    """The result as written (:meth:`_Guard.written`) is what is scored: it may not have more bodies
    than the input's written result, and its IoU may not be below the input's (as built, or as
    written when the input itself reads back lower) by more than the guard allows. Zero-thickness shells
    and faces that coincide exactly can read back other than the guard's solid. Falls back to the
    program before the order stage, else to the input program. Skipped (with a note) when the
    pass's time is used up. Sets ``log["iou_written"]``."""
    # (the snapshots are tried from the last stage back while the time lasts)
    g = st.guard
    if g.mode != "exact" or [_akey(a) for a in out] == [_akey(a) for a in prog_in]:
        return out
    if hard_deadline is not None:
        expected = 2.0 * (g.eval_ms / g.evals) / 1000.0 if g.evals else 0.0  # about two evaluations
        if time.perf_counter() + expected >= hard_deadline:  # outer limit (K18)
            st.clock_stop(deadline=True)
            log["changes"].append({"stage": "budget", "ops": [], "iou_before": None, "iou_after": None,
                                   "note": "written result not checked: the time budget is used up"})
            return out
    try:
        base = st.base if st.base is not None else g.iou(prog_in)
        allowed = st.cap() + 1e-9
        n_out, i_out = g.written(out)
        log["iou_written"] = i_out
        if n_out <= g.target_bodies() and base - i_out <= allowed:
            return out
        n_in, i_in = g.written(prog_in)
    except (_KernelSkip, ValueError) as e:
        log["changes"].append({"stage": "guard", "ops": [], "iou_before": None, "iou_after": None,
                               "note": f"written result not checked ({e})"})
        return out

    def fits(n, i):  # as written, compared with the input as built or as written
        return n <= max(n_in, g.target_bodies()) and (base - i <= allowed or i_in - i <= allowed)

    if fits(n_out, i_out):
        return out
    why = (f"the written result would have {n_out} bodies (input {n_in}) and IoU {i_out:.5f} "
           f"(input {i_in:.5f} as written, {base:.5f} as built)")
    seen = {tuple(_akey(a) for a in out), tuple(_akey(a) for a in prog_in)}
    for name, items in reversed(list(snapshots)):
        if name not in ("small", "drop", "unify", "bodies"):
            continue
        if hard_deadline is not None and time.perf_counter() >= hard_deadline:  # outer limit (K18)
            st.clock_stop(deadline=True)
            break
        try:
            prog = _emit(items)
            k = tuple(_akey(a) for a in prog)
            if k in seen:
                continue
            seen.add(k)
            n_s, i_s = g.written(prog)
            if fits(n_s, i_s) and base - g.iou(prog) <= allowed:
                log["changes"].append({"stage": "guard", "ops": [], "iou_before": None, "iou_after": None,
                                       "note": f"{why}; program after stage {name} returned"})
                log["iou_after"] = g.iou(prog)
                log["iou_written"] = i_s
                return prog
        except (_KernelSkip, ValueError):
            continue
    log["changes"].append({"stage": "guard", "ops": [], "iou_before": None, "iou_after": None,
                           "note": f"{why}; input program returned"})
    log["iou_after"] = log["iou_before"]
    log["iou_written"] = i_in
    return list(prog_in)


def _run(prog_in, target_mesh, log, min_feature, budget, hints, preferred, voxel_ctx, judge, stages, work_budget=None,
         hard_deadline=None, clock_limit=None):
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
    min_feature = _resolve_min_feature(target_mesh, voxel_ctx, min_feature)
    log["min_feature"] = min_feature
    def screen():
        return _Screen(target_mesh, voxel_ctx, prog_in)

    st = _State(_to_items(prog_in), guard, screen, min_feature, max(0.0, float(budget)), hints, preferred, log)
    st.next_id = len(prog_in)
    st.hard_deadline = hard_deadline
    st.clock_limit = clock_limit
    if work_budget is not None:
        st.pass_limit = max(float(work_budget), float(EVAL_BUDGET_MAX))
    st.target_mesh = target_mesh
    if judge is not None and getattr(judge, "ok", False):
        st.ensure_base()
    snapshots = [(None, list(st.items))]
    n_bodies = None  # bodies of st.items, when counted
    cosmetic_end = None  # drop, order and tidy share COSMETIC_SHARE of the pass's work
    # the stages share STAGES_WORK_SHARE of the work budget (a count: the same on every machine)
    stage_end = None if work_budget is None else STAGES_WORK_SHARE * float(work_budget)
    for name, fn in _STAGE_FUNCS:
        if name not in stages:
            continue
        if st.past_hard_deadline():  # outer limit (K18)
            log["changes"].append({"stage": "budget", "ops": [], "iou_before": None, "iou_after": None,
                                   "note": f"deadline reached before stage {name}: later stages not run"})
            break
        ts = time.perf_counter()
        ws = guard.work
        before = (list(st.items), st.cur, st.lossless_loss, st.small_loss, len(log["changes"]),
                  len(log["removed_small"]), st.unproven)
        if stage_end is not None:  # each stage may spend a share of what is left, so later stages get work
            st.limit = min(stage_end, ws + STAGE_SHARE.get(name, 1.0) * max(0.0, stage_end - ws))
            if name in COSMETIC_STAGES:
                if cosmetic_end is None:
                    cosmetic_end = ws + COSMETIC_SHARE * stage_end
                st.limit = min(st.limit, cosmetic_end)
        st.timed_out = False
        st.stage = name
        st.geom_changed = False
        st.change_snaps = []
        try:
            fn(st)
            if guard.mode == "exact" and st.geom_changed:
                # a stage may never add a body (decision 0025's bodies_extra)
                if st.past_hard_deadline():
                    raise _KernelSkip("the deadline came before its bodies could be counted")
                if n_bodies is None and st.bodies_of is not None and _same_items(st.bodies_of[0], before[0]):
                    n_bodies = st.bodies_of[1]  # counted by the bodies stage
                    log["bodies_before"] = n_bodies if log["bodies_before"] is None else log["bodies_before"]
                if n_bodies is None:
                    n_bodies = _count_bodies(st, before[0])
                    log["bodies_before"] = n_bodies if log["bodies_before"] is None else log["bodies_before"]
                n_new = _count_bodies(st, st.items)
                if n_bodies is not None and n_new is not None and n_new > n_bodies:
                    n_new = _undo_new_bodies(st, n_bodies, n_new)
                n_bodies = n_new
                st.bodies_of = (st.items, n_bodies)
        except Exception as e:  # noqa: BLE001 - skip the stage, keep the program
            st.items, st.cur, st.lossless_loss, st.small_loss = before[0], before[1], before[2], before[3]
            st.unproven = before[6]
            del log["changes"][before[4]:]
            del log["removed_small"][before[5]:]
            log["changes"].append({"stage": name, "ops": [], "iou_before": None, "iou_after": None,
                                   "note": f"stage skipped ({type(e).__name__}: {e})"})
        log["stage_ms"][name] = round((time.perf_counter() - ts) * 1000.0, 2)
        log["stage_work"][name] = guard.work - ws
        snapshots.append((name, list(st.items)))
    if log["bodies_before"] is None and guard.mode == "exact" and "bodies" in stages:
        log["bodies_before"] = n_bodies
    log["bodies_after"] = n_bodies
    try:
        log["target_bodies"] = guard.target_bodies() if guard.mode == "exact" else None
    except _KernelSkip:
        log["target_bodies"] = None
    out = st.program()
    if st.base is not None:  # something was evaluated: check the final program once more
        if not _final_check(st, guard, out, snapshots, prog_in, log, hard_deadline):
            out = st.final_program
    elif st.unproven:
        log["iou_before"] = log["iou_after"] = None
    out = _written_check(st, out, prog_in, log, hard_deadline, snapshots)
    log["evals"] = guard.evals
    log["work"] = guard.work
    return out


def _undo_new_bodies(st: _State, n_bodies: int, n_new: int) -> int:
    """The changes of the current stage gave the solid more bodies (``n_bodies -> n_new``): undo
    them from the last one back until the count is no longer above ``n_bodies`` (at most
    ``MAX_BODY_UNDO`` counts, then the whole stage). Returns the count after the undo. Raises
    :class:`_KernelSkip` (the stage is skipped as a whole) when no undo is possible."""
    snaps = st.change_snaps
    for k in range(len(snaps) - 1, max(-1, len(snaps) - 1 - MAX_BODY_UNDO), -1):
        if st.past_hard_deadline():
            break
        n = _count_bodies(st, snaps[k][0])
        if n is not None and n <= n_bodies:
            undone = len(snaps) - k
            st.restore(k)
            st.log["changes"].append({"stage": st.stage, "ops": [], "iou_before": None, "iou_after": None,
                                      "note": f"last {undone} change(s) undone: they would add a body "
                                              f"({n_bodies} -> {n_new})"})
            return n
    raise _KernelSkip(f"its changes would add a body ({n_bodies} -> {n_new})")


def _final_check(st, guard, out, snapshots, prog_in, log, hard_deadline) -> bool:
    """Evaluate the final program once more; on failure set ``st.final_program`` to the last stage
    snapshot that holds the guard. Returns True when ``out`` stands. Skipped (and ``out`` kept, its
    changes having been checked or bounded one by one) when the pass's time is used up."""
    if hard_deadline is not None:
        expected = (guard.eval_ms / guard.evals) / 1000.0 if guard.evals else 0.0
        if time.perf_counter() + expected >= hard_deadline:  # outer limit (K18)
            st.clock_stop(deadline=True)
            log["changes"].append({"stage": "budget", "ops": [], "iou_before": None, "iou_after": None,
                                   "note": "final check not run: the time budget is used up (every change was "
                                           "evaluated or bounded when it was made)"})
            log["iou_before"] = st.base
            log["iou_after"] = st.cur
            return True
    base = st.base
    allowed = st.cap() + 1e-9
    try:
        final = guard.iou(out)
    except _KernelSkip as e:
        log["changes"].append({"stage": "guard", "ops": [], "iou_before": None, "iou_after": None,
                               "note": f"final check skipped ({e}); input program returned"})
        st.final_program = list(prog_in)
        log["iou_before"] = log["iou_after"] = base
        return False
    if base - final <= allowed:
        log["iou_before"], log["iou_after"] = base, final
        return True
    # should not happen: a change applied without an evaluation was not identical after all
    for name, items in reversed(snapshots[:-1]):
        prog = _emit(items)
        try:
            v = guard.iou(prog)
        except _KernelSkip:
            continue
        if base - v <= allowed:
            log["changes"].append({"stage": "guard", "ops": [], "iou_before": final, "iou_after": v,
                                   "note": f"final check failed; reverted to the program after "
                                           f"stage {name or 'input'}"})
            st.final_program = prog
            log["iou_before"], log["iou_after"] = base, v
            return False
    st.final_program = list(prog_in)
    log["iou_before"] = log["iou_after"] = base
    return False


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
