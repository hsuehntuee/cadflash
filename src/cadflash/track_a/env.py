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

__all__ = ["Observation", "MeshToCadEnv", "snap_program", "load_mesh", "hint_pins", "TARGET_MESH_MAX_FACES",
           "PIN_TOL_MM", "FRAME_CONVENTION"]

TARGET_MESH_MAX_FACES = 50_000  # decision 0011: larger inputs get no target_mesh payload
PIN_TOL_MM = 0.02  # a value this close to a mesh hint is pinned to it by snap_program
FRAME_CONVENTION = "p_aligned = rotation @ p_input"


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


def snap_program(program, executor: VoxelExecutor, target, budget: float = 0.002, grids=(1.0, 0.5, 0.1),
                 hints: dict | None = None):
    """Round each action's numbers to the coarsest grid in ``grids`` (mm) such that the IoU
    against ``target`` never falls more than ``budget`` below the unsnapped program's IoU.
    Actions are snapped one at a time, in program order; an action that cannot be snapped
    within the budget keeps its exact values.

    With mesh ``hints``, a value within ``PIN_TOL_MM`` of a hint is pinned (see :func:`hint_pins`):
    it takes the hint value rounded to 0.01 mm and is never moved to the coarse grid. When no grid
    passes the budget, the pinned values alone are still applied if they pass."""
    base = iou_fn(executor.execute(program), target)
    prog = list(program)
    for i, a in enumerate(prog):
        if a.op == "stop":
            continue
        pins = hint_pins(a, hints, prog) if hints else {}
        for q in tuple(grids) + ((None,) if pins else ()):
            cand = Action(a.op, _round_params(a.params, q, pins=pins))
            try:
                REGISTRY.validate(cand)
            except ValueError:
                continue
            trial = prog[:i] + [cand] + prog[i + 1 :]
            if iou_fn(executor.execute(trial), target) >= base - budget:
                prog = trial
                break
    return prog


def _merge_vertices(v: np.ndarray, f: np.ndarray, quantum: float = 1e-8):
    """Merge vertices that agree to ``quantum`` mm (as trimesh's default merge does). Groups come from
    a 1-D unique of a 64-bit mix of the quantised coordinates, verified exactly (a lexsort of the
    three coordinates is the fallback on a hash collision). Returns ``(vertices, faces)``."""
    if len(v) == 0:
        return v, f
    if float(np.abs(v).max()) / quantum > 4e18:  # would overflow int64: fall back to trimesh
        import trimesh

        m = trimesh.Trimesh(v, f, process=False)
        m.merge_vertices()
        return np.asarray(m.vertices), np.asarray(m.faces)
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


def load_mesh(path_or_mesh, fill: bool = True):
    """Load any format trimesh reads (scenes are concatenated) and clean it: merge vertices, drop
    degenerate and duplicate faces and unused vertices, make the winding consistent and outward,
    and close holes when the mesh is not watertight (``voxelize.cap_holes``, then
    ``trimesh.repair.fill_holes`` on whatever is left). Returns ``(mesh, info)``; ``info["repair"]``
    lists what was done and ``info["load_ms"]`` (reading) / ``info["repair_ms"]`` (the rest) the times.
    The cleaning works on plain arrays: trimesh's cached properties re-hash the arrays on every
    access, which costs more than the work itself on large meshes."""
    import trimesh

    t0 = time.perf_counter()
    if isinstance(path_or_mesh, trimesh.Trimesh):
        loaded = path_or_mesh
    else:
        loaded = trimesh.load(str(path_or_mesh), force="mesh", process=False)
        if isinstance(loaded, trimesh.Scene):  # force="mesh" normally concatenates already
            geoms = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh)]
            loaded = trimesh.util.concatenate(geoms) if geoms else trimesh.Trimesh()
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"{path_or_mesh}: no triangle mesh found ({type(loaded).__name__})")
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
        raise ValueError(f"{path_or_mesh}: the mesh has no usable faces")
    v, f = _compact(v, f)
    watertight, consistent = _edge_stats(f, len(v))
    if not consistent:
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
    mesh = trimesh.Trimesh(v, f, process=False)
    repair_ms = (time.perf_counter() - t1) * 1000.0
    return mesh, {"repair": rep, "load_ms": load_ms, "repair_ms": repair_ms}


class MeshToCadEnv:
    track = "a"
    primary = "iou"

    def __init__(self, target, origin, pitch, input_info: dict | None = None, config: dict | None = None,
                 iou_done: float = 0.985, log=None, snap: bool = True):
        self.target = np.asarray(target, dtype=bool)
        self.target.flags.writeable = False
        self.origin = np.asarray(origin, dtype=np.float64)
        self.pitch = float(pitch)
        self.executor = VoxelExecutor(self.target.shape, self.origin, self.pitch)
        self.input_info = dict(input_info or {"kind": "grid"})
        self.config = dict(config or {})
        self.config.setdefault("res", int(self.target.shape[0]))
        self.config.setdefault("iou_done", iou_done)
        self.iou_done = float(iou_done)
        self.log = log
        self.snap = snap
        self.n_target = int(np.count_nonzero(self.target))
        self.final_info: dict = {}
        self.mesh = None  # the input mesh in the aligned frame (from_mesh only)
        self.mesh_hints: dict | None = None
        self.rotation = np.eye(3)  # p_aligned = rotation @ p_input
        self.aligned = False
        self.align_info: dict = {}
        self.reset()

    # ------------------------------------------------------------ construction
    @classmethod
    def from_mesh(cls, path, res: int = 64, align: bool = True, hints: bool = True, **kw) -> "MeshToCadEnv":
        """Build the env from a mesh file (any format trimesh reads) or a ``trimesh.Trimesh``.

        Stages, each timed into ``input_info["timings"]``: load (read + clean), repair (hole
        filling), align (``align_mesh``, skipped with ``align=False``), voxelize (fast Z parity for
        watertight meshes, robust otherwise), hints (``mesh_hints.extract_hints`` when that module
        exists). ``env.mesh`` is the cleaned mesh in the aligned frame."""
        from .voxelize import voxelize_mesh

        mesh, linfo = load_mesh(path)
        rep = linfo["repair"]
        t = time.perf_counter()
        if align:
            from .align import align_mesh, apply_rotation

            R, ainfo = align_mesh(mesh)
            mesh = apply_rotation(mesh, R)
        else:
            R, ainfo = np.eye(3), {"method": "none", "angle_deg": 0.0}
        align_ms = (time.perf_counter() - t) * 1000.0

        t = time.perf_counter()
        vinfo: dict = {}
        grid, origin, pitch = voxelize_mesh(mesh, res=res, mode="auto" if rep["watertight"] else "robust",
                                            info=vinfo)
        vox_ms = (time.perf_counter() - t) * 1000.0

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

        timings = {"load_ms": linfo["load_ms"], "repair_ms": linfo["repair_ms"], "align_ms": align_ms,
                   "voxelize_ms": vox_ms, "hints_ms": hints_ms}
        align_rec = {"rotation": np.asarray(R).tolist(), "aligned": bool(align), "method": ainfo.get("method"),
                     "angle_deg": round(float(ainfo.get("angle_deg", 0.0)), 6)}
        for k in ("planar_area_frac", "warning"):
            if k in ainfo:
                align_rec[k] = ainfo[k]
        info = {
            "kind": "mesh",
            "path": None if not isinstance(path, (str, Path)) else str(path),
            "triangles": int(len(mesh.faces)),
            "watertight": bool(rep["watertight"]),
            "bounds": np.asarray(mesh.bounds).tolist(),
            "voxelize_ms": round(vox_ms, 3),
            "voxelize": vinfo,
            "repair": rep,
            "align": align_rec,
            "timings": {k: round(v, 3) for k, v in timings.items()},
        }
        if hints_note:
            info["hints_note"] = hints_note
        env = cls(grid, origin, pitch, input_info=info, **kw)
        env.mesh = mesh
        env.mesh_hints = mesh_hints
        env.rotation = np.asarray(R, dtype=np.float64)
        env.aligned = bool(align)
        env.align_info = dict(ainfo)
        if ainfo.get("warning"):
            env._log("warning", "align: " + ainfo["warning"])
        return env

    def frame(self) -> dict:
        """The output frame (decision 0009)."""
        return {"rotation": np.asarray(self.rotation).tolist(), "aligned": bool(self.aligned),
                "convention": FRAME_CONVENTION}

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
        return Observation(
            target=self.target, current=cur, missing=missing, extra=extra,
            program=list(self._stack[-1]["program"]), step=self._steps, banned=set(self.banned),
            origin=self.origin, pitch=self.pitch, executor=self.executor,
            iou=self._values(self._stack[-1])["iou"],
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

    def finish(self, out_dir) -> dict:
        from .export import export_program
        from .metrics import chamfer

        prog = self.program()
        if self.snap and prog:
            before = self._values(self._stack[-1])["iou"]
            snapped = snap_program(prog, self.executor, self.target, hints=self.mesh_hints)
            grid = self.executor.execute(snapped)
            after = iou_fn(grid, self.target)
            self._stack.append({"program": snapped, "grid": grid, "values": None})
            pinned = " (values on mesh hints pinned to 0.01 mm)" if self.mesh_hints else ""
            self._log("info", f"snapped parameters to a 1.0/0.5/0.1 mm grid{pinned}: IoU {before:.4f} -> {after:.4f}")
        grid = self.current
        self.final_info = {"chamfer_voxel_mm": chamfer(grid, self.target, self.origin, self.pitch)}
        out = Path(out_dir)
        outputs = dict(export_program(self.program(), grid, self.origin, self.pitch, out, log=self._log) or {})
        out.mkdir(parents=True, exist_ok=True)
        (out / "frame.json").write_text(json.dumps(self.frame(), indent=1), encoding="utf-8")
        outputs["frame"] = out / "frame.json"
        return outputs
