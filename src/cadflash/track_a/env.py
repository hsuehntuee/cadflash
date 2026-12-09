"""MeshToCadEnv: the Track A environment (target voxel grid -> program of CAD ops)."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.dsl import Action
from ..core.env import Metrics, StepResult
from ..core.events import voxels_pair_payload, voxels_payload
from .executor import VoxelExecutor
from .metrics import iou as iou_fn
from .ops import REGISTRY

__all__ = ["Observation", "MeshToCadEnv", "snap_program"]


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


def _round_params(params, q: float, rot_q: float = 0.5):
    out = {}
    for k, v in params.items():
        if k in ("plane", "mode", "type", "step"):
            out[k] = v
        elif k == "profile":
            out[k] = _round_params(v, q, rot_q)
        elif k == "points":
            out[k] = [[round(round(c / q) * q, 4) for c in pt] for pt in v]
        elif k == "rot":
            out[k] = round(round(float(v) / rot_q) * rot_q, 4)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = round(round(float(v) / q) * q, 4)
        else:
            out[k] = copy.deepcopy(v)
    return out


def snap_program(program, executor: VoxelExecutor, target, budget: float = 0.002, grids=(1.0, 0.5, 0.1)):
    """Round each action's numbers to the coarsest grid in ``grids`` (mm) such that the IoU
    against ``target`` never falls more than ``budget`` below the unsnapped program's IoU.
    Actions are snapped one at a time, in program order; an action that cannot be snapped
    within the budget keeps its exact values."""
    base = iou_fn(executor.execute(program), target)
    prog = list(program)
    for i, a in enumerate(prog):
        if a.op == "stop":
            continue
        for q in grids:
            cand = Action(a.op, _round_params(a.params, q))
            try:
                REGISTRY.validate(cand)
            except ValueError:
                continue
            trial = prog[:i] + [cand] + prog[i + 1 :]
            if iou_fn(executor.execute(trial), target) >= base - budget:
                prog = trial
                break
    return prog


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
        self.reset()

    # ------------------------------------------------------------ construction
    @classmethod
    def from_mesh(cls, path, res: int = 64, **kw) -> "MeshToCadEnv":
        import trimesh

        from .voxelize import voxelize_mesh

        mesh = trimesh.load(str(path), force="mesh")
        mesh.merge_vertices()
        t = time.perf_counter()
        grid, origin, pitch = voxelize_mesh(mesh, res=res)
        vox_ms = (time.perf_counter() - t) * 1000.0
        info = {
            "kind": "mesh",
            "path": str(path),
            "triangles": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "bounds": np.asarray(mesh.bounds).tolist(),
            "voxelize_ms": round(vox_ms, 3),
        }
        env = cls(grid, origin, pitch, input_info=info, **kw)
        env.mesh = mesh
        return env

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
        return {
            "input": self.input_info,
            "config": self.config,
            "target": voxels_payload(self.target, self.origin, self.pitch),
            "units": "mm",
        }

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
            snapped = snap_program(prog, self.executor, self.target)
            grid = self.executor.execute(snapped)
            after = iou_fn(grid, self.target)
            self._stack.append({"program": snapped, "grid": grid, "values": None})
            self._log("info", f"snapped parameters to a 1.0/0.5/0.1 mm grid: IoU {before:.4f} -> {after:.4f}")
        grid = self.current
        self.final_info = {"chamfer_voxel_mm": chamfer(grid, self.target, self.origin, self.pitch)}
        out = Path(out_dir)
        return export_program(self.program(), grid, self.origin, self.pitch, out, log=self._log)
