"""Minimal stand-in for ``cadflash.core`` so Track B runs and tests on its own.

Implements exactly the shared-core contract (DSL, trace writer, payloads, policy and
env records, closed loop). Used when ``cadflash.core`` cannot be imported or when
``CADFLASH_TRACK_B_STANDALONE=1``. Behaviour mirrors the real core; keep it small.
"""
from __future__ import annotations

import base64
import json
import math
import random
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

EVENT_KEYS = {
    "run.start": ("input", "config", "policy", "target", "units"),
    "observe.scan": ("regions", "ms"),
    "feature.detected": ("features",),
    "decision.candidates": ("candidates", "ms"),
    "decision.chosen": ("action", "confidence", "score", "policy", "ms", "label"),
    "exec.applied": ("action", "ok", "ms", "state"),
    "exec.reverted": ("action", "reason"),
    "verify.metrics": ("metrics", "delta", "error", "ms"),
    "run.end": ("status", "steps", "metrics", "timing", "program", "outputs"),
    "log": ("level", "msg"),
}


def _jsonable(x, dp=4):
    if x is None or isinstance(x, (str, bool)):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return round(x, dp) if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _jsonable(v, dp) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_jsonable(v, dp) for v in (x.tolist() if isinstance(x, np.ndarray) else x)]
    if hasattr(x, "to_dict"):
        return _jsonable(x.to_dict(), dp)
    return str(x)


@dataclass(frozen=True)
class Action:
    op: str
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"op": str(self.op), "params": _jsonable(dict(self.params))}

    @staticmethod
    def from_dict(d: dict) -> "Action":
        if not isinstance(d, dict) or "op" not in d:
            raise ValueError(f"not an action dict: {d!r}")
        return Action(str(d["op"]), dict(d.get("params") or {}))

    def key(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def __hash__(self) -> int:
        return hash(self.key())


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str
    lo: float | None = None
    hi: float | None = None
    choices: tuple = ()
    optional: bool = False


@dataclass(frozen=True)
class OpSpec:
    name: str
    params: tuple
    doc: str = ""


class OpRegistry:
    def __init__(self, track: str):
        self.track = track
        self._specs: dict[str, OpSpec] = {}

    def register(self, spec: OpSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"op {spec.name!r} already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> OpSpec:
        if name not in self._specs:
            raise ValueError(f"unknown op {name!r} for track {self.track!r}")
        return self._specs[name]

    def names(self) -> list[str]:
        return list(self._specs)

    def validate(self, action) -> None:
        spec = self.get(action.op)
        known = {p.name for p in spec.params}
        if set(action.params) - known:
            raise ValueError(f"{action.op}: unknown params {sorted(set(action.params) - known)}")
        for p in spec.params:
            v = action.params.get(p.name)
            if v is None:
                if p.optional:
                    continue
                raise ValueError(f"{action.op}: missing param {p.name!r}")
            if p.kind in ("float", "int"):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f"{action.op}.{p.name}: bad number {v!r}")
                if (p.lo is not None and v < p.lo) or (p.hi is not None and v > p.hi):
                    raise ValueError(f"{action.op}.{p.name}: {v} out of range")
            elif p.kind == "enum" and v not in p.choices:
                raise ValueError(f"{action.op}.{p.name}: {v!r} not in {p.choices}")
            elif p.kind == "ids" and not (
                isinstance(v, (list, tuple)) and all(isinstance(i, int) and not isinstance(i, bool) for i in v)
            ):
                raise ValueError(f"{action.op}.{p.name}: expected a list of ints")


class TraceWriter:
    def __init__(self, path=None, track: str = "a", run_id: str | None = None, subscribers=None):
        self.track = track
        self.run_id = run_id or f"{track}-{datetime.now():%Y%m%d-%H%M%S}-{random.getrandbits(16):04x}"
        self.path = Path(path) if path is not None else None
        self.subscribers = list(subscribers or [])
        self.events: list[dict] = []
        self._t0 = time.perf_counter()
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "w", encoding="utf-8", newline="\n")

    def emit(self, type: str, data: dict, step: int = -1) -> dict:
        if type not in EVENT_KEYS:
            raise ValueError(f"unknown event type {type!r}")
        ev = {"v": 1, "run_id": self.run_id, "seq": len(self.events),
              "t_ms": round((time.perf_counter() - self._t0) * 1000.0, 3), "track": self.track,
              "step": int(step), "type": type, "data": _jsonable(data or {})}
        self.events.append(ev)
        if self._fh is not None:
            self._fh.write(json.dumps(ev, separators=(",", ":"), allow_nan=False) + "\n")
            self._fh.flush()
        for sub in self.subscribers:
            sub(ev)
        return ev

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_trace(path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def validate_trace(events: list[dict]) -> None:
    if not events:
        raise ValueError("empty trace")
    for i, ev in enumerate(events):
        for k in ("v", "run_id", "seq", "t_ms", "track", "step", "type", "data"):
            if k not in ev:
                raise ValueError(f"event {i}: missing envelope key {k!r}")
        if ev["v"] != 1 or ev["seq"] != i or ev["run_id"] != events[0]["run_id"]:
            raise ValueError(f"event {i}: bad v/seq/run_id")
        if ev["track"] not in ("a", "b") or ev["type"] not in EVENT_KEYS:
            raise ValueError(f"event {i}: bad track or type")
        if i and ev["t_ms"] < events[i - 1]["t_ms"]:
            raise ValueError(f"event {i}: t_ms goes backwards")
        for k in EVENT_KEYS[ev["type"]]:
            if k not in ev["data"]:
                raise ValueError(f"event {i} {ev['type']}: missing data key {k!r}")
    if events[0]["type"] != "run.start" or events[-1]["type"] != "run.end":
        raise ValueError("trace must start with run.start and end with run.end")
    if events[-1]["data"]["status"] not in ("converged", "stopped", "max_steps", "failed"):
        raise ValueError("bad run.end status")


def image_payload(arr_uint8) -> dict:
    import cv2

    a = np.asarray(arr_uint8)
    ok, buf = cv2.imencode(".png", a[:, :, ::-1] if a.ndim == 3 else a)  # payload is RGB, cv2 wants BGR
    if not ok:
        raise ValueError("PNG encoding failed")
    return {"kind": "image", "w": int(a.shape[1]), "h": int(a.shape[0]), "encoding": "png-b64",
            "data": base64.b64encode(buf.tobytes()).decode("ascii")}


def entities2d_payload(entities: list, bounds, units: str = "mm") -> dict:
    ents = [e.to_dict() if hasattr(e, "to_dict") else dict(e) for e in entities]
    return {"kind": "entities2d", "entities": _jsonable(ents), "bounds": [float(b) for b in bounds], "units": units}


@dataclass
class Candidate:
    action: Action
    score: float
    confidence: float
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"action": self.action.to_dict(), "score": float(self.score),
                "confidence": float(self.confidence), "meta": dict(self.meta)}


@dataclass
class Decision:
    chosen: Candidate
    candidates: list
    regions: list
    features: list
    timings_ms: dict
    label: str = ""


@dataclass
class StepResult:
    ok: bool
    state_payload: dict
    info: dict = field(default_factory=dict)


@dataclass
class Metrics:
    values: dict
    delta: dict
    error_payload: dict
    primary: str


def _summ(v):
    s = float(sum(v))
    return {"sum": round(s, 3), "mean": round(s / len(v), 3) if v else 0.0}


def run_loop(env, policy, trace, max_steps: int = 32, out_dir=None, tol: float = 1e-4) -> dict:
    ms = lambda t: (time.perf_counter() - t) * 1000.0  # noqa: E731
    times = {k: [] for k in ("observe_ms", "decide_ms", "exec_ms", "verify_ms", "total_ms")}
    status, steps, err = "max_steps", 0, None
    obs = env.reset()
    start = dict(env.start_payload())
    start["policy"] = getattr(policy, "name", type(policy).__name__)
    start["config"] = dict(start.get("config", {}), max_steps=max_steps, tol=tol)
    trace.emit("run.start", start)
    try:
        t = time.perf_counter()
        m0 = env.metrics()
        trace.emit("verify.metrics", {"metrics": m0.values, "delta": m0.delta, "error": m0.error_payload,
                                      "ms": ms(t)})
        for step in range(max_steps):
            t_step = time.perf_counter()
            d = policy.decide(obs)
            o_ms, d_ms = float(d.timings_ms.get("observe", 0.0)), float(d.timings_ms.get("decide", 0.0))
            act = d.chosen.action
            trace.emit("observe.scan", {"regions": d.regions, "ms": o_ms}, step)
            trace.emit("feature.detected", {"features": d.features}, step)
            trace.emit("decision.candidates", {"candidates": [c.to_dict() for c in d.candidates], "ms": d_ms}, step)
            trace.emit("decision.chosen", {"action": act.to_dict(), "confidence": d.chosen.confidence,
                                           "score": d.chosen.score, "policy": start["policy"], "ms": d_ms,
                                           "label": d.label or act.op, "meta": d.chosen.meta}, step)
            times["observe_ms"].append(o_ms)
            times["decide_ms"].append(d_ms)
            if act.op == "stop":
                times["exec_ms"].append(0.0)
                times["verify_ms"].append(0.0)
                times["total_ms"].append(ms(t_step))
                status = "stopped"
                break
            steps += 1
            t = time.perf_counter()
            res = env.step(act)
            e_ms = ms(t)
            trace.emit("exec.applied", {"action": act.to_dict(), "ok": bool(res.ok), "ms": e_ms,
                                        "state": res.state_payload, "info": res.info}, step)
            t = time.perf_counter()
            m = env.metrics()
            v_ms = ms(t)
            trace.emit("verify.metrics", {"metrics": m.values, "delta": m.delta, "error": m.error_payload,
                                          "ms": v_ms}, step)
            times["exec_ms"].append(e_ms)
            times["verify_ms"].append(v_ms)
            drop = float(m.delta.get(m.primary, 0.0))
            if not res.ok or drop < -tol:
                env.undo()
                env.ban(act)
                trace.emit("exec.reverted", {"action": act.to_dict(),
                                             "reason": "exec_failed" if not res.ok else f"{m.primary} dropped"},
                           step)
                times["total_ms"].append(ms(t_step))
                obs = env.observe()
                continue
            times["total_ms"].append(ms(t_step))
            if env.done(m):
                status = "converged"
                break
            obs = env.observe()
    except Exception as e:  # keep the trace valid
        status, err = "failed", f"{type(e).__name__}: {e}"
        trace.emit("log", {"level": "error", "msg": err + "\n" + traceback.format_exc(limit=6)})
    outputs = {}
    if out_dir is not None and status != "failed":
        outputs = env.finish(out_dir) or {}
    data = {"status": status, "steps": steps, "metrics": env.metrics().values,
            "timing": {k: _summ(v) for k, v in times.items()},
            "program": [a.to_dict() for a in env.program()], "outputs": {k: str(v) for k, v in outputs.items()}}
    if err:
        data["error"] = err
    return trace.emit("run.end", data)["data"]
