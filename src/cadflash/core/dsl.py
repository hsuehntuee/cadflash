"""Action DSL shared by every track.

An action is ``{"op": name, "params": {...}}``; a program is a list of actions.
Each track registers its ops as :class:`OpSpec` entries in an :class:`OpRegistry`
so that validation, model quantisation and UI labels come from one table.

Only the standard library is used here.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = [
    "Action",
    "ParamSpec",
    "OpSpec",
    "OpRegistry",
    "program_to_json",
    "program_from_json",
    "jsonable",
]

FLOAT_DP = 4
PARAM_KINDS = ("float", "int", "enum", "points", "profile", "ids")


def jsonable(x: Any, dp: int | None = FLOAT_DP) -> Any:
    """Return a JSON-safe copy of ``x``.

    numpy scalars and arrays become Python numbers and lists, tuples become lists,
    floats are rounded to ``dp`` decimals, and non-finite floats become ``None``.
    """
    if x is None or isinstance(x, (str, bool)):
        return x
    if isinstance(x, int):
        return int(x)  # also converts numpy ints that subclass int
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return round(float(x), dp) if dp is not None else float(x)
    if isinstance(x, dict):
        return {str(k): jsonable(v, dp) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v, dp) for v in x]
    # numpy without importing it: duck-type on .item() / .tolist()
    tolist = getattr(x, "tolist", None)
    if tolist is not None:
        return jsonable(tolist(), dp)
    item = getattr(x, "item", None)
    if item is not None:
        return jsonable(item(), dp)
    return str(x)


@dataclass(frozen=True)
class Action:
    op: str
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"op": str(self.op), "params": jsonable(dict(self.params))}

    @staticmethod
    def from_dict(d: dict) -> "Action":
        if not isinstance(d, dict) or "op" not in d:
            raise ValueError(f"not an action dict: {d!r}")
        params = d.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("action params must be a dict")
        return Action(str(d["op"]), dict(params))

    def key(self) -> str:
        """Canonical string used to compare and ban actions (actions hold dicts, so they are not hashable)."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def __hash__(self) -> int:  # dict field would make the generated hash fail
        return hash(self.key())


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str  # "float" | "int" | "enum" | "points" | "profile" | "ids"
    lo: float | None = None
    hi: float | None = None
    choices: tuple = ()
    optional: bool = False


@dataclass(frozen=True)
class OpSpec:
    name: str
    params: tuple  # of ParamSpec
    doc: str = ""


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


class OpRegistry:
    """Table of the ops a track understands."""

    def __init__(self, track: str):
        self.track = track
        self._specs: dict[str, OpSpec] = {}
        self._checks: dict[str, Callable[[Action], None]] = {}

    def register(self, spec: OpSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"op {spec.name!r} already registered for track {self.track!r}")
        for p in spec.params:
            if p.kind not in PARAM_KINDS:
                raise ValueError(f"op {spec.name!r}: unknown param kind {p.kind!r}")
        self._specs[spec.name] = spec

    def add_check(self, name: str, fn: Callable[[Action], None]) -> None:
        """Extra track-specific validation for op ``name`` (raises ValueError)."""
        self.get(name)
        self._checks[name] = fn

    def get(self, name: str) -> OpSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise ValueError(f"unknown op {name!r} for track {self.track!r}") from None

    def names(self) -> list[str]:
        return list(self._specs)

    def __contains__(self, name: str) -> bool:
        return name in self._specs

    def validate(self, action: Action) -> None:
        if not isinstance(action, Action):
            raise ValueError(f"expected Action, got {type(action).__name__}")
        spec = self.get(action.op)
        params = action.params
        if not isinstance(params, dict):
            raise ValueError(f"{action.op}: params must be a dict")
        known = {p.name for p in spec.params}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"{action.op}: unknown params {sorted(unknown)}")
        for p in spec.params:
            if p.name not in params or params[p.name] is None:
                if p.optional:
                    continue
                raise ValueError(f"{action.op}: missing param {p.name!r}")
            self._check_param(action.op, p, params[p.name])
        check = self._checks.get(action.op)
        if check is not None:
            check(action)

    @staticmethod
    def _check_param(op: str, p: ParamSpec, v: Any) -> None:
        where = f"{op}.{p.name}"
        if p.kind == "float":
            if not _is_number(v):
                raise ValueError(f"{where}: expected a finite number, got {v!r}")
            _range(where, float(v), p)
        elif p.kind == "int":
            if isinstance(v, bool) or not isinstance(v, int):
                if not (isinstance(v, float) and v.is_integer()):
                    raise ValueError(f"{where}: expected an int, got {v!r}")
            _range(where, float(v), p)
        elif p.kind == "enum":
            if v not in p.choices:
                raise ValueError(f"{where}: {v!r} not in {p.choices}")
        elif p.kind == "points":
            if not isinstance(v, (list, tuple)):
                raise ValueError(f"{where}: expected a list of [u, v] points")
            n = len(v)
            lo = int(p.lo) if p.lo is not None else 1
            hi = int(p.hi) if p.hi is not None else 10**9
            if not lo <= n <= hi:
                raise ValueError(f"{where}: needs {lo}..{hi} points, got {n}")
            for pt in v:
                if not isinstance(pt, (list, tuple)) or len(pt) != 2 or not all(_is_number(c) for c in pt):
                    raise ValueError(f"{where}: bad point {pt!r}")
        elif p.kind == "profile":
            if not isinstance(v, dict) or "type" not in v:
                raise ValueError(f"{where}: expected a profile dict with a 'type'")
            if p.choices and v["type"] not in p.choices:
                raise ValueError(f"{where}: profile type {v['type']!r} not in {p.choices}")
        elif p.kind == "ids":
            if not isinstance(v, (list, tuple)) or not all(
                isinstance(i, int) and not isinstance(i, bool) for i in v
            ):
                raise ValueError(f"{where}: expected a list of ints")
        else:  # pragma: no cover - guarded in register
            raise ValueError(f"{where}: unknown kind {p.kind!r}")


def _range(where: str, x: float, p: ParamSpec) -> None:
    if p.lo is not None and x < p.lo:
        raise ValueError(f"{where}: {x} < {p.lo}")
    if p.hi is not None and x > p.hi:
        raise ValueError(f"{where}: {x} > {p.hi}")


def program_to_json(actions: list[Action]) -> str:
    return json.dumps([a.to_dict() for a in actions], indent=1)


def program_from_json(s: str) -> list[Action]:
    data = json.loads(s)
    if isinstance(data, dict) and "program" in data:
        data = data["program"]
    if not isinstance(data, list):
        raise ValueError("a program is a JSON list of actions")
    return [Action.from_dict(d) for d in data]
