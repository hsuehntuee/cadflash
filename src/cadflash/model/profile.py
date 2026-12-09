"""Personal profile (decision 0028, layer 1; contract K8): the values a user's parts use.

``build_profile(programs)`` reads accepted programs (lists of ``Action`` or action dicts) and
counts, per kind:

- ``diameter``: ``2 r`` of every hole and every circle profile (add or cut);
- ``depth``: the depth of every cut extrude and every blind hole, measured inside the part
  (a cut from ``z0`` to beyond the top face has the depth ``top - z0``);
- ``fillet_r``: every fillet radius and every rect/polygon ``corner_r``;
- ``length``: the height ``z1 - z0`` of every add extrude and the ``w`` and ``h`` of every rect.

Values closer than ``CLUSTER_MM`` (0.02 mm) are one value: sorted values are grouped while they
stay within 0.02 mm of the group's first value, and the group is represented by its most frequent
member (ties: the smallest). ``preferred[kind]`` lists the representatives, most used first
(ties: smaller value first). The file::

    {"version": 1, "n_parts": int,
     "preferred": {"diameter": [...], "depth": [...], "fillet_r": [...], "length": [...]},
     "counts": {"diameter": {"6.0": 4, ...}, ..., "ops": {"extrude_add": n, ...},
                "profiles": {"rect": n, ...}},
     "ranker": "name.ranker.npz" | null}

The consumer side (snap and clean-up prefer these values under the exact accuracy guard) lives
in Track A; this module only writes and validates the file. numpy/stdlib only.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

__all__ = ["PROFILE_VERSION", "KINDS", "CLUSTER_MM", "ProfileError", "extract_values", "cluster_values",
           "build_profile", "save_profile", "load_profile", "empty_profile"]

PROFILE_VERSION = 1
KINDS = ("diameter", "depth", "fillet_r", "length")
CLUSTER_MM = 0.02
MAX_PREFERRED = 64  # per kind
_OPS = ("extrude_add", "extrude_cut", "hole", "fillet")
_PROFILES = ("rect", "circle", "polygon")


class ProfileError(ValueError):
    """A profile file that does not follow contract K8."""


def _actions(program):
    from ..core.dsl import Action

    out = []
    for a in program:
        out.append(a if isinstance(a, Action) else Action.from_dict(a))
    return out


def _r4(x: float) -> float:
    return round(float(x) + 0.0, 4)


def _normal_extents(program) -> dict:
    """axis -> (lo, hi) of the add extrudes of a program (the part's extent along each axis)."""
    from ..track_a.ops import PLANE_AXES

    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for a in program:
        if a.op == "extrude" and a.params.get("mode") == "add":
            na = PLANE_AXES[a.params["plane"]][2]
            lo[na] = min(lo[na], float(a.params["z0"]))
            hi[na] = max(hi[na], float(a.params["z1"]))
    return {ax: (lo[ax], hi[ax]) for ax in range(3) if lo[ax] < hi[ax]}


def extract_values(program) -> tuple[dict, Counter, Counter]:
    """``({kind: [values]}, op counts, profile counts)`` of one program."""
    from ..track_a.ops import PLANE_AXES

    prog = _actions(program)
    vals = {k: [] for k in KINDS}
    ops: Counter = Counter()
    profs: Counter = Counter()
    ext = _normal_extents(prog)

    def pos(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0

    for a in prog:
        p = a.params
        if a.op == "extrude":
            mode = p.get("mode")
            ops["extrude_" + str(mode)] += 1
            prof = p.get("profile") or {}
            t = prof.get("type")
            if t in _PROFILES:
                profs[t] += 1
            z0, z1 = float(p["z0"]), float(p["z1"])
            if t == "circle" and pos(prof.get("r")):
                vals["diameter"].append(2 * float(prof["r"]))
            if t == "rect":
                for k in ("w", "h"):
                    if pos(prof.get(k)):
                        vals["length"].append(float(prof[k]))
            if pos(prof.get("corner_r")):
                vals["fillet_r"].append(float(prof["corner_r"]))
            if mode == "add":
                if z1 > z0:
                    vals["length"].append(z1 - z0)
            elif mode == "cut":
                na = PLANE_AXES[p["plane"]][2]
                lo, hi = ext.get(na, (z0, z1))
                d = min(z1, hi) - max(z0, lo)
                # a cut through the whole part is not a depth
                if d > 0 and not (z0 <= lo + 1e-9 and z1 >= hi - 1e-9):
                    vals["depth"].append(d)
        elif a.op == "hole":
            ops["hole"] += 1
            if pos(p.get("r")):
                vals["diameter"].append(2 * float(p["r"]))
            if "z0" in p and "z1" in p:
                na = PLANE_AXES[p["plane"]][2]
                lo, hi = ext.get(na, (float(p["z0"]), float(p["z1"])))
                d = min(float(p["z1"]), hi) - max(float(p["z0"]), lo)
                if d > 0 and not (float(p["z0"]) <= lo + 1e-9 and float(p["z1"]) >= hi - 1e-9):
                    vals["depth"].append(d)
        elif a.op == "fillet":
            ops["fillet"] += 1
            if pos(p.get("r")):
                vals["fillet_r"].append(float(p["r"]))
    return vals, ops, profs


def cluster_values(values, tol: float = CLUSTER_MM) -> list[tuple[float, int]]:
    """``[(representative, count)]``, most used first (ties: smaller value first)."""
    xs = sorted(_r4(v) for v in values)
    groups: list[list[float]] = []
    for x in xs:
        if groups and x - groups[-1][0] <= tol + 1e-9:
            groups[-1].append(x)
        else:
            groups.append([x])
    out = []
    for g in groups:
        c = Counter(g)
        best = max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        out.append((best, len(g)))
    out.sort(key=lambda vc: (-vc[1], vc[0]))
    return out


def _vkey(v: float) -> str:
    return repr(_r4(v))


def empty_profile() -> dict:
    return {"version": PROFILE_VERSION, "n_parts": 0, "preferred": {k: [] for k in KINDS},
            "counts": {**{k: {} for k in KINDS}, "ops": {}, "profiles": {}}, "ranker": None}


def build_profile(programs) -> dict:
    """Profile (contract K8) of a list of programs."""
    allv = {k: [] for k in KINDS}
    ops: Counter = Counter()
    profs: Counter = Counter()
    n = 0
    for prog in programs:
        vals, o, p = extract_values(prog)
        for k in KINDS:
            allv[k].extend(vals[k])
        ops.update(o)
        profs.update(p)
        n += 1
    prof = empty_profile()
    prof["n_parts"] = n
    for k in KINDS:
        cl = cluster_values(allv[k])
        prof["preferred"][k] = [v for v, _ in cl[:MAX_PREFERRED]]
        prof["counts"][k] = {_vkey(v): int(c) for v, c in cl}
    prof["counts"]["ops"] = {k: int(ops[k]) for k in _OPS if ops[k]}
    prof["counts"]["profiles"] = {k: int(profs[k]) for k in _PROFILES if profs[k]}
    return prof


def _check(prof) -> dict:
    if not isinstance(prof, dict):
        raise ProfileError("a profile is a JSON object")
    if prof.get("version") != PROFILE_VERSION:
        raise ProfileError(f"unsupported profile version {prof.get('version')!r} (expected {PROFILE_VERSION})")
    n = prof.get("n_parts")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ProfileError("n_parts must be a non-negative integer")
    pref = prof.get("preferred")
    if not isinstance(pref, dict):
        raise ProfileError("preferred must be an object")
    for k in KINDS:
        v = pref.get(k, [])
        if not isinstance(v, list):
            raise ProfileError(f"preferred.{k} must be a list")
        for x in v:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
                raise ProfileError(f"preferred.{k}: {x!r} is not a positive number")
    counts = prof.get("counts", {})
    if not isinstance(counts, dict):
        raise ProfileError("counts must be an object")
    for k, d in counts.items():
        if not isinstance(d, dict):
            raise ProfileError(f"counts.{k} must be an object")
        for kk, c in d.items():
            if isinstance(c, bool) or not isinstance(c, int) or c < 0:
                raise ProfileError(f"counts.{k}.{kk} must be a non-negative integer")
    r = prof.get("ranker")
    if r is not None and not isinstance(r, str):
        raise ProfileError("ranker must be a file name or null")
    out = dict(prof)
    out["preferred"] = {**{k: [float(x) for x in pref.get(k, [])] for k in KINDS},
                        **{k: v for k, v in pref.items() if k not in KINDS}}
    out.setdefault("counts", {})
    out.setdefault("ranker", None)
    return out


def save_profile(prof: dict, path) -> Path:
    p = Path(path)
    _check(prof)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(prof, indent=1), encoding="utf-8")
    return p


def load_profile(path) -> dict:
    """Read and validate a profile; raises :class:`ProfileError` (a ``ValueError``)."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ProfileError(f"{p.name}: not JSON ({e})") from e
    return _check(data)
