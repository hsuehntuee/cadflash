"""Parameter table of a Track A program (decision 0027, contract K5).

``build_param_table(program, annotations=None)`` names the numbers a person would measure and
edit, and says how each sets numbers of the program::

    {"version": 1,
     "params": [{"name", "value", "unit", "kind", "min", "max", "shared", "label"}],
     "refs": [{"step", "path", "const", "terms"}],
     "groups": [{"kind", "members", "params", "values"}],
     "features": {"<step>": "<feature name>"}}

A reference sets one number of the program: ``value = const + sum(coef * param [* cos|sin(angle)])``
with terms ``[name, coef]`` or ``[name, coef, "cos" | "sin", angle_deg]``; ``path`` leads into the
action's ``params`` (``["z1"]``, ``["profile", "w"]``, ``["profile", "points", 2, 0]``). Numbers no
reference names stay literals.

What is exposed (kinds in brackets):

- extrusions: thickness of the first addition, height of later additions [depth], the depth of a
  blind cut measured from the face it enters [depth] (a cut through the part follows the part's
  faces and has no depth); faces that coincide with an earlier face follow it (a boss standing on
  the plate moves when the plate gets thicker);
- rect profiles: the two sizes [length], corner radius [radius], rotation [angle]; circle
  profiles and holes: diameter, ``r = d / 2`` [diameter]; polygon profiles with at most
  ``MAX_POLY_LEVELS`` distinct coordinates per axis: each coordinate as an offset from the
  smallest one [length];
- positions of every feature but the first addition (which fixes the frame) [position];
- fillets: radius [radius];
- revolves (M4, contract K22): the axis position in the two other world axes [position], each
  distinct non-zero radius of the profile [radius] and each distinct height along the axis
  [position]; a height on a face of an earlier feature follows that face instead.

Shared parameters come from :func:`cadflash.track_a.annotate.annotate`: one diameter for equal
holes, a bolt circle's diameter driving its holes' positions through cos/sin terms, a row's start
and pitch, a mirror pair's spacing about the part's centre plane, one depth for equal blind cuts.
A sharing is made only when the shared expression reproduces every member within ``REPRO_TOL``,
so ``apply_params(program, build_param_table(program))`` reproduces every number of the program.

Names are deterministic and unique: generic feature names (``plate``/``disc`` only for a flat
rectangle/circle as the first addition, else ``body``; ``boss_1``, ``hole_1``, ``pocket_1`` for
blind cuts, ``slot_1`` for elongated through cuts, ``cutout_1`` for other through cuts) followed by
the quantity (``plate_thickness``, ``hole_1_d``, ``boss_1_x``).
"""
from __future__ import annotations

import copy
import math

from ..core.dsl import Action
from .executor import resolve_fillets
from .ops import PLANE_AXES, REGISTRY

__all__ = ["ParamError", "build_param_table", "apply_params", "table_values", "evaluate_ref", "unlink",
           "feature_names", "TABLE_VERSION", "REPRO_TOL", "MAX_POLY_LEVELS"]

TABLE_VERSION = 1
REPRO_TOL = 1e-6
MAX_POLY_LEVELS = 8
_LIM_EPS = 1e-9
_AXES = "xyz"


class ParamError(ValueError):
    """A parameter value cannot be applied; ``.name`` is the parameter (or ``None``)."""

    def __init__(self, name, message: str):
        self.name = name
        super().__init__(f"{name}: {message}" if name else message)


def _actions(program) -> list[Action]:
    return [a if isinstance(a, Action) else Action.from_dict(a) for a in program]


# ====================================================================== feature names

def _depth(a: Action) -> float:
    return float(a.params["z1"]) - float(a.params["z0"])


def _is_flat(a: Action) -> bool:
    pr = a.params["profile"]
    t = _depth(a)
    if pr["type"] == "rect":
        return t <= 0.25 * min(float(pr["w"]), float(pr["h"]))
    if pr["type"] == "circle":
        return t <= 0.25 * 2 * float(pr["r"])
    return False


def _through(a: Action, box) -> bool:
    p = a.params
    if a.op == "hole" and (p.get("z0") is None or p.get("z1") is None):
        return True
    if box is None:
        return False
    na = PLANE_AXES[p["plane"]][2]
    return float(p["z0"]) <= box[0][na] + 1e-6 and float(p["z1"]) >= box[1][na] - 1e-6


def feature_names(program, box=None) -> dict[int, str]:
    """Step -> generic feature name (see the module docstring). Fillets and stops get none."""
    prog = _actions(program)
    if box is None:
        box = _part_box(prog)
    names: dict[int, str] = {}
    n = {"boss": 0, "hole": 0, "pocket": 0, "slot": 0, "cutout": 0, "revolve": 0}
    first = True
    for i, a in enumerate(prog):
        if a.op == "revolve":
            if a.params["mode"] == "add":
                first = False
            n["revolve"] += 1
            names[i] = f"revolve_{n['revolve']}"
            continue
        if a.op == "hole" or (a.op == "extrude" and a.params["mode"] == "cut"
                               and a.params["profile"]["type"] == "circle"):
            n["hole"] += 1
            names[i] = f"hole_{n['hole']}"
        elif a.op == "extrude" and a.params["mode"] == "add":
            if first:
                first = False
                t = a.params["profile"]["type"]
                names[i] = ("plate" if t == "rect" else "disc") if _is_flat(a) else "body"
            else:
                n["boss"] += 1
                names[i] = f"boss_{n['boss']}"
        elif a.op == "extrude":
            if _through(a, box):
                pr = a.params["profile"]
                if pr["type"] == "rect":
                    w, h = float(pr["w"]), float(pr["h"])
                else:
                    xs = [q[0] for q in pr["points"]]
                    ys = [q[1] for q in pr["points"]]
                    w, h = max(xs) - min(xs), max(ys) - min(ys)
                kind = "slot" if max(w, h) >= 2 * min(w, h) else "cutout"
            else:
                kind = "pocket"
            n[kind] += 1
            names[i] = f"{kind}_{n[kind]}"
    return names


def _part_box(prog):
    try:
        from .annotate import part_box

        return part_box(prog)
    except Exception:  # noqa: BLE001
        return None


# ====================================================================== expressions

def _term_value(term, values: dict) -> float:
    name, coef = term[0], float(term[1])
    v = float(values[name])
    if len(term) >= 4:
        f, ang = term[2], math.radians(float(term[3]))
        if f == "cos":
            v *= math.cos(ang)
        elif f == "sin":
            v *= math.sin(ang)
        else:
            raise ValueError(f"unknown function {f!r} in term {term!r}")
    return coef * v


def evaluate_ref(ref: dict, values: dict) -> float:
    """``const + sum(coef * values[name] [* cos|sin(angle_deg)])`` for one reference."""
    return float(ref.get("const", 0.0)) + sum(_term_value(t, values) for t in ref.get("terms") or [])


def table_values(table: dict) -> dict:
    """``{name: value}`` of a table."""
    return {p["name"]: float(p["value"]) for p in table.get("params") or []}


def _combine(*parts) -> list:
    """Sum of ``(scale, terms)`` pairs as one list of terms (like terms added, zeros dropped)."""
    acc: dict = {}
    order = []
    for scale, terms in parts:
        for t in terms or []:
            k = (t[0],) + tuple(t[2:])
            if k not in acc:
                acc[k] = 0.0
                order.append(k)
            acc[k] += float(scale) * float(t[1])
    return [[k[0], acc[k]] + list(k[1:]) for k in order if abs(acc[k]) > 1e-15]


# ====================================================================== the builder

class _Builder:
    def __init__(self, prog: list[Action], box):
        self.prog = prog
        self.box = box
        self.params: dict[str, dict] = {}
        self.refs: list[dict] = []
        self.groups: list[dict] = []
        self.faces: dict[int, list] = {0: [], 1: [], 2: []}  # axis -> [(value, terms)]
        self.used: set = set()
        self.shared_depth: dict = {}
        self.axis_of: dict[str, int] = {}  # position parameter -> world axis (for sharing equal positions)

    # -------------------------------------------------------- params
    def param(self, base: str, value: float, kind: str, lo: float, hi: float, label: str, shared=False) -> str:
        name = base
        k = 2
        while name in self.used:
            name = f"{base}_{k}"
            k += 1
        self.used.add(name)
        value = float(value)
        lo, hi = min(float(lo), value), max(float(hi), value)
        unit = "deg" if kind == "angle" else "mm"
        self.params[name] = {"name": name, "value": value, "unit": unit, "kind": kind, "min": lo, "max": hi,
                             "shared": bool(shared), "label": label}
        return name

    def values(self) -> dict:
        return {n: p["value"] for n, p in self.params.items()}

    def ref_if(self, step: int, path: list, actual: float, terms: list) -> None:
        """A reference only when there is a parameter to follow (else the number stays literal)."""
        if terms:
            self.ref(step, path, actual, terms)

    def ref(self, step: int, path: list, actual: float, terms: list) -> dict:
        vals = self.values()
        const = float(actual) - sum(_term_value(t, vals) for t in terms)
        r = {"step": int(step), "path": list(path), "const": const, "terms": [list(t) for t in terms]}
        self.refs.append(r)
        return r

    # -------------------------------------------------------- faces along world axes
    def face(self, axis: int, value: float):
        for v, terms in self.faces[axis]:
            if abs(v - value) <= 1e-9:
                return v, terms
        return None

    def add_face(self, axis: int, value: float, terms: list):
        if self.face(axis, value) is None:
            self.faces[axis].append((float(value), [list(t) for t in terms]))


def _size_limits(value: float, upper: float | None = None) -> tuple[float, float]:
    lo = max(0.05, 0.1 * value) if value > 0 else 0.0
    hi = 4.0 * value if upper is None else max(value, upper)
    return min(lo, value), max(hi, value)


# ====================================================================== sharing plans

def _plans(prog: list[Action], annotations: dict, box) -> dict:
    """Shared quantities from the annotations, kept only where they reproduce every member."""
    plan = {"d": {}, "pos": {}, "depth": {}, "groups": [], "pair": {}}
    groups = (annotations or {}).get("groups") or []

    def cyl(i):
        a = prog[i]
        if a.op == "hole":
            return float(a.params["cx"]), float(a.params["cy"]), float(a.params["r"])
        pr = a.params["profile"]
        return float(pr["cx"]), float(pr["cy"]), float(pr["r"])

    def is_cyl(i):
        if not 0 <= i < len(prog):
            return False
        a = prog[i]
        return a.op == "hole" or (a.op == "extrude" and a.params["profile"]["type"] == "circle")

    for g in groups:
        kind = g.get("kind")
        mem = [int(m) for m in g.get("members") or []]
        vals = g.get("values") or {}
        if kind == "bolt_circle" and len(mem) >= 3 and all(is_cyl(i) for i in mem):
            cu, cv = (float(x) for x in vals["centre"])
            D = float(vals["diameter"])
            if D <= 0 or any(i in plan["pos"] for i in mem):
                continue
            entries = {}
            ok = True
            for i in mem:
                u, v, _ = cyl(i)
                rho = math.hypot(u - cu, v - cv)
                ang = math.degrees(math.atan2(v - cv, u - cu))
                coef = rho / D
                if (abs(cu + coef * D * math.cos(math.radians(ang)) - u) > REPRO_TOL
                        or abs(cv + coef * D * math.sin(math.radians(ang)) - v) > REPRO_TOL):
                    ok = False
                    break
                entries[i] = (coef, ang)
            if not ok:
                continue
            gid = len(plan["groups"])
            plan["groups"].append({"kind": "bolt_circle", "members": mem, "values": dict(vals), "params": []})
            for i in mem:
                plan["pos"][i] = ("bolt", gid, cu, cv, entries[i])
            rs = {round(cyl(i)[2], 9) for i in mem}
            if len(rs) == 1 and not any(i in plan["d"] for i in mem):
                plan["d"].update({i: ("bolt_d", gid) for i in mem})
        elif kind == "row" and len(mem) >= 3 and all(is_cyl(i) for i in mem):
            if any(i in plan["pos"] for i in mem):
                continue
            du, dv = (float(x) for x in vals["direction"])
            p = float(vals["pitch"])
            u0, v0, _ = cyl(mem[0])
            if any(abs(u0 + k * p * du - cyl(i)[0]) > REPRO_TOL or abs(v0 + k * p * dv - cyl(i)[1]) > REPRO_TOL
                   for k, i in enumerate(mem)):
                continue
            gid = len(plan["groups"])
            plan["groups"].append({"kind": "row", "members": mem, "values": dict(vals), "params": []})
            for k, i in enumerate(mem):
                plan["pos"][i] = ("row", gid, k, du, dv)
    for g in groups:  # mirrors after the patterns, on the coordinates still free
        if g.get("kind") != "mirror":
            continue
        vals = g.get("values") or {}
        pairs = [tuple(int(x) for x in p) for p in vals.get("pairs") or []]
        crd = 0 if vals.get("coord") == "u" else 1
        c, s = float(vals["centre"]), float(vals["spacing"])
        good = []
        for lo_i, hi_i in pairs:
            if not (0 <= lo_i < len(prog) and 0 <= hi_i < len(prog)):
                continue
            if plan["pos"].get(lo_i, ("",))[0] in ("bolt", "row") or plan["pos"].get(hi_i, ("",))[0] in ("bolt", "row"):
                continue
            if (crd, lo_i) in plan["pos"] or (crd, hi_i) in plan["pos"]:
                continue
            ulo, uhi = _pos(prog[lo_i])[crd], _pos(prog[hi_i])[crd]
            if abs(c - 0.5 * s - ulo) > REPRO_TOL or abs(c + 0.5 * s - uhi) > REPRO_TOL:
                continue
            good.append((lo_i, hi_i))
        if not good:
            continue
        gid = len(plan["groups"])
        plan["groups"].append({"kind": "mirror", "members": sorted(x for p in good for x in p), "values": dict(vals),
                               "params": []})
        for lo_i, hi_i in good:
            plan["pos"][(crd, lo_i)] = ("mirror", gid, -0.5, c)
            plan["pos"][(crd, hi_i)] = ("mirror", gid, 0.5, c)
            # the two of a pair share their other coordinate unless another group drives it
            plan["pair"][(1 - crd, lo_i)] = plan["pair"][(1 - crd, hi_i)] = (gid, lo_i)
    for g in groups:
        kind = g.get("kind")
        mem = [int(m) for m in g.get("members") or []]
        vals = g.get("values") or {}
        if kind == "equal_radius" and len(mem) >= 2 and all(is_cyl(i) for i in mem):
            free = [i for i in mem if i not in plan["d"]]
            if len(free) < 2:
                continue
            r0 = cyl(free[0])[2]
            if any(abs(cyl(i)[2] - r0) > REPRO_TOL for i in free):
                continue
            gid = len(plan["groups"])
            plan["groups"].append({"kind": "equal_radius", "members": free, "values": dict(vals), "params": []})
            plan["d"].update({i: ("eq_d", gid) for i in free})
        elif kind == "equal_depth" and len(mem) >= 2:
            free = [i for i in mem if 0 <= i < len(prog) and i not in plan["depth"]]
            if len(free) < 2:
                continue
            d0 = _depth_of(prog[free[0]])
            if d0 is None or any(_depth_of(prog[i]) is None or abs(_depth_of(prog[i]) - d0) > REPRO_TOL for i in free):
                continue
            gid = len(plan["groups"])
            plan["groups"].append({"kind": "equal_depth", "members": free, "values": dict(vals), "params": []})
            plan["depth"].update({i: gid for i in free})
    return plan


def _depth_of(a: Action):
    p = a.params
    if p.get("z0") is None or p.get("z1") is None:
        return None
    return float(p["z1"]) - float(p["z0"])


def _pos(a: Action) -> tuple[float, float]:
    if a.op == "hole":
        return float(a.params["cx"]), float(a.params["cy"])
    pr = a.params["profile"]
    return float(pr["cx"]), float(pr["cy"])


# ====================================================================== build

def build_param_table(program, annotations: dict | None = None) -> dict:
    """Parameter table of ``program`` (list of Action or action dicts); see the module docstring.
    ``annotations``: the output of :func:`cadflash.track_a.annotate.annotate` (computed when
    ``None``; pass ``{"groups": []}`` for a table without shared parameters)."""
    prog = _actions(program)
    if annotations is None:
        from .annotate import annotate

        annotations = annotate(prog)
    box = _part_box(prog)
    names = feature_names(prog, box)
    plan = _plans(prog, annotations, box)
    b = _Builder(prog, box)
    shared: dict = {}  # (plan kind, group id, quantity) -> param name

    def shared_param(key, base, value, kind, lo, hi, label):
        if key not in shared:
            shared[key] = b.param(base, value, kind, lo, hi, label, shared=True)
            plan["groups"][key[1]]["params"].append(shared[key])
        return shared[key]

    first_add = next((i for i, a in enumerate(prog)
                      if a.op in ("extrude", "revolve") and a.params["mode"] == "add"), None)
    for i, a in enumerate(prog):
        if a.op in ("extrude", "hole"):
            _feature(b, i, a, names.get(i, f"op_{i}"), i == first_add, plan, shared_param, prog)
        elif a.op == "revolve":
            _revolve(b, i, a, names.get(i, f"op_{i}"))
        elif a.op == "fillet":
            s = int(a.params["step"])
            feat = names.get(s, f"op_{s}")
            r = float(a.params["r"])
            hi = r * 4
            if 0 <= s < len(prog) and prog[s].op == "extrude" and prog[s].params["profile"]["type"] == "rect":
                pr = prog[s].params["profile"]
                hi = min(float(pr["w"]), float(pr["h"])) / 2
            name = b.param(f"{feat}_corner_r", r, "radius", 0.0, hi, f"{feat}: corner radius")
            b.ref(i, ["r"], r, [[name, 1.0]])
    _share_equal(b, plan)
    groups = []
    for g in plan["groups"]:
        if g["params"]:
            groups.append({"kind": g["kind"], "members": list(g["members"]), "params": list(g["params"]),
                           "values": _plain(g["values"])})
    for g in (annotations or {}).get("groups") or []:  # annotations that drive no parameter, for the record
        if not any(x["kind"] == g.get("kind") and x["members"] == list(g.get("members") or []) for x in groups):
            groups.append({"kind": g.get("kind"), "members": list(g.get("members") or []), "params": [],
                           "values": _plain(g.get("values") or {})})
    return {"version": TABLE_VERSION, "params": list(b.params.values()), "refs": b.refs, "groups": groups,
            "features": {str(k): v for k, v in sorted(names.items())}}


SHARE_KINDS = ("length", "depth", "diameter", "radius", "position")


def _share_equal(b: _Builder, plan: dict) -> None:
    """Equal dimensions are one parameter: parameters of one kind with exactly the same value (and,
    for positions, along the same world axis) are merged into the first of them, which becomes
    shared; its limits are those all of them allow. Applying the table still reproduces every number
    (the values are equal, so every reference keeps its constant)."""
    groups: dict = {}
    for name, p in b.params.items():
        if p["kind"] not in SHARE_KINDS:
            continue
        if p["kind"] == "position":
            if name not in b.axis_of:
                continue
            key = (p["kind"], b.axis_of[name], float(p["value"]))
        else:
            if float(p["value"]) <= 0:
                continue
            key = (p["kind"], None, float(p["value"]))
        groups.setdefault(key, []).append(name)
    rename: dict = {}
    for names in groups.values():
        if len(names) < 2:
            continue
        keep = b.params[names[0]]
        lo, hi = float(keep["min"]), float(keep["max"])
        merged = [names[0]]
        for n in names[1:]:
            q = b.params[n]
            nlo, nhi = max(lo, float(q["min"])), min(hi, float(q["max"]))
            if nlo <= float(keep["value"]) <= nhi:
                lo, hi = nlo, nhi
                merged.append(n)
        if len(merged) < 2:
            continue
        keep["min"], keep["max"] = lo, hi
        keep["shared"] = True
        keep["label"] = f"{keep['label']} (shared by {len(merged)})"
        for n in merged[1:]:
            rename[n] = names[0]
    if not rename:
        return
    for n in rename:
        del b.params[n]
    for r in b.refs:
        r["terms"] = _combine((1.0, [[rename.get(t[0], t[0])] + list(t[1:]) for t in r["terms"]]))
    for g in plan["groups"]:
        seen: list = []
        for n in g["params"]:
            n = rename.get(n, n)
            if n not in seen:
                seen.append(n)
        g["params"] = seen


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, float):
        return float(x)
    return x


def _feature(b: _Builder, i: int, a: Action, feat: str, is_first: bool, plan: dict, shared_param, prog) -> None:
    p = a.params
    ua, va, na = PLANE_AXES[p["plane"]]
    L = _AXES
    box = b.box
    is_cut = a.op == "hole" or p.get("mode") == "cut"
    is_hole = a.op == "hole" or (is_cut and p["profile"]["type"] == "circle")
    if a.op == "hole":
        cx_path, cy_path, prof = ["cx"], ["cy"], None
        cx, cy, r = float(p["cx"]), float(p["cy"]), float(p["r"])
    else:
        prof = p["profile"]
        cx_path, cy_path = (["profile", "cx"], ["profile", "cy"]) if prof["type"] != "polygon" else (None, None)
        cx = float(prof.get("cx", 0.0)) if cx_path else None
        cy = float(prof.get("cy", 0.0)) if cy_path else None
        r = float(prof["r"]) if prof["type"] == "circle" else None
    noun = "hole" if is_hole else feat

    # ---------------------------------------------------- normal direction (z0, z1)
    if p.get("z0") is not None and p.get("z1") is not None:
        _normal(b, i, a, feat, is_first, is_cut, na, plan)

    # ---------------------------------------------------- diameter
    if r is not None:
        path = ["r"] if a.op == "hole" else ["profile", "r"]
        d = 2 * r
        upper = None
        if is_cut and box is not None:
            room = [min(cx - box[0][ua], box[1][ua] - cx), min(cy - box[0][va], box[1][va] - cy)]
            upper = 2 * max(min(room), 0.0)
        lo, hi = _size_limits(d, upper if upper and upper > 0 else None)
        if is_first:
            lo = max(lo, _contain_lower(b, i, ua, va, cx, cy, circle=True))
        sd = plan["d"].get(i)
        if sd is not None:
            kind, gid = sd
            n = len(plan["groups"][gid]["members"])
            base = "bolt_hole_d" if kind == "bolt_d" else ("hole_d" if is_cut else "boss_d")
            lim = _shared_limits(b, plan["groups"][gid]["members"], prog, "d")
            name = shared_param(("d", gid, "d"), base, d, "diameter", lim[0], lim[1],
                                f"{n} {'holes' if is_cut else 'bosses'}: diameter")
        else:
            name = b.param(f"{feat}_d", d, "diameter", lo, hi, f"{noun}: diameter")
        b.ref(i, path, r, [[name, 0.5]])

    # ---------------------------------------------------- rect sizes and positions, corner, angle
    done: set = set()  # coordinates whose position is already set
    if prof is not None and prof["type"] == "rect":
        done = _rect(b, i, a, prof, feat, is_first, is_cut, ua, va, plan)
        if float(prof.get("corner_r", 0.0) or 0.0) > 0:
            v = float(prof["corner_r"])
            name = b.param(f"{feat}_corner_r", v, "radius", 0.0, min(float(prof["w"]), float(prof["h"])) / 2,
                           f"{feat}: corner radius")
            b.ref(i, ["profile", "corner_r"], v, [[name, 1.0]])
        if float(prof.get("rot", 0.0) or 0.0):
            v = float(prof["rot"])
            name = b.param(f"{feat}_angle", v, "angle", -180.0, 180.0, f"{feat}: rotation")
            b.ref(i, ["profile", "rot"], v, [[name, 1.0]])
    if prof is not None and prof["type"] == "polygon":
        _polygon(b, i, prof, feat, ua, va, is_first)

    # ---------------------------------------------------- position
    if cx_path is None or is_first:
        return
    pos_plan = plan["pos"].get(i)
    if pos_plan is not None and pos_plan[0] == "bolt":
        _, gid, cu, cv, (coef, ang) = pos_plan
        g = plan["groups"][gid]
        D = float(g["values"]["diameter"])
        lim = _bolt_limits(b, g, prog)
        name = shared_param(("bolt", gid, "D"), "bolt_circle_d", D, "diameter", lim[0], lim[1],
                            f"bolt circle of {len(g['members'])} holes: diameter")
        b.ref(i, cx_path, cx, [[name, coef, "cos", ang]])
        b.ref(i, cy_path, cy, [[name, coef, "sin", ang]])
        return
    if pos_plan is not None and pos_plan[0] == "row":
        _, gid, k, du, dv = pos_plan
        g = plan["groups"][gid]
        u0, v0 = (float(x) for x in g["values"]["start"])
        n = len(g["members"])
        pitch = float(g["values"]["pitch"])
        lim_u = _pos_limits(b, ua, u0, r or 0.0)
        lim_v = _pos_limits(b, va, v0, r or 0.0)
        span = None
        if box is not None:
            span = math.hypot((box[1][ua] - box[0][ua]) * du, (box[1][va] - box[0][va]) * dv) / max(n - 1, 1)
        plo = 2 * (r or 0.0) + 0.1
        nu = shared_param(("row", gid, "u"), f"hole_row_{L[ua]}", u0, "position", lim_u[0], lim_u[1],
                          f"row of {n} holes: start {L[ua]}")
        nv = shared_param(("row", gid, "v"), f"hole_row_{L[va]}", v0, "position", lim_v[0], lim_v[1],
                          f"row of {n} holes: start {L[va]}")
        npitch = shared_param(("row", gid, "pitch"), "hole_row_pitch", pitch, "length", min(plo, pitch),
                              max(span or 4 * pitch, pitch), f"row of {n} holes: pitch")
        tu = [[nu, 1.0]] + ([[npitch, k * du]] if abs(du) > 0 and k else [])
        tv = [[nv, 1.0]] + ([[npitch, k * dv]] if abs(dv) > 0 and k else [])
        b.ref(i, cx_path, cx, tu)
        b.ref(i, cy_path, cy, tv)
        return
    for crd, (path, val, ax) in enumerate(((cx_path, cx, ua), (cy_path, cy, va))):
        if crd in done:
            continue
        mp = plan["pos"].get((crd, i))
        if mp is not None:
            _, gid, coef, c = mp
            g = plan["groups"][gid]
            s = float(g["values"]["spacing"])
            half = _half_width(a, crd)
            upper = (box[1][ax] - box[0][ax]) - 2 * half if box is not None else 4 * s
            base = ("hole" if is_hole else ("boss" if not is_cut else "cut")) + f"_spacing_{L[ax]}"
            name = shared_param(("mirror", gid, "s"), base, s, "length", min(s, 2 * half + 0.1), max(upper, s),
                                f"{len(g['members'])} {'holes' if is_hole else 'features'}: spacing along {L[ax]}")
            b.ref(i, path, val, [[name, coef]])
        elif (crd, i) in plan["pair"]:
            gid, key = plan["pair"][(crd, i)]
            lo, hi = _pos_limits(b, ax, val, _half_width(a, crd) if is_cut else 0.0)
            base = ("hole" if is_hole else ("boss" if not is_cut else "cut")) + f"_pair_{L[ax]}"
            name = shared_param(("pair", gid, key, crd), base, val, "position", lo, hi,
                                f"pair of {'holes' if is_hole else 'features'}: position {L[ax]}")
            b.ref(i, path, val, [[name, 1.0]])
        else:
            lo, hi = _pos_limits(b, ax, val, _half_width(a, crd) if is_cut else 0.0)
            name = b.param(f"{feat}_{L[ax]}", val, "position", lo, hi, f"{noun}: position {L[ax]}")
            b.axis_of[name] = ax
            b.ref(i, path, val, [[name, 1.0]])


def _rect(b: _Builder, i: int, a: Action, prof: dict, feat: str, is_first: bool, is_cut: bool, ua: int, va: int,
          plan: dict) -> set:
    """Sizes (and, where it can, positions) of a rect profile; returns the coordinates (0 = u, 1 = v)
    whose position it set. An edge that lies on a face of an earlier feature follows that face: a
    rect between two such faces has no parameter of its own along that axis, one with one edge on a
    face keeps its size and hangs from the face (decision 0027: faces that coincide follow)."""
    box = b.box
    L = _AXES
    rot = float(prof.get("rot", 0.0) or 0.0)
    done: set = set()
    faces = []
    axes = (("w", ua, ["profile", "cx"], "cx"), ("h", va, ["profile", "cy"], "cy"))
    for crd, (key, ax, path, cname) in enumerate(axes):
        v = float(prof[key])
        c = float(prof.get(cname, 0.0))
        upper = float(box[1][ax] - box[0][ax]) if (is_cut and box is not None) else None
        lo, hi = _size_limits(v, upper)
        if is_first and not rot:
            lo = max(lo, _contain_lower(b, i, ax, None, c, None))

        def size_param():
            name = b.param(f"{feat}_size_{L[ax]}", v, "length", lo, hi, f"{feat}: size along {L[ax]}")
            b.ref(i, ["profile", key], v, [[name, 1.0]])
            return [[name, 1.0]]

        patterned = plan["pos"].get(i) is not None or (crd, i) in plan["pos"] or (crd, i) in plan["pair"]
        if rot or patterned:
            size_param()
            continue
        if is_first:
            st, pt = size_param(), []  # the first addition fixes the frame: its position stays literal
        else:
            f_lo, f_hi = b.face(ax, c - v / 2), b.face(ax, c + v / 2)
            if f_lo is not None and f_hi is not None and f_hi[0] > f_lo[0]:
                st = _combine((1.0, f_hi[1]), (-1.0, f_lo[1]))
                pt = _combine((0.5, f_lo[1]), (0.5, f_hi[1]))
                b.ref_if(i, ["profile", key], v, st)
            elif f_lo is not None:
                st = size_param()
                pt = _combine((1.0, f_lo[1]), (0.5, st))
            elif f_hi is not None:
                st = size_param()
                pt = _combine((1.0, f_hi[1]), (-0.5, st))
            else:
                st = size_param()
                plo, phi = _pos_limits(b, ax, c, v / 2 if is_cut else 0.0)
                name = b.param(f"{feat}_{L[ax]}", c, "position", plo, phi, f"{feat}: position {L[ax]}")
                b.axis_of[name] = ax
                pt = [[name, 1.0]]
            b.ref_if(i, path, c, pt)
        done.add(crd)
        faces.append((ax, c - v / 2, _combine((1.0, pt), (-0.5, st))))
        faces.append((ax, c + v / 2, _combine((1.0, pt), (0.5, st))))
    for ax, val, terms in faces:  # the sides are faces (shorter ones on a rounded rect)
        b.add_face(ax, val, terms)
    return done


def _contain_lower(b: _Builder, i: int, ax: int, ax2, c: float, c2, circle: bool = False) -> float:
    """Smallest size of the first addition (centred at ``c`` along ``ax``; for a circle also ``c2``
    along ``ax2``) that still contains the boxes of the cuts in the program, so that shrinking it
    leaves no hole outside the part."""
    import numpy as np

    from .simplify import _box

    need = 0.0
    for j, a in enumerate(b.prog):
        if j == i or a.op not in ("extrude", "hole") or (a.op == "extrude" and a.params["mode"] == "add"):
            continue
        lo, hi = _box(a)
        if circle:
            for x in (lo[ax], hi[ax]):
                for y in (lo[ax2], hi[ax2]):
                    if np.isfinite(x) and np.isfinite(y):
                        need = max(need, 2 * math.hypot(x - c, y - c2))
        elif np.isfinite(lo[ax]) and np.isfinite(hi[ax]):
            need = max(need, 2 * max(abs(lo[ax] - c), abs(hi[ax] - c)))
    return need


def _half_width(a: Action, crd: int) -> float:
    if a.op == "hole":
        return float(a.params["r"])
    pr = a.params["profile"]
    if pr["type"] == "circle":
        return float(pr["r"])
    if pr["type"] == "rect":
        return float(pr["w" if crd == 0 else "h"]) / 2
    return 0.0


def _pos_limits(b: _Builder, axis: int, value: float, half: float) -> tuple[float, float]:
    if b.box is None:
        return value - 100.0, value + 100.0
    lo, hi = float(b.box[0][axis]) + half, float(b.box[1][axis]) - half
    if lo > hi:
        lo = hi = (lo + hi) / 2
    return min(lo, value), max(hi, value)


def _shared_limits(b: _Builder, members, prog, what: str) -> tuple[float, float]:
    """Diameter limits for a set of holes: each stays inside the part box."""
    los, his = [], []
    for i in members:
        a = prog[i]
        u, v = _pos(a)
        r = float(a.params["r"]) if a.op == "hole" else float(a.params["profile"]["r"])
        d = 2 * r
        upper = None
        if b.box is not None:
            ua, va, _ = PLANE_AXES[a.params["plane"]]
            room = min(u - b.box[0][ua], b.box[1][ua] - u, v - b.box[0][va], b.box[1][va] - v)
            upper = 2 * room if room > 0 else None
        lo, hi = _size_limits(d, upper)
        los.append(lo)
        his.append(hi)
    return max(los), min(his)


def _bolt_limits(b: _Builder, g: dict, prog) -> tuple[float, float]:
    vals = g["values"]
    D = float(vals["diameter"])
    n = len(g["members"])
    r = max(float(prog[i].params["r"]) if prog[i].op == "hole" else float(prog[i].params["profile"]["r"])
            for i in g["members"])
    lo = 2 * r / math.sin(math.pi / n) + 0.1 if n >= 2 else 2 * r
    hi = 4 * D
    if b.box is not None:
        a = prog[g["members"][0]]
        ua, va, _ = PLANE_AXES[a.params["plane"]]
        cu, cv = (float(x) for x in vals["centre"])
        room = min(cu - b.box[0][ua], b.box[1][ua] - cu, cv - b.box[0][va], b.box[1][va] - cv) - r
        if room > 0:
            hi = 2 * room
    return min(lo, D), max(hi, D)


def _normal(b: _Builder, i: int, a: Action, feat: str, is_first: bool, is_cut: bool, na: int, plan: dict) -> None:
    p = a.params
    z0, z1 = float(p["z0"]), float(p["z1"])
    t = z1 - z0
    L = _AXES
    box = b.box
    if not is_cut:
        word = "thickness" if is_first else "height"
        f0 = b.face(na, z0)
        f1 = b.face(na, z1)
        if is_first or f0 is not None or f1 is None:
            terms0 = f0[1] if f0 is not None else []
            if not is_first and f0 is None:
                lo, hi = _pos_limits(b, na, z0, 0.0)
                pz = b.param(f"{feat}_{L[na]}", z0, "position", lo - t, hi, f"{feat}: start {L[na]}")
                b.axis_of[pz] = na
                terms0 = [[pz, 1.0]]
            b.ref_if(i, ["z0"], z0, terms0)
            if f1 is not None and not is_first and f0 is not None:
                b.ref_if(i, ["z1"], z1, f1[1])  # spans two existing faces
                terms1 = f1[1]
            else:
                lo, hi = _size_limits(t)
                nt = b.param(f"{feat}_{word}", t, "depth", lo, hi, f"{feat}: {word}")
                terms1 = terms0 + [[nt, 1.0]]
                b.ref(i, ["z1"], z1, terms1)
        else:  # hangs below an existing face
            terms1 = f1[1]
            b.ref_if(i, ["z1"], z1, terms1)
            lo, hi = _size_limits(t)
            nt = b.param(f"{feat}_{word}", t, "depth", lo, hi, f"{feat}: {word}")
            terms0 = terms1 + [[nt, -1.0]]
            b.ref(i, ["z0"], z0, terms0)
        b.add_face(na, z0, terms0)
        b.add_face(na, z1, terms1)
        return
    # cuts: through the part, or blind from the face they enter; their faces (a pocket's floor) are
    # faces later features can follow
    faces = b.faces[na]
    if not faces:
        lo, hi = _pos_limits(b, na, z0, 0.0)
        pz = b.param(f"{feat}_{L[na]}", z0, "position", lo - t, hi, f"{feat}: start {L[na]}")
        b.axis_of[pz] = na
        b.ref(i, ["z0"], z0, [[pz, 1.0]])
        dn = _depth_param(b, i, feat, t, plan, None)
        b.ref(i, ["z1"], z1, [[pz, 1.0], [dn, 1.0]])
        terms0, terms1 = [[pz, 1.0]], [[pz, 1.0], [dn, 1.0]]
    else:
        fmin = min(faces, key=lambda f: f[0])
        fmax = max(faces, key=lambda f: f[0])
        top = [f for f in faces if z0 < f[0] <= z1 + 1e-9]
        bottom = [f for f in faces if z0 - 1e-9 <= f[0] < z1]
        if z0 <= fmin[0] + 1e-9 and z1 >= fmax[0] - 1e-9:  # through: follow the outer faces
            b.ref_if(i, ["z0"], z0, fmin[1])
            b.ref_if(i, ["z1"], z1, fmax[1])
            return
        if top:
            F = max(top, key=lambda f: f[0])
            depth = F[0] - z0
            room = F[0] - (box[0][na] if box is not None else F[0] - 4 * depth)
            dn = _depth_param(b, i, feat, depth, plan, room)
            terms1 = F[1]
            terms0 = _combine((1.0, F[1]), (-1.0, [[dn, 1.0]]))
            b.ref_if(i, ["z1"], z1, terms1)
            b.ref(i, ["z0"], z0, terms0)
        elif bottom:
            G = min(bottom, key=lambda f: f[0])
            depth = z1 - G[0]
            room = (box[1][na] if box is not None else G[0] + 4 * depth) - G[0]
            dn = _depth_param(b, i, feat, depth, plan, room)
            terms0 = G[1]
            terms1 = _combine((1.0, G[1]), (1.0, [[dn, 1.0]]))
            b.ref_if(i, ["z0"], z0, terms0)
            b.ref(i, ["z1"], z1, terms1)
        else:
            lo, hi = _pos_limits(b, na, z0, 0.0)
            pz = b.param(f"{feat}_{L[na]}", z0, "position", lo - t, hi, f"{feat}: start {L[na]}")
            b.axis_of[pz] = na
            b.ref(i, ["z0"], z0, [[pz, 1.0]])
            dn = _depth_param(b, i, feat, t, plan, None)
            terms0, terms1 = [[pz, 1.0]], [[pz, 1.0], [dn, 1.0]]
            b.ref(i, ["z1"], z1, terms1)
    b.add_face(na, z0, terms0)
    b.add_face(na, z1, terms1)


def _depth_param(b: _Builder, i: int, feat: str, depth: float, plan: dict, room) -> str:
    lo, hi = _size_limits(depth, room if room and room > 0 else None)
    gid = plan["depth"].get(i)
    if gid is None:
        return b.param(f"{feat}_depth", depth, "depth", lo, hi, f"{feat}: depth")
    if gid not in b.shared_depth:
        g = plan["groups"][gid]
        base = feat.rsplit("_", 1)[0] + "_depth"
        b.shared_depth[gid] = b.param(base, depth, "depth", lo, hi, f"{len(g['members'])} blind cuts: depth",
                                      shared=True)
        g["params"].append(b.shared_depth[gid])
    return b.shared_depth[gid]


def _polygon(b: _Builder, i: int, prof: dict, feat: str, ua: int, va: int, is_first: bool) -> None:
    """Polygon coordinates by level: all points on one level share it. A level on a face of an
    earlier feature follows that face (no parameter); the lowest level is a literal unless it does;
    every other level that carries an edge parallel to the axis (a face of the polygon) is one
    parameter, its offset from the lowest (when there are at most ``MAX_POLY_LEVELS`` of them, else
    they stay literal); the ends of slanted edges stay literal. The faces of the polygon become faces
    later features can follow."""
    pts = prof["points"]
    n = len(pts)
    for c, ax in ((0, ua), (1, va)):
        levels = sorted({float(q[c]) for q in pts})
        if len(levels) < 2:
            continue
        on_face = {lev: b.face(ax, lev) for lev in levels}
        # a level is a face of this polygon when an edge lies on it (parallel to the axis); the
        # other coordinates are ends of slanted edges: they stay literal, a person draws a slanted
        # outline by its corners on the faces, not by every vertex
        flat = {lev for lev in levels
                if any(float(pts[j][c]) == lev and float(pts[(j + 1) % n][c]) == lev for j in range(n))}
        base = levels[0]
        base_terms = on_face[base][1] if on_face[base] is not None else []
        free = [lev for lev in levels[1:] if on_face[lev] is None and lev in flat]
        param_ok = len(free) <= MAX_POLY_LEVELS
        terms_of: dict = {base: base_terms}
        for k, lev in enumerate(levels[1:], start=1):
            if on_face[lev] is not None:
                terms_of[lev] = on_face[lev][1]
                continue
            if not param_ok or lev not in flat:
                terms_of[lev] = None
                continue
            off = lev - base
            prev = levels[k - 1] - base
            nxt = levels[k + 1] - base if k + 1 < len(levels) else 4 * off
            lo = prev + 0.1 * (off - prev)
            hi = nxt - 0.1 * (nxt - off) if k + 1 < len(levels) else nxt
            name = b.param(f"{feat}_{_AXES[ax]}{free.index(lev) + 1}", off, "length", lo, hi,
                           f"{feat}: profile {_AXES[ax]} level {k} (from the lowest)")
            terms_of[lev] = _combine((1.0, base_terms), (1.0, [[name, 1.0]]))
        for j, q in enumerate(pts):
            t = terms_of.get(float(q[c]))
            if t:
                b.ref(i, ["profile", "points", j, c], float(q[c]), t)
        for lev in sorted(flat):  # faces: levels with an edge parallel to the axis
            t = terms_of.get(lev)
            if t is not None:
                b.add_face(ax, lev, t)


def _revolve(b: _Builder, i: int, a: Action, feat: str) -> None:
    """Parameters of a revolve: axis position, each distinct radius and height of its profile."""
    from .ops import REVOLVE_PLANE

    p = a.params
    ua, va, na = PLANE_AXES[REVOLVE_PLANE[p["axis"]]]
    L = _AXES
    pts = [(float(q[0]), float(q[1])) for q in p["profile"]]
    rmax = max(r for r, _ in pts)
    for key, ax in (("cx", ua), ("cy", va)):
        v = float(p[key])
        lo, hi = _pos_limits(b, ax, v, rmax)
        name = b.param(f"{feat}_{L[ax]}", v, "position", lo, hi, f"{feat}: axis {L[ax]}")
        b.axis_of[name] = ax
        b.ref(i, [key], v, [[name, 1.0]])
    radii = sorted({r for r, _ in pts if r > 0})
    for k, r in enumerate(radii, 1):
        lo, hi = _size_limits(r)
        name = b.param(f"{feat}_r{k}", r, "radius", lo, hi, f"{feat}: radius {k}")
        for j, (rj, _) in enumerate(pts):
            if rj == r:
                b.ref(i, ["profile", j, 0], r, [[name, 1.0]])
    # Only horizontal profile edges sweep out planar faces. Include the closing edge.
    caps = {h for j, (_, h) in enumerate(pts) if pts[j - 1][1] == h}
    heights = sorted({h for _, h in pts})
    span = max(heights) - min(heights)
    for k, h in enumerate(heights, 1):
        f = b.face(na, h)
        if f is not None and f[1]:
            terms = f[1]
        else:
            lo, hi = _pos_limits(b, na, h, 0.0)
            name = b.param(f"{feat}_h{k}", h, "position", lo - span, hi + span, f"{feat}: height {k} along {L[na]}")
            b.axis_of[name] = na
            terms = [[name, 1.0]]
        if h in caps:
            b.add_face(na, h, terms)
        for j, (_, hj) in enumerate(pts):
            if hj == h:
                b.ref(i, ["profile", j, 1], h, terms)


# ====================================================================== apply

def _set_path(cur, path: list, value: float):
    """Update a copied parameter tree, rebuilding immutable point tuples along the path."""
    key = path[0]
    if isinstance(cur, (list, tuple)):
        if not isinstance(key, int) or not -len(cur) <= key < len(cur):
            raise KeyError(key)
    elif key not in cur:
        raise KeyError(key)
    new = float(value) if len(path) == 1 else _set_path(cur[key], path[1:], value)
    if isinstance(cur, tuple):
        items = list(cur)
        items[key] = new
        return tuple(items)
    cur[key] = new
    return cur


def apply_params(program, table: dict, values: dict | None = None) -> list[Action]:
    """Program with the table's parameters (overridden by ``values``) written into it. Pure.
    Raises :class:`ParamError` naming the parameter for an unknown name, a non-finite value, a
    value outside its limits, or a value that makes an operation invalid."""
    prog = _actions(program)
    params = {p["name"]: p for p in table.get("params") or []}
    vals = table_values(table)
    changed = []
    for name, v in (values or {}).items():
        if name not in params:
            raise ParamError(name, "unknown parameter")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ParamError(name, f"not a finite number: {v!r}")
        if abs(float(v) - vals[name]) > 0:
            changed.append(name)
        vals[name] = float(v)
    for name in changed:
        p = params[name]
        v = vals[name]
        if v < float(p["min"]) - _LIM_EPS or v > float(p["max"]) + _LIM_EPS:
            raise ParamError(name, f"{v:g} is outside its limits {float(p['min']):g}..{float(p['max']):g}")
    new_params = [copy.deepcopy(a.params) for a in prog]
    touched: dict[int, list] = {}
    for ref in table.get("refs") or []:
        step = int(ref["step"])
        names = [t[0] for t in ref.get("terms") or []]
        for n in names:
            if n not in vals:
                raise ParamError(n, f"referenced by step {step} but not in the table")
        if not 0 <= step < len(prog):
            raise ParamError(names[0] if names else None, f"reference to step {step}, which the program does not have")
        try:
            _set_path(new_params[step], list(ref["path"]), evaluate_ref(ref, vals))
        except (KeyError, IndexError, TypeError) as e:
            raise ParamError(names[0] if names else None,
                             f"reference {ref['path']} of step {step} does not exist ({e})") from None
        touched.setdefault(step, []).extend(names)
    out = [Action(a.op, p) for a, p in zip(prog, new_params)]
    for step, a in enumerate(out):
        try:
            REGISTRY.validate(a)
        except ValueError as e:
            culprits = [n for n in touched.get(step, []) if n in changed] or touched.get(step, []) or [None]
            raise ParamError(culprits[0], f"makes step {step} ({a.op}) invalid: {e}") from None
    try:
        resolve_fillets(out)
    except ValueError as e:
        raise ParamError(changed[0] if changed else None, str(e)) from None
    return out


# ====================================================================== unlink

def unlink(table: dict, name: str) -> dict:
    """A copy of ``table`` where the shared parameter ``name`` is split into one parameter per
    feature it drives (same value, kind and limits). A parameter that drives one feature is left
    as it is (``shared`` becomes False)."""
    t = copy.deepcopy(table)
    params = t.get("params") or []
    idx = next((k for k, p in enumerate(params) if p["name"] == name), None)
    if idx is None:
        raise ParamError(name, "unknown parameter")
    src = params[idx]
    steps = sorted({int(r["step"]) for r in t.get("refs") or [] if any(term[0] == name for term in r["terms"])})
    feats = t.get("features") or {}
    if len(steps) <= 1:
        src["shared"] = False
        return t
    used = {p["name"] for p in params}
    new_names = {}
    new_params = []
    for s in steps:
        feat = feats.get(str(s), f"step_{s}")
        base = f"{name}_{feat}"
        nn, k = base, 2
        while nn in used:
            nn, k = f"{base}_{k}", k + 1
        used.add(nn)
        new_names[s] = nn
        q = dict(src)
        q.update(name=nn, shared=False, label=f"{feat}: {src['label'].split(': ', 1)[-1]}")
        new_params.append(q)
    params[idx:idx + 1] = new_params
    for r in t.get("refs") or []:
        s = int(r["step"])
        for term in r["terms"]:
            if term[0] == name:
                term[0] = new_names[s]
    for g in t.get("groups") or []:
        if name in (g.get("params") or []):
            g["params"] = [p for p in g["params"] if p != name]
    return t


def _stats_main(argv=None) -> int:  # pragma: no cover - measurement for docs/results/m2-E-cleanup.md
    """``python -m cadflash.track_a.params [PROGRAM.json ...]``: sharing statistics of the table on
    the generator programs (6 families, seeds 0-7) or on the given program files."""
    import json
    import statistics
    import sys
    import time

    from .annotate import annotate

    argv = sys.argv[1:] if argv is None else argv
    if argv:
        from ..core.dsl import program_from_json

        progs = []
        for f in argv:
            with open(f, encoding="utf-8") as fh:
                txt = fh.read()
            data = json.loads(txt)
            progs.append((f, _actions(data["program"]) if isinstance(data, dict) else program_from_json(txt)))
    else:
        from .generator import FAMILIES, generate

        progs = [(f"{fam}-{s}", generate(s, fam).program) for fam in FAMILIES for s in range(8)]

    def nums(x):
        if isinstance(x, dict):
            for v in x.values():
                yield from nums(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from nums(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            yield float(x)

    rows = []
    for tag, p in progs:
        p = [a for a in p if a.op != "stop"]
        if not p:
            continue
        t = time.perf_counter()
        ann = annotate(p)
        tab = build_param_table(p, ann)
        ms = (time.perf_counter() - t) * 1000.0
        q = apply_params(p, tab)
        err = max((abs(u - v) for a, b in zip(p, q) for u, v in zip(nums(a.params), nums(b.params))), default=0.0)
        kinds: dict = {}
        for g in ann["groups"]:
            kinds[g["kind"]] = kinds.get(g["kind"], 0) + 1
        rows.append({"ops": len(p), "params": len(tab["params"]), "shared": sum(x["shared"] for x in tab["params"]),
                     "refs": len(tab["refs"]), "groups": kinds, "err": err, "ms": ms})
    agg: dict = {}
    for r in rows:
        for k, v in r["groups"].items():
            agg[k] = agg.get(k, 0) + v
    print(json.dumps({"programs": len(rows), "operations": sum(r["ops"] for r in rows),
                      "params": sum(r["params"] for r in rows), "shared_params": sum(r["shared"] for r in rows),
                      "programs_with_shared": sum(r["shared"] > 0 for r in rows),
                      "refs": sum(r["refs"] for r in rows), "groups": agg,
                      "max_reproduction_error": max(r["err"] for r in rows),
                      "median_ms": statistics.median(r["ms"] for r in rows), "max_ms": max(r["ms"] for r in rows)},
                     indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_stats_main())
