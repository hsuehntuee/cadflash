"""Editing a Track A result from the viewer (decision 0027, contract K10 of docs/plan-m2.md).

- :func:`check_table` / :func:`check_values` validate a parameter table and the values sent by
  the page (finite numbers, size limits, known names; nothing is ever evaluated as code).
- :func:`apply_table` applies the values with ``cadflash.track_a.params.apply_params`` when that
  module is installed, else with the reference arithmetic of decision 0027 implemented here
  (``value = const + sum(coef * values[name] * (cos|sin(angle_deg) if given))``).
- :func:`mesh_preview` builds the exact kernel solid (manifold3d) of a program, operation by
  operation, so that it can say which operations no longer change the solid.
- :func:`export_zip` writes the edited part through ``cadflash.track_a.export.export_program``
  into a temporary folder and returns one zip.

The modules of other M2 packages (``params``, ``annotate``, ``cleanliness``, the new
``export_program`` keywords) are optional: everything here works with the M1 tree.
"""
from __future__ import annotations

import copy
import inspect
import io
import json
import math
import re
import secrets
import shutil
import threading
import time
import zipfile
from pathlib import Path

__all__ = [
    "BadRequest", "MAX_PROGRAM", "EXPORT_FORMATS", "check_program", "check_table", "check_values",
    "limit_violations", "evaluate_ref", "apply_table", "table_with_values", "validate_actions", "mesh_preview",
    "build_table", "cleanliness_of", "export_zip", "features", "ops_without_effect", "preview_warnings",
]

MAX_PROGRAM = 256
MAX_PARAMS = 512
MAX_REFS = 8192
MAX_TERMS = 16
MAX_PATH = 6
MAX_TEXT = 200
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
# format -> file name inside the zip
EXPORT_FORMATS = {"program": "program.json", "params": "params.json", "py": "model.py", "scad": "model.scad",
                  "stl": "model.stl", "step": "model.step"}
_export_lock = threading.Lock()


class BadRequest(ValueError):
    pass


def _finite(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise BadRequest(f"{what} must be a finite number")
    return float(v)


def _opt_finite(v, what: str):
    return None if v is None else _finite(v, what)


def _text(v, what: str) -> str:
    if v is None:
        return ""
    if not isinstance(v, str) or len(v) > MAX_TEXT:
        raise BadRequest(f"{what} must be a string of at most {MAX_TEXT} characters")
    return v


# ---------------------------------------------------------------- validation

def check_program(program) -> list:
    if not isinstance(program, list) or len(program) > MAX_PROGRAM:
        raise BadRequest(f"program must be a list of at most {MAX_PROGRAM} actions")
    return program


def check_table(table) -> dict:
    """Validated copy of a parameter table (decision 0027). Raises BadRequest naming the problem."""
    if not isinstance(table, dict):
        raise BadRequest("params must be a parameter table (an object with 'params' and 'refs')")
    params = table.get("params")
    refs = table.get("refs", [])
    if not isinstance(params, list) or len(params) > MAX_PARAMS:
        raise BadRequest(f"params.params must be a list of at most {MAX_PARAMS} parameters")
    if not isinstance(refs, list) or len(refs) > MAX_REFS:
        raise BadRequest(f"params.refs must be a list of at most {MAX_REFS} references")
    out_params, names = [], set()
    for i, p in enumerate(params):
        if not isinstance(p, dict):
            raise BadRequest(f"parameter {i} must be an object")
        name = p.get("name")
        if not isinstance(name, str) or not _NAME.match(name):
            raise BadRequest(f"parameter {i}: invalid name {name!r} (letters, digits and _ only)")
        if name in names:
            raise BadRequest(f"parameter {name!r} is defined twice")
        names.add(name)
        q = {
            "name": name,
            "value": _finite(p.get("value"), f"parameter {name!r}: value"),
            "unit": _text(p.get("unit", "mm"), f"parameter {name!r}: unit") or "mm",
            "kind": _text(p.get("kind", "length"), f"parameter {name!r}: kind") or "length",
            "min": _opt_finite(p.get("min"), f"parameter {name!r}: min"),
            "max": _opt_finite(p.get("max"), f"parameter {name!r}: max"),
            "shared": bool(p.get("shared", False)),
            "label": _text(p.get("label", name), f"parameter {name!r}: label") or name,
        }
        if q["min"] is not None and q["max"] is not None and q["min"] > q["max"]:
            raise BadRequest(f"parameter {name!r}: min is larger than max")
        out_params.append(q)
    out_refs = []
    for i, r in enumerate(refs):
        if not isinstance(r, dict):
            raise BadRequest(f"reference {i} must be an object")
        step = r.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step < MAX_PROGRAM:
            raise BadRequest(f"reference {i}: step must be an operation index")
        path = r.get("path")
        if not isinstance(path, list) or not 1 <= len(path) <= MAX_PATH:
            raise BadRequest(f"reference {i}: path must be a list of 1 to {MAX_PATH} keys")
        for k in path:
            ok = (isinstance(k, str) and 0 < len(k) <= 64) or (isinstance(k, int) and not isinstance(k, bool) and 0 <= k < 64)
            if not ok:
                raise BadRequest(f"reference {i}: invalid path element {k!r}")
        terms = r.get("terms", [])
        if not isinstance(terms, list) or len(terms) > MAX_TERMS:
            raise BadRequest(f"reference {i}: terms must be a list of at most {MAX_TERMS} terms")
        out_terms = []
        for t in terms:
            if not isinstance(t, list) or len(t) not in (2, 4):
                raise BadRequest(f"reference {i}: a term is [name, coef] or [name, coef, 'cos'|'sin', angle_deg]")
            if t[0] not in names:
                raise BadRequest(f"reference {i}: unknown parameter {t[0]!r}")
            term = [t[0], _finite(t[1], f"reference {i}: coefficient")]
            if len(t) == 4:
                if t[2] not in ("cos", "sin"):
                    raise BadRequest(f"reference {i}: function must be 'cos' or 'sin', got {t[2]!r}")
                term += [t[2], _finite(t[3], f"reference {i}: angle")]
            out_terms.append(term)
        out_refs.append({"step": step, "path": list(path), "const": _finite(r.get("const", 0.0), f"reference {i}: const"),
                         "terms": out_terms})
    groups = table.get("groups", [])
    if not isinstance(groups, list) or len(groups) > 4096:
        raise BadRequest("params.groups must be a list")
    version = table.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, int):
        raise BadRequest("params.version must be an integer")
    return {"version": version, "params": out_params, "refs": out_refs, "groups": groups}


def check_values(values, table: dict | None) -> dict:
    if values is None:
        return {}
    if not isinstance(values, dict) or len(values) > MAX_PARAMS:
        raise BadRequest(f"values must be an object of at most {MAX_PARAMS} numbers")
    if table is None:
        if values:
            raise BadRequest("values need a parameter table (params)")
        return {}
    known = {p["name"] for p in table["params"]}
    out = {}
    for k, v in values.items():
        if k not in known:
            raise BadRequest(f"unknown parameter {k!r}")
        out[k] = _finite(v, f"parameter {k!r}")
    return out


def _merged(table: dict, values: dict) -> dict:
    vals = {p["name"]: p["value"] for p in table["params"]}
    vals.update(values)
    return vals


def limit_violations(table: dict, values: dict) -> list[str]:
    """One message per parameter whose value lies outside its limits."""
    vals = _merged(table, values)
    out = []
    for p in table["params"]:
        v, lo, hi = vals[p["name"]], p["min"], p["max"]
        tol = 1e-9 * max(1.0, abs(v))
        if (lo is not None and v < lo - tol) or (hi is not None and v > hi + tol):
            lim = f"{lo:g} to {hi:g}" if lo is not None and hi is not None else (f">= {lo:g}" if lo is not None else f"<= {hi:g}")
            out.append(f"parameter {p['name']!r} = {v:g} is outside its limits ({lim} {p['unit']})")
    return out


def evaluate_ref(ref: dict, values: dict) -> float:
    """``const + sum(coef * values[name] * f(angle))`` (decision 0027)."""
    s = float(ref.get("const", 0.0))
    for t in ref.get("terms", []):
        f = 1.0
        if len(t) == 4:
            a = math.radians(float(t[3]))
            f = math.cos(a) if t[2] == "cos" else math.sin(a)
        s += float(t[1]) * float(values[t[0]]) * f
    return s


def table_with_values(table: dict, values: dict) -> dict:
    out = copy.deepcopy(table)
    for p in out["params"]:
        if p["name"] in values:
            p["value"] = float(values[p["name"]])
    return out


def _to_dicts(program) -> list:
    from ..core.dsl import Action

    return [a.to_dict() if isinstance(a, Action) else copy.deepcopy(a) for a in program]


def _apply_here(program: list, table: dict, values: dict) -> list:
    vals = _merged(table, values)
    prog = copy.deepcopy(program)
    for r in table["refs"]:
        step, path = r["step"], r["path"]
        where = f"operation {step + 1}, {'.'.join(map(str, path))}"
        if step >= len(prog) or not isinstance(prog[step], dict) or not isinstance(prog[step].get("params"), dict):
            raise BadRequest(f"reference to operation {step + 1}, but the program has {len(prog)} operations")
        obj = prog[step]["params"]
        for k in path[:-1]:
            try:
                obj = obj[k]
            except (KeyError, IndexError, TypeError):
                raise BadRequest(f"{where}: no such number in the program") from None
        last = path[-1]
        try:
            old = obj[last]
        except (KeyError, IndexError, TypeError):
            raise BadRequest(f"{where}: no such number in the program") from None
        if old is not None and (isinstance(old, bool) or not isinstance(old, (int, float))):
            raise BadRequest(f"{where}: not a number")
        v = evaluate_ref(r, vals)
        if not math.isfinite(v):
            raise BadRequest(f"{where}: the parameters give a non-finite value")
        obj[last] = v
    return prog


def apply_table(program: list, table: dict, values: dict, *, enforce_limits: bool) -> list:
    """The program with the table's references set from ``values`` (list of action dicts).

    With ``enforce_limits`` a value outside its limits is an error naming the parameter; without,
    the limits are widened so the preview can show the value (the caller reports a warning)."""
    if enforce_limits:
        bad = limit_violations(table, values)
        if bad:
            raise BadRequest(bad[0])
    try:
        from ..track_a.params import apply_params
    except ImportError:
        apply_params = None
    if apply_params is None:
        return _apply_here(program, table, values)
    t = table
    if not enforce_limits:
        vals = _merged(table, values)
        t = copy.deepcopy(table)
        for p in t["params"]:
            v = vals[p["name"]]
            if p["min"] is not None:
                p["min"] = min(p["min"], v)
            if p["max"] is not None:
                p["max"] = max(p["max"], v)
    try:
        out = apply_params(copy.deepcopy(program), t, dict(values))
    except (ValueError, KeyError, TypeError, IndexError) as e:
        raise BadRequest(str(e)) from None
    return _to_dicts(out)


def validate_actions(program: list) -> list:
    from ..core.dsl import Action
    from ..track_a.ops import REGISTRY

    actions = []
    for i, d in enumerate(program):
        try:
            a = Action.from_dict(d)
            REGISTRY.validate(a)
        except (ValueError, TypeError, KeyError) as e:
            op = d.get("op") if isinstance(d, dict) else None
            raise BadRequest(f"operation {i + 1}{f' ({op})' if op else ''}: {e}") from None
        actions.append(a)
    return actions


# ---------------------------------------------------------------- optional providers

def features() -> dict:
    """What this installation can do (cheap: no heavy import)."""
    import importlib.util as u

    def has(mod):
        try:
            return u.find_spec(mod) is not None
        except (ImportError, ValueError):
            return False

    params = has("cadflash.track_a.params")
    return {"mesh": has("manifold3d"), "params": params, "unlink": params,
            "cleanliness": has("cadflash.track_a.cleanliness"), "step": has("cadquery")}


_FEATURE = re.compile(r"^[A-Za-z0-9_]{1,40}$")


def unlink_table(body) -> dict:
    """``POST /api/unlink`` ``{params, name}`` -> ``{params, names}``: the table with the shared
    parameter ``name`` split into one parameter per feature it drives (package E's
    ``cadflash.track_a.params.unlink``), validated again, and the names that replaced it."""
    if not isinstance(body, dict):
        raise BadRequest("body must be an object {params, name}")
    name = body.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        raise BadRequest(f"name must be a parameter name, got {name!r}")
    raw = body.get("params")
    table = check_table(raw)
    if name not in {p["name"] for p in table["params"]}:
        raise BadRequest(f"unknown parameter {name!r}")
    feats = raw.get("features") if isinstance(raw, dict) else None
    feats = {str(k): v for k, v in feats.items() if str(k).isdigit() and isinstance(v, str) and _FEATURE.match(v)} \
        if isinstance(feats, dict) else {}
    try:
        from ..track_a.params import ParamError, unlink
    except ImportError:
        raise BadRequest("unlinking needs cadflash.track_a.params (package E), which is not installed") from None
    try:
        out = unlink(dict(table, features=feats), name)
    except (ParamError, KeyError, ValueError) as e:
        raise BadRequest(f"cannot unlink {name!r}: {e}") from None
    checked = check_table(out)
    if feats:
        checked["features"] = feats
    before = {p["name"] for p in table["params"]}
    names = [p["name"] for p in checked["params"] if p["name"] not in before]
    return {"params": checked, "names": names}


def build_table(program: list):
    """Parameter table of a program from package E's builder, or None when it is not installed."""
    try:
        from ..track_a.params import build_param_table
    except ImportError:
        return None
    ann = None
    try:
        from ..track_a.annotate import annotate

        ann = annotate(program)
    except ImportError:
        pass
    except Exception:  # annotations are a refinement; a failure must not cost the table
        ann = None
    try:
        t = build_param_table(program, ann)
        return check_table(json.loads(json.dumps(t)))
    except Exception:
        return None


def cleanliness_of(program: list):
    try:
        from ..track_a.cleanliness import cleanliness_report
    except ImportError:
        return None
    try:
        return json.loads(json.dumps(cleanliness_report(program), default=float))
    except Exception:
        return None


# ---------------------------------------------------------------- exact preview

def _op_name(a) -> str:
    p = a.params
    if a.op == "extrude":
        prof = p.get("profile") or {}
        return f"{p.get('mode', 'add')} {prof.get('type', '')} extrude".replace("  ", " ")
    if a.op == "revolve":
        return f"{p.get('mode', 'add')} revolve about {p.get('axis', '?')}"
    return a.op


def mesh_preview(actions: list, segments: int | None = None) -> dict:
    """Exact solid of ``actions`` from ``mesh_kernel.program_to_manifold`` (the kernel's own lazy
    build, so the volume is the kernel's): ``{"mesh", "volume_mm3", "bodies", "ms"}``."""
    import numpy as np

    from ..track_a import mesh_kernel as mk
    from .meshcodec import mesh_payload

    t0 = time.perf_counter()
    solid = mk.program_to_manifold(actions, segments or mk.DEFAULT_SEGMENTS)
    mesh = solid.to_mesh()
    vp = np.asarray(mesh.vert_properties, dtype=np.float32)
    verts = vp[:, :3] if vp.size else np.zeros((0, 3), np.float32)
    faces = np.asarray(mesh.tri_verts, dtype=np.uint32).reshape(-1, 3)
    bodies = 0 if solid.is_empty() else len(solid.decompose())
    return {"mesh": mesh_payload(verts, faces), "volume_mm3": float(solid.volume()), "bodies": bodies,
            "ms": (time.perf_counter() - t0) * 1000}


def ops_without_effect(actions: list, segments: int | None = None) -> list[int]:
    """Indices of the operations whose own boolean leaves the volume unchanged where they are
    applied (an add inside material, a cut or hole in empty space). One evaluated boolean per
    operation, so it costs more than the preview itself."""
    from ..track_a import mesh_kernel as mk
    from ..track_a.executor import resolve_fillets

    m = mk._require()
    seg = segments or mk.DEFAULT_SEGMENTS
    out: list[int] = []
    step = getattr(mk, "_apply_action", None)
    try:
        if step is not None:  # the kernel's own step (M2): through holes span the added material
            state = (m.Manifold(), None)
            for i, a in enumerate(resolve_fillets(actions)):
                if a is None:
                    continue
                before = float(state[0].volume())
                state = step(state, a, seg)
                after = float(state[0].volume())
                if abs(after - before) <= 1e-9 * max(1.0, before, after):
                    out.append(i)
            return out
        solid = m.Manifold()  # M1 kernel: through holes span the solid so far
        for i, a in enumerate(resolve_fillets(actions)):
            if a is None:
                continue
            add = a.op in ("extrude", "revolve") and a.params["mode"] == "add"
            part = mk.action_to_manifold(a, solid, seg)
            before = float(solid.volume())
            if part is None or (solid.is_empty() and not add):
                out.append(i)
                continue
            solid = solid + part if add else solid - part
            if abs(float(solid.volume()) - before) <= 1e-9 * max(1.0, before):
                out.append(i)
        return out
    except (TypeError, AttributeError):  # the kernel changed shape: no per-operation check
        return []


def preview_warnings(actions: list, prev: dict, no_effect: list[int] | None = None) -> list[str]:
    out = []
    if prev["bodies"] == 0:
        out.append("the solid is empty")
    elif prev["bodies"] > 1:
        out.append(f"the part fell apart into {prev['bodies']} separate bodies")
    for i in no_effect or []:
        out.append(f"operation {i + 1} ({_op_name(actions[i])}) no longer changes the solid")
    return out


# ---------------------------------------------------------------- export

def _write_outputs(actions: list, folder: Path, table: dict | None, want_step: bool) -> list[str]:
    """Write the export files into ``folder``; returns log messages."""
    from ..core.dsl import program_to_json
    from ..track_a import export as ex

    logs: list[str] = []

    def log(level, msg):
        logs.append(f"{level}: {msg}")

    sig = inspect.signature(ex.export_program).parameters
    if "step" in sig and "params" in sig:  # contract K3 (M2)
        try:
            ex.export_program(actions, None, None, None, folder, log, step=want_step, params=table)
        except ValueError as e:
            if table is None:
                raise BadRequest(f"export failed: {e}") from None
            # the scripts could not take the table (e.g. a name they reserve): export them with
            # literal numbers and keep the table in params.json
            log("warning", f"scripts written without named parameters: {e}")
            for f in folder.iterdir():
                f.unlink()
            ex.export_program(actions, None, None, None, folder, log, step=want_step)
    else:  # M1 export_program always tries STEP and needs a grid: write the files here instead
        from ..track_a.codegen_cq import program_to_cadquery
        from ..track_a.codegen_scad import program_to_openscad

        (folder / "program.json").write_text(program_to_json(actions), encoding="utf-8")
        script = program_to_cadquery(actions)
        (folder / "model.py").write_text(script, encoding="utf-8")
        (folder / "model.scad").write_text(program_to_openscad(actions), encoding="utf-8")
        mesh = ex.exact_mesh(actions)
        if mesh is not None:
            mesh.export(str(folder / "model.stl"))
        else:
            log("warning", "no exact mesh (manifold3d missing or empty solid): model.stl not written")
        if want_step:
            try:
                import cadquery as cq

                cq.exporters.export(ex.run_cadquery_script(script), str(folder / "model.step"))
            except ImportError:
                log("info", "cadquery is not installed: model.step not written")
            except Exception as e:
                log("warning", f"STEP export failed ({type(e).__name__}: {e})")
    if table is not None and not (folder / "params.json").is_file():
        (folder / "params.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    return logs


def export_zip(body, out_root: Path) -> tuple[bytes, list[str], list[str]]:
    """``(zip bytes, file names, log)`` for ``POST /api/export``."""
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    program = check_program(body.get("program"))
    table = check_table(body["params"]) if body.get("params") is not None else None
    values = check_values(body.get("values"), table)
    formats = body.get("formats")
    if formats is None:
        formats = list(EXPORT_FORMATS)
    if not isinstance(formats, list) or not formats or len(formats) > len(EXPORT_FORMATS):
        raise BadRequest(f"formats must be a non-empty list drawn from {', '.join(EXPORT_FORMATS)}")
    for f in formats:
        if f not in EXPORT_FORMATS:
            raise BadRequest(f"unknown format {f!r}; use {', '.join(EXPORT_FORMATS)}")
    if table is not None:
        program = apply_table(program, table, values, enforce_limits=True)
        table = table_with_values(table, values)
    actions = validate_actions(program)
    if not any(a.op in ("extrude", "hole", "revolve") for a in actions):
        raise BadRequest("program has no operation to export")
    folder = Path(out_root) / "ui-exports" / (time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3))
    folder.mkdir(parents=True, exist_ok=False)
    try:
        with _export_lock:
            logs = _write_outputs(actions, folder, table, "step" in formats)
        buf = io.BytesIO()
        names = []
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in formats:
                name = EXPORT_FORMATS[f]
                p = folder / name
                if p.is_file():
                    z.write(p, name)
                    names.append(name)
        return buf.getvalue(), names, logs
    finally:
        shutil.rmtree(folder, ignore_errors=True)
