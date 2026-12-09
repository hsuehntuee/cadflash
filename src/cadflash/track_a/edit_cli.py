"""``cadflash edit OUT``: list or change the named parameters of a finished run (decisions 0027, 0032).

    cadflash edit OUT --list
    cadflash edit OUT --set plate_thickness=8 --set hole_d=6.5 -o OUT2 [--no-step]

Reads ``OUT/program.json`` and ``OUT/params.json`` (the table is built from the program when the
file is missing), applies the values with :func:`cadflash.track_a.params.apply_params` and writes
``program.json``, ``params.json`` and every export (``model.py``, ``model.scad``, ``model.stl``,
``model.step`` unless ``--no-step``) to ``OUT2`` (default ``OUT/edited``). An unknown name, a
value that is not a number or a value outside the parameter's limits exits with code 2 and a
message naming the parameter. The command is registered by the Track A command line
(``register(subparsers)``).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

__all__ = ["register", "run_edit", "format_table", "parse_sets", "load_run"]


def parse_sets(items) -> dict:
    """``["a=1", "b=2.5"]`` -> ``{"a": 1.0, "b": 2.5}``; raises ValueError naming the bad item."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set {item!r}: expected name=value")
        name, val = item.split("=", 1)
        name = name.strip()
        try:
            v = float(val)
        except ValueError:
            raise ValueError(f"parameter {name}: {val!r} is not a number") from None
        if not name:
            raise ValueError(f"--set {item!r}: empty parameter name")
        if not math.isfinite(v):
            raise ValueError(f"parameter {name}: {val!r} is not a finite number")
        out[name] = v
    return out


def load_run(out_dir) -> tuple[list, dict, bool]:
    """``(program, table, table_was_built)`` of a run folder."""
    from ..core.dsl import program_from_json
    from .params import build_param_table

    out = Path(out_dir)
    program = program_from_json((out / "program.json").read_text(encoding="utf-8"))
    pfile = out / "params.json"
    if pfile.is_file():
        table = json.loads(pfile.read_text(encoding="utf-8"))
        if not isinstance(table, dict) or "params" not in table or "refs" not in table:
            raise ValueError(f"{pfile.name}: not a parameter table")
        return program, table, False
    try:
        from .annotate import annotate

        ann = annotate(program)
    except ImportError:  # pragma: no cover - annotate is part of this package
        ann = {"groups": []}
    return program, build_param_table(program, ann), True


def _g(x: float) -> str:
    return f"{float(x):.4g}" if abs(float(x)) < 1e4 else f"{float(x):.1f}"


def format_table(table: dict) -> str:
    """The table as aligned text, one parameter per line."""
    rows = [("name", "value", "unit", "kind", "limits", "shared", "label")]
    for p in table.get("params") or []:
        rows.append((p["name"], _g(p["value"]), p.get("unit", "mm"), p.get("kind", ""),
                     f"{_g(p['min'])}..{_g(p['max'])}", "yes" if p.get("shared") else "",
                     p.get("label", "")))
    widths = [max(len(r[k]) for r in rows) for k in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    return "\n".join(lines)


def _voxel_frame(program):
    """``(grid, origin, pitch)`` for the blocky fallback STL, or ``(None, None, None)`` when the exact
    kernel (manifold3d) writes the STL."""
    try:
        from .mesh_kernel import HAVE_MANIFOLD
    except ImportError:  # pragma: no cover
        HAVE_MANIFOLD = False
    if HAVE_MANIFOLD:
        return None, None, None
    from .executor import VoxelExecutor, grid_frame
    from .generator import program_bounds

    lo, hi = program_bounds(program)
    shape, origin, pitch = grid_frame(lo, hi, res=96)
    return VoxelExecutor(shape, origin, pitch).execute(program), origin, pitch


def _export(program, out2: Path, table: dict, step: bool, log) -> dict:
    import inspect

    from .export import export_program

    grid, origin, pitch = _voxel_frame(program)
    try:
        sig = inspect.signature(export_program).parameters
        m2 = "step" in sig and "params" in sig
    except (TypeError, ValueError):  # pragma: no cover
        m2 = True
    if m2:
        try:
            return export_program(program, grid, origin, pitch, out2, log, step=step, params=table)
        except TypeError as e:  # a wrapper that hides the keywords: fall back to the M1 call
            log("warning", f"export with step=/params= failed ({e}); using the M1 call")
    # the M1 signature: export_program(program, grid, origin, pitch, out_dir, log)
    return export_program(program, grid, origin, pitch, out2, log)


def run_edit(out_dir, sets=None, out2=None, list_only: bool = False, step: bool = True,
             stdout=None, stderr=None) -> int:
    """The ``edit`` command as a function; returns the exit code."""
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    from .params import ParamError, apply_params

    out = Path(out_dir)
    if not (out / "program.json").is_file():
        print(f"error: {out / 'program.json'}: no such file (is {out} a cadflash output folder?)", file=stderr)
        return 2
    try:
        values = parse_sets(sets)
    except ValueError as e:
        print(f"error: {e}", file=stderr)
        return 2
    try:
        program, table, built = load_run(out)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=stderr)
        return 2
    try:
        new_prog = apply_params(program, table, values)
    except ParamError as e:
        known = ", ".join(p["name"] for p in table.get("params") or [])
        print(f"error: parameter {e}" + (f" (parameters: {known})" if "unknown" in str(e) else ""), file=stderr)
        return 2
    new_table = json.loads(json.dumps(table))
    for p in new_table.get("params") or []:
        if p["name"] in values:
            p["value"] = float(values[p["name"]])
    if list_only:
        if built:
            print(f"(no params.json in {out}; table built from program.json)", file=stdout)
        print(format_table(new_table), file=stdout)
        if not values:
            return 0
    if not values and not list_only:
        print("nothing to change: give --set name=value (or --list to see the parameters)", file=stderr)
        return 2
    dest = Path(out2) if out2 else out / "edited"
    msgs = []
    outputs = _export(new_prog, dest, new_table, step, lambda level, msg: msgs.append((level, msg)))
    pfile = dest / "params.json"
    if "params" not in outputs or not pfile.is_file():
        pfile.write_text(json.dumps(new_table, indent=1), encoding="utf-8")
    for level, msg in msgs:
        if level in ("warning", "error"):
            print(f"{level}: {msg}", file=stderr)
    changed = ", ".join(f"{k}={_g(v)}" for k, v in values.items())
    files = ", ".join(sorted(Path(p).name for p in outputs.values())) if isinstance(outputs, dict) else ""
    print(f"edited {changed}; wrote {files} to {dest}", file=stdout)
    return 0


def _cmd_edit(args) -> int:
    return run_edit(args.out_dir, sets=args.set, out2=args.output, list_only=args.list, step=not args.no_step)


def register(subparsers) -> None:
    p = subparsers.add_parser("edit", help="Track A: list or change the named parameters of a result")
    p.add_argument("out_dir", metavar="OUT", help="output folder of a convert/mesh2cad run")
    p.add_argument("--list", action="store_true", help="print the parameter table")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="set a parameter (repeatable)")
    p.add_argument("-o", "--output", default=None, metavar="OUT2", help="where to write (default OUT/edited)")
    p.add_argument("--no-step", action="store_true", help="do not write model.step (no CadQuery import)")
    p.set_defaults(func=_cmd_edit)
