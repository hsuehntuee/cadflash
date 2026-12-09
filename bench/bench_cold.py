"""Cold-command time (decision 0020, item 7): one fresh ``python -m cadflash ...`` per part.

    python bench/bench_cold.py --json cadflash_out/bench/cold_tree.json
    python bench/bench_cold.py --src cadflash_out/m1_src/src --block-cadquery \\
        --json cadflash_out/bench/cold_m1.json

Writes the clean generated parts of ``a_mesh_v2`` (``--per-family`` seeds of every family, at
least 12 parts; default 2 x 6 = 12) as STL, then times one fresh interpreter per part:

- ``python -m cadflash convert PART -o OUT --no-step`` when the tree under test has the
  ``convert`` command with ``--no-step`` (decision 0032);
- otherwise ``python -m cadflash mesh2cad PART -o OUT`` (the M1 command; it writes STEP when
  CadQuery is importable, so ``--block-cadquery`` hides CadQuery from the child process the way
  a machine without CadQuery would, through a ``-c`` launcher that then runs the module).

The time is the wall time of the whole child process (interpreter start, imports, conversion,
writing the outputs), measured by this script with ``perf_counter``. One untimed run comes first
so that the first part does not pay for a cold disk cache. ``PYTHONPATH`` is ``--src`` (default:
this repository's ``src``). Timings depend on the machine and its load: the JSON says when other
work may have been running.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
for _p in (str(ROOT / "src"), str(BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BLOCK_LAUNCHER = ("import runpy, sys; sys.modules['cadquery'] = None; sys.argv = ['cadflash'] + sys.argv[1:]; "
                  "runpy.run_module('cadflash', run_name='__main__', alter_sys=True)")


def child_env(src: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(src).resolve())
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def detect_command(src: Path, timeout_s: float = 120.0) -> str:
    """``convert`` when the tree has ``convert --no-step``, else ``mesh2cad``."""
    try:
        p = subprocess.run([sys.executable, "-m", "cadflash", "convert", "--help"], capture_output=True, text=True,
                           env=child_env(src), cwd=str(ROOT), timeout=timeout_s)
        if p.returncode == 0 and "--no-step" in p.stdout:
            return "convert"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "mesh2cad"


def build_argv(command: str, part: Path, out: Path, block_cadquery: bool) -> list[str]:
    args = [command, str(part), "-o", str(out)]
    if command == "convert":
        args.append("--no-step")
    if block_cadquery:
        return [sys.executable, "-c", BLOCK_LAUNCHER] + args
    return [sys.executable, "-m", "cadflash"] + args


def shown_command(command: str, block_cadquery: bool) -> str:
    """The command as quoted in reports (relative, no machine path)."""
    tail = f"{command} PART.stl -o OUT" + (" --no-step" if command == "convert" else "")
    if block_cadquery:
        return f"python -c <launcher: cadquery hidden, then -m cadflash> {tail}"
    return f"python -m cadflash {tail}"


def time_one(argv: list[str], env: dict, timeout_s: float) -> tuple[float, int | None, str]:
    t = time.perf_counter()
    try:
        p = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=timeout_s,
                           encoding="utf-8", errors="replace")
        rc, err = p.returncode, (p.stderr or "")[-300:]
    except subprocess.TimeoutExpired:
        rc, err = None, f"timeout after {timeout_s:.0f} s"
    return (time.perf_counter() - t) * 1000.0, rc, err


def parts(per_family: int, seed_start: int = 0) -> list[tuple[str, int]]:
    from cadflash.track_a.generator import FAMILIES

    return [(fam, s) for s in range(seed_start, seed_start + per_family) for fam in FAMILIES]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", default=None, help="source tree under test (default: this repository's src)")
    ap.add_argument("--per-family", type=int, default=2, help="seeds per family (6 families; at least 12 parts)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--command", choices=["auto", "convert", "mesh2cad"], default="auto")
    ap.add_argument("--block-cadquery", action="store_true", help="hide CadQuery from the child process")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default=str(ROOT / "cadflash_out" / "bench" / "cold"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    from bench_mesh import git_commit, machine_string
    from cadflash.track_a.meshgen import make_mesh_sample

    src = Path(args.src).resolve() if args.src else ROOT / "src"
    env = child_env(src)
    command = detect_command(src) if args.command == "auto" else args.command
    todo = parts(args.per_family, args.seed_start)
    if len(todo) < 12:
        print(f"note: {len(todo)} parts; decision 0020 asks for at least 12")
    work = Path(args.out)
    shutil.rmtree(work, ignore_errors=True)
    (work / "inputs").mkdir(parents=True)
    names = []
    for fam, seed in todo:
        name = f"{fam}-{seed}-clean"
        make_mesh_sample(seed, fam, "clean").mesh.export(str(work / "inputs" / f"{name}.stl"))
        names.append(name)
    machine = machine_string()
    print(f"cold command | {machine} | code {'repository src' if not args.src else os.path.relpath(src, ROOT)} | "
          f"{shown_command(command, args.block_cadquery)} | {len(names)} parts")

    warm_ms, warm_rc, _ = time_one(build_argv(command, work / "inputs" / f"{names[0]}.stl", work / "warm",
                                              args.block_cadquery), env, args.timeout)
    rows = []
    for name in names:
        out = work / "runs" / name
        ms, rc, err = time_one(build_argv(command, work / "inputs" / f"{name}.stl", out, args.block_cadquery), env,
                               args.timeout)
        row = {"name": name, "wall_ms": round(ms, 1), "returncode": rc, "ok": rc == 0 and (out / "model.stl").exists(),
               "step_written": (out / "model.step").exists()}
        if rc != 0:
            row["error"] = err
        rows.append(row)
        print(f"  {name:<26} {ms:8.0f} ms  rc {rc}{'' if row['ok'] else '  (no model.stl)'}"
              f"{'  STEP' if row['step_written'] else ''}", flush=True)
    ok = [r["wall_ms"] for r in rows if r["ok"]]
    med = float(st.median(ok)) if ok else None
    summ = {"n": len(rows), "ok": len(ok), "median_ms": med, "min_ms": min(ok) if ok else None,
            "max_ms": max(ok) if ok else None, "step_written": sum(1 for r in rows if r["step_written"])}
    print(f"cold {command}: median {('%.0f' % med) if med is not None else 'n/a'} ms over {len(ok)}/{len(rows)} "
          f"parts (min {summ['min_ms']}, max {summ['max_ms']}); STEP written {summ['step_written']}/{len(rows)}; "
          f"warm-up {warm_ms:.0f} ms (rc {warm_rc})")
    if args.json:
        doc = {"benchmark": "cold_command", "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "machine": machine, "git_commit": git_commit(),
               "code": "repository src" if not args.src else os.path.relpath(src, ROOT).replace("\\", "/"),
               "command": shown_command(command, args.block_cadquery), "subcommand": command,
               "block_cadquery": bool(args.block_cadquery), "parts": "a_mesh_v2 clean, "
               f"seeds {args.seed_start}..{args.seed_start + args.per_family - 1} of every family",
               "rows": rows, **summ,
               "note": "wall time of one fresh child process per part (interpreter start included); other jobs "
                       "may have been running on the machine (provisional)"}
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
