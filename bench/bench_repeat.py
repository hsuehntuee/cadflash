"""Repeat a benchmark and compare its programs byte for byte (contract K21, plan M4 package R).

    python bench/bench_repeat.py real --split dev --runs 2 [--load 4]
    python bench/bench_repeat.py mesh --variants clean noisy dense multi --seeds 2 --seed-start 100 --runs 2 [--load 4]

``real`` runs ``bench/bench_real.py --split dev --block-cadquery`` ``--runs`` times, each into its
own tag (``<prefix>1``, ``<prefix>2``, ... under ``cadflash_out/bench/real_v0/``); ``mesh`` runs
``bench/bench_mesh.py --benchmark v2 --block-cadquery --keep`` ``--runs`` times, each into its own
output folder (``cadflash_out/R/repeat/<prefix><k>/``). The run folders are kept (their traces and
the generated input meshes are deleted afterwards, to keep them small). Then, for every part, the
``program.json`` files of the runs are compared byte for byte and the script prints

    identical: a/b
    differ: <names>
    clock stops: n runs (<run>/<name> ...)

A run whose ``summary.json`` has ``budget.by == "clock"`` was stopped by the clock (the outer limit
of contract K18); only such runs may differ (K21). The exit code is 1 when a part differs between
runs none of which was stopped by the clock (or a benchmark run failed), else 0.

``--load K`` starts K processes that burn a CPU each beside the runs (stopped at the end), to show
that the programs do not depend on the machine's speed.

Only the dev split of ``real_v0`` may be run here: ``--split test`` and ``--split all`` are refused
before anything runs (decision 0029: the held-out files are the lead's).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
REAL_RUNS = ROOT / "cadflash_out" / "bench" / "real_v0"
REPEAT_OUT = ROOT / "cadflash_out" / "R" / "repeat"

_BURN = "import time\nx = 0\nwhile True:\n    x = (x * 1103515245 + 12345) % 2147483648\n"


def start_load(k: int) -> list:
    """K processes that each keep one CPU busy (``--load``)."""
    return [subprocess.Popen([sys.executable, "-c", _BURN], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(max(0, int(k)))]


def stop_load(procs: list) -> None:
    for p in procs:
        try:
            p.kill()
        except OSError:
            pass
    for p in procs:
        try:
            p.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass


def run_dirs(root: Path) -> dict:
    """``{name: folder}`` of the part folders under ``root`` that hold a ``program.json`` or a
    ``summary.json``, sorted by name."""
    out = {}
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and not d.name.startswith(("_", ".")) and (
                    (d / "program.json").exists() or (d / "summary.json").exists()):
                out[d.name] = d
    return out


def budget_by(folder: Path):
    """``budget.by`` of a run folder's ``summary.json`` (``None`` when absent)."""
    try:
        s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    b = s.get("budget") if isinstance(s, dict) else None
    return b.get("by") if isinstance(b, dict) else None


def compare(runs: list[dict]) -> dict:
    """Compare ``program.json`` byte for byte across runs (each ``{name: folder}``). Returns
    ``{"names", "identical", "differ", "clock": [(run, name)], "differ_unexplained"}``: a part
    differs when its file is missing in a run or its bytes differ; it is explained when one of
    its runs was stopped by the clock."""
    names = sorted(set().union(*[set(r) for r in runs])) if runs else []
    identical, differ, unexplained, clock = [], [], [], []
    for n in names:
        blobs, clocked = [], False
        for k, r in enumerate(runs):
            d = r.get(n)
            p = None if d is None else d / "program.json"
            blobs.append(p.read_bytes() if p is not None and p.exists() else None)
            if d is not None and budget_by(d) == "clock":
                clock.append((k + 1, n))
                clocked = True
        if all(b is not None for b in blobs) and len(set(blobs)) == 1:
            identical.append(n)
        else:
            differ.append(n)
            if not clocked:
                unexplained.append(n)
    return {"names": names, "identical": identical, "differ": differ, "clock": clock,
            "differ_unexplained": unexplained}


def shrink(root: Path) -> None:
    """Delete traces and input meshes of kept run folders (the programs and summaries stay)."""
    for p in list(root.rglob("trace.jsonl")):
        p.unlink(missing_ok=True)
    for p in list(root.rglob("inputs/*.stl")):
        p.unlink(missing_ok=True)


def _real_cmd(args, k: int) -> tuple[list, Path]:
    tag = f"{args.prefix}{k}"
    cmd = [sys.executable, str(BENCH / "bench_real.py"), "--split", "dev", "--block-cadquery", "--tag", tag,
           "--json", str(REPEAT_OUT / f"{tag}.json"), "--no-residual-kinds"]
    if not args.full_score:
        cmd.append("--no-surface-distance")
    if args.files:
        cmd += ["--files", *args.files]
    return cmd, REAL_RUNS / tag


def _mesh_cmd(args, k: int) -> tuple[list, Path]:
    tag = f"{args.prefix}{k}"
    out = REPEAT_OUT / tag
    cmd = [sys.executable, str(BENCH / "bench_mesh.py"), "--benchmark", "v2", "--block-cadquery", "--keep",
           "--seeds", str(args.seeds), "--seed-start", str(args.seed_start), "--variants", *args.variants,
           "--out", str(out), "--json", str(REPEAT_OUT / f"{tag}.json"), "--score-workers", "1"]
    if args.families:
        cmd += ["--families", *args.families]
    if not args.full_score:
        cmd.append("--no-surface-distance")
    return cmd, out / "tree" / "runs"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    pr = sub.add_parser("real", help="real_v0 dev files")
    pr.add_argument("--split", default="dev", help="only dev is allowed (test and all are the lead's)")
    pr.add_argument("--files", nargs="+", default=None, help="only these dev names")
    pm = sub.add_parser("mesh", help="a_mesh_v2 generated parts")
    pm.add_argument("--variants", nargs="+", default=["clean"])
    pm.add_argument("--seeds", type=int, default=2)
    pm.add_argument("--seed-start", type=int, default=100)
    pm.add_argument("--families", nargs="+", default=None)
    for p in (pr, pm):
        p.add_argument("--runs", type=int, default=2, help="how many times the benchmark runs (>= 2)")
        p.add_argument("--load", type=int, default=0, metavar="K", help="K CPU-burning processes beside the runs")
        p.add_argument("--prefix", default=None, help="tag or folder prefix of the runs (default R_rep_<kind>)")
        p.add_argument("--full-score", action="store_true", help="also score surface distances (slower)")
        p.add_argument("--no-run", action="store_true", help="compare the existing run folders only")
        p.add_argument("--json", default=None, help="write the comparison here")
    args = ap.parse_args(argv)
    if args.kind == "real" and args.split != "dev":
        print(f"error: --split {args.split} is refused: only the dev split may be repeated here; the held-out "
              f"files are the lead's (decision 0029)", file=sys.stderr)
        return 2
    if args.runs < 2:
        print("error: --runs must be at least 2", file=sys.stderr)
        return 2
    if args.kind == "mesh" and args.seed_start < 100:
        print("note: seeds below 100 are the reporting seeds; tune on seeds >= 100")
    args.prefix = args.prefix or f"R_rep_{args.kind}"
    REPEAT_OUT.mkdir(parents=True, exist_ok=True)
    make = _real_cmd if args.kind == "real" else _mesh_cmd
    folders, failed, runs_info = [], [], []
    load = start_load(args.load) if not args.no_run else []
    try:
        for k in range(1, args.runs + 1):
            cmd, folder = make(args, k)
            folders.append(folder)
            if args.no_run:
                continue
            log = REPEAT_OUT / f"{args.prefix}{k}.log"
            print(f"run {k}/{args.runs} (load {args.load}): {' '.join(Path(c).name if i < 2 else c for i, c in enumerate(cmd))}",
                  flush=True)
            t = time.perf_counter()
            with open(log, "w", encoding="utf-8") as fh:
                rc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT).returncode
            s = time.perf_counter() - t
            head = None
            try:
                js = json.loads((REPEAT_OUT / f"{args.prefix}{k}.json").read_text(encoding="utf-8"))
                head = js.get("headline")
            except (OSError, ValueError):
                pass
            if isinstance(head, dict):
                head = head.get("overall")
            print(f"  exit {rc}, {s:.0f} s; {head or 'no headline'}", flush=True)
            runs_info.append({"run": k, "exit": rc, "seconds": round(s, 1), "headline": head})
            if rc != 0:
                failed.append(k)
    finally:
        stop_load(load)
    runs = [run_dirs(f) for f in folders]
    res = compare(runs)
    for f in folders:
        shrink(f.parent if args.kind == "mesh" else f)
    n = len(res["names"])
    print(f"identical: {len(res['identical'])}/{n}")
    print("differ: " + (", ".join(res["differ"]) if res["differ"] else "none"))
    clock_runs = sorted({(k, nm) for k, nm in res["clock"]})
    print(f"clock stops: {len(clock_runs)} runs" + (" (" + ", ".join(f"run {k}/{nm}" for k, nm in clock_runs) + ")"
                                                     if clock_runs else ""))
    if res["differ_unexplained"]:
        print("differ without a clock stop: " + ", ".join(res["differ_unexplained"]))
    if failed:
        print(f"benchmark runs that failed: {failed}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"kind": args.kind, "runs": args.runs, "load": args.load,
                                               "folders": [str(f.relative_to(ROOT)) if f.is_relative_to(ROOT)
                                                           else f.name for f in folders],
                                               "run_info": runs_info, **res,
                                               "clock": [list(c) for c in clock_runs]}, indent=1), encoding="utf-8")
    if n == 0:
        print("error: no run folders to compare", file=sys.stderr)
        return 1
    return 1 if (res["differ_unexplained"] or failed) else 0


if __name__ == "__main__":
    sys.exit(main())
