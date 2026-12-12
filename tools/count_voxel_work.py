"""Counted voxel work per part (M4 speed baseline; plan-m4.md section 3, decision 0055).

    python tools/count_voxel_work.py --json cadflash_out/bench/m4_work_dev.json
    python tools/count_voxel_work.py --files thingi_107068 thingi_59492
    python tools/count_voxel_work.py --generated 100 103 --json cadflash_out/bench/m4_work_gen.json
    python tools/count_voxel_work.py --generated 100 101 --variant noisy --json OUT.json
    python tools/count_voxel_work.py --compare OLD.json NEW.json

Runs ``run_mesh2cad`` in this process on each dev file of ``real_v0`` (or on generated parts
of ``a_mesh_v2``, six families per seed, variant ``clean`` unless ``--variant`` names another) with the counter of
``cadflash.track_a.workcount`` switched on, and writes cells per phase, decisions, exact
judgements, passes and the exact IoU per part. The unit and the phases are defined in
``workcount.py``. Counts do not depend on the machine's load unless the run's own choices do
(until package R of M4 lands, the pass policy and the clean-up read the clock; the JSON records
the passes each run made so that two counts can be compared).

The 17 test files of ``real_v0`` are refused: only dev names are accepted.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PHASES = ("scan", "verify", "refine", "lookahead")
SEARCH = ("scan", "refine", "lookahead")  # the three phases the M4 speed target names


def count_one(run_mesh2cad, workcount, path: str, out: Path, options: dict) -> dict:
    if out.exists():
        shutil.rmtree(out)
    workcount.start()
    try:
        res = run_mesh2cad(path, str(out), **options)
    finally:
        counts = workcount.stop()
    row = {"counts": counts, "status": res.get("status"), "steps": res.get("steps")}
    try:
        s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        s = {}
    row["exact_iou"] = s.get("exact_iou")
    row["res_used"] = s.get("res_used")
    row["passes"] = [{"res": p.get("res"), "ops": p.get("ops"), "kept": p.get("kept")} for p in s.get("passes") or []]
    row["budget_exhausted"] = (s.get("budget") or {}).get("exhausted")
    try:
        row["ops"] = len(json.loads((out / "program.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        row["ops"] = None
    row["exact_calls"] = int(counts.get("exact_judgements", 0))
    row["gain_evaluations"] = int(counts.get("gain_evaluations", 0))
    c = counts
    row["cells_search"] = sum(int(c.get(k, 0)) for k in SEARCH)
    row["cells_all"] = sum(int(c.get(k, 0)) for k in PHASES)
    row["decisions"] = int(c.get("decisions", 0))
    row["cells_search_per_decision"] = round(row["cells_search"] / max(1, row["decisions"]))
    return row


def summarise(rows: dict) -> dict:
    names = sorted(rows)
    out = {"n": len(names)}
    for k in PHASES:
        v = [rows[n]["counts"].get(k, 0) for n in names]
        out[k] = {"sum": int(sum(v)), "median": int(st.median(v)) if v else 0, "max": int(max(v)) if v else 0}
    for k in ("cells_search", "cells_all", "decisions", "cells_search_per_decision"):
        v = [rows[n][k] for n in names]
        out[k] = {"sum": int(sum(v)), "median": int(st.median(v)) if v else 0, "max": int(max(v)) if v else 0}
    return out


def compare(old_path: str, new_path: str) -> int:
    old = json.loads(Path(old_path).read_text(encoding="utf-8"))
    new = json.loads(Path(new_path).read_text(encoding="utf-8"))
    common = sorted(set(old["rows"]) & set(new["rows"]))
    print(f"{len(common)} parts in both files")
    print(f"{'part':<28}{'old cells':>16}{'new cells':>16}{'ratio':>8}  {'exact IoU old -> new':<22} passes")
    ratios = []
    n_same = n_iou = 0
    for n in common:
        a, b = old["rows"][n], new["rows"][n]
        r = b["cells_search"] / max(1, a["cells_search"])
        ratios.append(r)
        same = [(p["res"], p["kept"]) for p in a["passes"]] == [(p["res"], p["kept"]) for p in b["passes"]]
        n_same += same
        ia, ib = a.get("exact_iou"), b.get("exact_iou")
        eq = ia is not None and ib is not None and round(ia, 6) == round(ib, 6)
        n_iou += bool(same and eq)
        ious = f"{ia} -> {ib}{'' if eq else ' (differs)'}"
        print(f"{n:<28}{a['cells_search']:>16,}{b['cells_search']:>16,}{r:>8.3f}  {ious:<22} "
              f"same passes: {'yes' if same else 'no'}")
    so = sum(old["rows"][n]["cells_search"] for n in common)
    sn = sum(new["rows"][n]["cells_search"] for n in common)
    half = sum(1 for r in ratios if r <= 0.5)
    print(f"sum: {so:,} -> {sn:,} (ratio {sn / max(1, so):.3f}); median ratio "
          f"{st.median(ratios) if ratios else float('nan'):.3f}; parts at or under half: {half}/{len(common)}")
    for k, label in (("verify", "verify cells"), ("exact_judgements", "exact judgements"),
                     ("decisions", "decisions")):
        vo = sum(int(old["rows"][n]["counts"].get(k, 0)) for n in common)
        vn = sum(int(new["rows"][n]["counts"].get(k, 0)) for n in common)
        print(f"{label}: {vo:,} -> {vn:,} (ratio {vn / max(1, vo):.3f})")
    print(f"same passes: {n_same}/{len(common)}; same passes and the same exact IoU (six decimals): "
          f"{n_iou}/{len(common)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--files", nargs="+", help="dev file names of real_v0 (default: all 23 dev files)")
    ap.add_argument("--generated", nargs=2, type=int, metavar=("FIRST", "LAST"),
                    help="count clean generated parts of a_mesh_v2 for seeds FIRST..LAST instead (seeds >= 100)")
    ap.add_argument("--variant", default="clean", help="a_mesh_v2 variant of the generated parts (default clean)")
    ap.add_argument("--json", help="write the result here")
    ap.add_argument("--out", default=str(ROOT / "cadflash_out" / "work_count"))
    ap.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"), help="compare two result files and exit")
    ap.add_argument("--keep-traces", action="store_true", help="keep the trace.jsonl of every run (large)")
    args = ap.parse_args(argv)
    if args.compare:
        return compare(*args.compare)

    sys.modules["cadquery"] = None  # as the benchmark worker with --block-cadquery: no STEP
    from cadflash.track_a import workcount
    from cadflash.track_a.cli import run_mesh2cad

    out_root = Path(args.out)
    jobs = []
    if args.generated:
        first, last = args.generated
        if first < 100:
            ap.error("generated seeds below 100 are the report seeds; count on seeds >= 100")
        jobs = _generated_jobs(first, last, args.variant, out_root / "_inputs")
    else:
        import bench_real

        dev = bench_real.load_split()["dev"]
        names = args.files or dev
        bad = [n for n in names if n not in dev]
        if bad:
            ap.error("not dev files of real_v0 (test files are the lead's): " + ", ".join(bad))
        folder = bench_real.real_dir()
        jobs = [(n, str(folder / f"{n}.stl")) for n in names]

    rows = {}
    for name, path in jobs:
        row = count_one(run_mesh2cad, workcount, path, out_root / name, {})
        rows[name] = row
        if not args.keep_traces:  # the traces are large; program.json and summary.json stay
            for tr in (out_root / name).rglob("trace*.jsonl"):
                tr.unlink()
        c = row["counts"]
        print(f"{name:<28} scan {c['scan']:>14,} refine {c['refine']:>14,} lookahead {c['lookahead']:>14,} "
              f"verify {c['verify']:>14,} | decisions {row['decisions']:>3} exact {row['exact_calls']} "
              f"| iou {row['exact_iou']} res {row['res_used']} passes {len(row['passes'])}", flush=True)
    summary = summarise(rows)
    print(f"sum of scan + refine + lookahead: {summary['cells_search']['sum']:,} cells over {summary['n']} parts; "
          f"median per part {summary['cells_search']['median']:,}; "
          f"median per decision {summary['cells_search_per_decision']['median']:,}")
    if args.json:
        doc = {"what": "voxel work per part (cadflash.track_a.workcount)",
               "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "set": f"a_mesh_v2 {args.variant}, generated" if args.generated else "real_v0 dev",
               "phases": list(PHASES), "search_phases": list(SEARCH), "rows": rows, "summary": summary}
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 0


def _generated_jobs(first: int, last: int, variant: str, folder: Path) -> list:
    """Generated parts of ``a_mesh_v2`` (one per family and seed) written under ``folder``."""
    import bench_mesh_v2 as v2
    from cadflash.track_a.generator import FAMILIES

    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in range(first, last + 1):
        for fam in FAMILIES:
            name = v2.tag_of(fam, seed, variant)
            path = folder / f"{name}.stl"
            v2.write_input(fam, seed, variant, path)
            jobs.append((name, str(path)))
    return jobs


if __name__ == "__main__":
    raise SystemExit(main())
