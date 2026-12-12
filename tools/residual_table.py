"""Residual volume by kind (contract K15, with ``offset_skin``) of the programs of a ``real_v0`` run.

    python tools/residual_table.py [RUN_FOLDER] [--files NAME ...] [--json OUT.json] [--md]

``RUN_FOLDER`` (default ``cadflash_out/bench/real_v0/m4base_dev1``) holds one folder per file with
``program.json`` and ``frame.json``, as ``bench/bench_real.py`` writes them. Each program is
classified against its input mesh (``bench_real.real_dir()``, rotated into the output frame as the
benchmark does) with ``residual_kinds.classify_residual``. Only the dev files of
``bench/real_split.json`` are read: a name that is not a dev file is refused (exit 2), and so is a
run folder that holds no dev file.

Per file: the residual volume (the sum of the classified regions, mm^3), the residual volume of
the two booleans ``|T - S| + |S - T|`` as a check, the volume per kind, the target's volume, the
exact IoU from the regions and the IoU each kind alone would give if it were explained. The sum
over the files and each kind's share of it close the table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_RUN = ROOT / "cadflash_out" / "bench" / "real_v0" / "m4base_dev1"


def dev_names() -> list[str]:
    from bench_real import load_split

    return list(load_split()["dev"])


def file_row(name: str, run_dir: Path, mesh_dir: Path) -> dict:
    """The residual row of one file (``error`` set when it cannot be read)."""
    import numpy as np

    from bench_real import load_mesh, read_json, rotate_mesh

    from cadflash.core.dsl import Action
    from cadflash.track_a.residual_kinds import KINDS, classify_residual

    row: dict = {"name": name}
    prog = read_json(run_dir / "program.json")
    if isinstance(prog, dict):
        prog = prog.get("program", [])
    if not prog:
        row["error"] = "no program.json"
        return row
    frame = read_json(run_dir / "frame.json")
    R = np.asarray(frame.get("rotation", np.eye(3)), dtype=np.float64).reshape(3, 3)
    target = rotate_mesh(load_mesh(mesh_dir / f"{name}.stl"), R)
    program = [a if isinstance(a, Action) else Action.from_dict(a) for a in prog]
    program = [a for a in program if a.op != "stop"]
    t = time.perf_counter()
    regions = classify_residual(program, target, max_regions=1_000_000)
    row["classify_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
    vols = {k: 0.0 for k in KINDS}
    miss = {k: 0.0 for k in KINDS}
    extra = {k: 0.0 for k in KINDS}
    for r in regions:
        v = float(r["volume_mm3"])
        vols[r["kind"]] += v
        (miss if r["sign"] == "missing" else extra)[r["kind"]] += v
    row["regions"] = len(regions)
    row["kind_volume_mm3"] = {k: round(v, 6) for k, v in vols.items()}
    row["residual_volume_mm3"] = round(sum(vols.values()), 6)
    try:
        from cadflash.track_a.mesh_kernel import mesh_to_manifold, program_to_manifold

        T = mesh_to_manifold(target)
        S = program_to_manifold(program)
        vt = float(T.volume())
        row["target_volume_mm3"] = round(vt, 6)
        row["boolean_residual_mm3"] = round(float((T - S).volume()) + float((S - T).volume()), 6)
        inter = vt - sum(miss.values())
        union = vt + sum(extra.values())
        row["exact_iou"] = round(inter / union, 6) if union > 0 else None
        row["iou_without_kind"] = {k: round((inter + miss[k]) / (union - extra[k]), 6)
                                   for k in KINDS if vols[k] > 0 and union - extra[k] > 0}
    except Exception as e:  # the check is a report
        row["boolean_error"] = f"{type(e).__name__}: {e}"
    row["largest_kind"] = max(vols, key=lambda k: vols[k]) if any(vols.values()) else None
    return row


def summarize(rows: list[dict]) -> dict:
    from cadflash.track_a.residual_kinds import KINDS

    have = [r for r in rows if "kind_volume_mm3" in r]
    tot = {k: round(sum(r["kind_volume_mm3"].get(k, 0.0) for r in have), 6) for k in KINDS}
    total = sum(tot.values())
    failing = [r for r in have if (r.get("exact_iou") or 0.0) < 0.97]
    return {"files": len(have), "kind_volume_mm3": tot, "residual_volume_mm3": round(total, 6),
            "kind_share": {k: (round(v / total, 4) if total > 0 else 0.0) for k, v in tot.items()},
            "largest_files": {k: sum(1 for r in have if r.get("largest_kind") == k) for k in KINDS},
            "failing_files": len(failing),
            "lifts_failing": {k: sum(1 for r in failing if (r.get("iou_without_kind") or {}).get(k, 0.0) >= 0.97)
                              for k in KINDS},
            "max_sum_error_mm3": max((abs(r["residual_volume_mm3"] - r["boolean_residual_mm3"]) for r in have
                                      if "boolean_residual_mm3" in r), default=None)}


def print_table(rows: list[dict], summ: dict, md: bool = False) -> None:
    from cadflash.track_a.residual_kinds import KINDS

    cols = ["file", "iou"] + list(KINDS) + ["residual"]
    if md:
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
    else:
        print("  ".join(f"{c[:10]:>10}" for c in cols))

    def line(cells):
        if md:
            print("| " + " | ".join(cells) + " |")
        else:
            print("  ".join(f"{c:>10}" for c in cells))

    for r in rows:
        if "kind_volume_mm3" not in r:
            line([r["name"], "-"] + ["-"] * len(KINDS) + [r.get("error", "-")])
            continue
        kv = r["kind_volume_mm3"]
        iou = r.get("exact_iou")
        line([r["name"], "-" if iou is None else f"{iou:.4f}"]
             + [f"{kv[k]:.1f}" if kv[k] else "-" for k in KINDS] + [f"{r['residual_volume_mm3']:.1f}"])
    tv = summ["kind_volume_mm3"]
    line(["sum", ""] + [f"{tv[k]:.1f}" for k in KINDS] + [f"{summ['residual_volume_mm3']:.1f}"])
    line(["share", ""] + [f"{100 * summ['kind_share'][k]:.1f}%" for k in KINDS] + [""])
    line(["lifts", str(summ["failing_files"])] + [str(summ["lifts_failing"][k]) for k in KINDS] + [""])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", nargs="?", default=str(DEFAULT_RUN), help="folder of a real_v0 run (one folder per file)")
    ap.add_argument("--files", nargs="+", default=None, help="dev file names (default: every dev file in the folder)")
    ap.add_argument("--json", default=None, help="write the table here")
    ap.add_argument("--md", action="store_true", help="print a markdown table")
    args = ap.parse_args(argv)

    dev = dev_names()
    run = Path(args.run)
    if args.files:
        bad = [n for n in args.files if n not in dev]
        if bad:
            print(f"error: not dev files of bench/real_split.json: {bad} (only the lead reads the test files)",
                  file=sys.stderr)
            return 2
        names = list(args.files)
    else:
        if not run.is_dir():
            print(f"error: no run folder {run}", file=sys.stderr)
            return 2
        names = [n for n in dev if (run / n).is_dir()]
        if not names:
            print(f"error: {run} holds no dev file", file=sys.stderr)
            return 2
    from bench_real import real_dir

    mesh_dir = real_dir()
    if not mesh_dir.is_dir():
        print("error: real meshes not found (set CADFLASH_REAL_STL or put them in ../cadflash-data/real_stl)",
              file=sys.stderr)
        return 2
    rows = []
    for n in names:
        try:
            r = file_row(n, run / n, mesh_dir)
        except Exception as e:  # one unreadable file does not stop the table
            r = {"name": n, "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
        print(f"  {n:<15} residual {r.get('residual_volume_mm3', '-')} mm3, largest {r.get('largest_kind')}"
              f"{'  ' + r['error'] if 'error' in r else ''}", flush=True)
    summ = summarize(rows)
    print_table(rows, summ, md=args.md)
    if args.json:
        try:
            src = run.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            src = run.name
        out = {"run": src, "rows": rows, "summary": summ}
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
