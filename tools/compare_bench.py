"""Compare two result files of ``bench_real.py`` or ``bench_mesh.py --benchmark v2`` part by part.

    python tools/compare_bench.py OLD.json NEW.json [--variant clean] [--tol 0.0005] [--md]

Prints the counts of both files and every part whose success, clean flag, operation count or
IoU (beyond ``--tol``) differs. Used by the lead in M4 phase 0 (``docs/results/m4-phase0.md``).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def _rows(path: str, variant: str | None) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for r in d["rows"]:
        if "name" in r:
            key = r["name"]
            iou = r.get("exact_iou")
            ops = r.get("n_ops")
        else:
            if variant and r.get("variant") != variant:
                continue
            key = f"{r['family']}-{r['seed']}-{r['variant']}"
            iou = r.get("volume_iou")
            ops = r.get("program_ops")
        out[key] = {"iou": iou, "success": bool(r.get("success")), "clean": bool(r.get("clean")),
                    "clean_success": bool(r.get("clean_success")), "ops": ops, "status": r.get("status"),
                    "split": r.get("split"), "exact": r.get("exact"), "steps": r.get("steps")}
    return out


def _counts(rows: dict, names) -> dict:
    v = [rows[n] for n in names]
    ious = [r["iou"] for r in v if r["iou"] is not None]
    return {"n": len(v), "success": sum(r["success"] for r in v), "clean_success": sum(r["clean_success"] for r in v),
            "median_iou": round(st.median(ious), 6) if ious else None,
            "ge_095": sum(1 for x in ious if x >= 0.95), "ge_090": sum(1 for x in ious if x >= 0.90),
            "exact": sum(1 for r in v if r["exact"]) if any(r["exact"] is not None for r in v) else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--variant", default=None, help="a_mesh_v2 variant to compare (default: all in both files)")
    ap.add_argument("--tol", type=float, default=0.0005, help="IoU difference that counts as a change")
    ap.add_argument("--md", action="store_true", help="print markdown tables")
    args = ap.parse_args(argv)
    old, new = _rows(args.old, args.variant), _rows(args.new, args.variant)
    names = sorted(set(old) & set(new))
    groups = [("all", names)]
    splits = sorted({old[n]["split"] for n in names if old[n]["split"]})
    for s in splits:
        groups.append((s, [n for n in names if old[n]["split"] == s]))
    sep = " | " if args.md else "  "
    lead = "| " if args.md else ""
    print(f"{lead}group{sep}file{sep}n{sep}success{sep}clean success{sep}median IoU{sep}>= 0.95{sep}>= 0.90{sep}exact"
          + (" |" if args.md else ""))
    if args.md:
        print("|---|---|---|---|---|---|---|---|---|")
    for g, ns in groups:
        for label, rows in (("old", old), ("new", new)):
            c = _counts(rows, ns)
            print(f"{lead}{g}{sep}{label}{sep}{c['n']}{sep}{c['success']}{sep}{c['clean_success']}{sep}{c['median_iou']}"
                  f"{sep}{c['ge_095']}{sep}{c['ge_090']}{sep}{'-' if c['exact'] is None else c['exact']}"
                  + (" |" if args.md else ""))
    print()
    diff = []
    for n in names:
        a, b = old[n], new[n]
        d = None if a["iou"] is None or b["iou"] is None else b["iou"] - a["iou"]
        changed = (a["success"] != b["success"] or a["clean"] != b["clean"] or a["ops"] != b["ops"]
                   or d is None or abs(d) > args.tol)
        if changed:
            diff.append((n, a, b, d))
    print(f"{len(diff)} of {len(names)} parts differ (IoU tolerance {args.tol}); "
          f"{sum(1 for n in names if old[n]['iou'] == new[n]['iou'] and old[n]['ops'] == new[n]['ops'])} have the "
          f"same IoU to six decimals and the same operation count")
    if diff:
        print(f"{lead}part{sep}split{sep}IoU old{sep}IoU new{sep}diff{sep}success{sep}clean{sep}operations"
              + (" |" if args.md else ""))
        if args.md:
            print("|---|---|---|---|---|---|---|---|")
        for n, a, b, d in diff:
            yn = lambda x: "yes" if x else "no"  # noqa: E731
            print(f"{lead}`{n}`{sep}{a['split'] or '-'}{sep}{a['iou']}{sep}{b['iou']}{sep}"
                  f"{'-' if d is None else format(d, '+.4f')}{sep}{yn(a['success'])} -> {yn(b['success'])}{sep}"
                  f"{yn(a['clean'])} -> {yn(b['clean'])}{sep}{a['ops']} -> {b['ops']}" + (" |" if args.md else ""))
    only = sorted(set(old) ^ set(new))
    if only:
        print(f"in one file only: {len(only)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
