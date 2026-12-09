"""Track B benchmark: synthetic sketches of six part families at degradation levels 0..3.

    python bench/bench_b.py --seeds 8 --levels 0 1 2 3 --json cadflash_out/bench/b_synth_m1.json

A thin wrapper around ``cadflash.track_b.cli.bench`` (``python -m cadflash.track_b bench`` runs
the same code). Prints the per-family table and, per level: mean F1 / precision / recall,
closed-loop rate, entities versus ground truth, polyline and Hough baseline F1, median and p90
of the total time per part, the per-phase medians and the median verify time per step.
``--seed0`` moves the seed range (tuning uses seeds >= 100, reports use 0..7; decision 0013).
The JSON holds every row, the per-level summary, the machine string, the date and the commit.
Timings depend on the machine and its load.

``--potrace`` adds the external baseline of decision 0030: every sketch image is written as a
PNG and traced by ``bench/baselines/run_potrace.py`` in its own process (the only file that
imports the GPL ``potracer``); its curves are mapped to mm and scored next to ours by entity
count, closed-loop rate and the same symmetric Chamfer distance as ``track_b.metrics.evaluate``
(samples every ``diag / 2000``). Potrace outlines the ink, so every stroke comes back as its two
edges: its Chamfer distance includes about half the stroke width and its entities are Bezier and
corner segments, not lines and arcs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _print_summary(summary: dict) -> None:
    print()
    print("level   F1     P      R    closed  ents/gt     poly_F1 hough_F1 | total ms med   p90 | "
          "rectify pre   scan  decide exec  verify (sums, medians) | verify/step med")
    for lv, s in summary.items():
        ph = s["phase_ms_median"]
        print(f"{lv:>5} {s['f1']:6.3f} {s['precision']:6.3f} {s['recall']:6.3f} {s['closed_loop_rate']:6.3f}"
              f"  {s['entities']:5.1f}/{s['gt_entities']:5.1f} {s['polyline_f1']:8.3f} {s['hough_f1']:8.3f} |"
              f" {s['total_ms_median']:9.1f} {s['total_ms_p90']:6.1f} |"
              f" {ph['rectify_ms']:6.1f} {ph['preprocess_ms']:5.1f} {ph['scan_detect_ms']:6.1f}"
              f" {ph['decide_ms_sum']:6.1f} {ph['exec_ms_sum']:5.1f} {ph['verify_ms_sum']:6.1f}"
              f"                     | {s['verify_ms_per_step_median']:6.2f}")


POTRACE_SCRIPT = ROOT / "bench" / "baselines" / "run_potrace.py"


def potrace_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("potrace") is not None


def potrace_rows(seeds: int, seed0: int, levels, families, size: int, timeout_s: float = 120.0) -> list[dict]:
    """Run the potrace baseline on the bench's images (one process per image) and score it."""
    import subprocess
    import tempfile

    import cv2
    import numpy as np
    from scipy.spatial import cKDTree

    from cadflash.track_b import geom
    from cadflash.track_b.generator import FAMILIES, generate, px_to_mm
    from cadflash.track_b.metrics import part_diagonal

    fams = families or FAMILIES
    rows = []
    with tempfile.TemporaryDirectory(prefix="cadflash_potrace_") as tmp:
        for lv in levels:
            for f in fams:
                for sd in range(seed0, seed0 + seeds):
                    smp = generate(sd, f, lv, size)
                    png, js = Path(tmp) / f"{f}_{lv}_{sd}.png", Path(tmp) / f"{f}_{lv}_{sd}.json"
                    cv2.imwrite(str(png), smp.image)
                    t = time.perf_counter()
                    p = subprocess.run([sys.executable, str(POTRACE_SCRIPT), str(png), str(js)], capture_output=True,
                                       text=True, timeout=timeout_s)
                    wall = (time.perf_counter() - t) * 1000.0
                    row = {"family": f, "level": lv, "seed": sd, "wall_ms": round(wall, 1)}
                    if p.returncode != 0 or not js.exists():
                        row["error"] = (p.stderr or "")[-300:]
                        rows.append(row)
                        continue
                    res = json.loads(js.read_text(encoding="utf-8"))
                    gt = [e for e in smp.entities if e.op in geom.ENTITY_OPS]
                    diag = part_diagonal(gt)
                    step = diag / 2000
                    G = np.concatenate([geom.sample(e, step) for e in gt])
                    P = [px_to_mm(np.asarray(c["points"]), smp.image.shape[0], smp.mm_per_px) for c in res["curves"]
                         if len(c["points"])]
                    if P:
                        P = np.concatenate(P)
                        chamfer = 0.5 * (cKDTree(G).query(P)[0].mean() + cKDTree(P).query(G)[0].mean())
                    else:
                        chamfer = float("nan")
                    row.update({"entities": res["n_segments"], "curves": res["n_curves"], "gt_entities": len(gt),
                                "closed": res["closed_curves"] / res["n_curves"] if res["n_curves"] else 0.0,
                                "chamfer": float(chamfer), "trace_ms": res["ms"], "version": res["version"]})
                    rows.append(row)
    return rows


def _potrace_summary(prow: list[dict], ours: list[dict]) -> dict:
    import numpy as np

    out = {}
    for lv in sorted({r["level"] for r in prow}):
        pr = [r for r in prow if r["level"] == lv and "entities" in r]
        orow = [r for r in ours if r["level"] == lv]
        out[lv] = {"n": len(pr), "errors": sum(1 for r in prow if r["level"] == lv and "error" in r),
                   "potrace_entities": float(np.mean([r["entities"] for r in pr])) if pr else None,
                   "gt_entities": float(np.mean([r["gt_entities"] for r in pr])) if pr else None,
                   "potrace_closed": float(np.mean([r["closed"] for r in pr])) if pr else None,
                   "potrace_chamfer_mm": float(np.nanmean([r["chamfer"] for r in pr])) if pr else None,
                   "potrace_trace_ms_median": float(np.median([r["trace_ms"] for r in pr])) if pr else None,
                   "ours_entities": float(np.mean([r["n"] for r in orow])) if orow else None,
                   "ours_closed": float(np.mean([r["closed"] for r in orow])) if orow else None,
                   "ours_chamfer_mm": float(np.nanmean([r["chamfer"] for r in orow])) if orow else None}
    return out


def main(argv=None) -> int:
    from cadflash.track_b.cli import _fmt_bench, bench

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=None, help="keep the run directories here (default: temporary, deleted)")
    ap.add_argument("--potrace", action="store_true",
                    help="add the potrace baseline (bench/baselines/run_potrace.py, a separate process per image)")
    a = ap.parse_args(argv)
    t = time.perf_counter()
    r = bench(a.seeds, tuple(a.levels), a.families, a.size, a.out, seed0=a.seed0)
    print(_fmt_bench(r["rows"]))
    _print_summary(r["summary"])
    if a.potrace:
        if not potrace_installed():
            print("\nnote: potrace baseline not installed (potracer); continuing without it")
        else:
            prow = potrace_rows(a.seeds, a.seed0, a.levels, a.families, a.size)
            ps = _potrace_summary(prow, r["rows"])
            r["potrace_rows"], r["potrace_summary"] = prow, ps
            ver = next((x.get("version") for x in prow if x.get("version")), "?")
            print(f"\npotrace baseline (potracer {ver}, separate process per image; outlines both stroke edges):")
            print("level  tool     entities/gt   closed  chamfer mm")
            for lv, v in ps.items():
                print(f"{lv:>5}  potrace  {v['potrace_entities']:7.1f}/{v['gt_entities']:5.1f}  "
                      f"{v['potrace_closed']:6.3f}  {v['potrace_chamfer_mm']:8.3f}"
                      + (f"  ({v['errors']} errors)" if v["errors"] else ""))
                print(f"{lv:>5}  ours     {v['ours_entities']:7.1f}/{v['gt_entities']:5.1f}  "
                      f"{v['ours_closed']:6.3f}  {v['ours_chamfer_mm']:8.3f}")
    print(f"\nin-process potrace probe of track_b: {r['meta']['potrace']}")
    print(f"machine: {r['meta']['machine']} | {r['meta']['processor']} | python {r['meta']['python']}")
    print(f"wall time: {time.perf_counter() - t:.1f} s")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
