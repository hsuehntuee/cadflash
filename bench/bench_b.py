"""Track B benchmark: synthetic sketches of six part families at degradation levels 0..3.

    python bench/bench_b.py --seeds 8 --levels 0 1 2 3 --json cadflash_out/bench/b_synth_m1.json

A thin wrapper around ``cadflash.track_b.cli.bench`` (``python -m cadflash.track_b bench`` runs
the same code). Prints the per-family table and, per level: mean F1 / precision / recall,
closed-loop rate, entities versus ground truth, polyline and Hough baseline F1, median and p90
of the total time per part, the per-phase medians and the median verify time per step.
``--seed0`` moves the seed range (tuning uses seeds >= 100, reports use 0..7; decision 0013).
The JSON holds every row, the per-level summary, the machine string, the date and the commit.
Timings depend on the machine and its load.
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
    a = ap.parse_args(argv)
    t = time.perf_counter()
    r = bench(a.seeds, tuple(a.levels), a.families, a.size, a.out, seed0=a.seed0)
    print(_fmt_bench(r["rows"]))
    _print_summary(r["summary"])
    print(f"\npotrace baseline: {r['meta']['potrace']}")
    print(f"machine: {r['meta']['machine']} | {r['meta']['processor']} | python {r['meta']['python']}")
    print(f"wall time: {time.perf_counter() - t:.1f} s")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
