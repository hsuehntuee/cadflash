"""Cost of the cleanliness report (contract K1: at most 60 ms median on a 12-operation program).

    python bench/bench_cleanliness.py --json cadflash_out/bench/cleanliness_speed.json

Times ``cleanliness_report`` on the 12-operation program of ``tests/track_a/test_cleanliness.py``
(a plate with four holes plus eight more steps) in three uses: without a target (judged against
its own solid), with the target mesh, and with the target and the result mesh (as the benchmarks
call it). One untimed call first, then ``--repeat`` timed calls; the median is reported.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "tests" / "track_a"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def twelve_op_program():
    from test_cleanliness import circle, ext, hole, plate4, rect

    prog = plate4() + [hole(0, 0, 2), ext(rect(0, 0, 20, 10), 3, 6, "cut"), ext(circle(30, 0, 5), 6, 10),
                       hole(30, 0, 2), hole(-30, 0, 2), ext(rect(-20, 0, 8, 8), 6, 9), hole(-20, 0, 1.5)]
    assert len(prog) == 12
    return prog


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeat", type=int, default=21)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    from bench_mesh import machine_string
    from cadflash.track_a.cleanliness import cleanliness_report
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    prog = twelve_op_program()
    target = program_to_trimesh(prog)
    out = {}
    for label, kw in (("no target", {}), ("target", {"target_mesh": target}),
                      ("target and result mesh", {"target_mesh": target, "result_mesh": target})):
        cleanliness_report(prog, **kw)
        ts = []
        for _ in range(args.repeat):
            t = time.perf_counter()
            r = cleanliness_report(prog, **kw)
            ts.append((time.perf_counter() - t) * 1000.0)
        out[label] = {"median_ms": round(st.median(ts), 2), "min_ms": round(min(ts), 2), "clean": r["clean"]}
        print(f"{label:<24} median {st.median(ts):6.1f} ms  min {min(ts):6.1f} ms  clean {r['clean']}")
    if args.json:
        doc = {"benchmark": "cleanliness_speed", "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "machine": machine_string(), "n_ops": 12, "repeat": args.repeat, "results": out,
               "budget_ms": 60, "note": "other jobs may have been running on the machine (provisional)"}
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
