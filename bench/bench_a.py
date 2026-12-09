"""Track A synthetic benchmark (M0): search policy on generated parts.

    python bench/bench_a.py --seeds 4

Prints per-family final IoU (after parameter snapping), steps, and the latency breakdown,
plus executor per-op timings and voxeliser timings. Numbers depend on the machine.
"""
from __future__ import annotations

import argparse
import platform
import statistics as st
import tempfile
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--policy", default="search")
    args = ap.parse_args()

    import trimesh

    from cadflash.core.events import TraceWriter
    from cadflash.core.loop import run_loop
    from cadflash.track_a.cli import DEFAULT_IOU_DONE, make_policy
    from cadflash.track_a.env import MeshToCadEnv
    from cadflash.track_a.generator import FAMILIES, generate
    from cadflash.track_a.voxelize import voxelize_mesh

    print(f"machine: {platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | "
          f"python {platform.python_version()}")
    rows, decide_steps, obs_steps, totals, gen_ms = [], [], [], [], []
    op_ms: dict[str, list] = {}
    tmp = Path(tempfile.mkdtemp())
    for fam in FAMILIES:
        ious, steps, gt = [], [], []
        for seed in range(args.seeds):
            t = time.perf_counter()
            smp = generate(seed, fam)
            gen_ms.append((time.perf_counter() - t) * 1000)
            env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch, iou_done=DEFAULT_IOU_DONE)
            tw = TraceWriter(track="a")
            res = run_loop(env, make_policy(args.policy), tw, out_dir=tmp / f"{fam}-{seed}")
            ious.append(res["metrics"]["iou"])
            steps.append(res["steps"])
            gt.append(len(smp.program))
            totals.append(res["timing"]["total_ms"]["sum"])
            for e in tw.events:
                if e["type"] == "decision.chosen":
                    decide_steps.append(e["data"]["ms"])
                if e["type"] == "observe.scan":
                    obs_steps.append(e["data"]["ms"])
            for op, v in env.executor.timings.items():
                op_ms.setdefault(op, []).extend(v)
        rows.append((fam, np.mean(ious), np.min(ious), np.mean(steps), np.mean(gt)))
    print(f"\n{'family':<20} {'mean IoU':>9} {'min IoU':>8} {'steps':>6} {'gt ops':>7}")
    for fam, m, mn, s, g in rows:
        print(f"{fam:<20} {m:9.4f} {mn:8.4f} {s:6.1f} {g:7.1f}")
    allm = [r[1] for r in rows]
    print(f"{'all':<20} {np.mean(allm):9.4f} {min(r[2] for r in rows):8.4f}")
    print(f"\nper step: observe median {st.median(obs_steps):.1f} ms, decide median {st.median(decide_steps):.1f} ms "
          f"(p90 {np.percentile(decide_steps, 90):.1f})")
    print(f"per part: loop total median {st.median(totals):.1f} ms, max {max(totals):.1f} ms; "
          f"generator median {st.median(gen_ms):.1f} ms")
    print("executor per op (64^3, median ms): " + ", ".join(f"{k} {st.median(v):.3f} (n={len(v)})"
                                                         for k, v in sorted(op_ms.items())))
    for name, mesh in [("box 12 tris", trimesh.creation.box((10, 20, 30))),
                       ("icosphere 20480 tris", trimesh.creation.icosphere(subdivisions=5)),
                       ("icosphere 81920 tris", trimesh.creation.icosphere(subdivisions=6))]:
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            voxelize_mesh(mesh, res=64)
            ts.append((time.perf_counter() - t) * 1000)
        print(f"voxelise {name}: median {st.median(ts):.1f} ms")


if __name__ == "__main__":
    main()
