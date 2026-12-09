"""Track A benchmarks: the search policy on generated parts, and on exact mesh fixtures.

    python bench/bench_a.py --seeds 8 --json cadflash_out/bench/a_synth_m1.json
    python bench/bench_a.py --mesh-fixtures [--no-hints] [--beam 3 --depth 2]

Synthetic mode prints per-family final IoU (after parameter snapping), steps, and the latency
breakdown, plus executor per-op timings and voxeliser timings. ``--seed0`` moves the seed range
(tuning uses seeds >= 100, reports use seeds 0..7; decision 0013).

Mesh-fixture mode builds the parts of ``tests/track_a/meshparts.py`` with manifold3d, loads each
through ``MeshToCadEnv.from_mesh`` and runs the loop with mesh hints (``extract_hints`` of the
env's mesh), printing voxel IoU, steps, the ideal op count and the loop time per part.

``--json PATH`` writes the rows, the medians, the machine string and the date.
Numbers depend on the machine.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import json
import platform
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def machine() -> str:
    return (f"{platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | "
            f"python {platform.python_version()} | numpy {np.__version__}")


def _git_commit() -> str | None:
    try:
        import subprocess

        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def _policy(args, hints=None):
    from cadflash.track_a.cli import make_policy
    from cadflash.track_a.search_policy import GreedyResidualPolicy

    if args.policy != "search":
        return make_policy(args.policy)
    kw = {"beam": args.beam, "depth": args.depth}
    if hints is not None:
        kw["hints"] = hints
    return GreedyResidualPolicy(**kw)


def _no_hints_policy(args):
    from cadflash.track_a.search_policy import GreedyResidualPolicy

    return GreedyResidualPolicy(beam=args.beam, depth=args.depth, hints=False)


def run_synthetic(args) -> dict:
    import trimesh

    from cadflash.core.events import TraceWriter
    from cadflash.core.loop import run_loop
    from cadflash.track_a.cli import DEFAULT_IOU_DONE
    from cadflash.track_a.env import MeshToCadEnv
    from cadflash.track_a.generator import FAMILIES, generate
    from cadflash.track_a.voxelize import voxelize_mesh

    print(f"machine: {machine()}")
    rows, fam_rows, decide_steps, obs_steps, totals, gen_ms = [], [], [], [], [], []
    op_ms: dict[str, list] = {}
    tmp = Path(tempfile.mkdtemp())
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    for fam in FAMILIES:
        ious, steps, gt = [], [], []
        for seed in seeds:
            t = time.perf_counter()
            smp = generate(seed, fam)
            gen_ms.append((time.perf_counter() - t) * 1000)
            env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch, iou_done=DEFAULT_IOU_DONE)
            tw = TraceWriter(track="a")
            res = run_loop(env, _policy(args), tw, out_dir=tmp / f"{fam}-{seed}")
            ious.append(res["metrics"]["iou"])
            steps.append(res["steps"])
            gt.append(len(smp.program))
            total = res["timing"]["total_ms"]["sum"]
            totals.append(total)
            p_obs, p_dec = [], []
            for e in tw.events:
                if e["type"] == "decision.chosen":
                    decide_steps.append(e["data"]["ms"])
                    p_dec.append(e["data"]["ms"])
                if e["type"] == "observe.scan":
                    obs_steps.append(e["data"]["ms"])
                    p_obs.append(e["data"]["ms"])
            for op, v in env.executor.timings.items():
                op_ms.setdefault(op, []).extend(v)
            rows.append({"family": fam, "seed": seed, "iou": res["metrics"]["iou"], "steps": res["steps"],
                         "gt_ops": len(smp.program), "status": res["status"], "loop_total_ms": total,
                         "observe_ms": p_obs, "decide_ms": p_dec})
        fam_rows.append((fam, float(np.mean(ious)), float(np.min(ious)), float(np.mean(steps)), float(np.mean(gt))))
    print(f"\n{'family':<20} {'mean IoU':>9} {'min IoU':>8} {'steps':>6} {'gt ops':>7}")
    for fam, m, mn, s, g in fam_rows:
        print(f"{fam:<20} {m:9.4f} {mn:8.4f} {s:6.1f} {g:7.1f}")
    all_iou = [r["iou"] for r in rows]
    print(f"{'all':<20} {np.mean(all_iou):9.4f} {min(all_iou):8.4f}")
    print(f"\nper step: observe median {st.median(obs_steps):.1f} ms, decide median {st.median(decide_steps):.1f} ms "
          f"(p90 {np.percentile(decide_steps, 90):.1f})")
    print(f"per part: loop total median {st.median(totals):.1f} ms, max {max(totals):.1f} ms; "
          f"generator median {st.median(gen_ms):.1f} ms")
    print("executor per op (64^3, median ms): " + ", ".join(f"{k} {st.median(v):.3f} (n={len(v)})"
                                                         for k, v in sorted(op_ms.items())))
    vox = {}
    for name, mesh in [("box 12 tris", trimesh.creation.box((10, 20, 30))),
                       ("icosphere 20480 tris", trimesh.creation.icosphere(subdivisions=5)),
                       ("icosphere 81920 tris", trimesh.creation.icosphere(subdivisions=6))]:
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            voxelize_mesh(mesh, res=64)
            ts.append((time.perf_counter() - t) * 1000)
        vox[name] = st.median(ts)
        print(f"voxelise {name}: median {st.median(ts):.1f} ms")
    return {
        "mode": "synthetic", "seeds": seeds, "policy": args.policy, "beam": args.beam, "depth": args.depth,
        "rows": rows,
        "families": [{"family": f, "mean_iou": m, "min_iou": mn, "mean_steps": s, "mean_gt_ops": g}
                     for f, m, mn, s, g in fam_rows],
        "medians": {
            "mean_iou": float(np.mean(all_iou)), "min_iou": float(min(all_iou)),
            "observe_ms_per_step": float(st.median(obs_steps)), "decide_ms_per_step": float(st.median(decide_steps)),
            "decide_ms_p90": float(np.percentile(decide_steps, 90)),
            "loop_total_ms_per_part": float(st.median(totals)), "loop_total_ms_max": float(max(totals)),
            "generator_ms": float(st.median(gen_ms)),
            "executor_op_ms": {k: float(st.median(v)) for k, v in op_ms.items()},
            "voxelise_ms": vox,
        },
    }


def run_mesh_fixtures(args) -> dict:
    sys.path.insert(0, str(ROOT / "tests" / "track_a"))
    import meshparts

    from cadflash.core.events import TraceWriter
    from cadflash.core.loop import run_loop
    from cadflash.track_a.cli import DEFAULT_IOU_DONE
    from cadflash.track_a.env import MeshToCadEnv
    from cadflash.track_a.mesh_hints import extract_hints

    print(f"machine: {machine()}")
    out = ROOT / "cadflash_out" / "bench" / "mesh_fixtures"
    out.mkdir(parents=True, exist_ok=True)
    kw = {"iou_done": DEFAULT_IOU_DONE}
    if "align" in inspect.signature(MeshToCadEnv.from_mesh).parameters:
        kw["align"] = not args.no_align
    hints_label = "no" if args.no_hints else "yes"
    print(f"hints: {hints_label}, beam {args.beam}, depth {args.depth}")
    print(f"\n{'fixture':<18} {'tris':>6} {'IoU':>7} {'steps':>5} {'ideal':>5} {'hints ms':>8} {'loop ms':>8}  status")
    rows = []
    for name, (_, ideal, note) in meshparts.FIXTURES.items():
        path = out / f"{name}.stl"
        meshparts.write_fixture(name, path)
        env = MeshToCadEnv.from_mesh(path, **kw)
        hints, h_ms = None, 0.0
        if not args.no_hints:
            t = time.perf_counter()
            hints = extract_hints(env.mesh)
            h_ms = (time.perf_counter() - t) * 1000
        tw = TraceWriter(track="a")
        t = time.perf_counter()
        res = run_loop(env, _no_hints_policy(args) if args.no_hints else _policy(args, hints), tw, out_dir=None)
        loop_ms = (time.perf_counter() - t) * 1000
        iou = res["metrics"]["iou"]
        print(f"{name:<18} {len(env.mesh.faces):6d} {iou:7.4f} {res['steps']:5d} {ideal:5d} {h_ms:8.1f} {loop_ms:8.1f}"
              f"  {res['status']}")
        rows.append({"fixture": name, "note": note, "triangles": int(len(env.mesh.faces)), "iou": iou,
                     "steps": res["steps"], "ideal_ops": ideal, "hints_ms": h_ms, "loop_ms": loop_ms,
                     "status": res["status"], "program": res["program"]})
    ok = sum(1 for r in rows if r["iou"] >= 0.99 and r["steps"] <= r["ideal_ops"] + 1)
    print(f"\n{ok}/{len(rows)} fixtures reach IoU >= 0.99 with steps <= ideal + 1; "
          f"total steps {sum(r['steps'] for r in rows)} (ideal {sum(r['ideal_ops'] for r in rows)}); "
          f"median loop {st.median(r['loop_ms'] for r in rows):.1f} ms")
    return {"mode": "mesh_fixtures", "hints": not args.no_hints, "beam": args.beam, "depth": args.depth,
            "rows": rows, "medians": {"loop_ms": float(st.median(r["loop_ms"] for r in rows)),
                                      "iou": float(st.median(r["iou"] for r in rows))},
            "summary": {"ok": ok, "n": len(rows), "total_steps": sum(r["steps"] for r in rows),
                        "total_ideal": sum(r["ideal_ops"] for r in rows)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4, help="seeds per family (default 4)")
    ap.add_argument("--seed0", type=int, default=0, help="first seed (tuning: >= 100)")
    ap.add_argument("--policy", default="search")
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--json", default=None, help="write rows, medians, machine and date to this file")
    ap.add_argument("--mesh-fixtures", action="store_true", help="run the exact mesh fixtures instead")
    ap.add_argument("--no-hints", action="store_true", help="mesh fixtures without mesh hints")
    ap.add_argument("--no-align", action="store_true", help="mesh fixtures without pose alignment")
    args = ap.parse_args()
    res = run_mesh_fixtures(args) if args.mesh_fixtures else run_synthetic(args)
    if args.json:
        res.update(machine=machine(), date=_dt.datetime.now().isoformat(timespec="seconds"), commit=_git_commit(),
                   command=" ".join([Path(sys.executable).name] + sys.argv))
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
