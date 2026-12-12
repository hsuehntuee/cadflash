"""Mesh benchmark ``a_mesh_v2`` (decisions 0020 and 0025), run as ``bench_mesh.py --benchmark v2``.

    python bench/bench_mesh.py --benchmark v2 --seeds 8 --json cadflash_out/bench/a_mesh_v2.json
    python bench/bench_mesh.py --benchmark v2 --seeds 8 --src cadflash_out/m1_src/src \\
        --json cadflash_out/bench/a_mesh_v2_m1.json

The same generated parts as ``a_mesh_v1`` (``cadflash.track_a.meshgen`` of the current tree) in
seven variants: ``clean``, ``rotated``, ``noisy`` and the tessellation variants ``coarse``,
``dense``, ``holes``, ``multi``. The inputs are written as STL; the pipeline of the tree under
test (``--src``, default this repository) converts them in a worker subprocess
(``bench/_worker.py``: one untimed warm-up, ``run_mesh2cad`` with its defaults and
``max_steps``, in-process timing); every output is then scored here with the current tree, in
parallel processes (which does not touch the timings).

Per row:

- ``volume_iou``: exact volume IoU of the rebuilt program, mapped back with ``frame.json``,
  against the input (voxel IoU when the input is not a solid, ``iou_method`` says which);
- ``volume_iou_vs_clean``: against the noise-free, hole-free ground truth in the input frame;
  ``ceiling_volume_iou`` (noisy): the ground truth against the input;
- ``primary_iou``: ``volume_iou_vs_clean`` for ``noisy`` and ``holes`` (the designed part; the
  ``holes`` input has no volume), ``volume_iou`` otherwise;
- ``success``: ``primary_iou >= 0.97``; ``exact``: ``primary_iou >= 0.999`` and every
  ground-truth feature matched (``feature_recall`` 1; ``cadflash.track_a.featurematch``);
  ``feature_precision``;
- ``clean`` and ``clean_success`` (``cadflash.track_a.cleanliness`` against the input, or the
  ground truth for ``dense`` (the same solid, far fewer triangles) and ``holes``), ``dirt``;
- ``program_ops``, ``gt_ops``, ``ops_vs_ideal`` = ``program_ops - gt_ops``;
- ``surface_dist_mm`` against the reference of ``primary_iou`` (the ground truth for ``dense``);
  ``chamfer_mm`` stays in the JSON;
- ``wall_ms`` (in-process call), ``time_ms`` (STEP excluded), ``unexplained_frac`` (from
  ``summary.json`` when the run writes it), ``self_iou`` and ``self_report_error``
  (``|self_iou - volume_iou|``; against ``volume_iou_vs_clean`` when the input is not a solid).

Headline per variant: success, clean success, exact, median operations (with the median of
``ops_vs_ideal``), median time.

M4 adds the variant ``revolve`` (``meshgen.REVOLVE_VARIANT``: each part has exactly one revolve
in its ground truth; not in the default variants, so a default run is the seven of M3). Its rows
carry ``revolve_one_op``: the ground truth's revolve was found as one revolve of the output
(``featurematch.revolve_match``: same axis, its cone surface on the found profile within
``max(0.25 mm, 2%)``), and ``revolves`` (revolves in the output); every row carries ``revolves``.
The summary counts ``revolve_one_op`` and ``with_revolve`` (outputs that contain a revolve).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import statistics as st
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
for _p in (str(ROOT / "src"), str(BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BENCHMARK = "a_mesh_v2"
SUCCESS_IOU = 0.97
EXACT_IOU = 0.999
SELF_REPORT_TOL = 0.002
PRIMARY_VS_CLEAN = ("noisy", "holes")
CLEANLINESS_ON_GT = ("dense", "holes")


def tag_of(fam: str, seed: int, variant: str) -> str:
    return f"{fam}-{seed}-{variant}"


def write_input(fam: str, seed: int, variant: str, path: Path) -> int:
    from cadflash.track_a.meshgen import make_mesh_sample

    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):  # the machine is shared: a transient MemoryError is retried
        try:
            smp = make_mesh_sample(seed, fam, variant)
            smp.mesh.export(str(path))
            return int(len(smp.mesh.faces))
        except MemoryError:
            if attempt == 2:
                raise
            import gc

            gc.collect()
            time.sleep(5.0)
    return 0


def _read(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def score_row(fam: str, seed: int, variant: str, run_dir: str, wrow: dict, surface_distance: bool = True) -> dict:
    """Score one run folder (runs in a scoring process with the current tree)."""
    import trimesh

    from bench_mesh import align_residual_deg, read_frame, result_mesh_in_input_frame
    from bench_real import self_reported_iou, time_without_step
    from cadflash.track_a.cleanliness import cleanliness_report
    from cadflash.track_a.featurematch import feature_match
    from cadflash.track_a.meshgen import make_mesh_sample
    from cadflash.track_a.metrics import mesh_chamfer, mesh_surface_distance, mesh_volume_iou

    run_dir = Path(run_dir)
    row = {"family": fam, "seed": int(seed), "variant": variant, "status": wrow.get("status", "crashed"),
           "steps": wrow.get("steps"), "gt_ops": None, "program_ops": 0, "volume_iou": 0.0, "primary_iou": 0.0,
           "success": False, "exact": False, "clean": False, "clean_success": False, "feature_recall": None,
           "feature_precision": None, "ops_vs_ideal": None, "surface_dist_mm": None, "chamfer_mm": None,
           "wall_ms": wrow.get("wall_ms"), "unexplained_frac": None, "self_iou": None, "self_report_error": None}
    for k in ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "export_ms", "total_ms", "cleanup_ms",
              "step_ms", "error"):
        if k in wrow:
            row[k] = wrow[k]
    try:
        t0 = time.perf_counter()
        smp = make_mesh_sample(seed, fam, variant)
        row["gt_ops"] = sum(1 for a in smp.program if a.op != "stop")
        row["input_triangles"] = int(len(smp.mesh.faces))
        summary = _read(run_dir / "summary.json")
        program = _read(run_dir / "program.json")
        if isinstance(program, dict):
            program = program.get("program", [])
        program = program or []
        row["program_ops"] = sum(1 for a in program if a.get("op") != "stop")
        row["revolves"] = sum(1 for a in program if a.get("op") == "revolve")
        row["ops_vs_ideal"] = row["program_ops"] - row["gt_ops"]
        s_iou, _src = self_reported_iou(summary)
        row["self_iou"] = s_iou
        if summary.get("status"):
            row["status"] = summary["status"]
        un = summary.get("unexplained") or {}
        if isinstance(un, dict) and un:
            row["unexplained_frac"] = round(float(un.get("missing_frac", 0) or 0) + float(un.get("extra_frac", 0) or 0), 6)
        tm = summary.get("timings") or {}
        if isinstance(tm.get("step_ms"), (int, float)):
            row["step_ms"] = tm["step_ms"]
        row["step_written"] = (run_dir / "model.step").exists()
        row["script_written"] = (run_dir / "model.py").exists()
        row["time_ms"] = time_without_step(row)
        R, has_frame = read_frame(run_dir)
        row["frame_json"] = has_frame
        if has_frame:
            row["align_residual_deg"] = round(align_residual_deg(R @ smp.rotation), 3)
        # the ground truth in the input frame
        gt = result_mesh_in_input_frame([a.to_dict() for a in smp.program], smp.rotation.T)
        if variant == "noisy":
            row["ceiling_volume_iou"] = round(float(mesh_volume_iou(gt, smp.mesh)[0]), 6)
        if program:
            got = result_mesh_in_input_frame(program, R)
            iou, method = mesh_volume_iou(got, smp.mesh)
            row["volume_iou"] = round(float(iou), 6)
            row["iou_method"] = method
            row["volume_iou_vs_clean"] = round(float(mesh_volume_iou(got, gt)[0]), 6)
            primary = row["volume_iou_vs_clean"] if variant in PRIMARY_VS_CLEAN else row["volume_iou"]
            row["primary_iou"] = primary
            ref = gt if (variant in PRIMARY_VS_CLEAN or variant == "dense") else smp.mesh
            row["chamfer_mm"] = round(mesh_chamfer(got, ref), 5)
            if surface_distance:
                sd = mesh_surface_distance(got, ref)
                row["surface_dist_mm"] = None if sd is None else round(sd, 5)
            if s_iou is not None:
                basis = row["volume_iou"] if method == "exact" else row["volume_iou_vs_clean"]
                row["self_report_error"] = round(abs(float(s_iou) - basis), 6)
            # features, in the result's own frame: ground truth -> input (sample rotation) -> result (frame)
            fm = feature_match(smp.program, program, gt_to_result=R @ smp.rotation)
            row["feature_recall"] = fm["recall"]
            row["feature_precision"] = fm["precision"]
            row["features_gt"] = fm["n_gt"]
            row["features_missed"] = [f["kind"] for f in fm["missed"]]
            if any(a.op == "revolve" for a in smp.program):
                from cadflash.track_a.featurematch import revolve_match

                rm = revolve_match(smp.program, program, gt_to_result=R @ smp.rotation)
                row["revolve_one_op"] = bool(rm["one_op"])
                row["revolve_match"] = rm
            # cleanliness, in the result's frame
            target_in = smp.mesh if variant not in CLEANLINESS_ON_GT else gt
            target = trimesh.Trimesh(vertices=np.asarray(target_in.vertices) @ np.asarray(R).T,
                                     faces=np.asarray(target_in.faces), process=False)
            res_mesh = None
            stl = run_dir / "model.stl"
            if stl.exists():
                res_mesh = trimesh.load(str(stl), force="mesh")
            rep = cleanliness_report(program, target, result_mesh=res_mesh,
                                     input_bodies=2 if variant == "multi" else 1)
            row["cleanliness"] = rep
            row["clean"] = bool(rep["clean"])
            row["dirt"] = int(rep["dirt"])
        ok = row["status"] not in ("failed", "crashed")
        row["success"] = bool(ok and row["primary_iou"] >= SUCCESS_IOU)
        rec = row["feature_recall"]
        row["exact"] = bool(ok and row["primary_iou"] >= EXACT_IOU and (rec is None or rec >= 1.0))
        row["clean_success"] = bool(row["success"] and row["clean"])
        row["score_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    except Exception as e:  # scoring a part never stops the benchmark
        row["score_error"] = f"{type(e).__name__}: {e}"
        row["score_traceback"] = traceback.format_exc(limit=6)
    return row


def _score_star(a):
    row = score_row(*a)
    if "MemoryError" in str(row.get("score_error", "")):  # the machine is shared: try once more
        import gc

        gc.collect()
        time.sleep(2.0)
        row = score_row(*a)
    return row


# ---------------------------------------------------------------- summaries

def _med(xs):
    xs = [x for x in xs if x is not None]
    return float(st.median(xs)) if xs else None


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    rec = [r["feature_recall"] for r in rows if r.get("feature_recall") is not None]
    prec = [r["feature_precision"] for r in rows if r.get("feature_precision") is not None]
    errs = [r["self_report_error"] for r in rows if r.get("self_report_error") is not None]
    times = [r.get("time_ms") for r in rows]
    return {
        "n": n,
        "success": sum(1 for r in rows if r["success"]),
        "exact": sum(1 for r in rows if r["exact"]),
        "clean": sum(1 for r in rows if r["clean"]),
        "clean_success": sum(1 for r in rows if r["clean_success"]),
        "iou_ge_0999": sum(1 for r in rows if (r.get("primary_iou") or 0) >= EXACT_IOU),
        "median_ops": _med([r.get("program_ops") for r in rows]),
        "median_ops_vs_ideal": _med([r.get("ops_vs_ideal") for r in rows]),
        "mean_feature_recall": float(np.mean(rec)) if rec else None,
        "mean_feature_precision": float(np.mean(prec)) if prec else None,
        "median_time_ms": _med(times),
        "p90_time_ms": float(np.percentile([t for t in times if t is not None], 90)) if any(t is not None for t in times) else None,
        "median_wall_ms": _med([r.get("wall_ms") for r in rows]),
        "median_primary_iou": _med([r.get("primary_iou") for r in rows]),
        "min_primary_iou": min([r.get("primary_iou") or 0.0 for r in rows], default=None),
        "median_surface_dist_mm": _med([r.get("surface_dist_mm") for r in rows]),
        "self_report_over_tol": sum(1 for e in errs if e > SELF_REPORT_TOL),
        "self_report_max_error": max(errs) if errs else None,
        "converged_below_success": sum(1 for r in rows if r.get("status") == "converged" and not r["success"]),
        "crashed": sum(1 for r in rows if r.get("status") in ("crashed", "failed") or r.get("score_error")),
        "with_revolve": sum(1 for r in rows if (r.get("revolves") or 0) > 0),
        "revolve_one_op": sum(1 for r in rows if r.get("revolve_one_op")),
    }


def headline(name: str, s: dict) -> str:
    def f(x, spec):
        return "n/a" if x is None else format(x, spec)

    return (f"{name}: success {s['success']}/{s['n']}, clean success {s['clean_success']}/{s['n']}, "
            f"exact {s['exact']}/{s['n']}, median operations {f(s['median_ops'], '.0f')} "
            f"(vs ideal {f(s['median_ops_vs_ideal'], '+.0f')}), median time {f(s['median_time_ms'], '.0f')} ms")


def print_tables(rows, variants, families) -> None:
    def f(x, spec):
        return "-" if x is None else format(x, spec)

    hdr = (f"{'variant':<8} {'family':<19} {'ok':>5} {'clean':>5} {'exact':>5} {'IoU med':>8} {'recall':>6} "
           f"{'ops':>5} {'+ideal':>6} {'ms med':>7} {'rev1op':>6}")
    print(hdr)
    print("-" * len(hdr))
    for v in variants:
        for fam in families:
            rs = [r for r in rows if r["variant"] == v and r["family"] == fam]
            if not rs:
                continue
            s = summarize(rs)
            print(f"{v:<8} {fam:<19} {s['success']:>2}/{s['n']:<2} {s['clean_success']:>2}/{s['n']:<2} "
                  f"{s['exact']:>2}/{s['n']:<2} {f(s['median_primary_iou'], '8.4f')} {f(s['mean_feature_recall'], '6.2f')} "
                  f"{f(s['median_ops'], '5.0f')} {f(s['median_ops_vs_ideal'], '+6.0f')} {f(s['median_time_ms'], '7.0f')} "
                  f"{(str(s['revolve_one_op']) + '/' + str(s['n'])) if v == 'revolve' else '-':>6}")


# ---------------------------------------------------------------- main

def main_v2(argv=None) -> int:
    from bench_mesh import git_commit, machine_string
    from bench_real import run_worker
    from cadflash.track_a import meshgen
    from cadflash.track_a.generator import FAMILIES
    from cadflash.track_a.meshgen import VARIANTS

    choices = list(getattr(meshgen, "VARIANTS_M4", VARIANTS))  # M4: plus "revolve" (not a default)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", default="v2", choices=["v1", "v2"])
    ap.add_argument("--src", default=None, help="source tree under test (default: this repository's src)")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=choices)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=str(ROOT / "cadflash_out" / "bench" / BENCHMARK))
    ap.add_argument("--max-steps", type=int, default=32)
    ap.add_argument("--block-cadquery", action="store_true", help="the worker hides cadquery (no STEP)")
    ap.add_argument("--no-surface-distance", action="store_true")
    ap.add_argument("--score-workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--keep", action="store_true", help="keep inputs and every run folder")
    ap.add_argument("--baseline", choices=["mesh2cad"], default=None,
                    help="add mesh2cad columns on the clean variant (cached per part)")
    ap.add_argument("--baseline-timeout", type=float, default=600.0)
    ap.add_argument("--cold-json", default=None, help="bench_cold.py JSON whose median is copied in")
    args = ap.parse_args(argv)

    out = Path(args.out)
    src = Path(args.src).resolve() if args.src else ROOT / "src"
    tag = "tree" if not args.src else (src.parent.name if src.name == "src" else src.name)
    work = out / tag
    work.mkdir(parents=True, exist_ok=True)
    machine = machine_string()
    print(f"benchmark {BENCHMARK} | {machine} | tag {tag} | variants {' '.join(args.variants)}")

    t_all = time.perf_counter()
    keys = [(fam, seed, v) for v in args.variants for fam in args.families
            for seed in range(args.seed_start, args.seed_start + args.seeds)]
    jobs = []
    for fam, seed, v in keys:
        t = tag_of(fam, seed, v)
        p = work / "inputs" / f"{t}.stl"
        write_input(fam, seed, v, p)
        jobs.append({"name": t, "path": str(p), "out": str(work / "runs" / t)})
    gen_s = time.perf_counter() - t_all
    print(f"wrote {len(jobs)} inputs ({gen_s:.1f} s); converting ...", flush=True)
    t = time.perf_counter()
    header, wrows = run_worker(jobs, src, args.block_cadquery, work / "_work", {"max_steps": args.max_steps})
    convert_s = time.perf_counter() - t
    print(f"converted in {convert_s:.1f} s; scoring with {args.score_workers} processes ...", flush=True)

    t = time.perf_counter()
    tasks = [(fam, seed, v, j["out"], w, not args.no_surface_distance) for (fam, seed, v), j, w in zip(keys, jobs, wrows)]
    if args.score_workers > 1:
        with ProcessPoolExecutor(max_workers=args.score_workers) as ex:
            rows = list(ex.map(_score_star, tasks, chunksize=2))
    else:
        rows = [_score_star(a) for a in tasks]
    score_s = time.perf_counter() - t
    for r in rows:
        if r.get("score_error"):
            print(f"  score error {r['family']}-{r['seed']}-{r['variant']}: {r['score_error']}")

    baseline = None
    if args.baseline == "mesh2cad":
        try:
            from baselines.run_mesh2cad import mesh2cad_available, run_files

            ok, why = mesh2cad_available()
            if not ok:
                print(f"note: baseline mesh2cad not available ({why}); continuing without it")
            else:
                items = [(j["name"], Path(j["path"])) for (fam, seed, v), j in zip(keys, jobs) if v == "clean"]
                brows = run_files(items, ROOT / "cadflash_out" / "bench" / "baselines" / f"mesh2cad_{BENCHMARK}",
                                  timeout_s=args.baseline_timeout)
                baseline = {b["name"]: b for b in brows}
                for r in rows:
                    b = baseline.get(tag_of(r["family"], r["seed"], r["variant"]))
                    if b:
                        r["mesh2cad"] = {k: b.get(k) for k in ("volume_iou", "iou_method", "surface_dist_mm",
                                                               "wall_ms", "step_ok", "script_ok", "script_params",
                                                               "bodies", "sliver_faces", "status", "version")}
        except Exception as e:
            print(f"note: baseline mesh2cad failed ({type(e).__name__}: {e}); continuing without it")

    if not args.keep:
        for r, j in zip(rows, jobs):
            Path(j["path"]).unlink(missing_ok=True)
            d = Path(j["out"])
            if r["success"] and not r.get("score_error"):
                shutil.rmtree(d, ignore_errors=True)
            elif d.exists():
                for f in d.iterdir():
                    if f.is_file() and f.suffix != ".json":
                        f.unlink(missing_ok=True)
        shutil.rmtree(work / "_work", ignore_errors=True)

    print()
    print_tables(rows, args.variants, args.families)
    summary = {v: summarize([r for r in rows if r["variant"] == v]) for v in args.variants}
    overall = summarize(rows)
    print()
    for v in args.variants:
        s = summary[v]
        print(f"  {v}: self-report off by > {SELF_REPORT_TOL} on {s['self_report_over_tol']}/{s['n']}; "
              f"'converged' but not a success: {s['converged_below_success']}; IoU >= 0.999: {s['iou_ge_0999']}/{s['n']}; "
              f"feature recall {s['mean_feature_recall']}; outputs with a revolve: {s['with_revolve']}/{s['n']}")
        if v == "revolve":
            print(f"  {v}: the revolve found as one operation {s['revolve_one_op']}/{s['n']}")
    for v in args.variants:
        print(headline(v, summary[v]))
    print(headline("overall", overall))
    if baseline:
        bi = [b.get("volume_iou") for b in baseline.values() if b.get("volume_iou") is not None]
        print(f"baseline mesh2cad on clean: success {sum(1 for x in bi if x >= SUCCESS_IOU)}/{len(baseline)}, "
              f"script written {sum(1 for b in baseline.values() if b.get('script_ok'))}/{len(baseline)}")
    total_s = time.perf_counter() - t_all
    print(f"(benchmark wall time {total_s:.1f} s: inputs {gen_s:.1f}, convert {convert_s:.1f}, score {score_s:.1f})")

    if args.json:
        cold = None
        if args.cold_json and Path(args.cold_json).is_file():
            c = _read(Path(args.cold_json))
            cold = {k: c.get(k) for k in ("median_ms", "n", "command", "date")}
        doc = {
            "benchmark": BENCHMARK,
            "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "machine": machine,
            "git_commit": git_commit(),
            "tag": tag,
            "code": "repository src" if not args.src else os.path.relpath(src, ROOT).replace("\\", "/"),
            "worker": {k: v for k, v in header.items() if k not in ("code_src", "pid")},
            "args": {k: v for k, v in vars(args).items() if k not in ("out",)},
            "success_iou": SUCCESS_IOU,
            "exact_iou": EXACT_IOU,
            "rows": rows,
            "summary": summary,
            "overall": overall,
            "headline": {v: headline(v, summary[v]) for v in args.variants} | {"overall": headline("overall", overall)},
            "cold": cold,
            "bench_wall_s": round(total_s, 1),
            "convert_s": round(convert_s, 1),
            "time_note": "time_ms: in-process run_mesh2cad call in the worker, STEP excluded; other packages may "
                         "have been running on the machine (provisional)",
        }
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
        print(f"wrote {p}")
    return 0
