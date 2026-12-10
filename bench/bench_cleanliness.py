"""Cost of the cleanliness report, and a frozen copy of its counts.

    python bench/bench_cleanliness.py --json cadflash_out/bench/cleanliness_speed.json
    python bench/bench_cleanliness.py --real-dev --json cadflash_out/bench/m3_A_cleanliness_dev.json
    python bench/bench_cleanliness.py --real-dev --cold --json cadflash_out/bench/m3_A_cleanliness_dev_cold.json
    python bench/bench_cleanliness.py --snapshot-write tests/data/cleanliness_snapshot.json \
        --snapshot-real cadflash_out/bench/m3_A_cleanliness_snapshot_real.json
    python bench/bench_cleanliness.py --snapshot-check tests/data/cleanliness_snapshot.json \
        --snapshot-real cadflash_out/bench/m3_A_cleanliness_snapshot_real.json

Default: times ``cleanliness_report`` on the 12-operation program of
``tests/track_a/test_cleanliness.py`` (contract K1: at most 60 ms median) without a target, with
the target mesh, and with the target and the result mesh. One untimed call first, then
``--repeat`` timed calls; the median is reported.

``--real-dev``: one report per ``real_v0`` dev result (``--runs``, default the lead's M2 run of
all files, dev files only; ``bench/cleanliness_cases.py``) as ``bench/bench_real.py`` calls it
(input mesh in the output frame, result mesh). Warm: one untimed call per file, then
``--repeat`` timed calls. ``--cold``: every file in a fresh process that has imported cadflash
but not trimesh or scipy, as inside ``convert``; the first call is timed.

``--snapshot-write``: the counts of the report (``cleanliness_cases.snapshot_counts``) on the 48
generated programs of ``a_mesh_v2`` clean seeds 0 to 7, the out-of-family dev programs of
``--ood-runs``, with the programs that are not regenerated; with ``--snapshot-real``, the real
dev programs of ``--runs`` go to that second file (it is not committed: the meshes are not in the
repository). ``--snapshot-check`` recomputes them and lists differences.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "tests" / "track_a"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_RUNS = ROOT / "cadflash_out" / "bench" / "real_v0" / "lead_m2_all"
DEFAULT_OOD_RUNS = ROOT / "cadflash_out" / "bench" / "a_ood_dev" / "runs"


def twelve_op_program():
    from test_cleanliness import circle, ext, hole, plate4, rect

    prog = plate4() + [hole(0, 0, 2), ext(rect(0, 0, 20, 10), 3, 6, "cut"), ext(circle(30, 0, 5), 6, 10),
                       hole(30, 0, 2), hole(-30, 0, 2), ext(rect(-20, 0, 8, 8), 6, 9), hole(-20, 0, 1.5)]
    assert len(prog) == 12
    return prog


def _machine():
    from bench_mesh import machine_string

    return machine_string()


def _load():
    try:  # Windows: the load is reported with every timing (plan section 6)
        import psutil

        return {"cpu_percent_1s": psutil.cpu_percent(interval=1.0),
                "memory_used_percent": psutil.virtual_memory().percent}
    except Exception:  # pragma: no cover - psutil missing
        return None


def twelve_op(args) -> dict:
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
    return {"benchmark": "cleanliness_speed", "n_ops": 12, "repeat": args.repeat, "results": out, "budget_ms": 60}


def _cold_one(name: str, runs: str) -> dict:
    """In this (fresh) process: load the case without trimesh, then time the first report."""
    import numpy as np

    import bench_real as R_
    from cadflash.track_a import cleanliness as CL
    from cadflash.track_a.mesh_kernel import program_to_manifold
    from cadflash.track_a.stl_io import Mesh, load

    d = Path(runs) / name
    prog = json.loads((d / "program.json").read_text(encoding="utf-8"))
    if isinstance(prog, dict):
        prog = prog.get("program", [])
    fr = json.loads((d / "frame.json").read_text(encoding="utf-8")) if (d / "frame.json").is_file() else {}
    Rm = np.asarray(fr.get("rotation", np.eye(3)), dtype=np.float64).reshape(3, 3)
    mesh = load(R_.real_dir() / f"{name}.stl")
    target = Mesh(np.asarray(mesh.vertices) @ Rm.T, mesh.faces)
    mm = program_to_manifold(prog).to_mesh64()  # as convert reads model.stl back: arrays, no trimesh
    result = Mesh(mm.vert_properties[:, :3], mm.tri_verts)
    before = {m for m in ("trimesh", "scipy") if m in sys.modules}
    t = time.perf_counter()
    rep = CL.cleanliness_report(prog, target, result_mesh=result)
    ms = (time.perf_counter() - t) * 1000.0
    after = {m for m in ("trimesh", "scipy") if m in sys.modules}
    return {"name": name, "ms": round(ms, 1), "dirt": rep["dirt"], "imported": sorted(after - before)}


def real_dev(args) -> dict:
    from cleanliness_cases import real_cases

    runs = Path(args.runs)
    rows = []
    if args.cold:
        import bench_real as R_

        for name in R_.load_split()["dev"]:
            if not (runs / name / "program.json").is_file():
                continue
            p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cold-one", name, str(runs)],
                               capture_output=True, text=True, cwd=str(ROOT),
                               env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
            try:
                row = json.loads(p.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                row = {"name": name, "error": (p.stderr or "")[-300:]}
            rows.append(row)
            print(f"  {name:<15} cold {row.get('ms')} ms dirt {row.get('dirt')} imported {row.get('imported')}",
                  flush=True)
    else:
        from cadflash.track_a.cleanliness import cleanliness_report

        for c in real_cases(runs):
            cleanliness_report(c.program, c.target, result_mesh=c.result_mesh)
            ts = []
            for _ in range(args.repeat):
                t = time.perf_counter()
                rep = cleanliness_report(c.program, c.target, result_mesh=c.result_mesh)
                ts.append((time.perf_counter() - t) * 1000.0)
            rows.append({"name": c.name, "ms": round(st.median(ts), 1), "max_ms": round(max(ts), 1),
                         "n_ops": rep["n_ops"], "dirt": rep["dirt"]})
            print(f"  {c.name:<15} median {st.median(ts):7.1f} ms ops {rep['n_ops']} dirt {rep['dirt']}", flush=True)
    ms = [r["ms"] for r in rows if r.get("ms") is not None]
    summ = {"n": len(rows), "median_ms": round(st.median(ms), 1) if ms else None,
            "worst_ms": round(max(ms), 1) if ms else None,
            "worst": max(rows, key=lambda r: r.get("ms") or 0)["name"] if rows else None}
    print(f"cleanliness report on {summ['n']} dev results ({'cold' if args.cold else 'warm'}): median "
          f"{summ['median_ms']} ms, worst {summ['worst_ms']} ms ({summ['worst']})")
    return {"benchmark": "cleanliness_real_dev", "mode": "cold" if args.cold else "warm", "repeat": args.repeat,
            "runs": os.path.relpath(runs, ROOT).replace("\\", "/"), "rows": rows, "summary": summ}


def snapshot(args) -> dict:
    """``{"generated": [...], "ood": [...], "real": [...]}`` of the current report."""
    from cleanliness_cases import generated_cases, ood_cases, real_cases, snapshot_counts

    from cadflash.track_a.cleanliness import cleanliness_report

    doc = {"note": "counts of cadflash.track_a.cleanliness.cleanliness_report, frozen before it was made "
                   "bounded (M3 package A); bench/bench_cleanliness.py --snapshot-check recomputes them",
           "generated": [], "ood": [], "real": []}
    for c in generated_cases():
        rep = cleanliness_report(c.program, c.target)
        doc["generated"].append({**c.meta, "counts": snapshot_counts(rep)})
    if Path(args.ood_runs).is_dir():
        for c in ood_cases(Path(args.ood_runs)):
            rep = cleanliness_report(c.program, c.target)
            doc["ood"].append({**c.meta, "program": c.program, "counts": snapshot_counts(rep)})
    if args.snapshot_real and Path(args.runs).is_dir():
        for c in real_cases(Path(args.runs)):
            rep = cleanliness_report(c.program, c.target, result_mesh=c.result_mesh)
            doc["real"].append({"name": c.name, "rotation": c.meta["rotation"], "program": c.program,
                                "counts": snapshot_counts(rep)})
    return doc


def check_snapshot(path: Path, real_path: Path | None = None) -> list:
    """Recompute every case of the snapshot (and of ``real_path``); ``[(set, name, keys that
    differ)]``."""
    import numpy as np

    from cleanliness_cases import counts_equal, generated_cases, ood_target, snapshot_counts

    from cadflash.track_a.cleanliness import cleanliness_report

    snap = json.loads(Path(path).read_text(encoding="utf-8"))
    if real_path and Path(real_path).is_file():
        snap["real"] = json.loads(Path(real_path).read_text(encoding="utf-8")).get("real", [])
    bad = []
    gen = {(c.meta["family"], c.meta["seed"]): c for c in generated_cases()}
    for e in snap["generated"]:
        c = gen[(e["family"], e["seed"])]
        d = counts_equal(e["counts"], snapshot_counts(cleanliness_report(c.program, c.target)))
        if d:
            bad.append(("generated", c.name, d))
    for e in snap["ood"]:
        tgt = ood_target(e["part"], e["variant"], np.asarray(e["rotation"]))
        d = counts_equal(e["counts"], snapshot_counts(cleanliness_report(e["program"], tgt)))
        if d:
            bad.append(("ood", f"{e['part']}-{e['variant']}", d))
    if snap.get("real"):
        import bench_real as R_
        from cleanliness_cases import _rotated

        from cadflash.track_a.mesh_kernel import program_to_trimesh

        for e in snap["real"]:
            p = R_.real_dir() / f"{e['name']}.stl"
            if not p.is_file():
                continue
            tgt = _rotated(R_.load_mesh(p), np.asarray(e["rotation"]))
            rep = cleanliness_report(e["program"], tgt, result_mesh=program_to_trimesh(e["program"]))
            d = counts_equal(e["counts"], snapshot_counts(rep))
            if d:
                bad.append(("real", e["name"], d))
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeat", type=int, default=None, help="timed calls (default 21; 3 with --real-dev)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--real-dev", action="store_true", help="time the report on the real dev results")
    ap.add_argument("--cold", action="store_true", help="with --real-dev: first call in a fresh process")
    ap.add_argument("--runs", default=str(DEFAULT_RUNS), help="bench_real output folder of the dev results")
    ap.add_argument("--ood-runs", default=str(DEFAULT_OOD_RUNS), help="bench_ood run folder (dev set)")
    ap.add_argument("--snapshot-write", default=None)
    ap.add_argument("--snapshot-check", default=None)
    ap.add_argument("--snapshot-real", default=None, help="second snapshot file for the real dev programs")
    ap.add_argument("--cold-one", nargs=2, metavar=("NAME", "RUNS"), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.cold_one:
        print(json.dumps(_cold_one(*args.cold_one)))
        return 0
    if args.repeat is None:
        args.repeat = 3 if args.real_dev else 21
    if args.snapshot_check:
        bad = check_snapshot(Path(args.snapshot_check), Path(args.snapshot_real) if args.snapshot_real else None)
        for b in bad:
            print(f"differs: {b}")
        print(f"snapshot {args.snapshot_check}: {len(bad)} cases differ")
        return 1 if bad else 0
    if args.snapshot_write:
        doc = snapshot(args)
        real = doc.pop("real")
        if args.snapshot_real:
            q = Path(args.snapshot_real)
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(json.dumps({"note": doc["note"], "real": real}, separators=(",", ":")), encoding="utf-8")
        p = Path(args.snapshot_write)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
        print(f"wrote {p}: {len(doc['generated'])} generated, {len(doc['ood'])} out-of-family, "
              f"{len(real)} real dev cases ({p.stat().st_size // 1024} KiB)")
        return 0
    load = _load()
    doc = real_dev(args) if args.real_dev else twelve_op(args)
    doc.update({"date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "machine": _machine(),
                "load_before": load, "load_after": _load(),
                "note": "other jobs may have been running on the machine (load_before / load_after)"})
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
