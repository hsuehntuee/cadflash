"""Out-of-family parts ``a_ood_v1``: hand-built parts the generator never produces (decision 0020).

    python bench/bench_ood.py --json cadflash_out/bench/a_ood_dev.json
    python bench/bench_ood.py --set test --i-am-the-lead --json cadflash_out/bench/a_ood_test.json

``a_mesh`` draws its parts from the six generator families the search was developed on, so it
cannot say what happens on a part of another shape. These parts are built directly with
manifold3d (not through the cadflash DSL, ``bench/ood_build.py``) and run through
``run_mesh2cad`` exactly like ``bench_mesh.py``: clean and under one fixed random rotation.

- ``--set dev`` (default, ``bench/ood_parts_dev.py``): the 14 parts of the M1 probe ``a_ood_v0``
  (unchanged meshes) and 8 more; packages may tune on them;
- ``--set test`` (``bench/ood_parts_test.py``, 22 parts): held out; only the lead runs it, and
  the command refuses without ``--i-am-the-lead``.

- group ``in_dsl``: shapes the DSL can express (prisms on the three principal planes with rect,
  circle or polygon profiles of at most 16 points), but not from a generator family;
- group ``out_dsl``: shapes the DSL cannot express exactly (chamfers, countersinks, cones,
  3D fillets, spheres, angled holes, revolves, profiles with more than 16 corners). Here the best
  possible answer is an approximation, and the row says what a good approximation scores.

Every part has a hand-written feature list (``FEATURES`` in its set file). Scoring is the same as
``a_mesh_v1``: exact volume IoU of the rebuilt program against the input mesh in the input frame,
success at >= 0.97, end-to-end wall time, plus the cleanliness report (decision 0025) and the
operation count against ``ideal_ops``. These are parts we drew, not parts from the world.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import statistics as st
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

from ood_build import SEG, _m, box, cyl_x, cyl_y, cyl_z, prism_y, prism_z  # noqa: E402,F401
from ood_parts_dev import FEATURES, PARTS  # noqa: E402

SUCCESS_IOU = 0.97
LEAD_FLAG = "--i-am-the-lead"


def load_set(name: str):
    """``(PARTS, FEATURES)`` of the ``dev`` or ``test`` set."""
    if name == "dev":
        return PARTS, FEATURES
    if name == "test":
        import ood_parts_test

        return ood_parts_test.PARTS, ood_parts_test.FEATURES
    raise ValueError(f"unknown set {name!r}")


def fixed_rotation(i: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + i)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------- run and score

def run_part(i: int, name: str, group: str, build, ideal_ops, variant: str, out: Path, max_steps: int) -> dict:
    import trimesh

    from bench_mesh import read_frame, result_mesh_in_input_frame
    from cadflash.track_a.cli import run_mesh2cad
    from cadflash.track_a.mesh_kernel import manifold_to_trimesh
    from cadflash.track_a.metrics import mesh_surface_distance, mesh_volume_iou

    tag = f"{name}-{variant}"
    row = {"part": name, "group": group, "variant": variant, "ideal_ops": ideal_ops, "status": "crashed",
           "steps": None, "volume_iou": 0.0, "success": False, "wall_ms": None}
    try:
        mesh = manifold_to_trimesh(build())
        if variant == "rotated":
            R0 = fixed_rotation(i)
            mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices) @ R0.T, faces=mesh.faces, process=False)
        row["input_triangles"] = int(len(mesh.faces))
        row["watertight"] = bool(mesh.is_watertight)
        in_path = out / "inputs" / f"{tag}.stl"
        in_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(in_path))
        run_dir = out / "runs" / tag
        if run_dir.exists():
            shutil.rmtree(run_dir)
        t = time.perf_counter()
        res = run_mesh2cad(str(in_path), str(run_dir), max_steps=max_steps)
        row["wall_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
        row["status"] = res.get("status", "unknown")
        row["steps"] = res.get("steps")
        row["voxel_iou"] = (res.get("metrics") or {}).get("iou")
        program = res.get("program") or []
        row["program_ops"] = len(program)
        if program:
            R, _ = read_frame(run_dir)
            got = result_mesh_in_input_frame(program, R)
            iou, method = mesh_volume_iou(got, mesh)
            row["volume_iou"] = round(float(iou), 6)
            row["iou_method"] = method
            sd = mesh_surface_distance(got, mesh)
            row["surface_dist_mm"] = None if sd is None else round(sd, 5)
            try:
                from cadflash.track_a.cleanliness import cleanliness_report

                target = trimesh.Trimesh(vertices=np.asarray(mesh.vertices) @ np.asarray(R).T, faces=mesh.faces,
                                         process=False)
                rep = cleanliness_report(program, target)
                row["clean"] = bool(rep["clean"])
                row["dirt"] = int(rep["dirt"])
            except Exception as e:  # cleanliness never stops the probe
                row["clean_error"] = f"{type(e).__name__}: {e}"
        row["success"] = bool(row["status"] != "failed" and row["volume_iou"] >= SUCCESS_IOU)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc(limit=5)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", default="dev", choices=["dev", "test"])
    ap.add_argument(LEAD_FLAG, dest="lead", action="store_true", help="required for --set test")
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", nargs="+", default=["clean", "rotated"], choices=["clean", "rotated"])
    ap.add_argument("--max-steps", type=int, default=32)
    args = ap.parse_args(argv)
    if args.set == "test" and not args.lead:
        print(f"error: --set test is held out; only the lead runs it (decision 0020). Pass {LEAD_FLAG} if you "
              f"are the lead.", file=sys.stderr)
        return 2
    parts, _features = load_set(args.set)
    out = Path(args.out or ROOT / "cadflash_out" / "bench" / f"a_ood_{args.set}")

    from bench_mesh import machine_string
    from cadflash.track_a.cli import run_mesh2cad  # noqa: F401  (import cost outside the timers)

    # untimed warm-up, as in bench_mesh
    run_part(0, "warmup", "in_dsl", lambda: box(0, 0, 0, 20, 10, 5), 1, "clean", out, 8)

    rows = []
    for v in args.variants:
        for i, (name, group, build, ideal) in enumerate(parts):
            r = run_part(i, name, group, build, ideal, v, out, args.max_steps)
            r["set"] = args.set
            r["ops_vs_ideal"] = None if (ideal is None or r.get("program_ops") is None) else r["program_ops"] - ideal
            r["clean_success"] = bool(r["success"] and r.get("clean"))
            rows.append(r)
            print(f"  {name:<22} {group:<8} {v:<8} {r['status']:<10} IoU {r['volume_iou']:.4f} "
                  f"steps {r['steps']} (ideal {ideal}) clean {r.get('clean')} wall {r['wall_ms']} ms"
                  + (f"  ERROR {r['error']}" if r.get("error") else ""), flush=True)

    def summ(rs):
        walls = [r["wall_ms"] for r in rs if r["wall_ms"] is not None]
        ops = [r.get("program_ops") for r in rs if r.get("program_ops") is not None]
        return {"n": len(rs), "success": sum(r["success"] for r in rs),
                "clean_success": sum(r["clean_success"] for r in rs),
                "iou_ge_0999": sum(1 for r in rs if r["volume_iou"] >= 0.999),
                "mean_volume_iou": float(np.mean([r["volume_iou"] for r in rs])) if rs else None,
                "min_volume_iou": float(np.min([r["volume_iou"] for r in rs])) if rs else None,
                "median_ops": float(st.median(ops)) if ops else None,
                "median_wall_ms": st.median(walls) if walls else None,
                "max_wall_ms": max(walls) if walls else None}

    summary = {f"{g}/{v}": summ([r for r in rows if r["group"] == g and r["variant"] == v])
               for g in ("in_dsl", "out_dsl") for v in args.variants}
    summary["overall"] = summ(rows)
    print()
    for k, s in summary.items():
        if not s["n"]:
            continue
        print(f"{k}: success {s['success']}/{s['n']}, clean success {s['clean_success']}/{s['n']}, "
              f"IoU >= 0.999 {s['iou_ge_0999']}/{s['n']}, mean IoU {s['mean_volume_iou']:.4f}, "
              f"min {s['min_volume_iou']:.4f}, median ops {s['median_ops']}, median {s['median_wall_ms']:.0f} ms, "
              f"max {s['max_wall_ms']:.0f} ms")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"benchmark": "a_ood_v1", "set": args.set,
                                 "date": _dt.datetime.now().isoformat(timespec="seconds"),
                                 "machine": machine_string(), "success_iou": SUCCESS_IOU,
                                 "summary": summary, "rows": rows}, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
