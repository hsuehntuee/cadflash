"""Mesh benchmark ``a_mesh_v1`` (decisions 0004 and 0013): exact meshes in, editable programs out.

    python bench/bench_mesh.py --seeds 8 --variants clean rotated noisy --json cadflash_out/bench/a_mesh.json

For every (family, seed, variant) the exact kernel mesh of the generator's ground-truth program
(``cadflash.track_a.meshgen.make_mesh_sample``) is written as an STL and handed to
``cadflash.track_a.cli.run_mesh2cad`` inside a timer (end-to-end wall time: load, align,
voxelise, loop, export). The returned program is rebuilt with the exact kernel, mapped back into
the input frame with ``frame.json`` (``p_aligned = rotation @ p_input``; a missing file means
identity), and scored against the input mesh:

- ``volume_iou``: exact volume IoU (manifold3d booleans; ``iou_method`` says ``voxel`` when the
  input is not a valid manifold and the 128^3 voxel IoU was used instead),
- ``chamfer_mm``: symmetric mean nearest-neighbour distance of 4096 seeded surface samples
  (sample-to-sample: two different triangulations of one surface score about the sample
  spacing, roughly 1 mm on these parts, not 0),
- ``surface_dist_mm``: symmetric mean distance of the same samples to the other mesh's exact
  surface (no sampling floor; needs rtree, skipped with ``--no-surface-distance``),
- ``steps`` versus ``gt_ops`` (ground-truth program length),
- ``volume_iou_vs_clean``: exact volume IoU against the noise-free ground truth in the input
  frame, and for ``noisy`` the ``ceiling_volume_iou`` (ground truth versus the noisy input: the
  best ``volume_iou`` any answer without the noise can reach),
- ``success``: ``volume_iou >= 0.97``. A crash or a failed run is not a success; the run goes on.

Set ``CADFLASH_SRC`` (or pass ``--src DIR``) to run the benchmark against another source tree (for
example an exported older commit) while keeping this script and its output paths.

``--benchmark v2`` runs ``a_mesh_v2`` instead (decisions 0020 and 0025; ``bench/bench_mesh_v2.py``):
the pipeline in a worker subprocess, scoring with the current tree, tessellation variants,
feature recall, cleanliness and the ``exact`` tier. ``a_mesh_v1`` stays exactly as it was.

The headline (decision 0004) is ``success rate X/Y (Z%), median end-to-end T ms`` per variant
and overall. One untimed warm-up part runs first so that module imports are not charged to the
first sample.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import shutil
import statistics as st
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# The code under test: this repository's src/, or another tree (e.g. an exported older commit)
# named by the environment variable CADFLASH_SRC.
CODE_SRC = Path(os.environ.get("CADFLASH_SRC") or ROOT / "src").resolve()
if str(CODE_SRC) not in sys.path:
    sys.path.insert(0, str(CODE_SRC))

BENCHMARK = "a_mesh_v1"
SUCCESS_IOU = 0.97
ROW_KEYS = ("family", "seed", "variant", "status", "steps", "gt_ops", "volume_iou", "chamfer_mm", "success",
            "wall_ms")


# ---------------------------------------------------------------- provenance

def machine_string() -> str:
    cpu = platform.processor() or platform.machine()
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return f"{cpu} | {platform.system()} {platform.release()} | python {platform.python_version()} | numpy {np.__version__}"


def git_commit(root: Path = ROOT) -> str | None:
    """Commit of HEAD read from .git without running git (no index refresh, nothing written)."""
    git = root / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return head or None
    ref = head.split(":", 1)[1].strip()
    p = git / ref
    if p.exists():
        return p.read_text().strip() or None
    packed = git / "packed-refs"
    if packed.exists():
        for line in packed.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    return None


# ---------------------------------------------------------------- one sample

def read_frame(run_dir: Path) -> tuple[np.ndarray, bool]:
    """Rotation of ``frame.json`` (``p_aligned = R @ p_input``) and whether the file existed."""
    f = Path(run_dir) / "frame.json"
    if not f.exists():
        return np.eye(3), False
    d = json.loads(f.read_text(encoding="utf-8"))
    R = np.asarray(d.get("rotation", np.eye(3)), dtype=np.float64).reshape(3, 3)
    return R, True


def _axis_rotations() -> list[np.ndarray]:
    import itertools

    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            P = np.zeros((3, 3))
            P[range(3), perm] = signs
            if np.linalg.det(P) > 0:
                out.append(P)
    return out


def align_residual_deg(M) -> float:
    """Angle (degrees) from ``M`` (clean -> aligned) to the nearest of the 24 axis relabelings:
    0 when the alignment recovered the part's axes."""
    best = 180.0
    for P in _axis_rotations():
        c = (np.trace(P.T @ M) - 1.0) / 2.0
        best = min(best, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))
    return best


def result_mesh_in_input_frame(program_dicts, R):
    """Exact mesh of a returned program, mapped from the aligned frame back to the input frame."""
    import trimesh

    from cadflash.core.dsl import Action
    from cadflash.track_a.mesh_kernel import manifold_to_trimesh, program_to_manifold

    prog = [Action.from_dict(a) for a in program_dicts]
    mesh = manifold_to_trimesh(program_to_manifold(prog))
    # p_input = R^T @ p_aligned  ->  rows: v_in = v_al @ R
    return trimesh.Trimesh(vertices=np.asarray(mesh.vertices) @ np.asarray(R), faces=mesh.faces, process=False)


def run_sample(fam: str, seed: int, variant: str, out: Path, keep: bool, max_steps: int,
               surface_distance: bool = True) -> dict:
    from cadflash.track_a.cli import run_mesh2cad
    from cadflash.track_a.meshgen import make_mesh_sample
    from cadflash.track_a.metrics import mesh_chamfer, mesh_surface_distance, mesh_volume_iou

    tag = f"{fam}-{seed}-{variant}"
    row = {"family": fam, "seed": int(seed), "variant": variant, "status": "crashed", "steps": None, "gt_ops": None,
           "volume_iou": 0.0, "chamfer_mm": None, "success": False, "wall_ms": None}
    in_path = out / "inputs" / f"{tag}.stl"
    run_dir = out / "runs" / tag
    try:
        smp = make_mesh_sample(seed, fam, variant)
        row["gt_ops"] = len(smp.program)
        row["input_triangles"] = int(len(smp.mesh.faces))
        in_path.parent.mkdir(parents=True, exist_ok=True)
        smp.mesh.export(str(in_path))
        if run_dir.exists():
            shutil.rmtree(run_dir)
        t = time.perf_counter()
        res = run_mesh2cad(str(in_path), str(run_dir), max_steps=max_steps)
        row["wall_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
        row["status"] = res.get("status", "unknown")
        row["steps"] = res.get("steps")
        row["voxel_iou"] = (res.get("metrics") or {}).get("iou")
        for k in ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "export_ms", "total_ms"):
            if isinstance(res.get(k), (int, float)):
                row[k] = round(float(res[k]), 2)
        R, has_frame = read_frame(run_dir)
        row["frame_json"] = has_frame
        if has_frame:
            row["align_residual_deg"] = round(align_residual_deg(R @ smp.rotation), 3)
        program = res.get("program") or []
        row["program_ops"] = len(program)
        if res.get("status") == "failed":
            row["error"] = res.get("error", "run failed")
        # the noise-free ground truth in the input frame: what a perfect answer would rebuild
        gt = result_mesh_in_input_frame([a.to_dict() for a in smp.program], smp.rotation.T)
        if variant == "noisy":
            row["ceiling_volume_iou"] = round(float(mesh_volume_iou(gt, smp.mesh)[0]), 6)
        if program:
            got = result_mesh_in_input_frame(program, R)
            row["volume_iou_vs_clean"] = round(float(mesh_volume_iou(got, gt)[0]), 6)
            iou, method = mesh_volume_iou(got, smp.mesh)
            row["volume_iou"] = round(float(iou), 6)
            row["iou_method"] = method
            row["chamfer_mm"] = round(mesh_chamfer(got, smp.mesh), 5)
            if surface_distance:
                sd = mesh_surface_distance(got, smp.mesh)
                row["surface_dist_mm"] = None if sd is None else round(sd, 5)
            row["diag_mm"] = round(float(np.linalg.norm(smp.mesh.bounds[1] - smp.mesh.bounds[0])), 3)
        row["success"] = bool(row["status"] != "failed" and row["volume_iou"] >= SUCCESS_IOU)
    except Exception as e:  # a crash is a failed part; keep going
        row["status"] = "crashed"
        row["error"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc(limit=5)
        row["success"] = False
    if not keep:
        # inputs are reproducible from (family, seed, variant); keep only the small files of
        # parts that were not successful (program.json, frame.json, summary.json) for inspection
        in_path.unlink(missing_ok=True)
        if row["success"]:
            shutil.rmtree(run_dir, ignore_errors=True)
        elif run_dir.exists():
            for f in run_dir.iterdir():
                if f.is_file() and f.suffix not in (".json",):
                    f.unlink(missing_ok=True)
    return row


# ---------------------------------------------------------------- summaries

def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    ok = sum(1 for r in rows if r["success"])
    walls = [r["wall_ms"] for r in rows if r["wall_ms"] is not None]
    ious = [r["volume_iou"] for r in rows]
    chs = [r["chamfer_mm"] for r in rows if r["chamfer_mm"] is not None]
    sds = [r["surface_dist_mm"] for r in rows if r.get("surface_dist_mm") is not None]
    steps = [r["steps"] for r in rows if r["steps"] is not None]
    gts = [r["gt_ops"] for r in rows if r["gt_ops"] is not None]
    vc = [r["volume_iou_vs_clean"] for r in rows if r.get("volume_iou_vs_clean") is not None]
    ceil = [r["ceiling_volume_iou"] for r in rows if r.get("ceiling_volume_iou") is not None]
    return {
        "n": n,
        "success": ok,
        "success_vs_clean": sum(1 for v in vc if v >= SUCCESS_IOU),
        "mean_volume_iou_vs_clean": float(np.mean(vc)) if vc else None,
        "min_ceiling_volume_iou": float(np.min(ceil)) if ceil else None,
        "success_rate": ok / n if n else 0.0,
        "median_wall_ms": st.median(walls) if walls else None,
        "p90_wall_ms": float(np.percentile(walls, 90)) if walls else None,
        "mean_volume_iou": float(np.mean(ious)) if ious else None,
        "median_volume_iou": float(np.median(ious)) if ious else None,
        "min_volume_iou": float(np.min(ious)) if ious else None,
        "median_chamfer_mm": float(np.median(chs)) if chs else None,
        "median_surface_dist_mm": float(np.median(sds)) if sds else None,
        "mean_steps": float(np.mean(steps)) if steps else None,
        "mean_gt_ops": float(np.mean(gts)) if gts else None,
    }


def headline(name: str, s: dict) -> str:
    med = "n/a" if s["median_wall_ms"] is None else f"{s['median_wall_ms']:.0f}"
    return (f"{name}: success rate {s['success']}/{s['n']} ({100 * s['success_rate']:.0f}%), "
            f"median end-to-end {med} ms")


def _fmt(x, spec):
    return "-" if x is None else format(x, spec)


def print_tables(rows: list[dict], variants, families) -> None:
    hdr = (f"{'variant':<8} {'family':<20} {'ok':>5} {'mean IoU':>9} {'min IoU':>8} {'chamfer':>8} "
           f"{'surf d':>7} {'steps':>6} {'gt':>5} {'median ms':>10}")
    print(hdr)
    print("-" * len(hdr))
    for v in variants:
        for f in families:
            rs = [r for r in rows if r["variant"] == v and r["family"] == f]
            if not rs:
                continue
            s = summarize(rs)
            print(f"{v:<8} {f:<20} {s['success']:>2}/{s['n']:<2} {_fmt(s['mean_volume_iou'], '9.4f')} "
                  f"{_fmt(s['min_volume_iou'], '8.4f')} {_fmt(s['median_chamfer_mm'], '8.3f')} "
                  f"{_fmt(s['median_surface_dist_mm'], '7.3f')} "
                  f"{_fmt(s['mean_steps'], '6.1f')} {_fmt(s['mean_gt_ops'], '5.1f')} "
                  f"{_fmt(s['median_wall_ms'], '10.0f')}")
    failed = [r for r in rows if not r["success"]]
    if failed:
        print("\nnot successful:")
        for r in failed:
            extra = f" error={r['error']}" if r.get("error") else ""
            print(f"  {r['family']}-{r['seed']}-{r['variant']}: status={r['status']} IoU={r['volume_iou']:.4f}"
                  f" steps={r['steps']}{extra}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--benchmark", default="v1", choices=["v1", "v2"])
    pre.add_argument("--src", default=None)
    pre.add_argument("--baseline", default=None)
    known, _ = pre.parse_known_args(argv)
    if known.baseline and known.benchmark == "v1":  # a_mesh_v1 is frozen; baselines belong to v2
        print("note: --baseline runs on a_mesh_v2 (decision 0030); a_mesh_v1 is frozen. Running --benchmark v2.")
        known.benchmark = "v2"
    if known.benchmark == "v2":
        from bench_mesh_v2 import main_v2

        return main_v2(argv)
    if known.src:  # the code under test, in this process (as CADFLASH_SRC)
        src = str(Path(known.src).resolve())
        if "cadflash" in sys.modules and not str(Path(sys.modules["cadflash"].__file__).resolve()).startswith(src):
            raise SystemExit("--src must be given before cadflash is imported")
        sys.path.insert(0, src)
    from cadflash.track_a import meshgen
    from cadflash.track_a.generator import FAMILIES

    VARIANTS = getattr(meshgen, "VARIANTS_V1", meshgen.VARIANTS)  # a_mesh_v1 is frozen to its three

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", default="v1", choices=["v1", "v2"],
                    help="v1: a_mesh_v1 (default, frozen); v2: a_mesh_v2 (bench/bench_mesh_v2.py)")
    ap.add_argument("--src", default=None, help="source tree under test (default: CADFLASH_SRC or this repository)")
    ap.add_argument("--seeds", type=int, default=8, help="seeds per family (seed-start .. seed-start + N - 1)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--json", default=None, help="write the result JSON here")
    ap.add_argument("--out", default=str(ROOT / "cadflash_out" / "bench" / BENCHMARK), help="work directory")
    ap.add_argument("--max-steps", type=int, default=32)
    ap.add_argument("--no-surface-distance", action="store_true",
                    help="skip the point-to-surface distance (about 1-4 s per part, needs rtree)")
    ap.add_argument("--keep", action="store_true",
                    help="keep every input STL and run output (default: only the JSON files of unsuccessful parts)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    machine = machine_string()
    commit = git_commit()
    import cadflash

    code = str(Path(cadflash.__file__).resolve().parents[1])
    print(f"benchmark {BENCHMARK} | {machine} | commit {commit or 'unknown'} | code {code}")

    # untimed warm-up: imports and first-call costs are not charged to the first sample
    t = time.perf_counter()
    run_sample(args.families[0], 10_000, "clean", out / "_warmup", keep=False, max_steps=args.max_steps,
               surface_distance=False)
    shutil.rmtree(out / "_warmup", ignore_errors=True)
    warm_ms = (time.perf_counter() - t) * 1000.0

    rows: list[dict] = []
    t_all = time.perf_counter()
    for v in args.variants:
        for f in args.families:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                r = run_sample(f, seed, v, out, args.keep, args.max_steps, not args.no_surface_distance)
                rows.append(r)
                print(f"  {f}-{seed}-{v}: {r['status']:<9} IoU {r['volume_iou']:.4f} steps {r['steps']} "
                      f"wall {_fmt(r['wall_ms'], '.0f')} ms{'' if r['success'] else '  NOT OK'}", flush=True)
    total_s = time.perf_counter() - t_all

    print()
    print_tables(rows, args.variants, args.families)
    summary = {v: summarize([r for r in rows if r["variant"] == v]) for v in args.variants}
    overall = summarize(rows)
    print()
    for v in args.variants:
        sv = summary[v]
        extra = f", ceiling (ground truth vs input) min {sv['min_ceiling_volume_iou']:.4f}"             if sv["min_ceiling_volume_iou"] is not None else ""
        print(f"  secondary {v}: IoU >= {SUCCESS_IOU} against the noise-free ground truth "
              f"{sv['success_vs_clean']}/{sv['n']}{extra}")
    for v in args.variants:
        print(headline(v, summary[v]))
    print(headline("overall", overall))
    print(f"(benchmark wall time {total_s:.1f} s, warm-up {warm_ms:.0f} ms)")

    if args.json:
        doc = {
            "benchmark": BENCHMARK,
            "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "machine": machine,
            "git_commit": commit,
            "git_note": "HEAD read from .git; uncommitted working-tree changes are not detected",
            "code_src": code,
            "args": vars(args),
            "success_iou": SUCCESS_IOU,
            "rows": rows,
            "summary": summary,
            "overall": overall,
            "headline": {v: headline(v, summary[v]) for v in args.variants} | {"overall": headline("overall", overall)},
            "bench_wall_s": round(total_s, 2),
            "warmup_ms": round(warm_ms, 1),
        }
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
