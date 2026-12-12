"""Real-mesh benchmark ``real_v0`` (decisions 0025, 0029, 0030).

    python bench/bench_real.py --split dev --json cadflash_out/bench/real_v0_dev.json
    python bench/bench_real.py --split dev --src cadflash_out/m1_src/src --block-cadquery \\
        --json cadflash_out/bench/real_v0_dev_m1.json

Forty mechanical meshes from Thingi10K, chosen by us, read in place from the folder named by
``CADFLASH_REAL_STL`` (default ``../cadflash-data/real_stl`` next to the repository) with its
``MANIFEST.csv``. The split is fixed in ``bench/real_split.json``: ``--split dev`` (default) runs
the 23 dev files; ``test`` and ``all`` refuse to run without ``--i-am-the-lead``.

The pipeline runs in a worker subprocess (``bench/_worker.py``) with ``PYTHONPATH`` set to
``--src`` (default: this repository's ``src``): one untimed warm-up, then every file through
``run_mesh2cad`` of that tree with its default settings, timed in-process. Outputs go to
``cadflash_out/bench/real_v0/<tag>/<file>/``; the input mesh is never copied there. Scoring
happens here, with the current tree's metrics:

- ``exact_iou``: volume IoU of the written ``model.stl`` against the input rotated into the
  output frame with ``frame.json`` (``metrics.mesh_volume_iou``; ``iou_method`` is ``voxel``, and
  ``exact_method`` False, when a mesh is not a valid manifold);
- ``success`` (>= 0.97) and ``tight`` (>= 0.995);
- ``surface_dist_mm``: symmetric mean point-to-surface distance;
- the cleanliness report of ``program.json`` against the input (decision 0025), ``clean`` and
  ``clean_success``; ``n_ops``;
- ``self_iou``: what the run reported (``summary.exact_iou`` if present, else
  ``summary.metrics.iou``) and ``self_report_error`` = ``|self_iou - exact_iou|``;
- ``status`` (and ``loop_status``), stage timings, ``wall_ms`` (in-process call), ``step_ms``
  and ``time_ms`` = ``wall_ms`` without STEP (decision 0031);
- ``category`` and ``license`` from the manifest.

M3 columns (plan section 5, contracts K9, K15, K18):

- ``peak_mb`` (and ``rss_before_mb``, ``process_peak_mb``): resident memory of the worker process
  while the file ran (``bench/_worker.py`` samples it every 20 ms with psutil);
- ``residual_kinds``: the residual regions of the program against the input in the output frame
  (``cadflash.track_a.residual_kinds.classify_residual``, the 8 largest), ``residual_kind_volumes``
  (every region, summed per kind), ``residual_iou`` (the kernel's IoU from the same volumes) and
  ``iou_without_kind`` (the IoU if the regions of one kind were not there); the summary sums the
  volumes per kind (``residual_kind_volume_mm3``, ``residual_kind_frac_sum``) and counts, per
  kind, the files where it is the largest residual and the failing files it would lift to 0.97;
- ``bodies``, ``exact_iou_converted``, ``budget`` and ``budget_exhausted`` copied from
  ``summary.json`` when the run writes them, and ``stage_ms`` (the run's own timings); the
  summary counts ``budget_exhausted`` runs (the benchmark runs with the tree's default budget);
- ``--check-exports``: a second process (``bench/check_exports.py``, outside every timed path)
  checks the STEP and OpenSCAD of each result against the kernel: ``step_rel_err``,
  ``step_solids``, ``step_valid``, ``scad_rel_err``, ``scad_watertight``, ``scad_open_edges``,
  ``scad_shared_edges`` (``step_ok``/``scad_ok``: within 0.1% and valid / within 0.5% and closed);
- ``--reference-json FILE``: exact IoU per file against an earlier result JSON of this script
  (e.g. ``cadflash_out/bench/real_v0_all.json``), within 0.002.

Headline (decision 0025): success, clean success, median operations, median time.
``--baseline mesh2cad`` adds the columns of ``bench/baselines/run_mesh2cad.py`` (a missing
baseline prints a note). ``--reference docs/plan-m2.md`` (default for an M1 run) compares the
exact IoU of every file run with the lead's table in section 2.2.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

BENCHMARK = "real_v0"
SUCCESS_IOU = 0.97
TIGHT_IOU = 0.995
SELF_REPORT_TOL = 0.002
SPLIT_FILE = BENCH / "real_split.json"
LEAD_FLAG = "--i-am-the-lead"


# ---------------------------------------------------------------- data

def real_dir() -> Path:
    """Folder of the real meshes: ``CADFLASH_REAL_STL`` or ``../cadflash-data/real_stl``."""
    env = os.environ.get("CADFLASH_REAL_STL")
    return Path(env) if env else (ROOT.parent / "cadflash-data" / "real_stl")


def load_split(path: Path = SPLIT_FILE) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"dev": list(d["dev"]), "test": list(d["test"])}


def load_manifest(folder: Path) -> dict:
    """``{name: row}`` of ``MANIFEST.csv`` (name without ``.stl``)."""
    p = Path(folder) / "MANIFEST.csv"
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8", newline="") as fh:
        return {Path(r["file"]).stem: r for r in csv.DictReader(fh)}


def files_for(split: str, splits: dict) -> list[str]:
    if split == "all":
        return sorted(splits["dev"] + splits["test"])
    return list(splits[split])


def parse_reference(path: Path) -> dict:
    """Per-file rows of the lead's M1 table in ``docs/plan-m2.md`` section 2.2:
    ``{name: {"split", "exact_iou", "self_iou", "status", "n_ops", "loop_ms", "category"}}``."""
    out = {}
    pat = re.compile(r"^\|\s*`(thingi_\d+)`\s*\|(.*)\|\s*$")
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = pat.match(line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) < 8:
            continue
        try:
            out[m.group(1)] = {"category": cells[0], "split": cells[1], "triangles": int(cells[2]),
                               "exact_iou": float(cells[3]), "self_iou": float(cells[4]), "status": cells[5],
                               "n_ops": int(cells[6]), "loop_ms": float(cells[7].replace(",", ""))}
        except ValueError:
            continue
    return out


# ---------------------------------------------------------------- running

def run_worker(jobs: list[dict], src: Path, block_cadquery: bool, work: Path, options: dict | None = None,
               warmup: bool = True, max_restarts: int = 3, timeout_s: float | None = None) -> tuple[dict, list]:
    """Run ``jobs`` (``{"name", "path", "out"}``) in worker subprocesses; restart after a crash
    with the files left. Returns ``(header, rows)``."""
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(src).resolve())
    env.setdefault("PYTHONIOENCODING", "utf-8")
    rows: dict[str, dict] = {}
    header: dict = {}
    todo = list(jobs)
    attempt = 0
    while todo and attempt <= max_restarts:
        jobs_file = work / f"jobs_{attempt}.json"
        res_file = work / f"results_{attempt}.jsonl"
        res_file.unlink(missing_ok=True)
        jobs_file.write_text(json.dumps({"files": todo, "options": options or {}, "warmup": warmup}, indent=1),
                             encoding="utf-8")
        cmd = [sys.executable, str(BENCH / "_worker.py"), str(jobs_file), str(res_file)]
        if block_cadquery:
            cmd.append("--block-cadquery")
        try:
            proc = subprocess.run(cmd, env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout_s)
            rc, err = proc.returncode, proc.stderr
        except subprocess.TimeoutExpired as e:
            rc, err = -9, f"worker timed out after {timeout_s} s: {e}"
        got = []
        if res_file.exists():
            for line in res_file.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("type") == "worker":
                    header = header or d
                elif d.get("type") == "file":
                    rows[d["name"]] = d
                    got.append(d["name"])
        left = [j for j in todo if j["name"] not in rows]
        if left and rc != 0:
            # the first file not reported is the one the worker died on
            bad = left[0]
            rows[bad["name"]] = {"type": "file", "name": bad["name"], "status": "crashed",
                                 "error": f"worker exited with {rc}: {(err or '').strip()[-400:]}"}
            left = left[1:]
        elif left:
            for j in left:
                rows[j["name"]] = {"type": "file", "name": j["name"], "status": "crashed",
                                   "error": "worker ended without a result"}
            left = []
        todo = left
        attempt += 1
    for j in todo:
        rows[j["name"]] = {"type": "file", "name": j["name"], "status": "crashed", "error": "too many worker restarts"}
    return header, [rows[j["name"]] for j in jobs]


# ---------------------------------------------------------------- scoring

def load_mesh(path):
    import trimesh

    m = trimesh.load(str(path), force="mesh")
    return m


def rotate_mesh(mesh, R):
    """``p_aligned = R @ p_input`` for every vertex."""
    import trimesh

    return trimesh.Trimesh(vertices=np.asarray(mesh.vertices) @ np.asarray(R, dtype=np.float64).T,
                           faces=np.asarray(mesh.faces), process=False)


def read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def self_reported_iou(summary: dict):
    if isinstance(summary.get("exact_iou"), (int, float)):
        return float(summary["exact_iou"]), "exact_iou"
    iou = (summary.get("metrics") or {}).get("iou")
    return (float(iou), "metrics.iou") if isinstance(iou, (int, float)) else (None, None)


def program_ops(program) -> int:
    return sum(1 for a in program if (a.get("op") if isinstance(a, dict) else a.op) != "stop")


def score_run(input_mesh, run_dir: Path, surface_distance: bool = True, cleanliness: bool = True,
              residual: bool = True, rebuild_missing: bool = False) -> dict:
    """Score one run folder against its input mesh (in the input's own frame).

    ``rebuild_missing`` (``--no-run``, rescoring folders that were pruned to save disk): a folder
    without ``model.stl`` is scored on the program's kernel mesh (``result_source: kernel``);
    otherwise a missing ``model.stl`` is an error of the run."""
    from cadflash.track_a.metrics import mesh_surface_distance, mesh_volume_iou

    row: dict = {}
    run_dir = Path(run_dir)
    summary = read_json(run_dir / "summary.json")
    frame = read_json(run_dir / "frame.json")
    R = np.asarray(frame.get("rotation", np.eye(3)), dtype=np.float64).reshape(3, 3)
    row["frame_json"] = (run_dir / "frame.json").exists()
    target = rotate_mesh(input_mesh, R)
    program = read_json(run_dir / "program.json")
    if isinstance(program, dict):
        program = program.get("program", [])
    row["n_ops"] = program_ops(program) if program else 0
    s_iou, s_src = self_reported_iou(summary)
    row["self_iou"] = None if s_iou is None else round(s_iou, 6)
    row["self_iou_source"] = s_src
    row["summary_status"] = summary.get("status")
    row["loop_status"] = summary.get("loop_status")
    tm = summary.get("timings") or {}
    for k in ("step_ms", "cleanup_ms"):
        if isinstance(tm.get(k), (int, float)):
            row[k] = round(float(tm[k]), 2)
    unexpl = summary.get("unexplained") or {}
    if isinstance(unexpl, dict) and unexpl:
        row["unexplained_frac"] = round(float(unexpl.get("missing_frac", 0.0) or 0.0)
                                        + float(unexpl.get("extra_frac", 0.0) or 0.0), 6)
    row["step_written"] = (run_dir / "model.step").exists()
    row["script_written"] = (run_dir / "model.py").exists()
    row.update(summary_columns(summary))
    stl = run_dir / "model.stl"
    if stl.exists():
        got = load_mesh(stl)
        row["result_source"] = "model.stl"
    else:
        got = kernel_mesh(program) if (program and rebuild_missing) else None
        if got is None:
            row["error"] = "no model.stl"
            return row
        row["result_source"] = "kernel"  # the folder did not keep model.stl: rebuilt from program.json
    t = time.perf_counter()
    iou, method = mesh_volume_iou(got, target)
    row["exact_iou"] = round(float(iou), 6)
    row["iou_method"] = method
    row["exact_method"] = method == "exact"
    if s_iou is not None:
        row["self_report_error"] = round(abs(s_iou - float(iou)), 6)
    if surface_distance:
        sd = mesh_surface_distance(got, target)
        row["surface_dist_mm"] = None if sd is None else round(sd, 5)
    if cleanliness and program:
        try:
            from cadflash.track_a.cleanliness import cleanliness_report

            rep = cleanliness_report(program, target, result_mesh=got)
            row["cleanliness"] = rep
            row["clean"] = bool(rep["clean"])
        except Exception as e:  # scoring never stops the benchmark
            row["cleanliness_error"] = f"{type(e).__name__}: {e}"
            row["clean"] = False
    if residual and program:
        row.update(residual_columns(program, target))
    row["score_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
    return row


def kernel_mesh(program):
    """The program's ``model.stl`` as ``convert`` writes it (exact kernel solid, touching pieces
    moved apart, binary STL) read back like a written one, or None."""
    try:
        from cadflash.track_a.export import _exact_solid_mesh, write_stl
    except ImportError:
        return None
    try:
        vf = _exact_solid_mesh(program)
    except Exception:  # no kernel or a program it cannot build
        return None
    if vf is None:
        return None
    fd, tmp = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        write_stl(tmp, *vf)
        return load_mesh(Path(tmp))
    finally:
        os.unlink(tmp)


def summary_columns(summary: dict) -> dict:
    """Bodies (K9), the time budget (K18) and the stage timings of ``summary.json``, when the
    run writes them."""
    out = {}
    if isinstance(summary.get("bodies"), dict):
        out["bodies"] = summary["bodies"]
    if isinstance(summary.get("exact_iou_converted"), (int, float)):
        out["exact_iou_converted"] = round(float(summary["exact_iou_converted"]), 6)
    budget = summary.get("budget")
    if isinstance(budget, dict):
        out["budget"] = budget
        out["budget_exhausted"] = bool(budget.get("exhausted"))
        out["budget_by"] = budget.get("by")  # M4 (K18, K21): "work", "clock" or None
    tm = summary.get("timings")
    if isinstance(tm, dict):
        out["stage_ms"] = {k: round(float(v), 1) for k, v in tm.items() if isinstance(v, (int, float))}
    return out


RESIDUAL_LISTED = 8


def residual_columns(program, target) -> dict:
    """Residual kinds (contract K15) of ``program`` against ``target`` (output frame)."""
    try:
        from cadflash.track_a.residual_kinds import KINDS, classify_residual
    except ImportError:
        return {}
    regions = classify_residual(program, target, max_regions=100_000)
    vols = {k: 0.0 for k in KINDS}
    miss = {k: 0.0 for k in KINDS}
    extra = {k: 0.0 for k in KINDS}
    vt = None
    for r in regions:
        v = float(r["volume_mm3"])
        vols[r["kind"]] += v
        (miss if r["sign"] == "missing" else extra)[r["kind"]] += v
        if vt is None and r.get("frac"):
            vt = v / float(r["frac"])
    out = {"residual_kinds": regions[:RESIDUAL_LISTED], "residual_regions": len(regions),
           "residual_kind_volumes": {k: round(v, 6) for k, v in vols.items()}}
    if vt:
        inter = vt - sum(miss.values())
        union = vt + sum(extra.values())
        out["residual_target_volume_mm3"] = round(vt, 6)
        out["residual_iou"] = round(inter / union, 6) if union > 0 else None
        out["iou_without_kind"] = {k: round((inter + miss[k]) / (union - extra[k]), 6)
                                   for k in KINDS if vols[k] > 0 and union - extra[k] > 0}
        out["largest_residual_kind"] = max(vols, key=lambda k: vols[k])
    return out


def time_without_step(r: dict):
    """In-process time without STEP (decision 0031): ``step_ms`` when the run reports it, else
    the whole export stage when a STEP file was written, else the wall time."""
    w = r.get("wall_ms")
    if w is None:
        return None
    if isinstance(r.get("step_ms"), (int, float)):
        return round(w - r["step_ms"], 2)
    if r.get("step_written") and isinstance(r.get("export_ms"), (int, float)):
        return round(w - r["export_ms"], 2)
    return w


# ---------------------------------------------------------------- summary

def _med(xs):
    xs = [x for x in xs if x is not None]
    return float(st.median(xs)) if xs else None


def _pct(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else None


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    ious = [r.get("exact_iou") for r in rows if r.get("exact_iou") is not None]
    times = [r.get("time_ms") for r in rows]
    errs = [r.get("self_report_error") for r in rows if r.get("self_report_error") is not None]
    return {
        "n": n,
        "success": sum(1 for r in rows if r.get("success")),
        "clean_success": sum(1 for r in rows if r.get("clean_success")),
        "tight": sum(1 for r in rows if r.get("tight")),
        "clean": sum(1 for r in rows if r.get("clean")),
        "iou_ge_095": sum(1 for x in ious if x >= 0.95),
        "iou_ge_090": sum(1 for x in ious if x >= 0.90),
        "median_exact_iou": _med(ious),
        "median_ops": _med([r.get("n_ops") for r in rows]),
        "ops_ge_20": sum(1 for r in rows if (r.get("n_ops") or 0) >= 20),
        "median_time_ms": _med(times),
        "p90_time_ms": _pct(times, 90),
        "max_time_ms": max([t for t in times if t is not None], default=None),
        "median_wall_ms": _med([r.get("wall_ms") for r in rows]),
        "median_step_ms": _med([r.get("step_ms") for r in rows]),
        "median_surface_dist_mm": _med([r.get("surface_dist_mm") for r in rows]),
        "self_report_over_tol": sum(1 for e in errs if e > SELF_REPORT_TOL),
        "self_report_over_002": sum(1 for e in errs if e > 0.02),
        "self_report_max_error": max(errs) if errs else None,
        "converged_below_success": sum(1 for r in rows if r.get("status") == "converged"
                                       and (r.get("exact_iou") or 0.0) < SUCCESS_IOU),
        "non_exact_method": sum(1 for r in rows if r.get("exact_method") is False),
        "crashed": sum(1 for r in rows if r.get("status") in ("crashed", "failed")),
        "budget_exhausted": sum(1 for r in rows if r.get("budget_exhausted")),
        "budget_reported": sum(1 for r in rows if "budget_exhausted" in r),
        "budget_by_work": sum(1 for r in rows if r.get("budget_by") == "work"),
        "budget_by_clock": sum(1 for r in rows if r.get("budget_by") == "clock"),
        "median_peak_mb": _med([r.get("peak_mb") for r in rows]),
        "max_peak_mb": max([r["peak_mb"] for r in rows if r.get("peak_mb") is not None], default=None),
        "multi_body_files": sum(1 for r in rows if ((r.get("bodies") or {}).get("n") or 1) > 1),
        **residual_summary(rows),
        **export_summary(rows),
    }


def residual_summary(rows: list[dict]) -> dict:
    """Residual volume per kind summed over the files, and per kind the files where it is the
    largest residual and the failing files it alone would lift to ``SUCCESS_IOU``."""
    try:
        from cadflash.track_a.residual_kinds import KINDS
    except ImportError:
        return {}
    have = [r for r in rows if isinstance(r.get("residual_kind_volumes"), dict)]
    if not have:
        return {}
    vol = {k: round(sum(float(r["residual_kind_volumes"].get(k, 0.0)) for r in have), 6) for k in KINDS}
    frac = {k: round(sum(float(r["residual_kind_volumes"].get(k, 0.0)) / r["residual_target_volume_mm3"]
                         for r in have if r.get("residual_target_volume_mm3")), 6) for k in KINDS}
    total = sum(vol.values())
    largest = {k: sum(1 for r in have if r.get("largest_residual_kind") == k
                      and (r.get("residual_kind_volumes") or {}).get(k, 0) > 0) for k in KINDS}
    failing = [r for r in have if r.get("exact_iou") is not None and r["exact_iou"] < SUCCESS_IOU]
    lifts = {k: sum(1 for r in failing if (r.get("iou_without_kind") or {}).get(k, 0.0) >= SUCCESS_IOU)
             for k in KINDS}
    return {"residual_files": len(have), "residual_kind_volume_mm3": vol,
            "residual_kind_share": {k: (round(v / total, 4) if total > 0 else 0.0) for k, v in vol.items()},
            "residual_kind_frac_sum": frac, "residual_kind_largest_files": largest,
            "residual_kind_lifts_failing": lifts, "residual_failing_files": len(failing)}


def export_summary(rows: list[dict]) -> dict:
    se = [r["step_rel_err"] for r in rows if r.get("step_rel_err") is not None]
    sc = [r["scad_rel_err"] for r in rows if r.get("scad_rel_err") is not None]
    if not se and not sc:
        return {}
    return {"step_checked": len(se), "step_ok": sum(1 for r in rows if r.get("step_ok")),
            "step_max_rel_err": max(se) if se else None, "scad_checked": len(sc),
            "scad_ok": sum(1 for r in rows if r.get("scad_ok")), "scad_max_rel_err": max(sc) if sc else None,
            "scad_watertight": sum(1 for r in rows if r.get("scad_watertight")),
            "scad_with_shared_edges": sum(1 for r in rows if (r.get("scad_shared_edges") or 0) > 0)}


def headline(name: str, s: dict) -> str:
    def f(x, spec):
        return "n/a" if x is None else format(x, spec)

    return (f"{name}: success {s['success']}/{s['n']}, clean success {s['clean_success']}/{s['n']}, "
            f"median operations {f(s['median_ops'], '.0f')}, median time {f(s['median_time_ms'], '.0f')} ms "
            f"(in-process, STEP excluded)")


def _fmt(x, spec, dash="-"):
    return dash if x is None else format(x, spec)


def print_table(rows: list[dict], baseline: dict | None = None) -> None:
    hdr = (f"{'file':<15} {'category':<16} {'tri':>6} {'exact':>7} {'self':>7} {'err':>6} {'ok':>3} {'cln':>3} "
           f"{'ops':>4} {'dirt':>4} {'surf':>6} {'status':<11} {'ms':>7}")
    if baseline:
        hdr += f" | {'m2c IoU':>7} {'m2c s':>6} {'py':>3}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cl = r.get("cleanliness") or {}
        line = (f"{r['name']:<15} {str(r.get('category', ''))[:16]:<16} {_fmt(r.get('triangles'), '6d')} "
                f"{_fmt(r.get('exact_iou'), '7.4f')} {_fmt(r.get('self_iou'), '7.4f')} "
                f"{_fmt(r.get('self_report_error'), '6.3f')} {'y' if r.get('success') else '.':>3} "
                f"{'y' if r.get('clean_success') else '.':>3} {_fmt(r.get('n_ops'), '4d')} "
                f"{_fmt(cl.get('dirt'), '4d')} {_fmt(r.get('surface_dist_mm'), '6.3f')} "
                f"{str(r.get('status')):<11} {_fmt(r.get('time_ms'), '7.0f')}")
        if baseline:
            b = baseline.get(r["name"]) or {}
            line += (f" | {_fmt(b.get('volume_iou'), '7.4f')} {_fmt((b.get('wall_ms') or 0) / 1000 if b else None, '6.1f')}"
                     f" {'y' if b.get('script_ok') else '.':>3}")
        print(line)


def reference_check(rows: list[dict], ref: dict, tol: float = 0.002) -> dict:
    checked, bad = [], []
    for r in rows:
        x = ref.get(r["name"])
        if x is None or r.get("exact_iou") is None:
            continue
        d = abs(r["exact_iou"] - x["exact_iou"])
        checked.append({"name": r["name"], "ours": r["exact_iou"], "reference": x["exact_iou"], "diff": round(d, 6),
                        "ops": r.get("n_ops"), "reference_ops": x["n_ops"]})
        if d > tol:
            bad.append(r["name"])
    ref_success = sum(1 for c in checked if c["reference"] >= SUCCESS_IOU)
    return {"tolerance": tol, "n": len(checked), "within": len(checked) - len(bad), "outside": bad,
            "max_diff": max((c["diff"] for c in checked), default=None), "reference_success": ref_success,
            "rows": checked}


def _rel_posix(path: Path | str, start: Path = ROOT) -> str:
    try:
        return os.path.relpath(path, start).replace("\\", "/")
    except ValueError:
        return Path(path).resolve().as_posix()


def reference_json_check(rows: list[dict], path: Path, tol: float = SELF_REPORT_TOL) -> dict:
    """Exact IoU per file against the rows of an earlier result JSON of this script."""
    prev = {r["name"]: r for r in (read_json(Path(path)).get("rows") or [])}
    checked, bad = [], []
    for r in rows:
        x = (prev.get(r["name"]) or {}).get("exact_iou")
        if x is None or r.get("exact_iou") is None:
            continue
        d = abs(r["exact_iou"] - x)
        checked.append({"name": r["name"], "ours": r["exact_iou"], "reference": x, "diff": round(d, 6)})
        if d > tol:
            bad.append(r["name"])
    return {"file": _rel_posix(path, ROOT), "tolerance": tol, "n": len(checked),
            "within": len(checked) - len(bad), "outside": bad,
            "max_diff": max((c["diff"] for c in checked), default=None), "rows": checked}


def check_exports(rows: list[dict], jobs: list[dict], work: Path) -> dict | None:
    """``bench/check_exports.py`` in a second process (outside the timed runs); merges its
    columns into ``rows``."""
    dirs = [j["out"] for j in jobs if Path(j["out"], "program.json").is_file()]
    if not dirs:
        return None
    out = work / "export_check.json"
    work.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, str(BENCH / "check_exports.py"), *dirs, "--json", str(out),
                        "--work", str(work / "export_scratch")], env=env, cwd=str(ROOT), capture_output=True,
                       text=True)
    doc = read_json(out)
    if not doc:
        print(f"note: export check failed ({(p.stderr or '').strip()[-300:]})")
        return None
    by = {r["name"]: r for r in doc.get("rows", [])}
    keys = ("step_rel_err", "step_solids", "step_valid", "step_ok", "step_source", "step_note", "scad_rel_err",
            "scad_watertight", "scad_open_edges", "scad_shared_edges", "scad_closed", "scad_ok", "scad_source",
            "scad_note", "kernel_volume_mm3")
    for r in rows:
        e = by.get(r["name"]) or {}
        for k in keys:
            if k in e:
                r[k] = e[k]
    return doc.get("summary")


# ---------------------------------------------------------------- main

def machine_load() -> dict | None:
    """CPU (over one second) and memory use of the machine at the end of the run (psutil)."""
    try:
        import psutil

        return {"cpu_percent_1s": psutil.cpu_percent(interval=1.0),
                "memory_used_percent": psutil.virtual_memory().percent}
    except Exception:
        return None


def _tag_for(src: Path | None) -> str:
    if src is None:
        return "tree"
    p = Path(src).resolve()
    name = p.parent.name if p.name == "src" else p.name
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "src"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument(LEAD_FLAG, dest="lead", action="store_true", help="required for --split test / all")
    ap.add_argument("--files", nargs="+", default=None, help="run only these names of the split")
    ap.add_argument("--src", default=None, help="source tree under test (default: this repository's src)")
    ap.add_argument("--block-cadquery", action="store_true", help="the worker hides cadquery (no STEP)")
    ap.add_argument("--tag", default=None, help="output sub-folder (default from --src)")
    ap.add_argument("--json", default=None, help="write the result JSON here")
    ap.add_argument("--out", default=str(ROOT / "cadflash_out" / "bench" / BENCHMARK))
    ap.add_argument("--res", type=int, default=None, help="passed to run_mesh2cad (default: the tree's default)")
    ap.add_argument("--max-steps", type=int, default=None, help="passed to run_mesh2cad")
    ap.add_argument("--no-run", action="store_true", help="score the existing output folders only")
    ap.add_argument("--no-surface-distance", action="store_true")
    ap.add_argument("--baseline", choices=["mesh2cad"], default=None)
    ap.add_argument("--baseline-timeout", type=float, default=600.0, help="seconds per file")
    ap.add_argument("--baseline-rerun", action="store_true", help="ignore cached baseline results")
    ap.add_argument("--check-exports", action="store_true",
                    help="check the STEP and OpenSCAD of every result against the kernel (second process, "
                         "outside the timed runs; bench/check_exports.py)")
    ap.add_argument("--no-residual-kinds", action="store_true", help="skip the residual classification")
    ap.add_argument("--reference-json", default=None,
                    help="compare exact IoU per file with an earlier result JSON of this script (tolerance 0.002)")
    ap.add_argument("--reference", default="auto",
                    help="compare exact IoU with the lead's M1 table in this file; 'auto' (default): "
                         "docs/plan-m2.md when --src names another tree (the M1 export), else none")
    args = ap.parse_args(argv)

    if args.split in ("test", "all") and not args.lead:
        print(f"error: --split {args.split} runs held-out files; only the lead runs them (decision 0029). "
              f"Pass {LEAD_FLAG} if you are the lead.", file=sys.stderr)
        return 2
    folder = real_dir()
    if not folder.is_dir():
        print("error: real meshes not found (set CADFLASH_REAL_STL or put them in ../cadflash-data/real_stl)",
              file=sys.stderr)
        return 2
    splits = load_split()
    names = files_for(args.split, splits)
    if args.files:
        unknown = [n for n in args.files if n not in names]
        if unknown:
            print(f"error: not in split {args.split}: {unknown}", file=sys.stderr)
            return 2
        names = [n for n in names if n in args.files]
    manifest = load_manifest(folder)
    split_of = {n: s for s in ("dev", "test") for n in splits[s]}
    src = Path(args.src).resolve() if args.src else (ROOT / "src")
    tag = args.tag or _tag_for(Path(args.src) if args.src else None)
    out_root = Path(args.out) / tag
    out_root.mkdir(parents=True, exist_ok=True)
    from bench_mesh import git_commit, machine_string

    machine = machine_string()
    print(f"benchmark {BENCHMARK} split {args.split} ({len(names)} files) | {machine} | tag {tag}"
          f"{' | cadquery blocked' if args.block_cadquery else ''}")

    jobs = [{"name": n, "path": str(folder / f"{n}.stl"), "out": str(out_root / n)} for n in names]
    options = {k: v for k, v in (("res", args.res), ("max_steps", args.max_steps)) if v is not None}
    t_all = time.perf_counter()
    header: dict = {}
    if args.no_run:
        wrows = [{"type": "file", "name": n, "status": None} for n in names]
        prev = read_json(Path(args.json)) if args.json else {}
        old = {r["name"]: r for r in prev.get("rows", [])}
        for w in wrows:
            for k in ("wall_ms", "status", "steps", "load_ms", "export_ms", "loop_ms", "total_ms", "peak_mb",
                      "rss_before_mb", "process_peak_mb"):
                if k in old.get(w["name"], {}):
                    w[k] = old[w["name"]][k]
    else:
        header, wrows = run_worker(jobs, src, args.block_cadquery, out_root / "_work", options)
    run_s = time.perf_counter() - t_all

    rows = []
    for job, w in zip(jobs, wrows):
        n = job["name"]
        man = manifest.get(n, {})
        row = {"name": n, "split": split_of.get(n), "category": man.get("category"), "license": man.get("license"),
               "source_url": man.get("source_url")}
        try:
            row["triangles"] = int(man.get("triangles")) if man.get("triangles") else None
        except ValueError:
            row["triangles"] = None
        row.update({k: v for k, v in w.items() if k not in ("type", "name")})
        try:
            mesh = load_mesh(job["path"])
            row["input_triangles"] = int(len(mesh.faces))
            row.update(score_run(mesh, Path(job["out"]), surface_distance=not args.no_surface_distance,
                                 residual=not args.no_residual_kinds, rebuild_missing=args.no_run))
        except Exception as e:
            row["score_error"] = f"{type(e).__name__}: {e}"
            row["score_traceback"] = traceback.format_exc(limit=5)
        if row.get("summary_status"):
            row["status"] = row["summary_status"]
        iou = row.get("exact_iou")
        crashed = row.get("status") in ("crashed", "failed")
        row["success"] = bool(not crashed and iou is not None and iou >= SUCCESS_IOU)
        row["tight"] = bool(not crashed and iou is not None and iou >= TIGHT_IOU)
        row["clean_success"] = bool(row["success"] and row.get("clean"))
        row["time_ms"] = time_without_step(row)
        rows.append(row)
        print(f"  {n:<15} exact {_fmt(iou, '.4f')} ({row.get('iou_method', '-')}) self {_fmt(row.get('self_iou'), '.4f')}"
              f" ops {row.get('n_ops')} clean {row.get('clean')} {row.get('status')} {_fmt(row.get('time_ms'), '.0f')} ms"
              f" peak {_fmt(row.get('peak_mb'), '.0f')} MB residual {row.get('largest_residual_kind', '-')}"
              f"{' BUDGET' if row.get('budget_exhausted') else ''}"
              f"{' (' + str(row['budget_by']) + ')' if row.get('budget_by') else ''}", flush=True)

    export_summ = check_exports(rows, jobs, out_root / "_work") if args.check_exports else None

    baseline = None
    if args.baseline == "mesh2cad":
        try:
            from baselines.run_mesh2cad import mesh2cad_available, run_files

            ok, why = mesh2cad_available()
            if not ok:
                print(f"note: baseline mesh2cad not available ({why}); continuing without it")
            else:
                bdir = ROOT / "cadflash_out" / "bench" / "baselines" / f"mesh2cad_{BENCHMARK}"
                brows = run_files([(n, folder / f"{n}.stl") for n in names], bdir, timeout_s=args.baseline_timeout,
                                  rerun=args.baseline_rerun)
                baseline = {b["name"]: b for b in brows}
                for r in rows:
                    b = baseline.get(r["name"]) or {}
                    r["mesh2cad"] = {k: b.get(k) for k in ("volume_iou", "iou_method", "surface_dist_mm", "wall_ms",
                                                           "step_ok", "script_ok", "script_params", "bodies",
                                                           "sliver_faces", "status", "version")}
        except Exception as e:
            print(f"note: baseline mesh2cad failed ({type(e).__name__}: {e}); continuing without it")

    print()
    print_table(rows, baseline)
    summ = summarize(rows)
    if export_summ:
        summ["export_check"] = export_summ
    by_split = {s: summarize([r for r in rows if r["split"] == s]) for s in ("dev", "test")
                if any(r["split"] == s for r in rows)}
    print()
    print(f"exact IoU >= 0.95 / >= 0.90: {summ['iou_ge_095']}/{summ['n']} / {summ['iou_ge_090']}/{summ['n']}; "
          f"median exact IoU {_fmt(summ['median_exact_iou'], '.4f')}; tight {summ['tight']}/{summ['n']}")
    print(f"honesty: self-report off by > {SELF_REPORT_TOL} on {summ['self_report_over_tol']}/{summ['n']} "
          f"(> 0.02 on {summ['self_report_over_002']}); 'converged' below {SUCCESS_IOU}: "
          f"{summ['converged_below_success']}; non-exact scoring: {summ['non_exact_method']}")
    print(f"time: median / p90 / max {_fmt(summ['median_time_ms'], '.0f')} / {_fmt(summ['p90_time_ms'], '.0f')} / "
          f"{_fmt(summ['max_time_ms'], '.0f')} ms; operations >= 20: {summ['ops_ge_20']}; budget exhausted: "
          f"{summ['budget_exhausted']}/{summ['n']} (reported by {summ['budget_reported']}; by work "
          f"{summ['budget_by_work']}, by clock {summ['budget_by_clock']})")
    print(f"memory: worker peak median / max {_fmt(summ['median_peak_mb'], '.0f')} / {_fmt(summ['max_peak_mb'], '.0f')} MB")
    if summ.get("residual_kind_volume_mm3"):
        kv = summ["residual_kind_volume_mm3"]
        print("residual volume by kind (mm^3, share): " + ", ".join(
            f"{k} {v:.1f} ({summ['residual_kind_share'][k]:.2f})" for k, v in kv.items() if v > 0))
        print("files where the kind is the largest residual: " + ", ".join(
            f"{k} {c}" for k, c in summ["residual_kind_largest_files"].items() if c))
        print(f"failing files ({summ['residual_failing_files']}) lifted to {SUCCESS_IOU} without the kind: " + ", ".join(
            f"{k} {c}" for k, c in summ["residual_kind_lifts_failing"].items() if c))
    if export_summ:
        print(f"exports: STEP within 0.1% and valid {export_summ['step_ok']}/{export_summ['step_checked']} "
              f"(max rel err {_fmt(export_summ['step_max_rel_err'], '.2e')}), OpenSCAD within 0.5% and closed "
              f"{export_summ['scad_ok']}/{export_summ['scad_checked']} (max {_fmt(export_summ['scad_max_rel_err'], '.2e')}; "
              f"trimesh-watertight {summ.get('scad_watertight')}, pieces touching along an edge "
              f"{summ.get('scad_with_shared_edges')})")
    if baseline:
        bs = [b for b in baseline.values()]
        bi = [b.get("volume_iou") for b in bs if b.get("volume_iou") is not None]
        print(f"baseline mesh2cad {bs[0].get('version') if bs else ''}: success "
              f"{sum(1 for x in bi if x >= SUCCESS_IOU)}/{len(rows)}, median IoU {_fmt(_med(bi), '.4f')}, "
              f"median wall {_fmt(_med([b.get('wall_ms') for b in bs]), '.0f')} ms (cold command), "
              f"script written {sum(1 for b in bs if b.get('script_ok'))}/{len(rows)}")
    for s, v in by_split.items():
        print(headline(f"{BENCHMARK} {s}", v))
    if len(by_split) != 1:
        print(headline(f"{BENCHMARK} {args.split}", summ))

    ref = None
    ref_path = args.reference
    if ref_path == "auto":
        ref_path = str(ROOT / "docs" / "plan-m2.md") if args.src else "none"
    if ref_path and ref_path.lower() != "none" and Path(ref_path).is_file():
        ref = reference_check(rows, parse_reference(Path(ref_path)))
        print(f"reference ({_rel_posix(ref_path, ROOT)}): {ref['within']}/{ref['n']} files within {ref['tolerance']} of the lead's exact "
              f"IoU (max diff {_fmt(ref['max_diff'], '.4f')}); reference success {ref['reference_success']}/{ref['n']}"
              + (f"; outside: {ref['outside']}" if ref["outside"] else ""))
    ref_json = None
    if args.reference_json and Path(args.reference_json).is_file():
        ref_json = reference_json_check(rows, Path(args.reference_json))
        print(f"reference {ref_json['file']}: {ref_json['within']}/{ref_json['n']} files within {ref_json['tolerance']}"
              f" (max diff {_fmt(ref_json['max_diff'], '.4f')})" + (f"; outside: {ref_json['outside']}"
                                                                    if ref_json["outside"] else ""))
    print(f"(run {run_s:.1f} s)")

    if args.json:
        doc = {
            "benchmark": BENCHMARK,
            "split": args.split,
            "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "machine": machine,
            "git_commit": git_commit(),
            "tag": tag,
            "code": "repository src" if not args.src else _rel_posix(src, ROOT),
            "block_cadquery": bool(args.block_cadquery),
            "worker": {k: v for k, v in header.items() if k not in ("code_src", "pid")},
            "options": options,
            "success_iou": SUCCESS_IOU,
            "tight_iou": TIGHT_IOU,
            "rows": rows,
            "summary": summ,
            "summary_by_split": by_split,
            "headline": headline(f"{BENCHMARK} {args.split}", summ),
            "reference": ref,
            "reference_json": ref_json,
            "check_exports": bool(args.check_exports),
            "baseline": "mesh2cad" if baseline else None,
            "run_s": round(run_s, 1),
            "time_note": "time_ms: in-process run_mesh2cad call, STEP excluded (step_ms, or the export stage when "
                         "a STEP file was written and step_ms is not reported); other packages may have been "
                         "running on the machine (provisional)",
            "load": machine_load(),
        }
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
        print(f"wrote {p}")
    shutil.rmtree(out_root / "_work", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
