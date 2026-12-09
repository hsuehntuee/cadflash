"""Benchmark worker: converts a list of mesh files in one process and reports in-process timings.

    python bench/_worker.py JOBS.json RESULTS.jsonl [--block-cadquery]

Started by ``bench/bench_real.py`` (and ``bench/bench_cold.py``) as a subprocess with
``PYTHONPATH`` set to the source tree under test, so an exported older commit can be timed with
the current benchmark code. ``JOBS.json`` holds ``{"files": [{"name", "path", "out"}], "options":
{...}, "warmup": true}``. For every file the worker calls ``run_mesh2cad(path, out, **options)``
of the tree under test, timing the call with ``perf_counter``, and appends one JSON line to
``RESULTS.jsonl`` (so a crash loses only the file it happened on). One untimed warm-up part (a
generated part, not a benchmark file) runs first so that imports and first-call costs are not
charged to the first file.

``--block-cadquery`` sets ``sys.modules["cadquery"] = None`` before anything is imported, so a
tree that writes STEP whenever CadQuery is importable is timed without STEP.

The input mesh is never copied into the output folder: when the run's trace embeds the target
mesh (``run.start.data.target_mesh``), that field is replaced by a note.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

_STAGES = ("load_ms", "repair_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "export_ms", "total_ms",
           "import_ms", "cleanup_ms", "step_ms")


def strip_trace(trace: Path) -> bool:
    """Remove the embedded copy of the input mesh from a trace; True when something was removed."""
    if not trace.is_file():
        return False
    lines = trace.read_text(encoding="utf-8").splitlines()
    changed = False
    for i, line in enumerate(lines[:3]):  # run.start is the first event
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        data = ev.get("data") or {}
        tm = data.get("target_mesh")
        if ev.get("type") == "run.start" and tm is not None and not (isinstance(tm, dict) and "omitted" in tm):
            data["target_mesh"] = {"omitted": "input mesh not kept by the benchmark (decision 0029)"}
            lines[i] = json.dumps(ev, separators=(",", ":"))
            changed = True
    if changed:
        trace.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed


def _warmup(run, options: dict) -> float:
    t = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="cadflash_warm_"))
    try:
        from cadflash.track_a.meshgen import make_mesh_sample

        smp = make_mesh_sample(10_000, "plate_holes", "clean")
        p = tmp / "warm.stl"
        smp.mesh.export(str(p))
        run(str(p), str(tmp / "out"), **options)
    except Exception as e:  # a warm-up failure is reported, the files still run
        print(f"warm-up failed: {type(e).__name__}: {e}", file=sys.stderr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return (time.perf_counter() - t) * 1000.0


MEMORY_RETRIES = 2


def run_one(run_mesh2cad, job: dict, out: Path, options: dict) -> dict:
    """One timed ``run_mesh2cad`` call; an exception becomes a ``crashed`` row."""
    row = {"type": "file", "name": job["name"]}
    t = time.perf_counter()
    try:
        res = run_mesh2cad(job["path"], str(out), **options)
        row["wall_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
        row["status"] = res.get("status")
        row["steps"] = res.get("steps")
        for k in _STAGES:
            if isinstance(res.get(k), (int, float)):
                row[k] = round(float(res[k]), 2)
        if res.get("error"):
            row["error"] = str(res["error"])[:500]
    except Exception as e:
        row["wall_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
        row["status"] = "crashed"
        row["error"] = f"{type(e).__name__}: {e}"[:500]
        row["traceback"] = traceback.format_exc(limit=6)
    return row


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    block = "--block-cadquery" in argv
    argv = [a for a in argv if a != "--block-cadquery"]
    if block:
        sys.modules["cadquery"] = None  # import cadquery -> ImportError
    jobs_path, results_path = Path(argv[0]), Path(argv[1])
    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    options = jobs.get("options") or {}

    t = time.perf_counter()
    import cadflash
    from cadflash.track_a.cli import run_mesh2cad

    import_ms = (time.perf_counter() - t) * 1000.0
    code = str(Path(cadflash.__file__).resolve().parents[1])
    header = {"type": "worker", "pid": os.getpid(), "code_src": code, "import_ms": round(import_ms, 1),
              "block_cadquery": block, "python": sys.version.split()[0]}
    try:
        import importlib.util

        header["cadquery_importable"] = importlib.util.find_spec("cadquery") is not None and not block
    except (ImportError, ValueError):
        header["cadquery_importable"] = False
    if jobs.get("warmup", True):
        header["warmup_ms"] = round(_warmup(run_mesh2cad, options), 1)
    with open(results_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        fh.flush()
        for job in jobs["files"]:
            out = Path(job["out"])
            if out.exists():
                shutil.rmtree(out)
            for attempt in range(MEMORY_RETRIES + 1):  # a shared machine: retry an out-of-memory run
                if attempt:
                    gc.collect()
                    time.sleep(10.0 * attempt)
                    shutil.rmtree(out, ignore_errors=True)
                row = run_one(run_mesh2cad, job, out, options)
                if "MemoryError" not in str(row.get("error", "")):
                    break
            if attempt:
                row["memory_retries"] = attempt
            row["trace_stripped"] = strip_trace(out / "trace.jsonl")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
