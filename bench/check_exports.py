"""STEP and OpenSCAD of written results against the exact kernel (decision 0031, plan M3 A2).

    python bench/check_exports.py RUN_DIR [RUN_DIR ...] --json OUT.json

Run by ``bench/bench_real.py --check-exports`` as a second process after the timed runs, so none
of this is in a run's time. For every run folder with a ``program.json``:

- kernel: ``program_to_manifold(program, segments=256).volume()`` (the reference of
  ``tests/track_a/test_step_cq.py`` and ``test_scad_render.py``);
- STEP: the run's ``model.step`` when it wrote one, else the program's CadQuery script (with the
  run's ``params.json`` table, as ``convert`` writes it) exported through
  ``cadflash.track_a.export.export_step`` into a scratch folder; read back with CadQuery:
  ``step_rel_err`` = |sum of solid volumes - kernel| / kernel, ``step_solids``, ``step_valid``;
- OpenSCAD: the run's ``model.scad`` (else ``program_to_openscad`` with the table) rendered with
  the binary of ``export.find_openscad`` (``CADFLASH_OPENSCAD``, ``PATH`` or the standard install
  location): ``scad_rel_err``, ``scad_watertight`` (trimesh), ``scad_open_edges`` (edges of one
  triangle: holes) and ``scad_shared_edges`` (edges of more than two triangles: pieces that touch
  along an edge, which OpenSCAD 2021 writes as one edge; closed, but not ``is_watertight``).
  ``scad_ok``: within the tolerance and closed (no open edge).

Targets (plan section 3): STEP within 0.1% and valid solids, OpenSCAD within 0.5%. Missing tools
give ``null`` with a reason. Scratch files are deleted.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

STEP_REL_TOL = 1e-3
SCAD_REL_TOL = 5e-3


def _read(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b else float("inf")


def step_check(program, run_dir: Path, scratch: Path, params=None) -> dict:
    try:
        import cadquery as cq
    except ImportError:
        return {"step_rel_err": None, "step_note": "cadquery not installed"}
    from cadflash.track_a.export import export_step

    out = {}
    t = time.perf_counter()
    path = Path(run_dir) / "model.step"
    if path.is_file():
        out["step_source"] = "model.step"
    else:
        notes = []
        path = export_step(program, scratch, params=params, log=lambda _lvl, m: notes.append(m))
        if path is None and params is not None:  # the table did not fit the script: plain values
            path = export_step(program, scratch, log=lambda _lvl, m: notes.append(m))
        out["step_source"] = "export_step"
        if path is None:
            out.update({"step_rel_err": None, "step_note": "; ".join(notes)[:300] or "no STEP written"})
            return out
    try:
        solids = cq.importers.importStep(str(path)).solids().vals()
        vol = sum(s.Volume() for s in solids)
        out["step_solids"] = len(solids)
        out["step_valid"] = bool(solids) and all(s.isValid() for s in solids)
        out["step_volume_mm3"] = round(float(vol), 6)
    except Exception as e:
        out.update({"step_rel_err": None, "step_note": f"{type(e).__name__}: {e}"[:300]})
        return out
    out["step_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
    return out


def scad_check(program, run_dir: Path, scratch: Path, params=None, timeout_s: float = 600.0) -> dict:
    from cadflash.track_a.codegen_scad import program_to_openscad
    import trimesh

    from cadflash.track_a.export import find_openscad

    exe = find_openscad()
    if exe is None:
        return {"scad_rel_err": None, "scad_note": "OpenSCAD not found (set CADFLASH_OPENSCAD)"}
    scad = Path(run_dir) / "model.scad"
    out = {"scad_source": "model.scad"}
    if not scad.is_file():
        scad = scratch / "model.scad"
        try:
            src = program_to_openscad(program, params=params)
        except Exception:
            src = program_to_openscad(program)
        scad.write_text(src, encoding="utf-8")
        out["scad_source"] = "program_to_openscad"
    stl = scratch / "scad.stl"
    t = time.perf_counter()
    try:
        r = subprocess.run([exe, "-o", str(stl), str(scad)], capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        out.update({"scad_rel_err": None, "scad_note": f"OpenSCAD timed out after {timeout_s:.0f} s"})
        return out
    out["scad_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
    if r.returncode != 0 or not stl.is_file():
        out.update({"scad_rel_err": None, "scad_note": f"OpenSCAD exited with {r.returncode}"})
        return out
    m = trimesh.load(str(stl), force="mesh")  # vertices merged, as test_scad_render.py reads it
    out["scad_watertight"] = bool(m.is_watertight)
    out.update(edge_counts(m.faces))
    out["scad_volume_mm3"] = round(float(m.volume), 6)
    return out


def edge_counts(faces) -> dict:
    """``scad_open_edges``: edges of one triangle only (a hole); ``scad_shared_edges``: edges of
    more than two triangles (two pieces of the solid touching along an edge: closed, but not
    ``is_watertight`` for trimesh)."""
    import numpy as np

    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _u, cnt = np.unique(e, axis=0, return_counts=True)
    return {"scad_open_edges": int((cnt == 1).sum()), "scad_shared_edges": int((cnt > 2).sum())}


def check_run(run_dir: Path, work: Path) -> dict:
    from cadflash.track_a.mesh_kernel import program_to_manifold

    run_dir = Path(run_dir)
    prog = _read(run_dir / "program.json")
    if isinstance(prog, dict):
        prog = prog.get("program", [])
    row = {"name": run_dir.name}
    if not prog:
        row["note"] = "no program"
        return row
    params = _read(run_dir / "params.json")
    if not (isinstance(params, dict) and params.get("params")):
        params = None
    kv = float(program_to_manifold(prog, segments=256).volume())
    row["kernel_volume_mm3"] = round(kv, 6)
    Path(work).mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"{run_dir.name}_", dir=str(work)))
    try:
        row.update(step_check(prog, run_dir, scratch, params))
        row.update(scad_check(prog, run_dir, scratch, params))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if row.get("step_volume_mm3") is not None:
        row["step_rel_err"] = _rel(row["step_volume_mm3"], kv)
        row["step_ok"] = bool(row["step_rel_err"] <= STEP_REL_TOL and row.get("step_valid"))
    if row.get("scad_volume_mm3") is not None:
        row["scad_rel_err"] = _rel(row["scad_volume_mm3"], kv)
        row["scad_closed"] = row.get("scad_open_edges") == 0
        row["scad_ok"] = bool(row["scad_rel_err"] <= SCAD_REL_TOL and row["scad_closed"])
    return row


def summarize(rows: list[dict]) -> dict:
    se = [r["step_rel_err"] for r in rows if r.get("step_rel_err") is not None]
    sc = [r["scad_rel_err"] for r in rows if r.get("scad_rel_err") is not None]
    return {"n": len(rows), "step_checked": len(se), "step_ok": sum(1 for r in rows if r.get("step_ok")),
            "step_max_rel_err": max(se) if se else None, "scad_checked": len(sc),
            "scad_ok": sum(1 for r in rows if r.get("scad_ok")), "scad_max_rel_err": max(sc) if sc else None,
            "step_rel_tol": STEP_REL_TOL, "scad_rel_tol": SCAD_REL_TOL}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run folders (with program.json)")
    ap.add_argument("--json", required=True)
    ap.add_argument("--work", default=str(ROOT / "cadflash_out" / "bench" / "_export_check"))
    args = ap.parse_args(argv)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for d in args.runs:
            try:
                row = check_run(Path(d), work)
            except Exception as e:  # one bad file never stops the check
                row = {"name": Path(d).name, "error": f"{type(e).__name__}: {e}"[:300]}
            rows.append(row)
            print(f"  {row['name']:<15} STEP {row.get('step_rel_err')} ({row.get('step_solids')} solids) "
                  f"SCAD {row.get('scad_rel_err')} {row.get('step_note', '')}{row.get('scad_note', '')}", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    doc = {"rows": rows, "summary": summarize(rows)}
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
