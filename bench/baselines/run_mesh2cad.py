"""External baseline: the ``mesh2cad`` command line (MIT; decision 0030), scored like cadflash.

    python bench/baselines/run_mesh2cad.py --real dev --json cadflash_out/bench/mesh2cad_real_v0_dev.json
    python bench/baselines/run_mesh2cad.py --real all --json cadflash_out/bench/mesh2cad_real_v0_all.json
    python bench/baselines/run_mesh2cad.py --generated --seeds 8 --json cadflash_out/bench/mesh2cad_a_mesh_clean.json

For every input mesh, in a separate process per file and with a timeout:

1. ``python -m mesh2cad.cli convert IN -o OUT.step`` (default options), wall time of the cold
   command, return code;
2. ``python -m mesh2cad.cli convert IN --cadquery OUT.py``: whether a script was produced
   (``script_ok``) and, through ``mesh2cad params OUT.py``, how many named parameters it has;
3. the STEP is read and tessellated with CadQuery (linear tolerance 0.01 mm) and scored by the
   same functions as cadflash: volume IoU against the input (``metrics.mesh_volume_iou``, exact
   when both meshes are valid manifolds), surface distance, solid count (``bodies``), B-rep face
   count and smallest face area, and triangles with aspect ratio above 1,000 in the tessellation
   (``sliver_faces``; no cylinder exclusion is possible here, so the column is indicative only).

mesh2cad writes its result in the input's frame, so it is scored against the input as is.
Nothing of mesh2cad is imported here or anywhere under ``src/``: it is only run as a command.
Results are cached per file in the output folder (``--rerun`` ignores the cache): ``--real all``
(the 23 dev and 17 test files; a baseline may be run on the held-out files, cadflash may not)
shares its folder with ``--real dev``, so the dev results already scored are reused. After a file
is scored, its STEP and script are deleted (``--keep-outputs`` keeps them); only ``result.json``
stays.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = "mesh2cad"


def mesh2cad_available() -> tuple[bool, str]:
    """(installed, version or reason) without importing the package."""
    import importlib.metadata as md
    import importlib.util

    if importlib.util.find_spec("mesh2cad") is None:
        return False, "mesh2cad is not installed"
    try:
        return True, md.version("mesh2cad")
    except md.PackageNotFoundError:
        return True, "unknown"


def _run(cmd: list[str], timeout_s: float) -> dict:
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=str(ROOT),
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"}, encoding="utf-8", errors="replace")
        rc, out, err = p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired:
        rc, out, err = None, "", f"timeout after {timeout_s:.0f} s"
    ms = (time.perf_counter() - t) * 1000.0
    lines = [ln for ln in (out + "\n" + err).splitlines() if ln.strip() and "*" not in ln[:6]]
    return {"returncode": rc, "wall_ms": round(ms, 1), "tail": scrub(" | ".join(lines[-3:]))[-400:]}


def scrub(text: str) -> str:
    """Replace absolute paths of this machine in a log line by relative ones (results are public)."""
    for base, rep in ((str(ROOT), "."), (str(ROOT.parent), ".."), (str(Path.home()), "~")):
        for b in {base, base.replace("\\", "/")}:
            text = text.replace(b, rep)
    return text


def step_kind(tail: str | None) -> str | None:
    """The kind mesh2cad prints after writing a STEP: ``[exact]``, ``[faceted-hybrid]``, ..."""
    m = re.search(r"\[([A-Za-z][\w-]*)\]\s+faces=", tail or "")
    return m.group(1) if m else None


def count_params(script: Path, timeout_s: float = 120.0) -> int | None:
    """Number of rows printed by ``mesh2cad params SCRIPT`` (one per named parameter)."""
    r = subprocess.run([sys.executable, "-m", "mesh2cad.cli", "params", str(script)], capture_output=True,
                       text=True, timeout=timeout_s, cwd=str(ROOT), encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return None
    rows = [ln for ln in r.stdout.splitlines() if ln.strip()]
    if rows and re.match(r"^\s*name\s+value", rows[0]):
        rows = rows[1:]
    return len(rows)


def step_to_mesh(step: Path, tol: float = 0.01):
    """Tessellated solids of a STEP file (CadQuery), its solid count, face count and smallest
    face area."""
    import cadquery as cq
    import numpy as np
    import trimesh

    wp = cq.importers.importStep(str(step))
    solids = wp.solids().vals()
    faces = wp.faces().vals()
    verts, tris = [], []
    for s in solids or wp.vals():
        v, t = s.tessellate(tol, 0.1)
        off = len(verts)
        verts.extend((p.x, p.y, p.z) for p in v)
        tris.extend((a + off, b + off, c + off) for a, b, c in t)
    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64).reshape(-1, 3),
                           faces=np.asarray(tris, dtype=np.int64).reshape(-1, 3), process=True)
    areas = [f.Area() for f in faces]
    return mesh, len(solids), len(faces), (min(areas) if areas else None)


LARGE_OUTPUTS = ("model.step", "model.py")


def drop_outputs(out_dir: Path) -> int:
    """Delete the baseline's large outputs of one file (the scores are in ``result.json``);
    returns the bytes freed."""
    freed = 0
    for name in LARGE_OUTPUTS:
        f = Path(out_dir) / name
        if f.is_file():
            freed += f.stat().st_size
            f.unlink()
    return freed


def run_one(name: str, input_path: Path, out_dir: Path, timeout_s: float = 600.0,
            script_timeout_s: float = 300.0, keep_outputs: bool = False) -> dict:
    """Run and score one file (meant to run in its own process: ``--one``)."""
    import trimesh

    sys.path.insert(0, str(ROOT / "src"))
    from cadflash.track_a.cleanliness import _sliver_faces
    from cadflash.track_a.metrics import mesh_surface_distance, mesh_volume_iou

    ok, version = mesh2cad_available()
    row = {"name": name, "tool": TOOL, "version": version, "status": "not run"}
    if not ok:
        row["status"] = "not installed"
        return row
    out_dir.mkdir(parents=True, exist_ok=True)
    step, script = out_dir / "model.step", out_dir / "model.py"
    for f in (step, script):
        f.unlink(missing_ok=True)
    py = sys.executable
    r1 = _run([py, "-m", "mesh2cad.cli", "convert", str(input_path), "-o", str(step)], timeout_s)
    row.update({"wall_ms": r1["wall_ms"], "returncode": r1["returncode"], "log_tail": r1["tail"]})
    row["step_ok"] = step.is_file() and step.stat().st_size > 0
    row["step_kind"] = step_kind(r1["tail"])
    r2 = _run([py, "-m", "mesh2cad.cli", "convert", str(input_path), "--cadquery", str(script)], script_timeout_s)
    row["script_timeout"] = r2["returncode"] is None
    row["script_wall_ms"] = r2["wall_ms"]
    row["script_log_tail"] = r2["tail"]
    row["script_ok"] = script.is_file() and script.stat().st_size > 0
    row["script_params"] = count_params(script) if row["script_ok"] else None
    row["status"] = "ok" if row["step_ok"] else ("timeout" if r1["returncode"] is None else "no output")
    if row["step_ok"]:
        try:
            src = trimesh.load(str(input_path), force="mesh")
            got, n_solids, n_faces, min_area = step_to_mesh(step)
            row["bodies"] = n_solids
            row["brep_faces"] = n_faces
            row["min_face_area_mm2"] = None if min_area is None else round(float(min_area), 6)
            row["triangles"] = int(len(got.faces))
            iou, method = mesh_volume_iou(got, src)
            row["volume_iou"] = round(float(iou), 6)
            row["iou_method"] = method
            sd = mesh_surface_distance(got, src)
            row["surface_dist_mm"] = None if sd is None else round(sd, 5)
            row["sliver_faces"] = _sliver_faces(got, [])
        except Exception as e:  # a STEP that cannot be read or scored is reported, not fatal
            row["score_error"] = f"{type(e).__name__}: {e}"[:300]
    if not keep_outputs:
        row["outputs_deleted_bytes"] = drop_outputs(out_dir)
    return row


def run_files(items, out_root: Path, timeout_s: float = 600.0, rerun: bool = False, log=print,
              script_timeout_s: float = 300.0, keep_outputs: bool = False) -> list[dict]:
    """Run ``items`` (``[(name, input path)]``) one process per file; cached in
    ``out_root/<name>/result.json``."""
    out_root = Path(out_root)
    rows = []
    for name, path in items:
        d = out_root / name
        cache = d / "result.json"
        if cache.is_file() and not rerun:
            row = json.loads(cache.read_text(encoding="utf-8"))
            for k in ("log_tail", "script_log_tail"):  # caches written before scrub()
                if isinstance(row.get(k), str):
                    row[k] = scrub(row[k])
            row["step_kind"] = step_kind(row.get("log_tail"))
            if not keep_outputs:
                drop_outputs(d)
            rows.append(row)
            continue
        d.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--one", name, str(path), str(d),
               "--timeout", str(timeout_s), "--script-timeout", str(script_timeout_s)]
        if keep_outputs:
            cmd.append("--keep-outputs")
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + script_timeout_s + 600,
                               cwd=str(ROOT),
                               encoding="utf-8", errors="replace")
            row = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {
                "name": name, "tool": TOOL, "status": "runner failed", "error": (p.stderr or "")[-400:]}
        except subprocess.TimeoutExpired:
            row = {"name": name, "tool": TOOL, "status": "timeout"}
        rows.append(row)
        if log:
            log(f"  {TOOL} {name}: {row.get('status')} IoU {row.get('volume_iou')} "
                f"{(row.get('wall_ms') or 0) / 1000:.1f} s script {row.get('script_ok')} params {row.get('script_params')}")
    return rows


def summarize(rows: list[dict], success_iou: float = 0.97) -> dict:
    import statistics as st

    ious = [r["volume_iou"] for r in rows if r.get("volume_iou") is not None]
    walls = [r["wall_ms"] for r in rows if r.get("wall_ms") is not None]
    return {"n": len(rows), "step_ok": sum(1 for r in rows if r.get("step_ok")),
            "success": sum(1 for x in ious if x >= success_iou),
            "median_volume_iou": st.median(ious) if ious else None,
            "median_wall_ms": st.median(walls) if walls else None,
            "script_ok": sum(1 for r in rows if r.get("script_ok")),
            "median_script_params": st.median([r["script_params"] for r in rows if r.get("script_params")])
            if any(r.get("script_params") for r in rows) else None,
            "extra_bodies": sum(1 for r in rows if (r.get("bodies") or 1) > 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--one", nargs=3, metavar=("NAME", "INPUT", "OUTDIR"), help=argparse.SUPPRESS)
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds for the STEP call")
    ap.add_argument("--script-timeout", type=float, default=300.0, help="seconds for the --cadquery call")
    ap.add_argument("--real", choices=["dev", "all"], default=None,
                    help="the real_v0 dev files, or all 40 (dev results cached by --real dev are reused)")
    ap.add_argument("--keep-outputs", action="store_true", help="keep each file's STEP and script")
    ap.add_argument("--generated", action="store_true", help="the clean generated parts of a_mesh_v2")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--json", default=None)
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args(argv)

    if args.one:
        name, inp, out = args.one
        row = run_one(name, Path(inp), Path(out), args.timeout, args.script_timeout, keep_outputs=args.keep_outputs)
        Path(out, "result.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
        return 0

    ok, version = mesh2cad_available()
    if not ok:
        print(f"note: baseline {TOOL} not available ({version}); nothing to do")
        return 0
    sys.path.insert(0, str(ROOT / "bench"))
    sys.path.insert(0, str(ROOT / "src"))
    items, bench = [], None
    if args.real:
        from bench_real import load_split, real_dir

        folder = real_dir()
        splits = load_split()
        names = splits["dev"] if args.real == "dev" else sorted(splits["dev"] + splits["test"])
        split_of = {n: s for s in ("dev", "test") for n in splits[s]}
        items = [(n, folder / f"{n}.stl") for n in names]
        out_root = ROOT / "cadflash_out" / "bench" / "baselines" / f"{TOOL}_real_v0"
        bench = f"real_v0 {args.real}"
    elif args.generated:
        from cadflash.track_a.generator import FAMILIES
        from cadflash.track_a.meshgen import make_mesh_sample

        inputs = ROOT / "cadflash_out" / "bench" / "baselines" / "a_mesh_v2_inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        for fam in FAMILIES:
            for seed in range(args.seeds):
                tag = f"{fam}-{seed}-clean"
                p = inputs / f"{tag}.stl"
                if not p.exists():
                    make_mesh_sample(seed, fam, "clean").mesh.export(str(p))
                items.append((tag, p))
        out_root = ROOT / "cadflash_out" / "bench" / "baselines" / f"{TOOL}_a_mesh_v2"
        bench = "a_mesh_v2 clean"
    else:
        ap.error("choose --real dev or --generated")
    print(f"baseline {TOOL} {version} on {bench}: {len(items)} files")
    t = time.perf_counter()
    rows = run_files(items, out_root, timeout_s=args.timeout, rerun=args.rerun, script_timeout_s=args.script_timeout,
                     keep_outputs=args.keep_outputs)
    if args.real:
        for r in rows:
            r["split"] = split_of.get(r.get("name"))
    s = summarize(rows)
    by_split = ({sp: summarize([r for r in rows if r.get("split") == sp]) for sp in ("dev", "test")
                 if any(r.get("split") == sp for r in rows)} if args.real else {})
    print(f"{TOOL} {version} {bench}: STEP written {s['step_ok']}/{s['n']}, success (IoU >= 0.97) "
          f"{s['success']}/{s['n']}, median IoU {s['median_volume_iou']}, median wall "
          f"{s['median_wall_ms']} ms (cold command), script written {s['script_ok']}/{s['n']}")
    if args.json:
        doc = {"baseline": TOOL, "version": version, "benchmark": bench,
               "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "timeout_s": args.timeout, "script_timeout_s": args.script_timeout, "rows": rows, "summary": s, "summary_by_split": by_split, "run_s": round(time.perf_counter() - t, 1),
               "note": "wall_ms is one cold `python -m mesh2cad.cli convert IN -o OUT.step`; other jobs may have "
                       "been running on the machine (provisional)"}
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
