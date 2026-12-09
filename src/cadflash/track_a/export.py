"""Write Track A outputs: program.json, model.py (CadQuery), model.scad (OpenSCAD), model.stl,
params.json (with a parameter table) and, when asked and CadQuery is installed, model.step.

model.stl comes from the exact manifold3d kernel when it is installed (watertight, smooth arcs);
otherwise it is the blocky mesh of the voxel grid. STEP needs CadQuery (decision 0007) and is
written by :func:`export_step`, which runs the generated ``model.py`` (so the STEP file is the
script's own solid). Decision 0031: STEP is timed apart from the rest of the export, and
``export_program(..., step=False)`` never imports CadQuery.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from ..core.dsl import program_to_json
from .codegen_cq import program_to_cadquery
from .codegen_scad import program_to_openscad

__all__ = ["export_program", "export_step", "run_cadquery_script", "exact_mesh", "write_stl", "find_openscad"]


def find_openscad() -> str | None:
    """The OpenSCAD binary: the environment variable ``CADFLASH_OPENSCAD``, then ``openscad`` on
    ``PATH``, then the standard install locations of the platform; ``None`` when not found."""
    env = os.environ.get("CADFLASH_OPENSCAD")
    if env:
        return env if Path(env).is_file() else None
    for name in ("openscad", "openscad-nightly"):
        hit = shutil.which(name)
        if hit:
            return hit
    cands = []
    if sys.platform.startswith("win"):
        for var in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
            base = os.environ.get(var)
            if base:
                cands += [Path(base) / "OpenSCAD" / "openscad.exe",
                          Path(base) / "OpenSCAD (Nightly)" / "openscad.exe"]
    elif sys.platform == "darwin":
        cands += [Path("/Applications/OpenSCAD.app/Contents/MacOS/OpenSCAD"),
                  Path.home() / "Applications" / "OpenSCAD.app" / "Contents" / "MacOS" / "OpenSCAD"]
    else:
        cands += [Path("/usr/bin/openscad"), Path("/usr/local/bin/openscad"), Path("/snap/bin/openscad"),
                  Path("/var/lib/flatpak/exports/bin/org.openscad.OpenSCAD")]
    for c in cands:
        if c.is_file():
            return str(c)
    return None


def run_cadquery_script(script: str):
    """Execute a generated script and return its ``result`` (needs cadquery)."""
    ns: dict = {"__name__": "cadflash_model"}
    exec(compile(script, "model.py", "exec"), ns)
    return ns["result"]


def exact_mesh(program):
    """Exact kernel mesh of ``program``, or ``None`` when manifold3d is missing or the solid is empty."""
    from .mesh_kernel import HAVE_MANIFOLD, program_to_trimesh

    if not HAVE_MANIFOLD or not program:
        return None
    mesh = program_to_trimesh(program)
    return mesh if len(mesh.faces) else None


def write_stl(path, vertices, faces) -> int:
    """Write a binary STL (float32, unit face normals); returns the number of triangles."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    tri = v[f]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    ln[ln == 0] = 1.0
    rec = np.zeros(len(f), dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"] = nrm / ln[:, None]
    rec["v"] = tri
    with open(path, "wb") as fh:
        fh.write(b"cadflash exact STL".ljust(80, b" "))
        fh.write(np.uint32(len(f)).tobytes())
        fh.write(rec.tobytes())
    return len(f)


def separate_touching(vertices, faces, eps: float | None = None):
    """Move apart vertices that the kernel keeps separate but that sit at the same float32
    position (pieces that touch along an edge or at a point). An STL reader merges vertices by
    position, which would join such pieces into a non-manifold edge that readers (manifold3d
    included) misread: on ``thingi_40631`` the read-back solid was 10% too large. Each copy moves
    ``eps`` mm (default ``max(1e-3, 1e-5 * max|coordinate|)``, far above float32 resolution)
    towards the mean of its neighbours, i.e. into its own piece. Returns ``(vertices, moved)``."""
    v = np.array(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(v) < 2 or len(f) == 0:
        return v, 0
    if eps is None:
        eps = max(1e-3, 1e-5 * float(np.abs(v).max()))
    q = v.astype(np.float32)
    _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    dup = np.flatnonzero(cnt[inv] > 1)
    if not len(dup):
        return v, 0
    # neighbour sums over the (directed) edges of the faces
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    is_dup = np.zeros(len(v), bool)
    is_dup[dup] = True
    m = is_dup[a]
    acc = np.zeros((len(v), 3))
    np.add.at(acc, a[m], v[b[m]])
    n = np.bincount(a[m], minlength=len(v)).astype(np.float64)
    d = acc[dup] / np.maximum(n[dup], 1.0)[:, None] - v[dup]
    ln = np.linalg.norm(d, axis=1)
    ok = ln > 0
    v[dup[ok]] += eps * d[ok] / ln[ok, None]
    return v, int(ok.sum())


def _exact_solid_mesh(program):
    """(vertices, faces) of the exact kernel solid, or None when manifold3d is missing or the
    solid is empty."""
    from .mesh_kernel import HAVE_MANIFOLD, program_to_manifold

    if not HAVE_MANIFOLD or not program:
        return None
    solid = program_to_manifold(program)
    if solid.is_empty():
        return None
    mesh = solid.to_mesh64()
    verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
    if not len(faces):
        return None
    verts, _ = separate_touching(verts, faces)
    return verts, faces


def export_step(program, out_dir, *, params=None, log=None) -> Path | None:
    """Run the generated CadQuery script of ``program`` and write ``model.step`` into ``out_dir``.

    Returns the path, or ``None`` (with a log message) when CadQuery is not installed or the
    script fails. ``params`` is the parameter table the script is written with (decision 0027),
    so the STEP file is the solid of the script a user would edit."""
    def _log(level, msg):
        if log is not None:
            log(level, msg)

    try:
        import cadquery as cq
    except ImportError:
        _log("info", "cadquery is not installed: STEP export skipped (pip install cadflash[cad] for STEP)")
        return None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        result = run_cadquery_script(program_to_cadquery(program, params=params))
        if result is None:
            _log("warning", "the program has no solid: STEP export skipped")
            return None
        path = out / "model.step"
        cq.exporters.export(result, str(path))
        return path
    except Exception as e:
        _log("warning", f"CadQuery STEP export failed ({type(e).__name__}: {e})")
        return None


def export_program(program, grid, origin, pitch, out_dir, log=None, *, step=True, params=None) -> dict:
    """Write the outputs of a program into ``out_dir`` and return ``{kind: path}``.

    Kinds: ``program``, ``cadquery``, ``scad``, ``stl``, ``params`` (with a table) and ``step``
    (when ``step`` is true and CadQuery is installed). ``step=False`` never imports CadQuery.
    ``grid``/``origin``/``pitch`` are only used for the blocky fallback STL when manifold3d is
    missing; ``grid`` may be ``None`` when manifold3d is installed."""
    def _log(level, msg):
        if log is not None:
            log(level, msg)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    (out / "program.json").write_text(program_to_json(program), encoding="utf-8")
    outputs["program"] = out / "program.json"
    if params is not None:
        (out / "params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")
        outputs["params"] = out / "params.json"
    (out / "model.py").write_text(program_to_cadquery(program, params=params), encoding="utf-8")
    outputs["cadquery"] = out / "model.py"
    (out / "model.scad").write_text(program_to_openscad(program, params=params), encoding="utf-8")
    outputs["scad"] = out / "model.scad"

    stl = out / "model.stl"
    mesh = None
    try:
        mesh = _exact_solid_mesh(program)
    except Exception as e:  # never lose the run's outputs over the STL
        _log("warning", f"exact kernel failed ({type(e).__name__}: {e}); writing the voxel mesh instead")
    if mesh is not None:
        n = write_stl(stl, *mesh)
        # manifold3d only returns closed, oriented 2-manifolds, so the mesh is watertight
        _log("info", f"model.stl: exact kernel mesh (manifold3d), {n} triangles, watertight=True")
        outputs["stl"] = stl
    elif grid is not None:
        from .mesh_kernel import HAVE_MANIFOLD
        from .voxelize import grid_to_blocky_mesh

        if not HAVE_MANIFOLD:
            _log("info", "manifold3d is not installed: model.stl is the blocky voxel mesh "
                         "(pip install cadflash[mesh] for an exact STL)")
        bm = grid_to_blocky_mesh(grid, origin, pitch)
        bm.export(str(stl))
        _log("info", f"model.stl: blocky voxel mesh, {len(bm.faces)} triangles")
        outputs["stl"] = stl
    else:
        _log("warning", "no exact solid and no voxel grid: model.stl not written")

    if step:
        path = export_step(program, out, params=params, log=log)
        if path is not None:
            outputs["step"] = path
    return outputs


# ---------------------------------------------------------------- measurements (docs/results/m2-D-kernel.md)

def _bench_programs():
    from .generator import FAMILIES, generate

    return {f"{f}-{s}": generate(s, f).program for f in FAMILIES for s in range(8)}


def _bench_export(out_dir: Path, repeats: int = 3) -> dict:
    """Median time of ``export_program(..., step=False)`` over the 48 clean generated parts."""
    import statistics
    import time

    progs = list(_bench_programs().values())
    for i, p in enumerate(progs[:3]):  # warm-up: imports and caches
        export_program(p, None, None, None, out_dir / f"warm{i}", step=False)
    ts = []
    for _ in range(repeats):
        for i, p in enumerate(progs):
            t = time.perf_counter()
            export_program(p, None, None, None, out_dir / f"part{i}", step=False)
            ts.append((time.perf_counter() - t) * 1000.0)
    ts.sort()
    return {"n": len(ts), "median_ms": statistics.median(ts), "p90_ms": ts[int(0.9 * len(ts))], "max_ms": ts[-1],
            "cadquery_imported": "cadquery" in sys.modules}


def _judge_program():
    """A 12-operation part: plate, two bosses, a pocket, eight holes (two of them sideways)."""
    from ..core.dsl import Action

    def ext(prof, z0, z1, mode="add"):
        return Action("extrude", {"plane": "XY", "profile": prof, "z0": z0, "z1": z1, "mode": mode})

    def hole(plane, cx, cy, r, z0=None, z1=None):
        p = {"plane": plane, "cx": cx, "cy": cy, "r": r}
        if z0 is not None:
            p["z0"], p["z1"] = z0, z1
        return Action("hole", p)

    return ([ext({"type": "rect", "cx": 0, "cy": 0, "w": 120, "h": 80}, 0, 10),
             ext({"type": "circle", "cx": 30, "cy": 0, "r": 15}, 10, 30),
             ext({"type": "rect", "cx": -30, "cy": 10, "w": 30, "h": 30, "corner_r": 4}, 10, 25),
             ext({"type": "rect", "cx": -30, "cy": 10, "w": 18, "h": 18}, 15, 26, "cut"),
             hole("XY", 30, 0, 6)] + [hole("XY", sx * 50, sy * 30, 3) for sx in (-1, 1) for sy in (-1, 1)]
            + [hole("XZ", -50, 5, 2.5), hole("YZ", 0, 5, 2.5), hole("XY", 0, -25, 4, 5, 10)])


def _bench_judge(n_variants: int = 60) -> dict:
    """``ExactJudge.iou`` on 12-operation programs against a target of about 5,000 triangles: the
    first call, then programs that differ in their last operation (the search's use)."""
    import statistics
    import time

    import numpy as np

    from ..core.dsl import Action
    from .mesh_kernel import ExactJudge, mesh_to_manifold, program_to_manifold, program_to_trimesh, volume_iou

    prog = _judge_program()
    seg = 40
    target = program_to_trimesh(prog, segments=seg)
    while len(target.faces) < 4800:
        seg += 4
        target = program_to_trimesh(prog, segments=seg)
    t = time.perf_counter()
    judge = ExactJudge(target)
    init_ms = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    judge.iou(prog)
    first_ms = (time.perf_counter() - t) * 1000.0
    rng = np.random.default_rng(0)
    ts, diffs = [], []
    tm = mesh_to_manifold(target)
    for k in range(n_variants):
        last = prog[-1].params
        p2 = prog[:-1] + [Action("hole", dict(last, r=float(round(rng.uniform(2, 6), 2)),
                                              cx=float(round(rng.uniform(-20, 20), 2))))]
        t = time.perf_counter()
        v = judge.iou(p2)
        ts.append((time.perf_counter() - t) * 1000.0)
        if k < 10:
            diffs.append(abs(v - volume_iou(program_to_manifold(p2), tm)))
    scratch = []
    for _ in range(10):
        t = time.perf_counter()
        volume_iou(program_to_manifold(prog), tm)
        scratch.append((time.perf_counter() - t) * 1000.0)
    ts.sort()
    return {"target_triangles": int(len(target.faces)), "ops": len(prog), "init_ms": init_ms, "first_ms": first_ms,
            "n": len(ts), "median_ms": statistics.median(ts), "p90_ms": ts[int(0.9 * len(ts))],
            "max_abs_diff_vs_volume_iou": max(diffs), "volume_iou_from_scratch_median_ms": statistics.median(scratch)}


def _verify(kind: str, out_dir: Path) -> dict:
    """STEP or OpenSCAD volume versus the kernel (256 segments) on the 48 generated parts and on
    the hand-written programs of ``tests/track_a/test_export_m2.py`` when that file is present."""
    import importlib.util
    import statistics

    from .mesh_kernel import program_to_manifold

    progs = dict(_bench_programs())
    here = Path(__file__).resolve().parents[3] / "tests" / "track_a" / "test_export_m2.py"
    if here.exists():
        spec = importlib.util.spec_from_file_location("_m2_shared", here)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        progs.update(mod.OP_CASES)
    rows = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "step":
        import cadquery as cq

        for name, p in progs.items():
            path = export_step(p, out_dir / name)
            back = cq.importers.importStep(str(path)).solids().vals()
            k = program_to_manifold(p, segments=256).volume()
            rows[name] = {"solids": len(back), "valid": all(s.isValid() for s in back),
                          "rel": abs(sum(s.Volume() for s in back) - k) / k}
    else:
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        import trimesh

        exe = find_openscad()
        if exe is None:
            raise SystemExit("OpenSCAD not found (set CADFLASH_OPENSCAD)")

        def one(name):
            d = out_dir / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "model.scad").write_text(program_to_openscad(progs[name]), encoding="utf-8")
            subprocess.run([exe, "-o", str(d / "model.stl"), str(d / "model.scad")], capture_output=True, check=True)
            m = trimesh.load(str(d / "model.stl"), force="mesh")
            k = program_to_manifold(progs[name], segments=256).volume()
            return name, {"watertight": bool(m.is_watertight), "rel": abs(m.volume - k) / k}

        with ThreadPoolExecutor(8) as pool:
            rows = dict(pool.map(one, list(progs)))
    rels = [r["rel"] for r in rows.values()]
    return {"n": len(rows), "max_rel": max(rels), "median_rel": statistics.median(rels),
            "worst": max(rows, key=lambda k: rows[k]["rel"]),
            "all_one_valid_solid": all(r.get("solids", 1) == 1 and r.get("valid", True) for r in rows.values()),
            "all_watertight": all(r.get("watertight", True) for r in rows.values())}


if __name__ == "__main__":  # pragma: no cover - measurement commands
    import argparse

    ap = argparse.ArgumentParser(description="cadflash Track A export measurements (M2, package D)")
    ap.add_argument("what", choices=["export", "judge", "step", "scad"])
    ap.add_argument("--out", default="cadflash_out/m2-D")
    a = ap.parse_args()
    out = Path(a.out)
    if a.what == "export":
        res = _bench_export(out / "export")
    elif a.what == "judge":
        res = _bench_judge()
    else:
        res = _verify(a.what, out / a.what)
    print(json.dumps(res, indent=1, default=float))
