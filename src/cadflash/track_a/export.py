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

__all__ = ["export_program", "export_step", "run_cadquery_script", "exact_mesh", "write_stl", "find_openscad",
           "separate_touching", "weld_short_edges"]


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


def _weld_tolerance(v: np.ndarray) -> float:
    """Distance under which STL readers may merge two vertices: trimesh merges within 1e-8 mm,
    other readers at float32 resolution (about 6e-8 of the coordinate)."""
    return max(1e-6, 1e-7 * float(np.abs(v).max())) if len(v) else 1e-6


def _near_groups(v: np.ndarray, tol: float) -> np.ndarray:
    """Labels of vertices joined when they lie within ``tol / 2`` of each other along every axis
    (cells of size ``tol`` on the 8 grids offset by 0 or half a cell per axis), plus any equal
    float32 positions. Plain numpy: no scipy import on a cold command."""
    from .labels import graph_components

    n = len(v)
    a_parts, b_parts = [], []
    keys = [v.astype(np.float32).view(np.uint32).astype(np.int64)]
    base = v / tol
    for off in range(8):
        shift = np.array([(off >> k) & 1 for k in range(3)], dtype=np.float64) * 0.5
        keys.append(np.floor(base + shift).astype(np.int64))
    for key in keys:  # rows with equal keys: neighbours in lexicographic order are joined
        order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
        ks = key[order]
        same = np.flatnonzero(np.all(ks[1:] == ks[:-1], axis=1))
        if len(same):
            a_parts.append(order[same])
            b_parts.append(order[same + 1])
    if not a_parts:
        return np.arange(n)
    return graph_components(n, np.concatenate(a_parts), np.concatenate(b_parts))[1]


def _open_vertices(f: np.ndarray) -> np.ndarray:
    """Vertices on directed edges that occur more than once or whose reverse does not occur once
    (empty for a closed oriented 2-manifold by index)."""
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = int(f.max()) + 1
    fwd = d[:, 0] * n + d[:, 1]
    u, c = np.unique(fwd, return_counts=True)
    rev = d[:, 1] * n + d[:, 0]
    pos = np.searchsorted(u, rev)
    pos = np.minimum(pos, len(u) - 1)
    ok_rev = (u[pos] == rev) & (c[pos] == 1)
    ok_fwd = c[np.searchsorted(u, fwd)] == 1
    bad = ~(ok_rev & ok_fwd)
    return np.unique(d[bad].reshape(-1))


def _closed_oriented(f: np.ndarray) -> bool:
    """Every directed edge occurs once and its reverse occurs once: a closed oriented 2-manifold
    by index."""
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = int(f.max()) + 1
    fwd = d[:, 0] * n + d[:, 1]
    rev = d[:, 1] * n + d[:, 0]
    if len(np.unique(fwd)) != len(fwd):
        return False
    return bool(np.array_equal(np.sort(fwd), np.sort(rev)))


_WELD_ROUNDS = 16  # rounds of the weld that leave out the groups at broken edges


def _collapse(f: np.ndarray, label: np.ndarray) -> np.ndarray | None:
    """Faces with every vertex replaced by its group's label, degenerate ones dropped; ``None``
    when nothing would be left."""
    g = label[f]
    nf = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 2] != g[:, 0])]
    return nf if len(nf) else None


def _drop_slivers(v: np.ndarray, f: np.ndarray, tol: float) -> np.ndarray:
    """Faces of ``f`` without its closed pieces that are thinner than ``tol`` on average
    (|volume| <= tol * area / 2): manifold3d can leave pieces of zero volume (two triangles fans
    about 1e-9 mm apart) where a cut grazes a face; no reader can keep them closed and they hold
    no volume. Nothing is dropped when every piece is such a sliver."""
    from .labels import graph_components

    n, label = graph_components(len(v), np.concatenate([f[:, 0], f[:, 1]]), np.concatenate([f[:, 1], f[:, 2]]))
    if n < 2:
        return f
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    tl = label[f[:, 0]]
    vol = np.abs(np.bincount(tl, weights=np.einsum("ij,ij->i", a, np.cross(b, c)), minlength=n)) / 6.0
    area = np.bincount(tl, weights=np.linalg.norm(cr, axis=1), minlength=n) / 2.0
    thin = vol <= 0.5 * tol * area
    present = np.bincount(tl, minlength=n) > 0
    if not np.any(thin & present) or np.all(thin | ~present):
        return f
    return f[~thin[tl]]


def _caps(v: np.ndarray, f: np.ndarray, tol: float):
    """``(face, k)`` of the cap triangles: corner ``k`` lies within ``tol`` of the opposite edge
    and projects inside it."""
    out = []
    for k in range(3):
        a, b, c = v[f[:, (k + 1) % 3]], v[f[:, (k + 2) % 3]], v[f[:, k]]
        ab = b - a
        ll = np.einsum("ij,ij->i", ab, ab)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.einsum("ij,ij->i", c - a, ab) / ll
            h = np.linalg.norm(np.cross(ab, c - a), axis=1) / np.sqrt(ll)
        hit = np.flatnonzero((ll > 0) & (h < tol) & (t > 0) & (t < 1))
        out += [(int(i), k) for i in hit]
    return out


def _flip_caps(v: np.ndarray, f: np.ndarray, tol: float, passes: int = 8) -> np.ndarray:
    """Remove cap triangles of a closed oriented mesh by edge flips: cap ``(c, a, b)`` with ``c``
    on edge ``ab`` and its neighbour ``(b, a, d)`` become ``(c, a, d)`` and ``(c, d, b)`` (the
    shape moves by less than ``tol``). A flip that would create an existing edge or a new cap is
    skipped."""
    f = f.copy()
    for _ in range(passes):
        caps = _caps(v, f, tol)
        if not caps:
            break
        owner = {}
        for i, tri in enumerate(f.tolist()):
            for k in range(3):
                owner[(tri[k], tri[(k + 1) % 3])] = i
        done = set()
        flipped = 0
        for i, k in caps:
            if i in done:
                continue
            c, a, b = int(f[i, k]), int(f[i, (k + 1) % 3]), int(f[i, (k + 2) % 3])
            j = owner.get((b, a))
            if j is None or j in done:
                continue
            d = [x for x in f[j].tolist() if x not in (a, b)]
            if len(d) != 1 or d[0] == c or (c, d[0]) in owner or (d[0], c) in owner:
                continue
            d = d[0]
            new = np.array([[c, a, d], [c, d, b]], dtype=np.int64)
            if _caps(v, new, tol) or np.any(np.linalg.norm(np.cross(v[new[:, 1]] - v[new[:, 0]],
                                                                    v[new[:, 2]] - v[new[:, 0]]), axis=1) <= 0):
                continue
            f[i], f[j] = new
            for tri, idx in ((new[0], i), (new[1], j)):
                for m in range(3):
                    owner[(int(tri[m]), int(tri[(m + 1) % 3]))] = idx
            for key in ((a, b), (b, a)):
                owner.pop(key, None)
            done.update((i, j))
            flipped += 1
        if not flipped:
            break
    return f


def weld_short_edges(vertices, faces, tol: float | None = None):
    """Collapse the edges of a closed mesh that are shorter than ``tol`` (default: the reader
    merge distance of :func:`_weld_tolerance`). manifold3d leaves edges of about 1e-9 mm where an
    intersection lands next to an existing vertex; an STL reader that merges vertices within a
    tolerance (trimesh: 1e-8 mm) collapses them itself, but without removing the zero-area
    triangles, so its mesh is no longer watertight. Collapsing them here keeps the written mesh
    closed for every reader; the surface moves by less than ``tol``.

    Each group of vertices joined by short edges goes to its lowest index. All groups are
    collapsed together; where that breaks the closed oriented 2-manifold (index) structure, the
    groups at the broken edges are left as they are and the rest is collapsed again.
    Closed pieces thinner than ``tol`` (zero-volume slivers, :func:`_drop_slivers`) are removed
    first. Last, cap triangles (a vertex within ``tol`` of the opposite edge, which float32
    coordinates turn into zero-area triangles) are removed by flipping that edge
    (:func:`_flip_caps`): manifold3d re-triangulates zero-area triangles when it reads a mesh and
    can change the solid doing so (+0.5% volume on one real result). A mesh that is not closed and
    oriented to begin with is returned unchanged. Returns
    ``(vertices, faces, collapsed)``; ``collapsed`` counts the vertices removed."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(f) == 0:
        return v, f, 0
    tol = _weld_tolerance(v) if tol is None else float(tol)
    if not _closed_oriented(f):
        return v, f, 0
    from .labels import graph_components

    f = _drop_slivers(v, f, tol)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    short = e[np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) < tol]
    if not len(short):
        return _compact(v, _flip_caps(v, f, tol))
    n_comp, comp = graph_components(len(v), short[:, 0], short[:, 1])
    rep = np.full(n_comp, len(v), dtype=np.int64)
    np.minimum.at(rep, comp, np.arange(len(v)))
    # Collapse every group at once; where that breaks the closed oriented structure (two groups
    # on one triangle, a group whose collapse folds the surface), leave the groups at the broken
    # edges uncollapsed and try again: joint collapses (both ends of a sliver wall) stay together.
    groups = np.flatnonzero(np.bincount(comp) > 1)
    active = np.zeros(n_comp, dtype=bool)
    active[groups] = True
    for _ in range(_WELD_ROUNDS):
        label = np.where(active[comp], rep[comp], np.arange(len(v)))
        nf = _collapse(f, label)
        bad = None if nf is None else _open_vertices(nf)
        if bad is not None and not len(bad):
            break
        if bad is None:  # nothing left: undo everything
            active[:] = False
            continue
        hit = np.unique(comp[bad])
        if not np.any(active[hit]):
            active[:] = False
            continue
        active[hit] = False
    else:
        nf = f
    return _compact(v, _flip_caps(v, nf, tol))


def _compact(v: np.ndarray, f: np.ndarray):
    """``(used vertices, faces renumbered, vertices removed)``."""
    used = np.unique(f)
    if len(used) == len(v):
        return v, f, 0
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return v[used], remap[f], len(v) - len(used)


def separate_touching(vertices, faces, eps: float | None = None, tol: float | None = None):
    """Move apart vertices that the kernel keeps separate but that an STL reader would merge:
    the same float32 position, or closer than ``tol`` (default :func:`_weld_tolerance`; pieces
    that touch along an edge or at a point). A reader that merges them would join such pieces
    into a non-manifold edge that readers (manifold3d included) misread: on ``thingi_40631`` the
    read-back solid was 10% too large. Each copy moves ``eps`` mm (default
    ``max(1e-3, 1e-5 * max|coordinate|)``, far above float32 resolution) towards the mean of its
    neighbours, i.e. into its own piece. Returns ``(vertices, moved)``."""
    v = np.array(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(v) < 2 or len(f) == 0:
        return v, 0
    if eps is None:
        eps = max(1e-3, 1e-5 * float(np.abs(v).max()))
    inv = _near_groups(v, _weld_tolerance(v) if tol is None else float(tol))
    cnt = np.bincount(inv)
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
    verts, faces, _ = weld_short_edges(verts, faces)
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
