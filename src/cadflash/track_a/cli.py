"""Track A commands: ``convert`` (alias ``mesh2cad``), batch conversion of a folder, and the ``demo a``
runner.

``run_mesh2cad`` is the pipeline around the loop (plan M2, package C): load (numpy STL reader),
repair, pick a body, align and put the part in its canonical pose, choose the voxel resolution from
the part (``--res auto``), run the loop, snap, clean up, build the parameter table, export, accept by
the exact kernel IoU (decision 0024), rerun at a higher resolution when the voxel and the exact
IoU disagree, write STEP outside the timed path (decision 0031) and write ``summary.json``.
Heavy modules (trimesh, CadQuery) are imported only where they are needed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

__all__ = ["register", "run_demo", "run_mesh2cad", "convert_folder", "make_policy", "format_timings",
           "load_profile", "DEFAULT_IOU_DONE", "AUTO_MAX_PASSES", "AUTO_BUDGET_MS", "GAP_TRIGGER"]

# The env's own default is 0.985 (SPEC 2.3). The CLI asks for more: at 0.985 small holes are often
# left out because the remaining gain is below the threshold, which reads as a wrong part. The loop
# still stops earlier when no candidate gains more than eps.
DEFAULT_IOU_DONE = 0.998
AUTO_MAX_PASSES = 3  # --res auto: at most this many passes ...
AUTO_BUDGET_MS = 6000.0  # ... and no new pass when it is expected to end after this (ms from the first)
GAP_TRIGGER = 0.01  # a pass whose voxel IoU exceeds its exact IoU by more than this is rerun higher
TIE_IOU = 1e-4  # passes whose exact IoU differ by at most this are a tie (fewer operations wins)
FILE_GAP = 1e-3  # model.stl and the program disagree by more than this: say so in the summary
UNIT_NOTE_MIN, UNIT_NOTE_MAX = 5.0, 2000.0  # decision 0034: outside this box size, warn about units

_SEARCH_DEFAULTS = {"beam": 1, "depth": 2, "hints": None, "min_feature": None, "ranker": None}


def _accepts(cls, name: str) -> bool:
    import inspect

    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def make_policy(name: str = "search", **kw):
    """Policy factory (contracts C2, K7). ``"search"`` -> ``GreedyResidualPolicy(**kw)``; keyword
    arguments equal to the contract defaults (``beam=1``, ``depth=2``, ``hints=None``,
    ``min_feature=None``, ``ranker=None``) are not passed, and ``min_feature`` / ``ranker`` are dropped
    when the installed policy does not take them, so the call also works with an older policy.
    Any other name is looked up in ``cadflash.model.neural_policy`` (``make_policy(name, **kw)``
    there if it exists, else a class whose ``name`` attribute matches)."""
    if name == "search":
        from .search_policy import GreedyResidualPolicy

        kw = {k: v for k, v in kw.items() if not (k in _SEARCH_DEFAULTS and v == _SEARCH_DEFAULTS[k])}
        for k in ("min_feature", "ranker"):
            if k in kw and not _accepts(GreedyResidualPolicy, k):
                kw.pop(k)
        return GreedyResidualPolicy(**kw)
    kw = {k: v for k, v in kw.items() if not (k in ("min_feature", "ranker") and v is None)}
    try:
        from ..model import neural_policy as npol
    except ImportError as e:
        raise ValueError(f"unknown policy {name!r}: only 'search' is available ({e})") from e
    factory = getattr(npol, "make_policy", None)
    if callable(factory):
        return factory(name, **kw)
    for obj in vars(npol).values():
        if isinstance(obj, type) and getattr(obj, "name", None) == name:
            return obj(**kw)
    names = sorted({getattr(o, "name") for o in vars(npol).values() if isinstance(o, type) and hasattr(o, "name")})
    raise ValueError(f"unknown policy {name!r} (choose search or one of {names})")


class _Recorder:
    """Policy proxy that keeps the last decision (for the policy's ``unexplained``, contract K6)."""

    def __init__(self, policy):
        self._policy = policy
        self.last = None

    def decide(self, obs):
        d = self._policy.decide(obs)
        self.last = d
        return d

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._policy, name)


def _policy_unexplained(rec) -> dict | None:
    d = getattr(rec, "last", None)
    if d is None:
        return None
    info = getattr(d, "info", None)
    if isinstance(info, dict) and isinstance(info.get("unexplained"), dict):
        return info["unexplained"]
    meta = getattr(getattr(d, "chosen", None), "meta", None) or {}
    u = meta.get("unexplained")
    return u if isinstance(u, dict) else None


def _run(env, policy, out_dir: Path, max_steps: int) -> dict:
    from ..core.events import TraceWriter
    from ..core.loop import run_loop

    out_dir.mkdir(parents=True, exist_ok=True)
    policy = make_policy(policy) if isinstance(policy, str) else policy
    with TraceWriter(out_dir / "trace.jsonl", track="a") as tw:
        env.log = lambda level, msg: tw.emit("log", {"level": level, "msg": msg})
        t = time.perf_counter()
        res = run_loop(env, policy, tw, max_steps=max_steps, out_dir=out_dir)
        res = dict(res)
        res["wall_ms"] = (time.perf_counter() - t) * 1000.0
    res["trace"] = str(out_dir / "trace.jsonl")
    res["executor_op_ms"] = env.executor.op_ms()
    return res


def run_demo(seed: int, out_dir, policy: str = "search", family: str | None = None, max_steps: int = 32,
             iou_done: float = DEFAULT_IOU_DONE) -> dict:
    from .env import MeshToCadEnv
    from .generator import generate

    t = time.perf_counter()
    smp = generate(seed, family)
    gen_ms = (time.perf_counter() - t) * 1000.0
    env = MeshToCadEnv(
        smp.target_grid, smp.origin, smp.pitch,
        input_info={"kind": "generated", "family": smp.family, "seed": int(seed), "gen_ms": round(gen_ms, 3),
                    "ground_truth_ops": len(smp.program)},
        config={"family": smp.family}, iou_done=iou_done,
    )
    res = _run(env, policy, Path(out_dir), max_steps)
    res["family"] = smp.family
    return res


def _preload() -> None:
    """Import the modules the mesh pipeline needs, so ``total_ms`` measures the work and not the
    one-off Python imports (reported separately as ``import_ms``). Neither trimesh nor CadQuery is
    among them (cold start, plan M2)."""
    from ..core import events, loop  # noqa: F401
    from . import align, env, export, search_policy, stl_io, voxelize  # noqa: F401

    for name in ("mesh_hints", "mesh_kernel", "simplify", "annotate", "params", "cleanliness"):
        try:
            __import__(f"{__package__}.{name}")
        except ImportError:
            pass


# ---------------------------------------------------------------- profile (contract K8)

def load_profile(path) -> dict:
    """A personal profile (``cadflash learn``): ``cadflash.model.profile.load_profile`` when it
    exists, else the JSON file. ``ranker`` is resolved against the profile's folder."""
    p = Path(path)
    try:
        from ..model.profile import load_profile as _lp
    except ImportError:
        _lp = None
    prof = dict(_lp(p)) if _lp is not None else json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(prof, dict):
        raise ValueError(f"{p.name}: a profile is a JSON object")
    pref = prof.get("preferred") or {}
    if not isinstance(pref, dict):
        raise ValueError(f"{p.name}: 'preferred' must be an object")
    prof["preferred"] = {k: [float(x) for x in (pref.get(k) or []) if isinstance(x, (int, float))]
                         for k in ("diameter", "depth", "fillet_r", "length")}
    rk = prof.get("ranker")
    if rk:
        rp = Path(rk)
        prof["_ranker_path"] = str(rp if rp.is_absolute() else p.parent / rp)
    return prof


def _load_ranker(path: str | None, notes: list):
    if not path:
        return None
    try:
        from ..model.ranker import load_ranker
    except ImportError:
        notes.append("profile names a ranker but cadflash.model.ranker is not available: ranker not used")
        return None
    try:
        return load_ranker(path)
    except Exception as e:
        notes.append(f"ranker not loaded ({type(e).__name__}: {e})")
        return None


# ---------------------------------------------------------------- resolution from the part

def _thinnest_wall(prep) -> tuple[float | None, str]:
    """``mesh_hints.thinnest_wall`` (package B, contract K13) when it exists, else our own estimate
    from the mesh's axis-aligned faces."""
    bounds = prep.info["bounds"]
    try:
        from .mesh_hints import thinnest_wall
    except ImportError:
        thinnest_wall = None
    if thinnest_wall is not None and prep.hints is not None:
        try:
            w = thinnest_wall(prep.hints, bounds)
            return (None if w is None else float(w)), "mesh_hints"
        except Exception:
            pass
    from .voxelize import thinnest_wall_estimate

    try:
        return thinnest_wall_estimate(prep.mesh), "estimate"
    except Exception:
        return None, "none"


def _next_res(r: int):
    from .voxelize import RES_LADDER

    higher = [x for x in RES_LADDER if x > r]
    return higher[0] if higher else None


def _move_pass(src: Path, dst: Path) -> None:
    import os
    import shutil

    for f in src.iterdir():
        if f.is_file():
            os.replace(f, dst / f.name)
    shutil.rmtree(src, ignore_errors=True)


def _convert_prepared(prep, out_dir: Path, *, res, max_steps, policy, iou_done, beam, depth, step, cleanup,
                      min_feature, simplify_budget, preferred, ranker, time_budget_ms, t0, import_ms, notes,
                      config_extra) -> dict:
    """Passes at one or more resolutions, STEP, cleanliness and summary.json for one prepared part."""
    from .env import SUCCESS_IOU, MeshToCadEnv, default_min_feature
    from .voxelize import RES_LADDER, resolution_for_wall

    out_dir.mkdir(parents=True, exist_ok=True)
    bounds = prep.info["bounds"]
    mf = float(min_feature) if min_feature is not None else default_min_feature(bounds)
    finish_opts = {"cleanup": bool(cleanup), "min_feature": mf, "simplify_budget": float(simplify_budget),
                   "preferred": preferred}
    auto = isinstance(res, str)
    wall, wall_src = (None, "n/a")
    if auto:
        wall, wall_src = _thinnest_wall(prep)
        r = resolution_for_wall(wall, bounds)
    else:
        r = int(res)

    def new_policy():
        if not isinstance(policy, str):
            return policy
        return make_policy(policy, beam=beam, depth=depth, min_feature=mf, ranker=ranker)

    passes, runs = [], []
    t_first = time.perf_counter()
    skipped: list = []
    while True:
        pdir = out_dir if not runs else out_dir / f".pass-{r}"
        if pdir.exists() and pdir != out_dir:
            import shutil

            shutil.rmtree(pdir, ignore_errors=True)
        tp = time.perf_counter()
        env = MeshToCadEnv.from_prepared(prep, res=r, iou_done=iou_done, finish_options=finish_opts)
        rec = _Recorder(new_policy())
        out = _run(env, rec, pdir, max_steps)
        prog_exact = env.final_info.get("exact_iou")
        # the written model.stl, read back as any reader sees it, is what is accepted (decision 0024):
        # it is the file the user gets and the one every benchmark scores
        rm = _read_result_mesh(pdir / "model.stl")
        file_exact, file_method = _stl_readback_iou(rm, env)
        exact = round(file_exact, 6) if file_exact is not None else prog_exact
        ms = (time.perf_counter() - tp) * 1000.0
        vox = float((out.get("metrics") or {}).get("iou", 0.0))
        p = {"res": int(r), "exact_iou": exact, "voxel_iou": round(vox, 6),
             "iou_method": file_method or env.final_info.get("iou_method"), "ops": len(out.get("program") or []),
             "loop_status": out.get("status"), "ms": round(ms, 1)}
        if prog_exact is not None and exact is not None and abs(exact - prog_exact) > FILE_GAP:
            p["program_exact_iou"] = prog_exact
        passes.append(p)
        runs.append((env, out, pdir, rec, rm, prog_exact))
        if not auto or len(runs) >= AUTO_MAX_PASSES:
            break
        bad = exact is None or exact < SUCCESS_IOU or (vox - exact) > GAP_TRIGGER
        if not bad:
            break
        # next: one step up the ladder from the highest resolution tried; when that is not possible
        # (top of the ladder, or over the time budget) and the first pass was above the ladder's
        # base, the base resolution once (cheap, and the search is at its best there)
        tried = {q["res"] for q in passes}
        cands = [c for c in (_next_res(max(tried)), RES_LADDER[0]) if c is not None and c not in tried]
        elapsed = (time.perf_counter() - t_first) * 1000.0
        chosen = None
        for c in cands:
            est = ms * (c / r) ** 2
            if elapsed + est <= time_budget_ms:
                chosen = c
                break
            skipped.append({"res": int(c), "reason": f"expected to end after {time_budget_ms:.0f} ms "
                                                     f"({elapsed:.0f} ms so far, about {est:.0f} ms more)"})
        if chosen is None:
            break
        r = chosen

    def key(i):
        p = passes[i]
        e = p["exact_iou"] if p["exact_iou"] is not None and p["loop_status"] != "failed" else -1.0
        return e, p["ops"]

    best = 0
    for i in range(1, len(passes)):
        eb, ob = key(best)
        ei, oi = key(i)
        if ei > eb + TIE_IOU or (abs(ei - eb) <= TIE_IOU and oi < ob):
            best = i
    for i, (_, _, pdir, _, _, _) in enumerate(runs):
        if i == best or pdir == out_dir:
            continue
        import shutil

        shutil.rmtree(pdir, ignore_errors=True)
    if runs[best][2] != out_dir:
        _move_pass(runs[best][2], out_dir)
    env, out, _, rec, result_mesh, prog_exact = runs[best]
    for i, p in enumerate(passes):
        p["kept"] = i == best
    total_ms = (time.perf_counter() - t0) * 1000.0  # STEP and the cleanliness report are not in it
    fi = env.finish_info
    ft = fi.get("timings", {})
    program = env.program()
    exact = passes[best]["exact_iou"]
    loop_status = out.get("status")
    if loop_status == "failed":
        status = "failed"
    elif exact is not None and exact >= SUCCESS_IOU:
        status = "converged"
    else:
        status = "approximate"

    # ---- STEP, outside the timed path (decision 0031)
    outputs = dict(out.get("outputs") or {})
    step_ms, step_note = None, None
    if step and status != "failed" and program:
        t = time.perf_counter()
        step_note = _write_step(program, out_dir, fi.get("params_table"))
        step_ms = (time.perf_counter() - t) * 1000.0
        if (out_dir / "model.step").exists():
            outputs["step"] = "model.step"

    # ---- the written model.stl was read back in its pass (float32, vertices merged, as any reader
    # sees it). Faces of different operations closer than float32 resolution, or bodies that only
    # touch, become one non-manifold surface on reading, so the file can score lower than the
    # program; the accepted IoU is the file's and the summary says when the two differ.
    if prog_exact is not None and exact is not None and abs(exact - prog_exact) > FILE_GAP:
        notes.append(f"model.stl as written scores IoU {exact:.4f} against the input, the program itself "
                     f"{prog_exact:.4f}: faces that nearly coincide or bodies that only touch become one "
                     f"surface when the file is read; the file's IoU is the result")

    # ---- cleanliness report (package A, contract K1), also outside total_ms. The faces, bodies and
    # sliver triangles are read from model.stl as written (``result_mesh``), which also keeps
    # trimesh (about 1.5 s to import) out of the command.
    clean, clean_line, clean_ms = None, None, None
    if program:
        try:
            from .cleanliness import cleanliness_report, format_cleanliness
        except ImportError:
            cleanliness_report = format_cleanliness = None
        if cleanliness_report is not None:
            t = time.perf_counter()
            try:
                import inspect

                from .env import jsonable_tree

                ckw = {"min_feature": mf, "input_bodies": 1}
                if result_mesh is not None and "result_mesh" in inspect.signature(cleanliness_report).parameters:
                    ckw["result_mesh"] = result_mesh
                clean = jsonable_tree(cleanliness_report(program, env.mesh, **ckw))
                clean_line = format_cleanliness(clean)
            except Exception as e:
                notes.append(f"cleanliness report failed ({type(e).__name__}: {e})")
                clean = None
            clean_ms = (time.perf_counter() - t) * 1000.0

    # ---- unexplained (contract K6): exact boxes > the policy's > our voxel estimate; outside total_ms
    t = time.perf_counter()
    from .env import jsonable_tree, residual_regions

    unexplained = residual_regions(env, program) if program else None
    if unexplained is None or unexplained.get("method") != "exact":
        pu = _policy_unexplained(rec)
        if pu:
            unexplained = dict(jsonable_tree(pu), method=pu.get("method", "policy"))
    residual_ms = (time.perf_counter() - t) * 1000.0

    tm = env.input_info["timings"]
    out["status"] = status
    out["loop_status"] = loop_status
    out["exact_iou"] = exact
    out["voxel_iou"] = fi.get("voxel_iou")
    out["iou_method"] = passes[best]["iou_method"]
    out["res_used"] = passes[best]["res"]
    out["passes"] = passes
    out["load_ms"] = tm["load_ms"] + tm["repair_ms"]
    out["repair_ms"] = tm["repair_ms"]
    out["align_ms"] = tm["align_ms"]
    out["voxelize_ms"] = tm["voxelize_ms"]
    out["hints_ms"] = tm["hints_ms"]
    finish_ms = sum(float(ft.get(k, 0.0)) for k in ("snap_ms", "cleanup_ms", "params_ms", "export_ms", "exact_ms"))
    out["cleanup_ms"] = float(ft.get("cleanup_ms", 0.0))
    out["export_ms"] = finish_ms - out["cleanup_ms"]
    out["loop_ms"] = max(out["wall_ms"] - finish_ms, 0.0)
    out["passes_ms"] = float(sum(p["ms"] for p in passes))
    out["total_ms"] = total_ms
    out["import_ms"] = import_ms
    if step_ms is not None:
        out["step_ms"] = step_ms
    out["frame"] = env.frame()
    out["outputs"] = outputs
    out["input"] = {k: env.input_info.get(k) for k in ("path", "triangles", "watertight", "repair", "align", "bounds",
                                                       "scale", "bodies") if k in env.input_info}

    summary = {k: out.get(k) for k in ("status", "loop_status", "steps", "metrics", "outputs", "frame", "input")}
    summary.update(exact_iou=exact, voxel_iou=out["voxel_iou"], iou_method=out["iou_method"],
                   program_exact_iou=prog_exact, res_used=out["res_used"], passes=passes)
    out["program_exact_iou"] = prog_exact
    if auto:
        summary["res_auto"] = {"thinnest_wall_mm": None if wall is None else round(float(wall), 4),
                               "wall_source": wall_src, "first_res": passes[0]["res"]}
        if skipped:
            summary["res_auto"]["skipped"] = skipped
    timings = {k: round(float(out[k]), 3) for k in _STAGE_KEYS + ("repair_ms", "import_ms", "cleanup_ms",
                                                                     "passes_ms")}
    for k in ("snap_ms", "params_ms", "exact_ms"):
        if k in ft:
            timings[k] = round(float(ft[k]), 3)
    if step_ms is not None:
        timings["step_ms"] = round(step_ms, 3)
    if clean_ms is not None:
        timings["cleanliness_ms"] = round(clean_ms, 3)
    timings["unexplained_ms"] = round(residual_ms, 3)
    summary["timings"] = timings
    summary.update({k: timings[k] for k in _STAGE_KEYS})
    bodies = env.input_info.get("bodies")
    if bodies is not None:
        summary["bodies"] = bodies
    if clean is not None:
        summary["cleanliness"] = clean
    if fi.get("cleanup") is not None:
        summary["cleanup"] = fi["cleanup"]
        summary["removed_small"] = fi["cleanup"].get("removed_small", []) if isinstance(fi["cleanup"], dict) else []
    elif fi.get("cleanup_note") or fi.get("cleanup_error"):
        summary["cleanup"] = {"note": fi.get("cleanup_note") or fi.get("cleanup_error")}
    if unexplained is not None:
        summary["unexplained"] = unexplained
    if "params" in outputs:
        summary["params"] = outputs["params"]
    if step_note:
        summary["step_note"] = step_note
    summary["config"] = {"res": res if auto else int(res), "max_steps": max_steps,
                         "policy": getattr(rec, "name", str(policy)), "iou_done": iou_done,
                         "align": bool(env.aligned), "beam": beam, "depth": depth, "min_feature": round(mf, 4),
                         "simplify_budget": simplify_budget, "cleanup": bool(cleanup), "step": bool(step),
                         **config_extra}
    if notes:
        summary["notes"] = list(notes)
    if out.get("error"):
        summary["error"] = out["error"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    out["summary"] = str(out_dir / "summary.json")
    out["cleanliness"] = clean
    out["cleanliness_line"] = clean_line
    out["notes"] = list(notes)
    out["trace"] = str(out_dir / "trace.jsonl")
    return out


def _read_result_mesh(path: Path):
    """The written model.stl as a light :class:`stl_io.Mesh` with merged vertices, or None."""
    try:
        from .env import _merge_vertices
        from .stl_io import Mesh, read_stl

        if not path.exists():
            return None
        v, f = read_stl(path)
        if len(f) == 0:
            return None
        return Mesh(*_merge_vertices(v, f))
    except Exception:
        return None


def _stl_readback_iou(result_mesh, env) -> tuple[float | None, str | None]:
    """IoU of the written STL file (float32 as stored, see :func:`_read_result_mesh`) against the
    env's target mesh, measured as ``metrics.mesh_volume_iou`` measures it: exact booleans when both
    are valid manifolds (``"exact"``), else both voxelised at 128^3 in one frame (``"voxel128"``).
    ``(None, None)`` when there is no file, no target or no manifold3d."""
    if result_mesh is None or env.mesh is None:
        return None, None
    try:
        from . import mesh_kernel as mk

        if not getattr(mk, "HAVE_MANIFOLD", False):
            return None, None
        cache = env.target_cache
        if "target_solid" not in cache:
            cache["target_solid"] = mk.mesh_to_manifold(env.mesh)
        got = mk.mesh_to_manifold(result_mesh)
        if got is not None and cache["target_solid"] is not None:
            return float(mk.volume_iou(got, cache["target_solid"])), "exact"
        from .metrics import mesh_volume_iou

        iou, method = mesh_volume_iou(result_mesh, env.mesh, res=128)
        return float(iou), "exact" if method == "exact" else "voxel128"
    except Exception:
        return None, None


def _write_step(program, out_dir: Path, table) -> str | None:
    """model.step through ``export.export_step`` (package D, contract K3) or, with the M1 export
    module, through the generated CadQuery script. Returns a note when nothing was written."""
    import inspect

    notes: list[str] = []

    def log(level, msg):
        if level in ("warning", "error"):
            notes.append(msg)

    try:
        from .export import export_step
    except ImportError:
        export_step = None
    if export_step is not None:
        kw = {"log": log}
        if table is not None and "params" in inspect.signature(export_step).parameters:
            kw["params"] = table
        try:
            export_step(program, out_dir, **kw)
        except Exception as e:
            notes.append(f"STEP export failed ({type(e).__name__}: {e})")
        return "; ".join(notes) or None
    try:
        import cadquery as cq
    except ImportError:
        return "cadquery is not installed: STEP export skipped (pip install cadflash[cad] for STEP)"
    try:
        from .codegen_cq import program_to_cadquery
        from .export import run_cadquery_script

        result = run_cadquery_script(program_to_cadquery(program))
        cq.exporters.export(result, str(out_dir / "model.step"))
    except Exception as e:
        return f"STEP export failed ({type(e).__name__}: {e})"
    return None


def _units_note(bounds) -> str | None:
    import numpy as np

    b = np.asarray(bounds, dtype=float)
    size = float(np.max(b[1] - b[0]))
    if size < UNIT_NOTE_MIN or size > UNIT_NOTE_MAX:
        return (f"note: the part is {size:.4g} units across; cadflash reads STL units as millimetres. "
                f"If the file is in another unit, rerun with --scale (e.g. --scale 25.4 for inches).")
    return None


def run_mesh2cad(path, out_dir, res="auto", max_steps: int = 32, policy="search",
                 iou_done: float = DEFAULT_IOU_DONE, align: bool = True, beam: int = 1, depth: int = 2, *,
                 step: bool = True, cleanup: bool = True, min_feature: float | None = None,
                 simplify_budget: float = 1e-3, body: str = "largest", profile=None, scale: float = 1.0,
                 canonical: bool = True, time_budget_ms: float = AUTO_BUDGET_MS) -> dict:
    """Mesh file -> editable program (contracts C7, K9, K14). Writes trace.jsonl, program.json,
    program_raw.json, model.py, model.scad, model.stl, frame.json, params.json (when the parameter
    table exists), model.step (``step=True`` and CadQuery installed, after the timed part) and
    summary.json into ``out_dir``.

    ``res`` is ``"auto"`` (from the part's thinnest wall, with up to ``AUTO_MAX_PASSES`` passes when
    the exact and voxel IoU disagree) or an int (one pass). Returns the ``run.end`` data of the kept
    pass with ``status`` replaced by the accepted status (``converged`` only at exact IoU >= 0.97,
    else ``approximate``, or ``failed``; the loop's own word is ``loop_status``) plus ``exact_iou``,
    ``voxel_iou``, ``iou_method``, ``res_used``, ``passes``, the stage timings ``load_ms, align_ms,
    voxelize_ms, hints_ms, loop_ms, cleanup_ms, export_ms, total_ms`` (``total_ms``: everything after
    the one-off imports, all passes, STEP excluded; ``step_ms`` alone) and ``frame``.

    ``body``: ``"largest"`` converts the largest connected body, ``"all"`` each body into
    ``out_dir/body_<k>``. ``profile``: a profile file or dict (contract K8). ``scale`` multiplies the
    input. ``policy`` is a name for :func:`make_policy` or a policy object."""
    ti = time.perf_counter()
    _preload()
    import_ms = (time.perf_counter() - ti) * 1000.0
    from .env import load_mesh, prepare_mesh, split_bodies

    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    notes: list[str] = []
    preferred, ranker, cfg = None, None, {}
    if profile is not None:
        prof = profile if isinstance(profile, dict) else load_profile(profile)
        preferred = prof.get("preferred") or None
        ranker = _load_ranker(prof.get("_ranker_path"), notes)
        cfg["profile"] = Path(profile).name if isinstance(profile, (str, Path)) else prof.get("_name", "dict")
        cfg["ranker"] = ranker is not None
    if body not in ("largest", "all"):
        raise ValueError(f"body must be 'largest' or 'all', got {body!r}")
    if not (isinstance(res, str) and res == "auto"):
        res = int(res)
    cfg["body"] = body
    if scale != 1.0:
        cfg["scale"] = float(scale)
    loaded = load_mesh(path)
    kw = dict(res=res, max_steps=max_steps, policy=policy, iou_done=iou_done, beam=beam, depth=depth, step=step,
              cleanup=cleanup, min_feature=min_feature, simplify_budget=simplify_budget, preferred=preferred,
              ranker=ranker, time_budget_ms=time_budget_ms, import_ms=import_ms, config_extra=cfg)
    n_bodies = None
    if body == "all":
        bodies = split_bodies(loaded[0])
        n_bodies = len(bodies)
    if body == "all" and n_bodies > 1:
        results = []
        for k in range(n_bodies):
            tb = time.perf_counter()
            prep = prepare_mesh(path, align=align, canonical=canonical, scale=scale, body=k, loaded=loaded)
            bnotes = list(notes)
            un = _units_note(prep.info["bounds"])
            if un:
                bnotes.append(un)
            results.append(_convert_prepared(prep, out_dir / f"body_{k + 1}", t0=tb, notes=bnotes, **kw))
        first = dict(results[0])
        first["bodies"] = [{"body": k + 1, "dir": f"body_{k + 1}", "status": r["status"], "exact_iou": r["exact_iou"],
                            "ops": len(r.get("program") or [])} for k, r in enumerate(results)]
        first["total_ms"] = (time.perf_counter() - t0) * 1000.0
        top = {"input": {"path": Path(path).name if isinstance(path, (str, Path)) else None},
               "bodies": first["bodies"], "n_bodies": n_bodies, "total_ms": round(first["total_ms"], 3),
               "status": "converged" if all(r["status"] == "converged" for r in results) else (
                   "failed" if all(r["status"] == "failed" for r in results) else "approximate")}
        (out_dir / "summary.json").write_text(json.dumps(top, indent=1, default=str), encoding="utf-8")
        first["summary"] = str(out_dir / "summary.json")
        return first
    prep = prepare_mesh(path, align=align, canonical=canonical, scale=scale,
                        body="largest" if body == "largest" else "all", loaded=loaded)
    nb = (prep.info.get("bodies") or {}).get("n", 1) if body == "largest" else 1
    if nb > 1:
        notes.append(f"the input has {nb} separate bodies; converted the largest (--body all converts each)")
    un = _units_note(prep.info["bounds"])
    if un:
        notes.append(un)
    return _convert_prepared(prep, out_dir, t0=t0, notes=notes, **kw)


_STAGE_KEYS = ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "export_ms", "total_ms")


def format_timings(res: dict) -> str:
    """One line with the stage timings and the total (STEP shown next to it, not in it)."""
    keys = ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "cleanup_ms", "export_ms", "total_ms")
    line = "timings: " + ", ".join(f"{k[:-3]} {res[k]:.1f} ms" for k in keys if k in res)
    if "import_ms" in res:
        line += f" (one-off imports {res['import_ms']:.0f} ms not included)"
    if "step_ms" in res:
        line += f"; STEP {res['step_ms']:.0f} ms (not in total)"
    return line


def format_result(res: dict) -> str:
    """The result line: the exact IoU first (decision 0024)."""
    ex = res.get("exact_iou")
    passes = res.get("passes") or []
    pr = ""
    if len(passes) > 1:
        pr = f", {len(passes)} passes (" + ", ".join(str(p["res"]) for p in passes) + f"; kept {res.get('res_used')})"
    elif passes:
        pr = f", resolution {res.get('res_used')}"
    vox = res.get("voxel_iou")
    vtxt = f"; the loop's voxel IoU at {res.get('res_used')}^3 was {vox:.4f}" if isinstance(vox, (int, float)) else ""
    method = {"exact": "exact kernel", "voxel128": "128^3 voxels: the input is not a closed manifold"}.get(
        res.get("iou_method"), res.get("iou_method"))
    etxt = f"IoU {ex:.4f} ({method})" if isinstance(ex, (int, float)) else "IoU not measured"
    return (f"result: {res.get('status')}, {etxt}{vtxt}; {len(res.get('program') or [])} operations{pr} "
            f"(loop status {res.get('loop_status')})")


def _print_one(res: dict, args_path: str, verbose: bool = True) -> None:
    from ..cli import print_run

    inp = res.get("input") or {}
    al = inp.get("align") or {}
    rep = inp.get("repair") or {}
    note = ""
    if rep.get("faces_added") or rep.get("loops_capped"):
        note = f"; repaired holes (+{rep.get('faces_added', 0)} faces)"
    print(f"loaded {Path(args_path).name}: {inp.get('triangles')} triangles{note}; "
          + (f"aligned ({al.get('method')}, rotated {al.get('angle_deg', 0.0):.2f} deg)" if res["frame"]["aligned"]
             else "alignment off"))
    if al.get("warning"):
        print(f"warning: {al['warning']}")
    for n in res.get("notes") or []:
        print(n if n.startswith("note:") else f"note: {n}")
    if verbose:
        view = dict(res)
        if isinstance(res.get("exact_iou"), (int, float)):
            view["metrics"] = {"iou": res["exact_iou"]}  # the final line shows the exact IoU, not the voxel one
        print_run(view)
    print(format_result(res))
    if res.get("cleanliness_line"):
        print(res["cleanliness_line"])
    print(format_timings(res))


def _parse_res(value: str):
    if str(value).lower() == "auto":
        return "auto"
    try:
        r = int(value)
    except ValueError:
        raise ValueError(f"--res must be 'auto' or an integer between 32 and 160 (got {value})") from None
    if not 32 <= r <= 160:
        raise ValueError(f"--res must be between 32 and 160 (got {r})")
    return r


def _options(args) -> dict:
    return dict(res=args.res, max_steps=args.max_steps, policy=args._policy, iou_done=args.iou_done,
                align=not args.no_align, beam=args.beam, depth=args.depth, step=not args.no_step,
                cleanup=not args.no_cleanup, min_feature=args.min_feature, simplify_budget=args.simplify_budget,
                body=args.body, profile=args._profile, scale=args.scale)


def convert_folder(folder, out, **opts) -> dict:
    """Convert every mesh file of ``folder`` in this process into ``out/<stem>/`` and write
    ``out/summary.json`` and ``out/summary.md`` (one row per file). Returns the summary."""
    from .stl_io import MESH_SUFFIXES

    folder, out = Path(folder), Path(out)
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in MESH_SUFFIXES)
    stems = [p.stem for p in files]
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for p in files:
        name = p.stem if stems.count(p.stem) == 1 else f"{p.stem}_{p.suffix.lstrip('.').lower()}"
        row = {"file": p.name, "dir": name}
        try:
            r = run_mesh2cad(p, out / name, **opts)
            row.update(status=r["status"], loop_status=r.get("loop_status"), exact_iou=r.get("exact_iou"),
                       voxel_iou=r.get("voxel_iou"), iou_method=r.get("iou_method"), res_used=r.get("res_used"),
                       passes=len(r.get("passes") or []), ops=len(r.get("program") or []),
                       clean=(r.get("cleanliness") or {}).get("clean"), total_ms=round(r["total_ms"], 1),
                       step_ms=None if r.get("step_ms") is None else round(r["step_ms"], 1))
        except Exception as e:  # one bad file does not stop the batch
            row.update(status="failed", error=f"{type(e).__name__}: {e}")
        rows.append(row)
        ex = row.get("exact_iou")
        print(f"{p.name}: {row['status']}" + (f", exact IoU {ex:.4f}" if isinstance(ex, (int, float)) else "")
              + (f", {row['ops']} operations, res {row['res_used']}, {row['total_ms']:.0f} ms" if "ops" in row else "")
              + (f" ({row['error']})" if row.get("error") else ""))
    summary = {"folder": folder.name, "n": len(rows), "converged": sum(r["status"] == "converged" for r in rows),
               "approximate": sum(r["status"] == "approximate" for r in rows),
               "failed": sum(r["status"] == "failed" for r in rows),
               "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1), "files": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    cols = ("file", "status", "exact_iou", "voxel_iou", "ops", "clean", "res_used", "passes", "total_ms", "step_ms")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append(f"{v:.4f}" if isinstance(v, float) and c.endswith("iou") else ("" if v is None else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(table, encoding="utf-8")
    print(table, end="")
    print(f"{summary['converged']}/{summary['n']} converged (exact IoU >= 0.97), {summary['approximate']} approximate, "
          f"{summary['failed']} failed; {summary['wall_ms'] / 1000.0:.1f} s; summary: {out / 'summary.json'}")
    return summary


def _cmd_convert(args) -> int:
    import sys

    try:
        args.res = _parse_res(args.res)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for name, v, lo in (("--scale", args.scale, None), ("--min-feature", args.min_feature, 0.0),
                        ("--simplify-budget", args.simplify_budget, 0.0)):
        if v is not None and (v < 0 if lo is not None else v <= 0):
            print(f"error: {name} must be {'>= 0' if lo is not None else '> 0'} (got {v})", file=sys.stderr)
            return 2
    try:
        args._policy = make_policy(args.policy, beam=args.beam, depth=args.depth)
        if args.policy == "search":
            args._policy = "search"  # a fresh policy per pass, with the part's min_feature
    except NotImplementedError as e:
        print(f"error: {e}. The installed search policy does not support --beam {args.beam}; "
              f"run with --beam 1.", file=sys.stderr)
        return 2
    except TypeError as e:  # a policy without the beam/depth keywords
        print(f"error: policy {args.policy!r} does not accept --beam/--depth ({e}); "
              f"use the defaults (--beam 1 --depth 2).", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args._profile = None
    if args.profile:
        try:
            args._profile = load_profile(args.profile)
            args._profile.setdefault("_name", Path(args.profile).name)
        except (OSError, ValueError) as e:
            print(f"error: --profile {Path(args.profile).name}: {e}", file=sys.stderr)
            return 2
    src = Path(args.path)
    if src.is_dir():
        summ = convert_folder(src, args.out, **_options(args))
        return 0 if summ["n"] and summ["failed"] == 0 else 1
    if not src.is_file():
        print(f"error: {args.path}: no such file or folder", file=sys.stderr)
        return 2
    try:
        res = run_mesh2cad(args.path, args.out, **_options(args))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if res.get("bodies"):
        for b in res["bodies"]:
            ex = b.get("exact_iou")
            print(f"body {b['body']}: {b['status']}" + (f", exact IoU {ex:.4f}" if isinstance(ex, (int, float)) else "")
                  + f", {b['ops']} operations -> {b['dir']}/")
    _print_one(res, args.path)
    return 0 if res["status"] != "failed" else 1


_cmd_mesh2cad = _cmd_convert  # M1 name


def _add_convert_args(p) -> None:
    p.add_argument("path", help="input mesh file (STL/OBJ/PLY/...) or a folder of them (batch)")
    p.add_argument("-o", "--out", default="cadflash_out/convert", help="output directory")
    p.add_argument("--res", default="auto",
                   help="voxel resolution: auto (default: from the part's thinnest wall, rerun higher when the "
                        "exact check disagrees) or an integer 32..160 (one pass)")
    p.add_argument("--no-step", action="store_true", help="do not write model.step (CadQuery is not imported)")
    p.add_argument("--no-cleanup", action="store_true", help="skip the clean-up pass (program as the loop left it)")
    p.add_argument("--min-feature", type=float, default=None, metavar="MM",
                   help="smallest feature size in mm (default max(0.4, 0.4%% of the diagonal); 0 keeps small features)")
    p.add_argument("--simplify-budget", type=float, default=1e-3, metavar="F",
                   help="exact IoU the clean-up may spend on removing small features (default 0.001)")
    p.add_argument("--body", choices=("largest", "all"), default="largest",
                   help="multi-body files: convert the largest body (default) or each body into its own folder")
    p.add_argument("--profile", default=None, metavar="FILE", help="personal profile from 'cadflash learn'")
    p.add_argument("--scale", type=float, default=1.0, metavar="F",
                   help="multiply the input coordinates (e.g. 25.4 for a file in inches)")
    p.add_argument("--max-steps", type=int, default=32)
    p.add_argument("--policy", default="search", help="policy name (default search; e.g. neural-stub)")
    p.add_argument("--iou-done", type=float, default=DEFAULT_IOU_DONE, help="stop when IoU reaches this")
    p.add_argument("--no-align", action="store_true", help="do not straighten the mesh (keep its pose)")
    p.add_argument("--beam", type=int, default=1, help="search beam width (default 1)")
    p.add_argument("--depth", type=int, default=2, help="search lookahead depth (default 2)")
    p.set_defaults(func=_cmd_convert)


def register(subparsers) -> None:
    import argparse

    p = subparsers.add_parser("convert", help="Track A: mesh (STL/OBJ/PLY) or a folder of meshes -> editable CAD "
                                              "program, STEP, STL, OpenSCAD")
    _add_convert_args(p)
    p = subparsers.add_parser("mesh2cad", help=argparse.SUPPRESS)  # M1 name, kept as an alias (decision 0032)
    _add_convert_args(p)
    for mod in ("cadflash.track_a.edit_cli", "cadflash.model.learn_cli"):
        try:
            import importlib

            reg = getattr(importlib.import_module(mod), "register", None)
        except ImportError:
            continue
        if reg is not None:
            try:
                reg(subparsers)
            except Exception as e:  # a broken optional command must not take the CLI down
                import sys

                print(f"warning: {mod}.register failed: {type(e).__name__}: {e}", file=sys.stderr)
