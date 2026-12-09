"""Track A commands: ``mesh2cad`` and the ``demo a`` runner."""
from __future__ import annotations

import json
import time
from pathlib import Path

__all__ = ["register", "run_demo", "run_mesh2cad", "make_policy", "format_timings", "DEFAULT_IOU_DONE"]

# The env's own default is 0.985 (SPEC 2.3). The CLI asks for more: at 0.985 small holes are often
# left out because the remaining gain is below the threshold, which reads as a wrong part. The loop
# still stops earlier when no candidate gains more than eps.
DEFAULT_IOU_DONE = 0.998


_SEARCH_DEFAULTS = {"beam": 1, "depth": 2, "hints": None}


def make_policy(name: str = "search", **kw):
    """Policy factory (contract C2). ``"search"`` -> ``GreedyResidualPolicy(**kw)``; keyword arguments
    equal to the contract defaults (``beam=1``, ``depth=2``, ``hints=None``) are not passed, so the
    call also works with a policy that predates them. Any other name is looked up in
    ``cadflash.model.neural_policy`` (``make_policy(name, **kw)`` there if it exists, else a class whose
    ``name`` attribute matches)."""
    if name == "search":
        from .search_policy import GreedyResidualPolicy

        kw = {k: v for k, v in kw.items() if not (k in _SEARCH_DEFAULTS and v == _SEARCH_DEFAULTS[k])}
        return GreedyResidualPolicy(**kw)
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


def _run(env, policy_name, out_dir: Path, max_steps: int) -> dict:
    from ..core.events import TraceWriter
    from ..core.loop import run_loop

    out_dir.mkdir(parents=True, exist_ok=True)
    policy = make_policy(policy_name) if isinstance(policy_name, str) else policy_name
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
    one-off Python imports (reported separately as ``import_ms``)."""
    import trimesh  # noqa: F401

    from ..core import events, loop  # noqa: F401
    from . import align, env, export, search_policy, voxelize  # noqa: F401

    try:
        from . import mesh_hints  # noqa: F401
    except ImportError:
        pass


def run_mesh2cad(path, out_dir, res: int = 64, max_steps: int = 32, policy="search",
                 iou_done: float = DEFAULT_IOU_DONE, align: bool = True, beam: int = 1, depth: int = 2) -> dict:
    """Mesh file -> editable program (contract C7). Writes trace.jsonl, program.json, model.py,
    model.stl, frame.json and summary.json into ``out_dir`` and returns the ``run.end`` data plus
    ``load_ms, align_ms, voxelize_ms, hints_ms, loop_ms, export_ms, total_ms`` and ``frame``.
    ``load_ms`` includes cleaning and repair (also given alone as ``repair_ms``); ``loop_ms`` is the
    closed loop including trace writing; ``total_ms`` is everything after the one-off module imports
    (``import_ms``).
    ``policy`` is a name for :func:`make_policy` or a policy object. Raises NotImplementedError when
    the search policy does not support the requested ``beam``."""
    ti = time.perf_counter()
    _preload()
    import_ms = (time.perf_counter() - ti) * 1000.0
    from .env import MeshToCadEnv

    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    pol = make_policy(policy, beam=beam, depth=depth) if isinstance(policy, str) else policy
    env = MeshToCadEnv.from_mesh(path, res=res, align=align, iou_done=iou_done)
    # time env.finish (snap + export + frame.json) separately from the loop
    finish = env.finish
    export_t = {"ms": 0.0}

    def timed_finish(d):
        t = time.perf_counter()
        try:
            return finish(d)
        finally:
            export_t["ms"] = (time.perf_counter() - t) * 1000.0

    env.finish = timed_finish
    out = _run(env, pol, out_dir, max_steps)
    tm = env.input_info["timings"]
    out["load_ms"] = tm["load_ms"] + tm["repair_ms"]
    out["repair_ms"] = tm["repair_ms"]
    out["align_ms"] = tm["align_ms"]
    out["voxelize_ms"] = tm["voxelize_ms"]
    out["hints_ms"] = tm["hints_ms"]
    out["export_ms"] = export_t["ms"]
    out["loop_ms"] = max(out["wall_ms"] - export_t["ms"], 0.0)
    out["frame"] = env.frame()
    out["total_ms"] = (time.perf_counter() - t0) * 1000.0
    out["import_ms"] = import_ms
    out["input"] = {k: env.input_info.get(k) for k in ("path", "triangles", "watertight", "repair", "align")}
    summary = {k: out.get(k) for k in ("status", "steps", "metrics", "outputs", "frame", "input")}
    summary["timings"] = {k: round(float(out[k]), 3) for k in _STAGE_KEYS + ("repair_ms", "import_ms")}
    summary.update({k: summary["timings"][k] for k in _STAGE_KEYS})
    summary["config"] = {"res": res, "max_steps": max_steps, "policy": getattr(pol, "name", str(policy)),
                         "iou_done": iou_done, "align": align, "beam": beam, "depth": depth}
    if out.get("error"):
        summary["error"] = out["error"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    out["summary"] = str(out_dir / "summary.json")
    return out


_STAGE_KEYS = ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "export_ms", "total_ms")


def format_timings(res: dict) -> str:
    """One line with the stage timings and the total."""
    line = "timings: " + ", ".join(f"{k[:-3]} {res[k]:.1f} ms" for k in _STAGE_KEYS if k in res)
    if "import_ms" in res:
        line += f" (one-off imports {res['import_ms']:.0f} ms not included)"
    return line


def _cmd_mesh2cad(args) -> int:
    import sys

    from ..cli import print_run

    if not 32 <= args.res <= 160:
        print(f"error: --res must be between 32 and 160 (got {args.res})", file=sys.stderr)
        return 2
    try:
        pol = make_policy(args.policy, beam=args.beam, depth=args.depth)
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
    if not Path(args.path).is_file():
        print(f"error: {args.path}: no such file", file=sys.stderr)
        return 2
    res = run_mesh2cad(args.path, args.out, res=args.res, max_steps=args.max_steps, policy=pol,
                       iou_done=args.iou_done, align=not args.no_align, beam=args.beam, depth=args.depth)
    inp = res.get("input") or {}
    al = inp.get("align") or {}
    rep = inp.get("repair") or {}
    note = ""
    if rep.get("faces_added") or rep.get("loops_capped"):
        note = f"; repaired holes (+{rep.get('faces_added', 0)} faces)"
    print(f"loaded {args.path}: {inp.get('triangles')} triangles{note}; "
          + (f"aligned ({al.get('method')}, rotated {al.get('angle_deg', 0.0):.2f} deg)" if res["frame"]["aligned"]
             else "alignment off"))
    if al.get("warning"):
        print(f"warning: {al['warning']}")
    print_run(res)
    print(format_timings(res))
    return 0 if res["status"] != "failed" else 1


def register(subparsers) -> None:
    p = subparsers.add_parser("mesh2cad", help="Track A: mesh (STL/OBJ/PLY) -> editable CAD program")
    p.add_argument("path", help="input mesh file")
    p.add_argument("-o", "--out", default="cadflash_out/mesh2cad", help="output directory")
    p.add_argument("--res", type=int, default=64, help="voxel resolution, 32..160 (default 64)")
    p.add_argument("--max-steps", type=int, default=32)
    p.add_argument("--policy", default="search", help="policy name (default search; e.g. neural-stub)")
    p.add_argument("--iou-done", type=float, default=DEFAULT_IOU_DONE, help="stop when IoU reaches this")
    p.add_argument("--no-align", action="store_true", help="do not straighten the mesh (keep its pose)")
    p.add_argument("--beam", type=int, default=1, help="search beam width (default 1)")
    p.add_argument("--depth", type=int, default=2, help="search lookahead depth (default 2)")
    p.set_defaults(func=_cmd_mesh2cad)
