"""Track A commands: ``mesh2cad`` and the ``demo a`` runner."""
from __future__ import annotations

import time
from pathlib import Path

__all__ = ["register", "run_demo", "run_mesh2cad", "make_policy", "DEFAULT_IOU_DONE"]

# The env's own default is 0.985 (SPEC 2.3). The CLI asks for more: at 0.985 small holes are often
# left out because the remaining gain is below the threshold, which reads as a wrong part. The loop
# still stops earlier when no candidate gains more than eps.
DEFAULT_IOU_DONE = 0.998


def make_policy(name: str):
    from .search_policy import GreedyResidualPolicy

    if name == "search":
        return GreedyResidualPolicy()
    if name == "neural-stub":
        from ..model.neural_policy import NeuralPolicy

        return NeuralPolicy()
    raise ValueError(f"unknown policy {name!r} (choose search or neural-stub)")


def _run(env, policy_name: str, out_dir: Path, max_steps: int) -> dict:
    from ..core.events import TraceWriter
    from ..core.loop import run_loop

    out_dir.mkdir(parents=True, exist_ok=True)
    policy = make_policy(policy_name)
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


def run_mesh2cad(path, out_dir, res: int = 64, max_steps: int = 32, policy: str = "search",
                 iou_done: float = DEFAULT_IOU_DONE) -> dict:
    from .env import MeshToCadEnv

    env = MeshToCadEnv.from_mesh(path, res=res, iou_done=iou_done)
    out = _run(env, policy, Path(out_dir), max_steps)
    out["voxelize_ms"] = env.input_info.get("voxelize_ms")
    return out


def _cmd_mesh2cad(args) -> int:
    from ..cli import print_run

    res = run_mesh2cad(args.path, args.out, res=args.res, max_steps=args.max_steps, policy=args.policy,
                       iou_done=args.iou_done)
    print(f"voxelised {args.path} in {res['voxelize_ms']:.1f} ms")
    print_run(res)
    return 0 if res["status"] != "failed" else 1


def register(subparsers) -> None:
    p = subparsers.add_parser("mesh2cad", help="Track A: mesh (STL/OBJ/PLY) -> editable CAD program")
    p.add_argument("path", help="input mesh file")
    p.add_argument("-o", "--out", default="cadflash_out/mesh2cad", help="output directory")
    p.add_argument("--res", type=int, default=64, help="voxel resolution (default 64)")
    p.add_argument("--max-steps", type=int, default=32)
    p.add_argument("--policy", choices=["search", "neural-stub"], default="search")
    p.add_argument("--iou-done", type=float, default=DEFAULT_IOU_DONE, help="stop when IoU reaches this")
    p.set_defaults(func=_cmd_mesh2cad)
