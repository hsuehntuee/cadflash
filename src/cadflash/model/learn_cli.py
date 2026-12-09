"""``cadflash learn DIR -o profile.json``: learn a personal profile (and optionally a candidate
ranker) from a folder of the user's own parts (decision 0028). Nothing leaves the machine.

DIR may hold (searched recursively):

- meshes (``.stl .obj .ply .3mf``): each is converted in this process with
  ``track_a.cli.run_mesh2cad`` (STEP export off when the installed version can switch it off); the
  result is **accepted** when its exact IoU (``summary.json`` ``exact_iou`` when present, else
  ``metrics.mesh_volume_iou`` of ``model.stl`` against the input in the output frame) is at least
  ``--min-iou`` and, when ``track_a.cleanliness`` is installed, the program is clean;
- STEP files (``.step .stp``): tessellated with CadQuery when it is importable, then as a mesh;
  skipped with a message otherwise;
- cadflash programs (``program.json`` or ``*.program.json``): accepted as they are when they parse
  and validate.

``--ranker`` also trains the candidate ranker on the accepted parts and ``--augment N`` jittered
variants of each (rebuilt with the exact kernel), starting from ``--base`` weights when given (or
``CADFLASH_RANKER_BASE``), and writes ``<profile stem>.ranker.npz`` next to the profile.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path

__all__ = ["register", "run_learn", "find_inputs", "MESH_EXTS", "STEP_EXTS"]

MESH_EXTS = (".stl", ".obj", ".ply", ".3mf")
STEP_EXTS = (".step", ".stp")


def find_inputs(folder) -> dict:
    """``{"mesh": [...], "step": [...], "program": [...]}`` (sorted paths)."""
    root = Path(folder)
    out = {"mesh": [], "step": [], "program": []}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        name = p.name.lower()
        if p.suffix.lower() in MESH_EXTS:
            out["mesh"].append(p)
        elif p.suffix.lower() in STEP_EXTS:
            out["step"].append(p)
        elif name == "program.json" or name.endswith(".program.json"):
            out["program"].append(p)
    return out


def _rel(p: Path, root: Path) -> str:
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.name


def _read_program(path: Path):
    from ..core.dsl import program_from_json
    from ..track_a.ops import REGISTRY

    prog = program_from_json(path.read_text(encoding="utf-8"))
    if not prog:
        raise ValueError("empty program")
    for a in prog:
        REGISTRY.validate(a)
    return prog


def _step_to_mesh(path: Path):
    import cadquery as cq  # noqa: F401 - ImportError is handled by the caller
    import numpy as np
    import trimesh

    shape = cq.importers.importStep(str(path)).val()
    verts, tris = shape.tessellate(0.01, 0.1)
    v = np.array([[p.x, p.y, p.z] for p in verts], float)
    f = np.array(tris, np.int64).reshape(-1, 3)
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def _cleanliness(program, target_mesh):
    """``(clean, note)``; ``clean`` is None when the module is not installed."""
    try:
        from ..track_a.cleanliness import cleanliness_report
    except ImportError:
        return None, "cleanliness check not available"
    try:
        rep = cleanliness_report(program, target_mesh=target_mesh)
    except Exception as e:  # a failing check is a rejection reason, not a crash
        return False, f"cleanliness check failed ({type(e).__name__}: {e})"
    return bool(rep.get("clean")), f"dirt {rep.get('dirt')}"


def _exact_iou(out_dir: Path, summary: dict, input_path: Path):
    """(iou, method, input mesh in the output frame)."""
    import numpy as np
    import trimesh

    from ..track_a.env import load_mesh

    inp, _ = load_mesh(str(input_path))
    R = np.asarray(((summary.get("frame") or {}).get("rotation")) or np.eye(3), float)
    inp = trimesh.Trimesh(vertices=np.asarray(inp.vertices) @ R.T, faces=np.asarray(inp.faces), process=False)
    if summary.get("exact_iou") is not None:
        return float(summary["exact_iou"]), "summary", inp
    from ..track_a.metrics import mesh_volume_iou

    model = trimesh.load(str(out_dir / "model.stl"), force="mesh")
    iou, method = mesh_volume_iou(model, inp)
    return float(iou), method, inp


def _convert(mesh_path: Path, out_dir: Path, res=None):
    from ..track_a.cli import run_mesh2cad

    params = inspect.signature(run_mesh2cad).parameters
    kw = {}
    if "step" in params:
        kw["step"] = False
    elif "no_step" in params:
        kw["no_step"] = True
    if res is not None:
        kw["res"] = res
    return run_mesh2cad(str(mesh_path), str(out_dir), **kw)


def _accept_mesh(path: Path, work: Path, min_iou: float, res=None):
    """``(program | None, reason)``."""
    from ..core.dsl import program_from_json

    res_d = _convert(path, work, res)
    if res_d.get("status") == "failed":
        return None, f"conversion failed ({res_d.get('error', 'unknown error')})"
    summary = json.loads((work / "summary.json").read_text(encoding="utf-8"))
    pj = work / "program.json"
    prog = program_from_json(pj.read_text(encoding="utf-8")) if pj.is_file() else None
    if not prog:
        return None, "no program"
    iou, method, inp = _exact_iou(work, summary, path)
    if iou < min_iou:
        return None, f"exact IoU {iou:.4f} < {min_iou}" + ("" if method in ("exact", "summary") else f" ({method})")
    clean, note = _cleanliness(prog, inp)
    if clean is False:
        return None, f"not clean ({note})"
    tag = f"exact IoU {iou:.4f}" + ("" if method in ("exact", "summary") else f" ({method})")
    tag += ", clean" if clean else f", {note}"
    return prog, tag


def run_learn(folder, out, *, ranker: bool = False, min_iou: float = 0.99, augment: int | None = None,
              epochs: int = 20, device: str = "auto", base=None, res=None, log=print) -> dict:
    """Build (and save) a profile from ``folder``; returns a report dict."""
    from .profile import build_profile, save_profile

    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"{folder}: not a folder")
    out = Path(out)
    t0 = time.perf_counter()
    inputs = find_inputs(root)
    accepted, rejected = [], []  # (name, program, note) / (name, reason)
    with tempfile.TemporaryDirectory(prefix="cadflash_learn_") as tmp:
        tmp = Path(tmp)
        for i, p in enumerate(inputs["program"]):
            name = _rel(p, root)
            try:
                accepted.append((name, _read_program(p), "program"))
            except Exception as e:
                rejected.append((name, f"not a valid program ({type(e).__name__}: {e})"))
        step_mesh = []
        if inputs["step"]:
            try:
                import cadquery  # noqa: F401

                have_cq = True
            except ImportError:
                have_cq = False
            for p in inputs["step"]:
                name = _rel(p, root)
                if not have_cq:
                    rejected.append((name, "skipped: reading STEP needs CadQuery (pip install cadflash[cad])"))
                    continue
                try:
                    m = _step_to_mesh(p)
                    f = tmp / f"step_{len(step_mesh)}.stl"
                    m.export(str(f))
                    step_mesh.append((name, f))
                except Exception as e:
                    rejected.append((name, f"could not read STEP ({type(e).__name__}: {e})"))
        meshes = [(_rel(p, root), p) for p in inputs["mesh"]] + step_mesh
        for j, (name, p) in enumerate(meshes):
            t = time.perf_counter()
            try:
                prog, note = _accept_mesh(p, tmp / f"run_{j}", min_iou, res)
            except Exception as e:
                prog, note = None, f"error ({type(e).__name__}: {e})"
            if prog is None:
                rejected.append((name, note))
            else:
                accepted.append((name, prog, note))
            log(f"  {name}: {'accepted' if prog is not None else 'rejected'} ({note}; "
                f"{time.perf_counter() - t:.1f} s)")
    prof = build_profile([p for _, p, _ in accepted])
    report = {"accepted": [{"name": n, "note": note} for n, _, note in accepted],
              "rejected": [{"name": n, "reason": r} for n, r in rejected],
              "profile": str(out), "ranker": None}
    if ranker and accepted:
        try:
            rinfo = _learn_ranker(accepted, out, augment=8 if augment is None else augment, epochs=epochs,
                                  device=device, base=base, log=log)
            prof["ranker"] = Path(rinfo["path"]).name
            report["ranker"] = rinfo
        except ImportError as e:
            log(f"ranker not trained: it needs torch (pip install cadflash[model]) ({e})")
    elif ranker:
        log("ranker not trained: no accepted parts")
    save_profile(prof, out)
    n_in = len(accepted) + len(rejected)
    log(f"accepted {len(accepted)} of {n_in} parts; profile written to {out} "
        f"({time.perf_counter() - t0:.1f} s)")
    for n, _, note in accepted:
        log(f"  accepted: {n} ({note})")
    for n, r in rejected:
        log(f"  rejected: {n}: {r}")
    top = {k: v[:5] for k, v in prof["preferred"].items() if v}
    if top:
        log("  most used values: " + "; ".join(f"{k} {', '.join(f'{x:g}' for x in v)}" for k, v in top.items()))
    report["n_parts"] = prof["n_parts"]
    return report


def _learn_ranker(accepted, out: Path, *, augment: int, epochs: int, device: str, base, log) -> dict:
    import numpy as np

    from .dataset import augmented_items, collect
    from .ranker import save_ranker_npz
    from .train import train_ranker

    import torch  # noqa: F401 - fail early with ImportError

    base = base or os.environ.get("CADFLASH_RANKER_BASE") or None
    if base and not Path(base).is_file():
        log(f"base weights {base} not found: training from scratch")
        base = None
    rng = np.random.default_rng(0)
    t = time.perf_counter()
    ds = collect(augmented_items([(n, p) for n, p, _ in accepted], augment, rng), log=log)
    data_s = time.perf_counter() - t
    log(f"ranker data: {len(ds.parts)} parts (with {augment} variants each), {ds.n_decisions} decisions, "
        f"{ds.n_candidates} candidates ({data_s:.1f} s)")
    if ds.n_decisions == 0:
        raise ValueError("no decisions to learn from")
    r, info = train_ranker(ds, epochs=epochs, device=device, init=base, lr=5e-4 if base else 2e-3)
    path = out.with_name(out.stem + ".ranker.npz")
    save_ranker_npz(path, r.layers, r.mu, r.sd, {"n_decisions": info["n_decisions"]})
    log(f"ranker: {info['n_params']} parameters, {'fine-tuned' if base else 'trained'} on {info['device']} "
        f"in {info['train_s']:.1f} s -> {path.name}")
    return {**info, "path": str(path), "data_s": round(data_s, 3)}


def _cmd_learn(args) -> int:
    try:
        rep = run_learn(args.dir, args.out, ranker=args.ranker, min_iou=args.min_iou, augment=args.augment,
                        epochs=args.epochs, device=args.device, base=args.base, res=args.res)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0 if rep["n_parts"] > 0 else 1


def register(subparsers) -> None:
    p = subparsers.add_parser("learn", help="learn a personal profile (and optional ranker) from your own parts")
    p.add_argument("dir", help="folder with meshes (STL/OBJ/PLY/3MF), STEP files or cadflash program.json files")
    p.add_argument("-o", "--out", default="profile.json", help="profile file to write (default profile.json)")
    p.add_argument("--ranker", action="store_true", help="also train the candidate ranker (needs torch)")
    p.add_argument("--min-iou", type=float, default=0.99, help="accept a converted mesh at this exact IoU")
    p.add_argument("--augment", type=int, default=None, help="jittered variants per accepted part (ranker; default 8)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--base", default=None, help="ranker weights to fine-tune (default: $CADFLASH_RANKER_BASE)")
    p.add_argument("--res", type=int, default=None, help="voxel resolution for the conversions")
    p.set_defaults(func=_cmd_learn)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="cadflash")
    sub = ap.add_subparsers(dest="command", required=True)
    register(sub)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
