"""Programs and targets on which the cleanliness report is timed and its counts are frozen.

Three sets, each a list of ``Case(name, program, target, result_mesh)`` in the program's frame:

- ``generated``: the 48 generator programs of ``a_mesh_v2`` clean (six families, seeds 0 to 7)
  against their clean meshes (the exact mesh of the same program);
- ``ood``: the programs found by ``bench/bench_ood.py`` on the out-of-family dev parts (read from
  a run folder, ``program.json`` and ``frame.json``) against the part rotated into the output
  frame;
- ``real``: the programs of a ``bench/bench_real.py`` run on the ``real_v0`` dev files (never the
  test files) against the input mesh rotated into the output frame, with the run's
  ``model.stl`` as the result mesh (rebuilt by the kernel when the run did not keep it).

``snapshot_counts`` is what ``tests/data/cleanliness_snapshot.json`` freezes: the defect lists
and counts of the report, without the parameter counts (they come from another package's
parameter table) and without its timing.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SNAPSHOT_KEYS = ("redundant_ops", "tiny_ops", "sliver_ops", "near_coincident", "bodies", "bodies_extra",
                 "sliver_faces", "n_ops", "untidy_values", "min_feature_mm", "min_feature_used", "reference",
                 "dirt", "clean")
SNAPSHOT_FLOATS = ("volume_mm3", "iou")


@dataclass
class Case:
    name: str
    program: list
    target: object
    result_mesh: object = None
    meta: dict | None = None


def snapshot_counts(rep: dict) -> dict:
    out = {k: rep.get(k) for k in SNAPSHOT_KEYS}
    for k in SNAPSHOT_FLOATS:
        out[k] = rep.get(k)
    return out


def counts_equal(a: dict, b: dict, rel: float = 1e-6) -> list[str]:
    """Keys on which two snapshots differ (floats within ``rel`` count as equal)."""
    bad = []
    for k in SNAPSHOT_KEYS:
        if a.get(k) != b.get(k):
            bad.append(k)
    for k in SNAPSHOT_FLOATS:
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            if x is not y:
                bad.append(k)
        elif abs(float(x) - float(y)) > rel * max(1.0, abs(float(x))):
            bad.append(k)
    return bad


def _rotated(mesh, R):
    import trimesh

    return trimesh.Trimesh(vertices=np.asarray(mesh.vertices, dtype=np.float64) @ np.asarray(R, dtype=np.float64).T,
                           faces=np.asarray(mesh.faces), process=False)


def _read(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _program_of(run_dir: Path) -> list:
    prog = _read(Path(run_dir) / "program.json")
    if isinstance(prog, dict):
        prog = prog.get("program", [])
    return list(prog or [])


def _frame_of(run_dir: Path) -> np.ndarray:
    fr = _read(Path(run_dir) / "frame.json") or {}
    return np.asarray(fr.get("rotation", np.eye(3)), dtype=np.float64).reshape(3, 3)


def generated_cases(seeds=range(8)) -> list[Case]:
    from cadflash.track_a.generator import FAMILIES
    from cadflash.track_a.meshgen import make_mesh_sample

    out = []
    for fam in FAMILIES:
        for seed in seeds:
            smp = make_mesh_sample(int(seed), fam, "clean")
            out.append(Case(f"{fam}-{seed}", [a.to_dict() for a in smp.program], smp.mesh,
                            meta={"family": fam, "seed": int(seed)}))
    return out


def ood_target(part: str, variant: str, R) -> object:
    """The out-of-family dev part ``part`` as ``bench_ood`` gives it to the run, in the output
    frame ``R``."""
    import bench_ood
    from cadflash.track_a.mesh_kernel import manifold_to_trimesh

    parts, _features = bench_ood.load_set("dev")
    for i, (name, _group, build, _ideal) in enumerate(parts):
        if name == part:
            mesh = manifold_to_trimesh(build())
            if variant == "rotated":
                mesh = _rotated(mesh, bench_ood.fixed_rotation(i))
            return _rotated(mesh, R)
    raise KeyError(part)


def ood_cases(runs: Path | None = None, variants=("clean", "rotated")) -> list[Case]:
    runs = Path(runs) if runs else ROOT / "cadflash_out" / "bench" / "a_ood_dev" / "runs"
    import bench_ood

    parts, _features = bench_ood.load_set("dev")
    out = []
    for name, _group, _build, _ideal in parts:
        for variant in variants:
            d = runs / f"{name}-{variant}"
            prog = _program_of(d)
            if not prog:
                continue
            R = _frame_of(d)
            out.append(Case(f"{name}-{variant}", prog, ood_target(name, variant, R),
                            meta={"part": name, "variant": variant, "rotation": R.tolist()}))
    return out


def real_cases(runs: Path | None = None, names=None) -> list[Case]:
    """Dev files only: a name of the test split is refused."""
    import bench_real as R_

    runs = Path(runs) if runs else ROOT / "cadflash_out" / "bench" / "real_v0" / "lead_m2_all"
    split = R_.load_split()
    dev = list(split["dev"])
    names = list(names) if names else dev
    bad = [n for n in names if n not in dev]
    if bad:
        raise ValueError(f"not dev files: {bad}")
    folder = R_.real_dir()
    out = []
    for n in names:
        d = runs / n
        prog = _program_of(d)
        if not prog or not (folder / f"{n}.stl").is_file():
            continue
        R = _frame_of(d)
        target = _rotated(R_.load_mesh(folder / f"{n}.stl"), R)
        if (d / "model.stl").is_file():
            res, src = R_.load_mesh(d / "model.stl"), "model.stl"
        else:  # the run's model.stl was not kept: the same exact mesh, rebuilt
            from cadflash.track_a.mesh_kernel import program_to_trimesh

            res, src = program_to_trimesh(prog), "kernel"
        out.append(Case(n, prog, target, res, meta={"rotation": R.tolist(), "result_mesh": src}))
    return out
