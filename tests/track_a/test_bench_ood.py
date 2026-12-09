"""The out-of-family probe (bench/bench_ood.py): its parts must be valid inputs."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("manifold3d")

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("bench_ood", ROOT / "bench" / "bench_ood.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parts_are_watertight_solids_with_unique_names():
    from cadflash.track_a.mesh_kernel import manifold_to_trimesh

    ood = _load()
    names = [p[0] for p in ood.PARTS]
    assert len(names) == len(set(names)) >= 14
    assert {p[1] for p in ood.PARTS} == {"in_dsl", "out_dsl"}
    for name, _group, build, ideal in ood.PARTS:
        solid = build()
        assert solid.volume() > 0, name
        mesh = manifold_to_trimesh(solid)
        assert mesh.is_watertight, name
        assert ideal is None or ideal >= 1


def test_fixed_rotation_is_a_proper_rotation():
    import numpy as np

    ood = _load()
    for i in range(len(ood.PARTS)):
        R = ood.fixed_rotation(i)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) > 0.999
        assert np.allclose(R, ood.fixed_rotation(i))


def test_one_part_runs_end_to_end(tmp_path):
    ood = _load()
    name, group, build, ideal = ood.PARTS[0]
    row = ood.run_part(0, name, group, build, ideal, "clean", tmp_path, 16)
    assert "error" not in row, row.get("error")
    assert row["success"] and row["volume_iou"] >= 0.99
