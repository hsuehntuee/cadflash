"""The out-of-family parts (bench/ood_parts_dev.py, bench/ood_parts_test.py, bench/bench_ood.py):
every part is a valid, watertight input with a feature list."""
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("manifold3d")

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"


def _load(name):
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("set_name", ["ood_parts_dev", "ood_parts_test"])
def test_parts_are_watertight_solids_with_unique_names(set_name):
    from cadflash.track_a.mesh_kernel import manifold_to_trimesh

    mod = _load(set_name)
    names = [p[0] for p in mod.PARTS]
    assert len(names) == len(set(names)) >= 20
    assert {p[1] for p in mod.PARTS} == {"in_dsl", "out_dsl"}
    assert set(mod.FEATURES) == set(names)
    for name, group, build, ideal in mod.PARTS:
        solid = build()
        assert solid.volume() > 0, name
        assert len(solid.decompose()) == 1, name
        mesh = manifold_to_trimesh(solid)
        assert mesh.is_watertight, name
        assert (ideal is None) == (group == "out_dsl"), name
        assert ideal is None or ideal >= 1
        feats = mod.FEATURES[name]
        assert feats and all(isinstance(f, dict) and f.get("kind") and f.get("axis") for f in feats), name


def test_sets_do_not_share_parts_and_dev_keeps_the_m1_probe():
    dev, test = _load("ood_parts_dev"), _load("ood_parts_test")
    assert not {p[0] for p in dev.PARTS} & {p[0] for p in test.PARTS}
    m1 = ["u_channel", "t_slot_plate", "hex_standoff", "enclosure", "pillow_block", "gusset_bracket",
          "cross_drilled_block", "ribbed_heatsink", "chamfered_block", "countersunk_plate", "tapered_knob",
          "rounded_block_3d", "angled_hole_block", "gear_blank"]
    assert [p[0] for p in dev.PARTS][:14] == m1


def test_fixed_rotation_is_a_proper_rotation():
    import numpy as np

    ood = _load("bench_ood")
    for i in range(len(ood.PARTS)):
        R = ood.fixed_rotation(i)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) > 0.999
        assert np.allclose(R, ood.fixed_rotation(i))


def test_test_set_needs_the_lead_flag(capsys):
    ood = _load("bench_ood")
    assert ood.main(["--set", "test"]) == 2
    assert "--i-am-the-lead" in capsys.readouterr().err


def test_one_part_runs_end_to_end(tmp_path):
    ood = _load("bench_ood")
    name, group, build, ideal = ood.PARTS[0]
    row = ood.run_part(0, name, group, build, ideal, "clean", tmp_path, 16)
    assert "error" not in row, row.get("error")
    assert row["success"] and row["volume_iou"] >= 0.99
