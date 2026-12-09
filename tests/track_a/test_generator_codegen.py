import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.track_a.codegen_cq import program_to_cadquery
from cadflash.track_a.executor import VoxelExecutor
from cadflash.track_a.generator import FAMILIES, check_sample, generate
from cadflash.track_a.ops import REGISTRY


@pytest.mark.parametrize("family", FAMILIES)
def test_generator_deterministic_and_valid(family):
    for seed in range(3):
        a, b = generate(seed, family), generate(seed, family)
        assert a.family == family
        assert [x.to_dict() for x in a.program] == [x.to_dict() for x in b.program]
        assert np.array_equal(a.target_grid, b.target_grid)
        for act in a.program:
            REGISTRY.validate(act)
        assert check_sample(a.program, a.grids) is None
        # re-executing the program in a fresh executor gives the identical grid
        g = VoxelExecutor(a.target_grid.shape, a.origin, a.pitch).execute(a.program)
        assert np.array_equal(g, a.target_grid)
        # padding: the part does not touch the grid border
        assert not a.target_grid[[0, -1]].any() and not a.target_grid[:, [0, -1]].any()


def test_generator_families_and_default():
    assert len(FAMILIES) >= 5
    assert generate(7).family == FAMILIES[7 % len(FAMILIES)]
    with pytest.raises(ValueError):
        generate(0, "teapot")


@pytest.mark.parametrize("family", FAMILIES)
def test_codegen_compiles(family):
    smp = generate(1, family)
    src = program_to_cadquery(smp.program)
    compile(src, "model.py", "exec")
    assert "import cadquery as cq" in src
    assert src.rstrip().splitlines()[-1].startswith("result = ")
    if any(a.op == "hole" for a in smp.program):
        assert "hole1_d" in src


def test_codegen_rounded_and_rotated():
    prog = [
        Action("extrude", {"plane": "XZ", "profile": {"type": "rect", "cx": 0, "cy": 5, "w": 20, "h": 10, "rot": 15},
                           "z0": -3, "z1": 3, "mode": "add"}),
        Action("fillet", {"step": 0, "r": 2.0}),
        Action("extrude", {"plane": "YZ", "profile": {"type": "polygon", "points": [[0, 0], [5, 0], [0, 5]]},
                           "z0": -1, "z1": 1, "mode": "cut"}),
        Action("hole", {"plane": "XY", "cx": 1, "cy": 2, "r": 1, "z0": 0, "z1": 4}),
    ]
    src = program_to_cadquery(prog)
    compile(src, "model.py", "exec")
    assert "base_corner_r = 2.0  # set by fillet" in src and "cut1_points" in src and "hole1_z0" in src


def test_codegen_runs_in_cadquery(tmp_path):
    cq = pytest.importorskip("cadquery")
    from cadflash.track_a.export import run_cadquery_script

    for family in FAMILIES:
        smp = generate(0, family)
        res = run_cadquery_script(program_to_cadquery(smp.program))
        vol = res.val().Volume()
        assert vol > 0
        vox = smp.target_grid.sum() * smp.pitch ** 3
        assert abs(vol - vox) / vox < 0.1
        cq.exporters.export(res, str(tmp_path / f"{family}.step"))
