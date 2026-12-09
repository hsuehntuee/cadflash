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
    pytest.importorskip("manifold3d")
    from cadflash.track_a.export import run_cadquery_script
    from cadflash.track_a.mesh_kernel import program_to_manifold

    for family in FAMILIES:
        smp = generate(0, family)
        res = run_cadquery_script(program_to_cadquery(smp.program))
        vol = res.val().Volume()
        assert vol > 0
        exact = program_to_manifold(smp.program, segments=256).volume()
        assert abs(vol - exact) / exact < 1e-3  # full check in test_step_cq.py
        cq.exporters.export(res, str(tmp_path / f"{family}.step"))


def _hand_cases():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("_cadflash_hand_cases", Path(__file__).with_name("test_mesh_kernel.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.HAND_CASES


def _star16():
    import math

    pts = []
    for k in range(16):  # 16-point concave star, counter-clockwise
        r = 30.0 if k % 2 == 0 else 14.0
        a = 2 * math.pi * k / 16
        pts.append([round(r * math.cos(a), 3), round(r * math.sin(a), 3)])
    return pts


def test_codegen_cq_concave_and_hand_cases():
    pytest.importorskip("manifold3d")
    cases = dict(_hand_cases())
    cases["star16_rounded"] = [
        Action("extrude", {"plane": "XY", "profile": {"type": "polygon", "points": _star16(), "corner_r": 1.5},
                           "z0": 0, "z1": 5, "mode": "add"})]
    for name, prog in cases.items():
        src = program_to_cadquery(prog)
        compile(src, "model.py", "exec")
        # parameters are named at the top, before the helpers and features
        assert src.index("# ---------------------------------------------------------------- parameters") < \
            src.index("def workplane")
    src = program_to_cadquery(cases["star16_rounded"])
    assert src.count("(") >= 16 and "base_corner_r = 1.5" in src
    # the polygon helper opens the polygon by a disk (decision 0021): convex corners round, concave stay sharp
    assert "opened_polygon(points, corner_r)" in src and "def opened_polygon(points, corner_r):" in src


def test_codegen_too_large_radius_stays_sharp():
    """A radius whose inner polygon degenerates leaves the polygon sharp (as in the executor); the
    generated script says so and passes corner_r = 0."""
    thin = [Action("extrude", {"plane": "XY", "profile": {"type": "polygon", "points": [[0, 0], [10, 0], [10, 2], [0, 2]],
                                                          "corner_r": 1.5}, "z0": 0, "z1": 1, "mode": "add"})]
    src = program_to_cadquery(thin)
    compile(src, "model.py", "exec")
    assert "base_corner_r = 0.0  # too large for this polygon: cadflash keeps it sharp" in src
