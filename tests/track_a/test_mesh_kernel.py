"""Exact mesh kernel (manifold3d) versus the voxel executor, and the mesh metrics."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")

from cadflash.core.dsl import Action  # noqa: E402
from cadflash.track_a.executor import VoxelExecutor, grid_frame  # noqa: E402
from cadflash.track_a.generator import FAMILIES, generate, program_bounds  # noqa: E402
from cadflash.track_a.mesh_kernel import (  # noqa: E402
    HAVE_MANIFOLD,
    mesh_to_manifold,
    program_to_manifold,
    program_to_trimesh,
    volume_iou,
)
from cadflash.track_a.metrics import iou, mesh_chamfer, mesh_volume_iou  # noqa: E402
from cadflash.track_a.ops import PLANE_AXES  # noqa: E402
from cadflash.track_a.voxelize import voxelize_mesh  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "src"

# A generic sub-voxel offset: no face of a 0.5 mm-quantised program lands exactly on a voxel centre.
GENERIC_SHIFT = np.array([0.3183099, 0.2718282, 0.1414214])


def _ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def _poly12():
    # a 12-point concave "plus" outline, counter-clockwise
    return [[-6, -18], [6, -18], [6, -6], [18, -6], [18, 6], [6, 6], [6, 18], [-6, 18], [-6, 6], [-18, 6],
            [-18, -6], [-6, -6]]


HAND_CASES = {
    "rotated_rect": [_ext("XY", {"type": "rect", "cx": 3, "cy": -2, "w": 50, "h": 22, "rot": 27.5}, 0, 8)],
    "rounded_rect": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 36}, 0, 10),
                     Action("fillet", {"step": 0, "r": 8.0})],
    "slot_rect_full_round": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 20, "rot": 10,
                                         "corner_r": 10.0}, 0, 6)],
    "concave_L6": [_ext("YZ", {"type": "polygon", "points": [[0, 0], [40, 0], [40, 8], [8, 8], [8, 45], [0, 45]]},
                        -25, 25)],
    "concave_L6_rounded": [_ext("XY", {"type": "polygon", "points": [[0, 0], [40, 0], [40, 10], [10, 10], [10, 45],
                                                                    [0, 45]], "corner_r": 4.0}, 0, 6)],
    "concave_12": [_ext("XY", {"type": "polygon", "points": _poly12()}, 0, 7),
                   Action("hole", {"plane": "XY", "cx": 0, "cy": 0, "r": 3.0})],
    "concave_12_rounded": [_ext("XY", {"type": "polygon", "points": _poly12(), "corner_r": 3.0}, 0, 7)],
    "rounded_convex_polygon": [_ext("XY", {"type": "polygon", "points": [[0, 0], [50, 5], [42, 38], [8, 30]]}, 0, 9),
                               Action("fillet", {"step": 0, "r": 5.0})],
    "blind_hole": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 50, "h": 40}, 0, 20),
                   Action("hole", {"plane": "XY", "cx": 5, "cy": -3, "r": 6.0, "z0": 8.0, "z1": 25.0}),
                   Action("hole", {"plane": "YZ", "cx": 0, "cy": 10, "r": 4.0, "z0": -30.0, "z1": -5.0})],
    "cut_xz": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 40}, 0, 30),
               _ext("XZ", {"type": "rect", "cx": 10, "cy": 22, "w": 20, "h": 30, "rot": 15}, -12, 25, mode="cut"),
               Action("hole", {"plane": "XZ", "cx": -15, "cy": 12, "r": 5.0})],
    "cut_yz": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 40}, 0, 30),
               _ext("YZ", {"type": "polygon", "points": [[-10, 18], [12, 18], [0, 34]]}, -40, 10, mode="cut"),
               Action("hole", {"plane": "YZ", "cx": -8, "cy": 9, "r": 4.0})],
}


def _frame(program, res=64):
    return grid_frame(*program_bounds(program), res=res)


def _voxel_agreement(program, shape, origin, pitch, mesh=None):
    mesh = program_to_trimesh(program) if mesh is None else mesh
    target = VoxelExecutor(shape, origin, pitch).execute(program)
    grid, _, _ = voxelize_mesh(mesh, origin=origin, pitch=pitch, shape=shape)
    return iou(grid, target), grid, np.asarray(target)


def _tie_voxels(program, origin, pitch, shape, tol=1e-6):
    """Voxels whose centre lies (within tol) on a cap plane (z0/z1) of an extrude or blind hole:
    the executor counts such centres as inside an added solid, the ray voxeliser as outside."""
    tie = np.zeros(shape, dtype=bool)
    for a in program:
        if a.op not in ("extrude", "hole") or a.params.get("z0") is None:
            continue
        na = PLANE_AXES[a.params["plane"]][2]
        c = origin[na] + (np.arange(shape[na]) + 0.5) * pitch
        for z in (float(a.params["z0"]), float(a.params["z1"])):
            hit = np.abs(c - z) <= tol
            idx = [slice(None)] * 3
            idx[na] = hit
            tie[tuple(idx)] = True
    return tie


def test_have_manifold():
    assert HAVE_MANIFOLD


@pytest.mark.parametrize("family", FAMILIES)
def test_kernel_agrees_with_voxel_executor_on_generator(family):
    """For seeds 0..7: the voxelised kernel mesh has IoU >= 0.99 against the generator's target
    grid. Where a cap face lies exactly on a row of voxel centres the two voxelisations break the
    tie differently (executor: closed solid; ray voxeliser: half-open), so those samples must also
    show that every disagreeing voxel is such a tie, and must agree in a generic (shifted) frame."""
    for seed in range(8):
        smp = generate(seed, family)
        mesh = program_to_trimesh(smp.program)
        assert mesh.is_watertight, (family, seed)
        shape = smp.target_grid.shape
        grid, _, _ = voxelize_mesh(mesh, origin=smp.origin, pitch=smp.pitch, shape=shape)
        v = iou(grid, smp.target_grid)
        if v < 0.99:
            diff = grid != smp.target_grid
            tie = _tie_voxels(smp.program, smp.origin, smp.pitch, shape)
            assert not (diff & ~tie).any(), (family, seed, v)
        v_generic, _, _ = _voxel_agreement(smp.program, shape, smp.origin + GENERIC_SHIFT * smp.pitch, smp.pitch,
                                           mesh)
        assert v_generic >= 0.99, (family, seed, v_generic)


@pytest.mark.parametrize("name", sorted(HAND_CASES))
def test_kernel_agrees_on_hand_cases(name):
    program = HAND_CASES[name]
    mesh = program_to_trimesh(program)
    assert mesh.is_watertight and mesh.volume > 0
    shape, origin, pitch = _frame(program)
    for off in (np.zeros(3), GENERIC_SHIFT):
        v, _, _ = _voxel_agreement(program, shape, origin + off * pitch, pitch, mesh)
        assert v >= 0.99, (name, off, v)


def test_kernel_volumes_exact():
    # 60 x 36 x 10 box with r = 8 corners: area = w*h - (4 - pi) r^2
    m = program_to_manifold(HAND_CASES["rounded_rect"], segments=720)
    assert m.volume() == pytest.approx((60 * 36 - (4 - np.pi) * 64) * 10, rel=2e-4)
    # blind hole r=6 depth 12 (8..20) and side hole r=4 from x=-25 to -5 (20 mm inside)
    m = program_to_manifold(HAND_CASES["blind_hole"], segments=720)
    expect = 50 * 40 * 20 - np.pi * 36 * 12 - np.pi * 16 * 20
    assert m.volume() == pytest.approx(expect, rel=2e-4)
    # concave L, no rounding
    m = program_to_manifold(HAND_CASES["concave_L6"])
    assert m.volume() == pytest.approx((40 * 8 + 8 * 37) * 50, rel=1e-9)


def test_plane_mapping():
    prof = {"type": "rect", "cx": 10, "cy": 20, "w": 4, "h": 6}
    for plane in ("XY", "XZ", "YZ"):
        m = program_to_trimesh([_ext(plane, prof, 1, 3)])
        ua, va, na = PLANE_AXES[plane]
        lo, hi = m.bounds
        assert lo[ua] == pytest.approx(8) and hi[ua] == pytest.approx(12)
        assert lo[va] == pytest.approx(17) and hi[va] == pytest.approx(23)
        assert lo[na] == pytest.approx(1) and hi[na] == pytest.approx(3)
        assert m.volume == pytest.approx(48)


def test_through_hole_goes_through_everything_so_far():
    prog = [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 20, "h": 20}, 0, 5),
            _ext("XY", {"type": "circle", "cx": 0, "cy": 0, "r": 4}, 5, 40),
            Action("hole", {"plane": "XY", "cx": 0, "cy": 0, "r": 2})]
    m = program_to_manifold(prog, segments=720)
    expect = 400 * 5 + np.pi * 16 * 35 - np.pi * 4 * 40
    assert m.volume() == pytest.approx(expect, rel=2e-4)
    # a hole before any material, and a cut, are no-ops; an empty program is empty
    assert program_to_manifold([Action("hole", {"plane": "XY", "cx": 0, "cy": 0, "r": 2})]).is_empty()
    assert program_to_manifold([]).is_empty()


def test_program_dicts_and_stop_are_accepted():
    prog = HAND_CASES["concave_12"]
    dicts = [a.to_dict() for a in prog] + [{"op": "stop", "params": {}}]
    assert program_to_manifold(dicts).volume() == pytest.approx(program_to_manifold(prog).volume())


def test_volume_iou_shifted_cube():
    a = trimesh.creation.box((10, 10, 10))
    b = a.copy()
    b.apply_translation((5, 0, 0))
    assert abs(volume_iou(a, b) - 1 / 3) < 1e-6
    assert abs(volume_iou(a, a) - 1.0) < 1e-12
    c = a.copy()
    c.apply_translation((20, 0, 0))
    assert volume_iou(a, c) == 0.0


def test_mesh_to_manifold_rejects_non_manifold():
    box = trimesh.creation.box((10, 10, 10))
    assert mesh_to_manifold(box) is not None
    open_box = trimesh.Trimesh(box.vertices, box.faces[:-1], process=False)
    assert mesh_to_manifold(open_box) is None
    assert mesh_to_manifold(trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))) is None
    with pytest.raises(ValueError):
        volume_iou(open_box, box)


def _box_with_flipped_face():
    box = trimesh.creation.box((10, 10, 10))
    f = box.faces.copy()
    f[0] = f[0][::-1]  # inconsistent orientation: not a valid oriented manifold
    return trimesh.Trimesh(box.vertices, f, process=False)


def test_mesh_volume_iou_exact_and_voxel_fallback():
    a = trimesh.creation.box((10, 10, 10))
    b = a.copy()
    b.apply_translation((5, 0, 0))
    v, method = mesh_volume_iou(a, b)
    assert method == "exact" and abs(v - 1 / 3) < 1e-6
    bad = _box_with_flipped_face()
    assert mesh_to_manifold(bad) is None
    v, method = mesh_volume_iou(bad, a)
    assert method == "voxel" and v == pytest.approx(1.0, abs=1e-9)
    v, method = mesh_volume_iou(bad, b)
    assert method == "voxel" and v == pytest.approx(1 / 3, abs=0.02)


def test_mesh_chamfer_self_and_monotone():
    mesh = program_to_trimesh(generate(0, "l_bracket").program)
    diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    assert mesh_chamfer(mesh, mesh) < 0.002 * diag
    vals = []
    for d in (0.5, 1.0, 2.0):
        m2 = mesh.copy()
        m2.apply_translation((d, 0, 0))
        vals.append(mesh_chamfer(mesh, m2))
    assert vals[0] < vals[1] < vals[2]
    assert mesh_chamfer(mesh, mesh, seed=3) == mesh_chamfer(mesh, mesh, seed=3)


def test_module_imports_without_manifold(tmp_path):
    """Without manifold3d: the kernel module imports, HAVE_MANIFOLD is False, and the export
    falls back to the blocky voxel STL."""
    code = f"""
import sys
sys.modules['manifold3d'] = None
from cadflash.track_a import mesh_kernel
assert mesh_kernel.HAVE_MANIFOLD is False
from cadflash.track_a.export import export_program
from cadflash.track_a.generator import generate
smp = generate(0, 'plate_holes')
logs = []
out = export_program(smp.program, smp.target_grid, smp.origin, smp.pitch, r'{tmp_path}', log=lambda l, m: logs.append(m))
assert set(out) >= {{'program', 'cadquery', 'stl', 'scad'}}, out
assert any('blocky voxel mesh' in m for m in logs), logs
try:
    mesh_kernel.program_to_manifold(smp.program)
except ImportError:
    pass
else:
    raise SystemExit('expected ImportError')
print('OK')
"""
    env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr


def test_mesh_surface_distance():
    pytest.importorskip("rtree")
    from cadflash.track_a.metrics import mesh_surface_distance

    a = program_to_trimesh(HAND_CASES["rounded_rect"])
    # a different triangulation of (nearly) the same surface: no sampling floor
    b = program_to_trimesh(HAND_CASES["rounded_rect"], segments=128)
    assert mesh_surface_distance(a, a, n=1024) < 1e-9
    assert mesh_surface_distance(a, b, n=1024) < 0.05
    vals = []
    for d in (0.5, 1.0, 2.0):
        m2 = a.copy()
        m2.apply_translation((0, 0, d))
        vals.append(mesh_surface_distance(a, m2, n=1024))
    assert vals[0] < vals[1] < vals[2]
    # top and bottom caps (2 * 60 * 36 of the area) move by d, the side walls not at all
    area = a.area
    assert vals[1] == pytest.approx(2 * (60 * 36 - (4 - np.pi) * 64) / area * 1.0, rel=0.1)


def _star16(r_out=30.0, r_in=14.0):
    import math

    return [[round((r_out if k % 2 == 0 else r_in) * math.cos(2 * math.pi * k / 16), 3),
             round((r_out if k % 2 == 0 else r_in) * math.sin(2 * math.pi * k / 16), 3)] for k in range(16)]


@pytest.mark.parametrize("r", [1.0, 3.0, 6.0, 12.0])
def test_kernel_agrees_on_rounded_concave_star(r):
    """16-point concave star with growing corner_r, up to radii where the inner polygon
    self-intersects or flips (the profile then stays sharp in both)."""
    from cadflash.track_a.mesh_kernel import rounding_keeps_polygon

    prog = [_ext("XY", {"type": "polygon", "points": _star16(), "corner_r": r}, 0, 10)]
    mesh = program_to_trimesh(prog)
    assert mesh.is_watertight
    shape, origin, pitch = _frame(prog)
    v, _, _ = _voxel_agreement(prog, shape, origin + GENERIC_SHIFT * pitch, pitch, mesh)
    assert v >= 0.99, (r, v, rounding_keeps_polygon(_star16(), r))


def test_local_simplicity_rule_matches_dsl():
    from cadflash.track_a import mesh_kernel

    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(3, 17))
        pts = np.round(rng.uniform(-10, 10, size=(n, 2)), 0).tolist()
        assert mesh_kernel._polygon_is_simple_local(pts) == mesh_kernel.polygon_is_simple(pts)


@pytest.mark.parametrize("pts,r", [([[0, 0], [40, 0], [40, 10], [10, 10], [10, 45], [0, 45]], 6.0),
                                   ([[0, 0], [10, 0], [10, 2], [0, 2]], 1.5),
                                   (_star16(), 20.0)])
def test_kernel_agrees_when_rounding_degenerates(pts, r):
    from cadflash.track_a.mesh_kernel import rounding_keeps_polygon

    prog = [_ext("XY", {"type": "polygon", "points": pts, "corner_r": r}, 0, 10)]
    mesh = program_to_trimesh(prog)
    assert mesh.is_watertight
    if not rounding_keeps_polygon(pts, r):  # sharp: exactly the polygon's area
        from cadflash.track_a.profiles import polygon_area

        assert mesh.volume == pytest.approx(10 * polygon_area(pts), rel=1e-9)
    shape, origin, pitch = _frame(prog)
    for off in (np.zeros(3), GENERIC_SHIFT):
        v, _, _ = _voxel_agreement(prog, shape, origin + off * pitch, pitch, mesh)
        assert v >= 0.99, (r, v)


# ---------------------------------------------------------------- M2: exact judge (contract K2)

def _plate(holes):
    prog = [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 80, "h": 50}, 0, 8)]
    return prog + [Action("hole", {"plane": "XY", "cx": x, "cy": y, "r": 4.0}) for x, y in holes]


def test_exact_judge_imports_and_matches_volume_iou_on_generator_samples():
    from cadflash.track_a.mesh_kernel import ExactJudge, JudgeUnavailable  # noqa: F401

    for family in FAMILIES:
        for seed in (0, 1, 2):
            smp = generate(seed, family)
            target = program_to_trimesh(smp.program, segments=64)  # a different tessellation
            judge = ExactJudge(target)
            assert judge.ok and judge.target_volume == pytest.approx(target.volume, rel=1e-9)
            progs = [smp.program, smp.program[:-1], smp.program[:1], smp.program[:-1] + [smp.program[-1]]]
            for p in progs:
                ref = volume_iou(program_to_manifold(p), mesh_to_manifold(target))
                assert abs(judge.iou(p) - ref) <= 1e-9, (family, seed, len(p))
            v = judge.volumes(smp.program)
            assert set(v) == {"inter", "union", "result", "target"}
            assert v["result"] == pytest.approx(program_to_manifold(smp.program).volume(), rel=1e-9)
            assert v["union"] == pytest.approx(v["result"] + v["target"] - v["inter"], rel=1e-12)


def test_exact_judge_prefix_cache_and_dicts():
    from cadflash.track_a.mesh_kernel import ExactJudge

    prog = _plate([(-30, -15), (30, -15), (-30, 15), (30, 15)])
    judge = ExactJudge(program_to_trimesh(prog))
    assert judge.iou(prog) == pytest.approx(1.0, abs=1e-9)
    applied = judge.stats["ops_applied"]
    variant = prog[:-1] + [Action("hole", {"plane": "XY", "cx": 30, "cy": 15, "r": 5.0})]
    ref = volume_iou(program_to_manifold(variant), mesh_to_manifold(program_to_trimesh(prog)))
    assert judge.iou(variant) == pytest.approx(ref, abs=1e-9)
    assert judge.stats["ops_applied"] == applied + 1  # only the last operation was built
    # dicts, a trailing stop and a fillet that rewrites an earlier extrude
    dicts = [a.to_dict() for a in prog] + [{"op": "stop", "params": {}}]
    assert judge.iou(dicts) == pytest.approx(judge.iou(prog), abs=1e-12)
    fil = prog + [Action("fillet", {"step": 0, "r": 6.0})]
    ref = volume_iou(program_to_manifold(fil), mesh_to_manifold(program_to_trimesh(prog)))
    assert judge.iou(fil) == pytest.approx(ref, abs=1e-9) and judge.iou(fil) < 1.0
    # empty program, a hole before any material, disjoint parts
    assert judge.iou([]) == 0.0
    assert judge.iou([Action("hole", {"plane": "XY", "cx": 0, "cy": 0, "r": 2})]) == 0.0
    far = [_ext("XY", {"type": "rect", "cx": 500, "cy": 0, "w": 10, "h": 10}, 0, 8)]
    assert judge.iou(far) == 0.0 and judge.volumes(far)["result"] == pytest.approx(800.0)


def test_exact_judge_unavailable_for_open_mesh():
    from cadflash.track_a.mesh_kernel import ExactJudge, JudgeUnavailable

    box = trimesh.creation.box((10, 10, 10))
    open_box = trimesh.Trimesh(box.vertices, box.faces[:-1], process=False)
    judge = ExactJudge(open_box)
    assert judge.ok is False and judge.reason
    prog = [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 10, "h": 10}, -5, 5)]
    for call in (lambda: judge.iou(prog), lambda: judge.volumes(prog), lambda: judge.residual_boxes(prog),
                 lambda: judge.solid(prog)):
        with pytest.raises(JudgeUnavailable):
            call()
    assert issubclass(JudgeUnavailable, RuntimeError)
    assert ExactJudge(_box_with_flipped_face()).ok is False
    assert ExactJudge(box).ok is True


def test_residual_boxes_finds_the_missing_hole():
    from cadflash.track_a.mesh_kernel import ExactJudge

    target = _plate([(-25, 0), (25, 0)])
    judge = ExactJudge(program_to_trimesh(target))
    res = judge.residual_boxes(target[:-1])  # the program lacks the hole at (25, 0)
    assert [b["kind"] for b in res["boxes"]] == ["extra"]
    b = res["boxes"][0]
    assert b["volume_mm3"] == pytest.approx(program_to_manifold(_plate([])).volume()
                                            - program_to_manifold(_plate([(25, 0)])).volume(), rel=1e-6)
    assert b["min"][:2] == pytest.approx([21, -4], abs=1e-6) and b["max"][:2] == pytest.approx([29, 4], abs=1e-6)
    assert b["min"][2] == pytest.approx(0, abs=1e-6) and b["max"][2] == pytest.approx(8, abs=1e-6)
    assert res["missing_frac"] == pytest.approx(0, abs=1e-9)
    assert res["extra_frac"] == pytest.approx(b["volume_mm3"] / judge.target_volume, rel=1e-9)
    # a program with an extra hole: one 'missing' piece; boxes sorted by volume and capped
    res = judge.residual_boxes(target + [Action("hole", {"plane": "XY", "cx": 0, "cy": 0, "r": 6.0})])
    assert [b["kind"] for b in res["boxes"]] == ["missing"]
    res = judge.residual_boxes(_plate([(-25, 0), (25, 0), (0, 0)])[:1], max_boxes=1)
    assert len(res["boxes"]) == 1 and res["boxes"][0]["kind"] == "extra"
    assert judge.residual_boxes(target)["boxes"] == []


def test_exact_judge_speed_smoke():
    """Last-operation variants cost much less than judging from scratch (timing is reported in
    docs/results/m2-D-kernel.md; here only a loose bound so a loaded machine does not fail)."""
    import time

    from cadflash.track_a.mesh_kernel import ExactJudge

    prog = _plate([(-30, -15), (30, -15), (-30, 15), (30, 15)])
    judge = ExactJudge(program_to_trimesh(prog, segments=64))
    judge.iou(prog)
    ts = []
    for k in range(9):
        variant = prog[:-1] + [Action("hole", {"plane": "XY", "cx": 30.0, "cy": 15.0, "r": 3.0 + 0.2 * k})]
        t = time.perf_counter()
        judge.iou(variant)
        ts.append(time.perf_counter() - t)
    assert sorted(ts)[4] < 0.25


def test_cut_flush_with_the_top_face_leaves_no_sheet():
    """A cavity cut whose profile ends exactly on the block's top face must open the top. Before
    the fix the 2D profile's quantised coordinates missed the block's top by about 1e-9 mm and the
    exported STL kept a zero-thickness lid over the cavity (thingi_65004, demo milestone)."""
    import numpy as np
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    top = 24.7239
    block = {"op": "extrude", "params": {"plane": "XY", "profile": {"type": "rect", "cx": 0.0, "cy": 0.0,
             "w": 81.929, "h": 60.0}, "z0": 0.0, "z1": top, "mode": "add"}}
    cavity = {"op": "extrude", "params": {"plane": "XZ", "profile": {"type": "polygon", "points": [
        [-39.3645, 1.0], [39.3645, 1.0], [39.3645, top], [-39.3645, top]]}, "z0": -28.4, "z1": 28.4,
        "mode": "cut"}}
    m = program_to_trimesh([block, cavity])
    assert m.is_watertight
    expect = 81.929 * 60.0 * top - 2 * 39.3645 * 2 * 28.4 * (top - 1.0)
    assert abs(m.volume - expect) < 1e-6 * expect
    at_top = np.abs(m.triangles_center[:, 2] - top) < 1e-4
    rim = 81.929 * 60.0 - 2 * 39.3645 * 2 * 28.4
    assert m.area_faces[at_top].sum() < rim + 1e-3  # the rim only, no lid
