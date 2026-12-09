import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.track_a.executor import VoxelExecutor, grid_frame, resolve_fillets
from cadflash.track_a.ops import REGISTRY


def box(cx, cy, w, h, z0, z1, mode="add", plane="XY", **kw):
    prof = {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h, **kw}
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


@pytest.fixture
def ex():
    shape, origin, pitch = grid_frame([-10, -10, 0], [10, 10, 20], res=64)
    return VoxelExecutor(shape, origin, pitch)


def test_box_voxel_count_within_3pct():
    shape, origin, pitch = grid_frame([0, 0, 0], [10, 20, 30], res=64)
    ex = VoxelExecutor(shape, origin, pitch)
    g = ex.execute([box(5, 10, 10, 20, 0, 30)])
    vol = g.sum() * pitch ** 3
    assert abs(vol - 6000) / 6000 < 0.03


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
def test_planes_put_the_slab_on_the_right_axis(ex, plane):
    g = ex.execute([box(0, 5, 4, 2, 2, 8, plane=plane)])
    idx = np.argwhere(g)
    c = ex.origin + (idx + 0.5) * ex.pitch
    ua, va, na = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}[plane]
    assert c[:, ua].min() > -2 and c[:, ua].max() < 2
    assert c[:, va].min() > 4 and c[:, va].max() < 6
    assert c[:, na].min() > 2 and c[:, na].max() < 8


def test_add_cut_hole_fillet(ex):
    base = box(0, 0, 16, 16, 0, 10)
    g0 = ex.execute([base])
    pocket = box(0, 0, 6, 6, 5, 11, mode="cut")
    g1 = ex.execute([base, pocket])
    assert g1.sum() < g0.sum() and not (g1 & ~g0).any()
    assert np.array_equal(g1, g0 & ~ex.execute([box(0, 0, 6, 6, 5, 11)]))
    hole = Action("hole", {"plane": "XY", "cx": 4, "cy": 4, "r": 1.5})
    g2 = ex.execute([base, hole])
    removed = g0 & ~g2
    zc = ex.centres[2][np.argwhere(removed)[:, 2]]
    assert removed.any() and zc.min() < 0.5 and zc.max() > 9.5  # through all
    blind = Action("hole", {"plane": "XY", "cx": 4, "cy": 4, "r": 1.5, "z0": 6, "z1": 20})
    assert (g0 & ~ex.execute([base, blind])).sum() < removed.sum()
    fil = Action("fillet", {"step": 0, "r": 4.0})
    g3 = ex.execute([base, fil])
    assert g3.sum() < g0.sum() and not (g3 & ~g0).any()
    corner = ex.execute([box(7.5, 7.5, 1, 1, 0, 10)])
    assert (corner & g0).any() and not (corner & g3).any()
    # fillet replays: a later op sees the rounded profile
    g4 = ex.execute([base, hole, fil])
    assert np.array_equal(g4, g3 & g2)


def test_fillet_validation():
    with pytest.raises(ValueError):
        resolve_fillets([Action("fillet", {"step": 0, "r": 1.0})])
    circ = Action("extrude", {"plane": "XY", "profile": {"type": "circle", "cx": 0, "cy": 0, "r": 3}, "z0": 0,
                              "z1": 1, "mode": "add"})
    with pytest.raises(ValueError, match="circle"):
        resolve_fillets([circ, Action("fillet", {"step": 0, "r": 1.0})])


def test_executor_determinism_and_cache(ex):
    prog = [box(0, 0, 16, 16, 0, 10), Action("hole", {"plane": "XY", "cx": 4, "cy": 4, "r": 1.5}),
            Action("fillet", {"step": 0, "r": 3.0})]
    a = ex.execute(prog)
    b = VoxelExecutor(ex.shape, ex.origin, ex.pitch).execute(prog)
    c = ex.execute(prog)  # cached
    assert np.array_equal(a, b) and np.array_equal(a, c)
    assert not a.flags.writeable


def test_registry_rejects_bad_track_a_actions():
    with pytest.raises(ValueError, match="z0"):
        REGISTRY.validate(box(0, 0, 1, 1, 5, 5))
    with pytest.raises(ValueError, match="w and h"):
        REGISTRY.validate(box(0, 0, 0, 1, 0, 5))
    bad_poly = Action("extrude", {"plane": "XY", "profile": {"type": "polygon", "points": [[0, 0], [0, 1], [1, 0]]},
                                  "z0": 0, "z1": 1, "mode": "add"})
    with pytest.raises(ValueError, match="counter-clockwise"):
        REGISTRY.validate(bad_poly)
    REGISTRY.validate(Action("hole", {"plane": "XZ", "cx": 0, "cy": 0, "r": 1}))


# ---------------------------------------------------------------- M1: reference implementation

def _reference_execute(ex, program):
    """Straightforward evaluation: every voxel's sample point tested against every action on the
    full grid (no bounding boxes, no caches, no broadcasting tricks)."""
    from cadflash.track_a.executor import SAMPLE_OFFSET
    from cadflash.track_a.profiles import inside

    idx = np.indices(ex.shape).reshape(3, -1).T.astype(np.float64)
    P = ex.origin + (idx + 0.5 + np.asarray(SAMPLE_OFFSET)) * ex.pitch
    grid = np.zeros(len(P), bool)
    for a in resolve_fillets(program):
        if a is None:
            continue
        p = a.params
        ua, va, na = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}[p["plane"]]
        if a.op == "extrude":
            prof, z0, z1 = p["profile"], p["z0"], p["z1"]
        else:
            prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
            z0 = -np.inf if p.get("z0") is None else p["z0"]
            z1 = np.inf if p.get("z1") is None else p["z1"]
        m = inside(P[:, ua], P[:, va], prof) & (P[:, na] >= z0) & (P[:, na] <= z1)
        if a.op == "extrude" and p["mode"] == "add":
            grid |= m
        else:
            grid &= ~m
    return grid.reshape(ex.shape)


def test_executor_matches_reference_on_random_programs(ex):
    rng = np.random.default_rng(7)
    planes = ["XY", "XZ", "YZ"]
    for trial in range(12):
        prog = [box(0, 0, 16, 16, 0, 12, plane=planes[trial % 3])]
        for _ in range(5):
            plane = planes[rng.integers(3)]
            cu, cv = rng.uniform(-9, 9, 2)
            kind = rng.integers(5)
            z0 = float(rng.uniform(-2, 15))
            z1 = z0 + float(rng.uniform(0.3, 12))
            mode = "add" if rng.uniform() < 0.4 else "cut"
            if kind == 0:
                prof = {"type": "rect", "cx": cu, "cy": cv, "w": rng.uniform(1, 12), "h": rng.uniform(1, 12),
                        "rot": float(rng.uniform(-60, 60))}
            elif kind == 1:
                prof = {"type": "circle", "cx": cu, "cy": cv, "r": rng.uniform(0.5, 6)}
            elif kind == 2:
                w, h, t = rng.uniform(4, 12, 3)
                t = min(t, w - 1, h - 1) / 2
                prof = {"type": "polygon", "points": [[cu, cv], [cu + w, cv], [cu + w, cv + t], [cu + t, cv + t],
                                                      [cu + t, cv + h], [cu, cv + h]]}
            elif kind == 3:
                prog.append(Action("hole", {"plane": plane, "cx": cu, "cy": cv, "r": rng.uniform(0.5, 4)}))
                continue
            else:
                prog.append(Action("hole", {"plane": plane, "cx": cu, "cy": cv, "r": rng.uniform(0.5, 4), "z0": z0,
                                            "z1": z1}))
                continue
            prog.append(Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode}))
        if trial % 2 == 0:
            prog.append(Action("fillet", {"step": 0, "r": float(rng.uniform(0.5, 4))}))
        for a in prog:
            REGISTRY.validate(a)
        assert np.array_equal(ex.execute(prog), _reference_execute(ex, prog)), prog
        # step-by-step apply equals the cached execute
        g = ex.empty()
        for a in prog:
            if a.op != "fillet":
                g = ex.apply(g, a)
        if prog[-1].op != "fillet":
            assert np.array_equal(g, ex.execute(prog))


def test_boundary_samples_are_half_open(ex):
    """A face exactly on a plane of voxel centres: the sample offset decides it consistently in
    +x, +y, +z (a slab [z0, z1] with z1 on a centre plane excludes that layer, z0 includes it)."""
    from cadflash.track_a.executor import SAMPLE_OFFSET

    zc = ex.origin[2] + (20 + 0.5) * ex.pitch  # a centre plane
    g = ex.execute([box(0, 0, 4, 4, zc - 3 * ex.pitch, zc)])
    assert not g[:, :, 20].any() and g[:, :, 19].any()
    g = ex.execute([box(0, 0, 4, 4, zc, zc + 3 * ex.pitch)])
    assert g[:, :, 20].any() and not g[:, :, 23].any()
    assert all(0 < o < 1e-3 for o in SAMPLE_OFFSET)


def test_sample_offset_matches_the_voxeliser():
    from cadflash.track_a import voxelize
    from cadflash.track_a.executor import SAMPLE_OFFSET

    nudge = getattr(voxelize, "_NUDGE3", None)
    if nudge is None:
        pytest.skip("voxelize has no per-axis sample offset")
    assert tuple(nudge) == tuple(SAMPLE_OFFSET)


def test_execute_window_equals_slice(ex):
    prog = [box(0, 0, 16, 16, 0, 10), Action("hole", {"plane": "XY", "cx": 4, "cy": 4, "r": 1.5}),
            box(0, 0, 6, 6, 5, 11, mode="cut"), Action("fillet", {"step": 0, "r": 3.0})]
    full = ex.execute(prog)
    for w in [(slice(0, 64), slice(0, 64), slice(0, 64)), (slice(5, 20), slice(40, 60), slice(10, 30)),
              (slice(30, 31), slice(0, 64), slice(33, 34))]:
        assert np.array_equal(ex.execute_window(prog, w), full[w])


def test_64_point_rounded_polygon_matches_the_kernel():
    """M2: polygons up to 64 points; corner_r is the opening in the executor and in the kernel."""
    pytest.importorskip("manifold3d")
    import math

    from cadflash.track_a.generator import program_bounds
    from cadflash.track_a.mesh_kernel import program_to_trimesh
    from cadflash.track_a.metrics import iou
    from cadflash.track_a.voxelize import voxelize_mesh

    gear = [[round((40.0 if k % 2 == 0 else 33.0) * math.cos(2 * math.pi * k / 64), 4),
             round((40.0 if k % 2 == 0 else 33.0) * math.sin(2 * math.pi * k / 64), 4)] for k in range(64)]
    prog = [Action("extrude", {"plane": "XZ", "profile": {"type": "polygon", "points": gear, "corner_r": 1.0},
                               "z0": -4, "z1": 6, "mode": "add"}),
            Action("hole", {"plane": "XZ", "cx": 0, "cy": 0, "r": 10.0})]
    for a in prog:
        REGISTRY.validate(a)
    mesh = program_to_trimesh(prog)
    shape, origin, pitch = grid_frame(*program_bounds(prog), res=96)
    for off in (np.zeros(3), np.array([0.318, 0.272, 0.141])):
        o = origin + off * pitch
        target = VoxelExecutor(shape, o, pitch).execute(prog)
        grid, _, _ = voxelize_mesh(mesh, origin=o, pitch=pitch, shape=shape)
        assert iou(grid, target) >= 0.99
