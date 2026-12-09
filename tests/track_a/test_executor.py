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
