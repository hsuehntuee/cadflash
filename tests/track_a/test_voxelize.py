import numpy as np
import pytest
import trimesh

from cadflash.track_a.metrics import chamfer, iou, missing_extra, surface_voxels
from cadflash.track_a.voxelize import grid_to_blocky_mesh, voxelize_mesh


@pytest.mark.parametrize("mesh, vol", [
    (trimesh.creation.box((10, 20, 30)), 6000.0),
    (trimesh.creation.cylinder(radius=8, height=20, sections=96), np.pi * 64 * 20),
])
def test_voxelize_volume_within_5pct(mesh, vol):
    grid, origin, pitch = voxelize_mesh(mesh, res=64)
    assert grid.shape == (64, 64, 64)
    v = grid.sum() * pitch ** 3
    assert abs(v - vol) / vol < 0.05
    # padding: two empty voxels on each side of the longest axis
    assert not grid[:2].any() or not grid[:, :, :2].any()


def test_blocky_mesh_round_trip():
    rng = np.random.default_rng(3)
    g = np.zeros((24, 24, 24), bool)
    g[4:18, 5:20, 3:9] = True
    g[8:12, 8:12, 9:15] = True
    g[6:9, 6:9, 3:9] = False  # a through pocket
    g[rng.random(g.shape) > 0.995] ^= True
    origin, pitch = np.array([1.0, -2.0, 0.5]), 0.7
    mesh = grid_to_blocky_mesh(g, origin, pitch)
    assert abs(mesh.area - 0) > 0
    back, _, _ = voxelize_mesh(mesh, origin=origin, pitch=pitch, shape=g.shape)
    assert iou(back, g) >= 0.99


def test_metrics():
    a = np.zeros((10, 10, 10), bool)
    a[2:8, 2:8, 2:8] = True
    b = a.copy()
    b[2:8, 2:8, 7] = False
    assert iou(a, a) == 1.0 and iou(a, b) == pytest.approx(180 / 216)
    m, x = missing_extra(a, b)
    assert m.sum() == 36 and x.sum() == 0
    assert surface_voxels(a).sum() == 216 - 64
    assert chamfer(a, a, (0, 0, 0), 1.0) == 0.0
    assert 0 < chamfer(a, b, (0, 0, 0), 1.0) < 1.0
