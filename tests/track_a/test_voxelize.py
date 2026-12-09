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


# ---------------------------------------------------------------- M1 front end (package B)

def _fixtures():
    import sys
    from pathlib import Path

    pytest.importorskip("manifold3d")
    sys.path.insert(0, str(Path(__file__).parent))
    import mesh_fixtures_b

    return mesh_fixtures_b


@pytest.mark.parametrize("res", [32, 64, 100, 160])
def test_voxelize_resolutions(res):
    mesh = trimesh.creation.box((10, 20, 30))
    info = {}
    grid, origin, pitch = voxelize_mesh(mesh, res=res, info=info)
    assert grid.shape == (res, res, res) and info["mode"] == "fast" and info["odd_columns"] == 0
    assert abs(grid.sum() * pitch ** 3 - 6000.0) / 6000.0 < 0.1
    with pytest.raises(ValueError):
        voxelize_mesh(mesh, res=4)
    with pytest.raises(ValueError):
        voxelize_mesh(mesh, res=res, mode="exact")


@pytest.mark.parametrize("name", ["bracket", "l_bracket", "flange", "box"])
def test_robust_mode_equals_fast_mode_on_watertight(name):
    F = _fixtures()
    mesh = F.make(name)
    for res in (32, 64, 160):
        fast = voxelize_mesh(mesh, res=res, mode="fast")[0]
        info = {}
        rob = voxelize_mesh(mesh, res=res, mode="robust", info=info)[0]
        assert np.array_equal(fast, rob), (name, res)
        assert info["mode"] == "robust" and info["uncertain_voxels"] == 0


@pytest.mark.parametrize("name", ["bracket", "l_bracket", "flange", "box"])
def test_two_percent_faces_deleted(name):
    """Done criterion: 2% of the faces deleted (seeded) -> IoU >= 0.98 against the intact grid."""
    F = _fixtures()
    mesh = F.make(name)
    ref = voxelize_mesh(mesh, res=64)[0]
    for seed in range(8):
        broken = F.drop_faces(mesh, 0.02, seed)
        assert not broken.is_watertight
        info = {}
        g = voxelize_mesh(broken, res=64, info=info)[0]
        assert iou(g, ref) >= 0.98, (name, seed, iou(g, ref), info)
        if info["odd_columns"]:
            assert info["mode"] == "robust"


def test_robust_mode_on_rotated_broken_meshes():
    """Holes in a rotated part spoil rays along all three axes; capping + votes still hold up."""
    F = _fixtures()
    mesh = F.make("bracket")
    vals = []
    for seed in range(4):
        rot = F.rotate(mesh, F.random_rotation(seed))
        ref = voxelize_mesh(rot, res=64)[0]
        vals.append(iou(voxelize_mesh(F.drop_faces(rot, 0.02, seed), res=64)[0], ref))
    assert min(vals) >= 0.98, vals


def test_m0_fast_path_unchanged_on_generic_mesh():
    """Away from exact ties the fast path is the M0 parity rule: same voxels as a brute-force
    point-in-mesh test by ray parity at the voxel centres."""
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    grid, origin, pitch = voxelize_mesh(mesh, res=32)
    c = origin + (np.argwhere(np.ones_like(grid)) + 0.5) * pitch
    inside = np.linalg.norm(c, axis=1) < 9.8  # strictly inside the inscribed polyhedron
    outside = np.linalg.norm(c, axis=1) > 10.0
    flat = grid.reshape(-1)
    assert flat[inside].all() and not flat[outside].any()


def test_cap_holes_and_boundary_loops():
    from cadflash.track_a.voxelize import boundary_loops, cap_holes

    box = trimesh.creation.box((4, 5, 6))
    assert boundary_loops(box.faces) == []
    top = box.face_normals[:, 2] > 0.5
    open_box = trimesh.Trimesh(box.vertices, box.faces[~top], process=False)  # the top side removed
    loops = boundary_loops(open_box.faces)
    assert len(loops) == 1 and len(loops[0]) == 4
    v, f, n = cap_holes(open_box.vertices, open_box.faces)
    closed = trimesh.Trimesh(v, f, process=False)
    assert n == 1 and closed.is_watertight and closed.is_winding_consistent
    assert closed.volume == pytest.approx(120.0)


def test_winding_numbers():
    from cadflash.track_a.voxelize import winding_numbers

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
    pts = np.array([[0, 0, 0], [1, 2, -1], [0, 0, 7], [9, 9, 9.0]])
    w = winding_numbers(pts, mesh.triangles)
    assert np.allclose(w, [1, 1, 0, 0], atol=1e-9)
    assert np.allclose(winding_numbers(pts, mesh.triangles[:, ::-1]), [-1, -1, 0, 0], atol=1e-9)


def test_mesh_payload_round_trip():
    import base64

    from cadflash.track_a.voxelize import decode_mesh_payload, mesh_payload

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=3.0)
    p = mesh_payload(mesh)
    assert p["kind"] == "mesh" and p["encoding"] == "f32-u32-b64"
    assert p["n_vertices"] == len(mesh.vertices) and p["n_faces"] == len(mesh.faces)
    assert len(base64.b64decode(p["vertices"])) == 12 * len(mesh.vertices)
    v, f = decode_mesh_payload(p)
    assert v.dtype == np.float32 and f.dtype == np.uint32
    assert np.array_equal(v, np.asarray(mesh.vertices, dtype=np.float32))
    assert np.array_equal(f, mesh.faces)
    # little-endian, C order: the first float is vertex 0's x
    assert np.frombuffer(base64.b64decode(p["vertices"])[:4], "<f4")[0] == np.float32(mesh.vertices[0, 0])
    import json

    assert json.loads(json.dumps(p)) == p
    with pytest.raises(ValueError):
        decode_mesh_payload(dict(p, n_faces=p["n_faces"] + 1))
    with pytest.raises(ValueError):
        decode_mesh_payload(dict(p, kind="voxels"))


def test_cap_holes_rebuilds_flat_faces_exactly():
    """Plane-aware loop triangulation: deleted faces of a CAD mesh come back exactly, also across a
    corner (a centroid fan would cut a chamfer there), and the result is watertight."""
    from cadflash.track_a.voxelize import cap_holes

    F = _fixtures()
    for name, rel in (("bracket", 1e-4), ("l_bracket", 1e-4), ("flange", 1e-2)):  # flange: holes in curved bands
        mesh = F.make(name)
        for seed in range(4):
            broken = F.drop_faces(mesh, 0.10, seed)
            v, f, n = cap_holes(broken.vertices, broken.faces)
            closed = trimesh.Trimesh(v, f, process=False)
            assert n > 0 and closed.is_watertight and closed.is_winding_consistent, (name, seed)
            assert closed.volume == pytest.approx(mesh.volume, rel=rel), (name, seed)


def test_split_pinched_loops():
    from cadflash.track_a.voxelize import _split_simple

    assert _split_simple([1, 2, 3]) == [[1, 2, 3]]
    assert _split_simple([1, 2, 3, 1, 4, 5]) == [[1, 2, 3], [1, 4, 5]]
    assert _split_simple([1, 2, 3, 4, 2, 5, 6]) == [[2, 3, 4], [1, 2, 5, 6]]
