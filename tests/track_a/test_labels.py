"""track_a.labels: numpy connected components equal scipy's label for label, and model.stl
pieces that touch along an edge are moved apart so a reader's vertex merge keeps them valid."""
import numpy as np
import pytest
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from cadflash.track_a import labels


@pytest.fixture
def numpy_path(monkeypatch):
    monkeypatch.setattr(labels, "_use_scipy", lambda size: False)


def _cross(nd, axes):
    s = np.zeros((3,) * nd, bool)
    c = (1,) * nd
    s[c] = True
    for a in axes:
        for d in (0, 2):
            i = list(c)
            i[a] = d
            s[tuple(i)] = True
    return s


def test_numpy_label_and_find_objects_equal_scipy(numpy_path):
    rng = np.random.default_rng(0)
    for _ in range(200):
        nd = int(rng.choice([2, 3]))
        shape = tuple(int(x) for x in rng.integers(1, 12, nd))
        m = rng.random(shape) < rng.uniform(0.2, 0.8)
        axes = None
        if rng.random() < 0.5:
            axes = tuple(sorted(int(x) for x in rng.choice(nd, int(rng.integers(1, nd + 1)), replace=False)))
        ref, n_ref = ndimage.label(m, structure=_cross(nd, range(nd) if axes is None else axes))
        got, n = labels.label(m, axes)
        assert n == n_ref and got.dtype == ref.dtype and np.array_equal(got, ref)
        assert labels.find_objects(got, n) == ndimage.find_objects(ref)


def test_graph_components_equal_scipy():
    rng = np.random.default_rng(1)
    for _ in range(100):
        n = int(rng.integers(1, 60))
        e = rng.integers(0, n, (int(rng.integers(0, 80)), 2))
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        k_ref, lab_ref = connected_components(g, directed=False)
        k, lab = labels.graph_components(n, e[:, 0], e[:, 1])
        assert k == k_ref and np.array_equal(lab, lab_ref)


def test_large_grids_and_loaded_scipy_use_scipy(monkeypatch):
    assert labels._use_scipy(labels.NUMPY_MAX_VOXELS + 1)
    m = np.zeros((4, 4), bool)
    m[1, 1] = m[2, 2] = True
    lab, n = labels.label(m)  # scipy.ndimage is loaded in this test process
    assert n == 2


def test_touching_pieces_survive_the_stl_vertex_merge(tmp_path):
    m3 = pytest.importorskip("manifold3d")
    from types import SimpleNamespace

    from cadflash.track_a import mesh_kernel as mk
    from cadflash.track_a.export import separate_touching, write_stl
    from cadflash.track_a.env import _merge_vertices
    from cadflash.track_a.stl_io import read_stl

    # two cubes sharing one edge: the kernel keeps the edge's vertices apart
    solid = m3.Manifold.cube([10, 10, 10]) + m3.Manifold.cube([10, 10, 10]).translate([10, 10, 0])
    g = solid.to_mesh64()
    v = np.asarray(g.vert_properties, dtype=np.float64)[:, :3]
    f = np.asarray(g.tri_verts, dtype=np.int64).reshape(-1, 3)
    assert len(np.unique(v, axis=0)) < len(v)
    vv, n = separate_touching(v, f)
    assert n == 4 and np.abs(vv - v).max() <= 1.001e-3
    p = tmp_path / "t.stl"
    write_stl(p, vv, f)
    rv, rf = _merge_vertices(*read_stl(p))
    assert len(rv) == len(v)  # no vertex of the two pieces merged with the other piece
    e = np.sort(np.concatenate([rf[:, [0, 1]], rf[:, [1, 2]], rf[:, [2, 0]]]), axis=1)
    assert set(np.unique(e, axis=0, return_counts=True)[1].tolist()) == {2}  # 2-manifold after the merge
    back = mk.mesh_to_manifold(SimpleNamespace(vertices=rv, faces=rf))
    assert back is not None and abs(back.volume() - 2000.0) < 0.5  # the 1e-3 mm moves cost about 0.13 mm^3
