"""Pose alignment (decision 0009): exact and noisy fixtures, random and fixed rotations, fallbacks."""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

pytest.importorskip("manifold3d")
sys.path.insert(0, str(Path(__file__).parent))
import mesh_fixtures_b as F  # noqa: E402

from cadflash.track_a.align import PROPER_RELABELINGS, align_mesh, apply_rotation, rotation_angle_deg  # noqa: E402

ROTATIONS = [("seed", s) for s in range(20)] + [("fixed", None)]


def _rot(kind, seed):
    return F.fixed_rotation() if kind == "fixed" else F.random_rotation(seed)


def test_relabelings_are_the_24_proper_ones():
    assert PROPER_RELABELINGS.shape == (24, 3, 3)
    assert np.allclose([np.linalg.det(P) for P in PROPER_RELABELINGS], 1.0)
    assert len({P.tobytes() for P in PROPER_RELABELINGS}) == 24


@pytest.mark.parametrize("name", list(F.FIXTURES))
def test_aligned_fixture_gives_exact_identity(name):
    R, info = align_mesh(F.make(name))
    assert R is not None and np.array_equal(R, np.eye(3))
    assert info["angle_deg"] == 0.0 and info["method"].startswith("normals")
    assert info["ms"] >= 0 and 0 < info["planar_area_frac"] <= 1


@pytest.mark.parametrize("name", list(F.FIXTURES))
def test_rotated_fixtures_planar_faces_on_axes(name):
    mesh = F.make(name)
    pm = F.planar_mask(mesh)
    area = mesh.area_faces[pm]
    assert area.sum() > 0.5 * mesh.area * 0.9  # the fixtures are mostly planar
    for kind, seed in ROTATIONS:
        Q = _rot(kind, seed)
        rotated = F.rotate(mesh, Q)
        R, info = align_mesh(rotated)
        assert abs(np.linalg.det(R) - 1.0) < 1e-9
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        err = F.axis_error_deg(np.asarray(rotated.face_normals)[pm] @ R.T)
        frac = area[err <= 0.5].sum() / area.sum()
        assert frac >= 0.99, (name, kind, seed, frac, err.max())
        assert err.max() < 1e-3, (name, kind, seed, err.max())  # exact meshes: far below the bound


def test_fixed_rotation_is_undone_exactly():
    """27 degrees is below 45, so the relabeling closest to identity is the original pose."""
    mesh = F.make("bracket")
    Q = F.fixed_rotation()
    R, info = align_mesh(F.rotate(mesh, Q))
    assert np.abs(R @ Q - np.eye(3)).max() < 1e-6
    assert info["angle_deg"] == pytest.approx(27.0, abs=1e-4)
    back = apply_rotation(F.rotate(mesh, Q), R)
    assert np.abs(np.asarray(back.vertices) - np.asarray(mesh.vertices)).max() < 1e-4


@pytest.mark.parametrize("name", ["bracket", "l_bracket", "box"])
def test_random_rotation_recovered_up_to_relabeling(name):
    mesh = F.make(name)
    for seed in range(8):
        Q = F.random_rotation(seed)
        R, _ = align_mesh(F.rotate(mesh, Q))
        P = R @ Q
        assert np.abs(P - np.round(P)).max() < 1e-6  # a signed permutation
        assert rotation_angle_deg(R) <= 120.0 + 1e-9  # closest proper relabeling to identity


def test_one_axis_part_keeps_free_rotation_minimal():
    """A disc has one dominant direction; the rest of the frame is the smallest rotation."""
    mesh = F.make("flange")
    R, info = align_mesh(mesh)
    assert np.array_equal(R, np.eye(3)) and info["method"] == "normals-1axis"
    Q = F.random_rotation(3)
    R, info = align_mesh(F.rotate(mesh, Q))
    P = R @ Q
    assert np.abs(np.abs(P[:, 2]).max() - 1.0) < 1e-9  # the disc axis lands on an axis


@pytest.mark.parametrize("name", list(F.FIXTURES))
def test_noisy_meshes_within_half_degree(name):
    """Subdivided twice with vertex noise sigma 0.08 mm (the M1 'noisy' variant)."""
    mesh = F.make(name)
    v, f = trimesh.remesh.subdivide(mesh.vertices, mesh.faces)
    v, f = trimesh.remesh.subdivide(v, f)
    for seed in range(4):
        rng = np.random.default_rng(seed)
        noisy = trimesh.Trimesh(v + rng.normal(0.0, 0.08, v.shape), f, process=False)
        Q = F.random_rotation(seed)
        R, info = align_mesh(F.rotate(noisy, Q))
        P = R @ Q
        if name == "flange":  # rotation about the disc axis is free: only that axis counts
            err = np.degrees(np.arccos(min(1.0, np.abs(P[:, 2]).max())))
        else:
            c = (np.trace(np.round(P).T @ P) - 1.0) / 2.0
            err = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        assert err <= 0.5, (name, seed, err, info)


def test_small_tilt_snaps_to_identity_and_larger_tilt_is_corrected():
    from scipy.spatial.transform import Rotation

    mesh = F.make("l_bracket")
    small = Rotation.from_rotvec(np.radians(0.3) * np.array([0.0, 0.6, 0.8])).as_matrix()
    R, info = align_mesh(F.rotate(mesh, small))
    assert np.array_equal(R, np.eye(3))
    big = Rotation.from_rotvec(np.radians(1.5) * np.array([0.0, 0.6, 0.8])).as_matrix()
    R, info = align_mesh(F.rotate(mesh, big))
    assert np.abs(R @ big - np.eye(3)).max() < 1e-6 and info["angle_deg"] == pytest.approx(1.5, abs=1e-4)


@pytest.mark.parametrize("mesh", [trimesh.creation.icosphere(3, radius=10.0),
                                  trimesh.creation.cylinder(5.0, 60.0, sections=64),
                                  trimesh.creation.torus(20.0, 5.0)], ids=["sphere", "rod", "torus"])
def test_non_prismatic_falls_back_to_obb(mesh):
    R, info = align_mesh(F.rotate(mesh, F.fixed_rotation()))
    assert info["method"] == "obb" and "warning" in info and info["planar_area_frac"] < 0.3
    assert abs(np.linalg.det(R) - 1.0) < 1e-9 and np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_empty_mesh_is_identity():
    R, info = align_mesh(trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)))
    assert np.array_equal(R, np.eye(3)) and info["method"] == "none"


def test_apply_rotation_keeps_orientation():
    mesh = F.make("box")
    R, _ = align_mesh(F.rotate(mesh, F.random_rotation(5)))
    out = apply_rotation(F.rotate(mesh, F.random_rotation(5)), R)
    assert out.is_watertight and out.volume == pytest.approx(mesh.volume, rel=1e-9)
    assert apply_rotation(mesh, np.eye(3)).vertices.tolist() == mesh.vertices.tolist()


# ---------------------------------------------------------------- canonical pose (M2)

def _plate_with_boss():
    import manifold3d as m

    part = m.Manifold.cube([30, 80, 6]) + m.Manifold.cylinder(14, 6, 6, 48).translate([15, 20, 6])
    return F.light(F._to_trimesh(part))


def test_canonical_pose_orders_axes_and_keeps_material_low():
    from cadflash.track_a.align import canonical_pose

    mesh = _plate_with_boss()
    P, info = canonical_pose(mesh)
    v = mesh.vertices @ P.T
    ext = v.max(0) - v.min(0)
    assert ext[0] == pytest.approx(80) and ext[1] == pytest.approx(30) and ext[2] == pytest.approx(20)
    assert abs(np.linalg.det(P) - 1) < 1e-12 and set(np.abs(P).sum(0)) == {1.0}
    # the plate is at the bottom and the boss points up (volume centroid below the box centre)
    assert v[:, 2].min() == pytest.approx(0.0) and info["decided"][2]


def test_canonical_pose_same_for_all_24_relabelings():
    from cadflash.track_a.align import canonical_pose

    mesh = _plate_with_boss()
    ref = None
    for Q in PROPER_RELABELINGS:
        m = apply_rotation(mesh, Q)
        P, _ = canonical_pose(m)
        T = P @ Q
        if ref is None:
            ref = T
        assert np.allclose(T, ref), Q


def test_canonical_pose_of_empty_mesh_is_identity():
    from cadflash.track_a.align import canonical_pose
    from cadflash.track_a.stl_io import Mesh

    P, info = canonical_pose(Mesh(np.zeros((0, 3)), np.zeros((0, 3), int)))
    assert np.array_equal(P, np.eye(3)) and info["order"] == [0, 1, 2]


def test_apply_rotation_keeps_light_mesh_light():
    from cadflash.track_a.stl_io import Mesh

    m = F.light(F.make("box"))
    r = apply_rotation(m, F.fixed_rotation())
    assert isinstance(r, Mesh) and r.volume == pytest.approx(m.volume)
    assert apply_rotation(m, np.eye(3)) is m
