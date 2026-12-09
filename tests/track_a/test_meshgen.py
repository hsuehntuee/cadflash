"""Benchmark meshes (meshgen) and the scoring helpers of bench/bench_mesh.py."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")

from cadflash.track_a.generator import FAMILIES, generate  # noqa: E402
from cadflash.track_a.mesh_kernel import program_to_trimesh, volume_iou  # noqa: E402
from cadflash.track_a.meshgen import NOISE_FRAC, VARIANTS, make_mesh_sample, random_rotation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _bench():
    spec = importlib.util.spec_from_file_location("_bench_mesh", ROOT / "bench" / "bench_mesh.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("variant", VARIANTS)
def test_deterministic(variant):
    a = make_mesh_sample(5, "flange", variant)
    b = make_mesh_sample(5, "flange", variant)
    assert np.array_equal(a.mesh.vertices, b.mesh.vertices) and np.array_equal(a.mesh.faces, b.mesh.faces)
    assert np.array_equal(a.rotation, b.rotation)
    assert (a.family, a.seed, a.variant) == ("flange", 5, variant)
    if variant != "multi":  # multi's ground truth is the two-body program
        assert [x.to_dict() for x in a.program] == [x.to_dict() for x in generate(5, "flange").program]
    c = make_mesh_sample(6, "flange", variant)
    if variant != "clean":
        assert not np.array_equal(np.round(a.mesh.vertices[:4], 6), np.round(c.mesh.vertices[:4], 6)) or \
            len(a.mesh.vertices) != len(c.mesh.vertices)


def test_default_family_and_bad_variant():
    assert make_mesh_sample(7).family == FAMILIES[7 % len(FAMILIES)]
    with pytest.raises(ValueError):
        make_mesh_sample(0, "flange", "blurry")


@pytest.mark.parametrize("family", FAMILIES)
def test_clean_is_the_exact_kernel_mesh(family):
    s = make_mesh_sample(2, family, "clean")
    ref = program_to_trimesh(s.program)
    assert np.array_equal(s.mesh.vertices, ref.vertices)
    assert s.mesh.is_watertight and np.allclose(s.rotation, np.eye(3))


@pytest.mark.parametrize("family", FAMILIES)
def test_rotated_is_a_proper_rotation_of_clean(family):
    clean = make_mesh_sample(3, family, "clean")
    rot = make_mesh_sample(3, family, "rotated")
    R = rot.rotation
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(clean.mesh.vertices @ R.T, rot.mesh.vertices, atol=1e-9)
    assert rot.mesh.is_watertight
    assert rot.mesh.volume == pytest.approx(clean.mesh.volume, rel=1e-9)
    assert not np.allclose(R, np.eye(3))


def test_random_rotation_is_uniform_enough():
    rng = np.random.default_rng(0)
    Rs = np.array([random_rotation(rng) for _ in range(2000)])
    assert np.allclose(np.linalg.det(Rs), 1.0)
    # for a uniform (Haar) rotation every matrix entry has mean 0 and variance 1/3
    assert np.abs(Rs.mean(axis=0)).max() < 0.05
    assert np.abs(Rs.var(axis=0) - 1 / 3).max() < 0.05


@pytest.mark.parametrize("family", ["plate_holes", "l_bracket", "flange"])
def test_noisy_sigma(family):
    clean = make_mesh_sample(1, family, "clean")
    noisy = make_mesh_sample(1, family, "noisy")
    v, f = clean.mesh.vertices, clean.mesh.faces
    for _ in range(2):
        v, f = trimesh.remesh.subdivide(v, f)
    assert np.array_equal(noisy.mesh.faces, f)
    assert len(noisy.mesh.faces) == 16 * len(clean.mesh.faces)
    diag = float(np.linalg.norm(clean.mesh.bounds[1] - clean.mesh.bounds[0]))
    sigma = NOISE_FRAC * diag
    assert noisy.noise_sigma == pytest.approx(sigma)
    measured = float(np.std(noisy.mesh.vertices - v))
    assert abs(measured - sigma) / sigma < 0.10
    assert noisy.mesh.is_watertight  # topology is unchanged by the noise


def test_bench_scoring_of_ground_truth(tmp_path):
    """The benchmark's scoring maps a result back with frame.json and scores the ground truth ~1."""
    bench = _bench()
    smp = make_mesh_sample(0, "l_bracket", "rotated")
    prog = [a.to_dict() for a in smp.program]
    # the alignment a front end would report: p_aligned = rotation @ p_input with rotation = R^T
    (tmp_path / "frame.json").write_text(json.dumps({"rotation": smp.rotation.T.tolist(), "aligned": True,
                                                      "convention": "p_aligned = rotation @ p_input"}))
    R, has = bench.read_frame(tmp_path)
    assert has and np.allclose(R, smp.rotation.T)
    got = bench.result_mesh_in_input_frame(prog, R)
    assert volume_iou(got, smp.mesh) > 0.9999
    # missing frame.json means identity: then the unrotated result does not match the rotated input
    R0, has0 = bench.read_frame(tmp_path / "nothing")
    assert not has0 and np.allclose(R0, np.eye(3))
    assert volume_iou(bench.result_mesh_in_input_frame(prog, R0), smp.mesh) < 0.9
    # alignment residual: 0 for any of the 24 axis relabelings, otherwise the rotation angle
    P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    assert bench.align_residual_deg(P) == pytest.approx(0.0, abs=1e-6)
    c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
    assert bench.align_residual_deg(P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])) == pytest.approx(10.0, abs=1e-6)


def test_bench_helpers():
    bench = _bench()
    assert "python" in bench.machine_string()
    commit = bench.git_commit()
    assert commit is None or len(commit) >= 7
    rows = [{"success": True, "wall_ms": 100.0, "volume_iou": 0.99, "chamfer_mm": 0.1, "steps": 3, "gt_ops": 3},
            {"success": False, "wall_ms": 300.0, "volume_iou": 0.5, "chamfer_mm": None, "steps": None, "gt_ops": 4}]
    s = bench.summarize(rows)
    assert s["success"] == 1 and s["n"] == 2 and s["median_wall_ms"] == 200.0
    assert bench.headline("clean", s) == "clean: success rate 1/2 (50%), median end-to-end 200 ms"


# ---------------------------------------------------------------- a_mesh_v2 variants (decision 0020)

from cadflash.track_a.meshgen import (  # noqa: E402
    COARSE_SEGMENTS,
    HOLES_FRAC,
    VARIANTS_V1,
    explicit_holes,
    translate_program,
)

# Signatures of the v1 meshes as the M1 code (commit 1f6367f) wrote them: sorted unique vertices
# rounded to 1e-4 mm, triangle count, volume. The v2 variants must not change them.
M1_SIGNATURES = {
    ("flange", 5, "clean"): ("11eb8e2891fca125", 2316, 33618.516),
    ("flange", 5, "rotated"): ("e355a71e69079ce3", 2316, 33618.516),
    ("l_bracket", 2, "clean"): ("5efca7aef103a5f2", 1184, 28815.082),
    ("l_bracket", 2, "rotated"): ("302e253f88c0562d", 1184, 28815.082),
    ("plate_slot_rounded", 1, "clean"): ("58ed699295b93b55", 792, 37672.619),
    ("plate_slot_rounded", 1, "rotated"): ("e4f2a1b8bffeb9b9", 792, 37672.619),
    ("block_pocket_boss", 3, "clean"): ("d1d1a084e7123208", 412, 115136.244),
    ("block_pocket_boss", 3, "rotated"): ("56142b2b0535f71c", 412, 115136.244),
}


def _signature(mesh):
    import hashlib

    vs = np.unique(np.round(np.asarray(mesh.vertices), 4), axis=0)
    return hashlib.sha256(vs.tobytes()).hexdigest()[:16], len(mesh.faces), round(float(mesh.volume), 3)


def test_v1_variants_are_unchanged():
    assert VARIANTS_V1 == ("clean", "rotated", "noisy") and VARIANTS[:3] == VARIANTS_V1
    for (fam, seed, v), sig in M1_SIGNATURES.items():
        got = _signature(make_mesh_sample(seed, fam, v).mesh)
        assert got[1:] == sig[1:] and got[0] == sig[0], (fam, seed, v)


@pytest.mark.parametrize("family", FAMILIES)
def test_coarse_uses_16_segment_circles(family):
    s = make_mesh_sample(1, family, "coarse")
    ref = program_to_trimesh(s.program, segments=COARSE_SEGMENTS)
    assert np.array_equal(s.mesh.vertices, ref.vertices) and s.mesh.is_watertight
    assert len(s.mesh.faces) <= len(make_mesh_sample(1, family, "clean").mesh.faces)


@pytest.mark.parametrize("family", ["flange", "stepped_block"])
def test_dense_is_the_same_solid_with_about_200k_triangles(family):
    s = make_mesh_sample(0, family, "dense")
    n = len(s.mesh.faces)
    assert 100_000 <= n <= 400_000
    clean = make_mesh_sample(0, family, "clean")
    assert volume_iou(s.mesh, clean.mesh) == pytest.approx(1.0, abs=1e-9)


def test_holes_deletes_2_percent_of_the_faces():
    clean = make_mesh_sample(4, "plate_holes", "clean")
    h = make_mesh_sample(4, "plate_holes", "holes")
    n = len(clean.mesh.faces)
    assert len(h.mesh.faces) == n - round(HOLES_FRAC * n)
    assert not h.mesh.is_watertight
    kept = {tuple(f) for f in np.asarray(h.mesh.faces).tolist()}
    assert kept <= {tuple(f) for f in np.asarray(clean.mesh.faces).tolist()}
    assert np.array_equal(h.mesh.faces, make_mesh_sample(4, "plate_holes", "holes").mesh.faces)


@pytest.mark.parametrize("family", FAMILIES)
def test_multi_has_two_bodies_and_a_two_body_program(family):
    from cadflash.track_a.mesh_kernel import program_to_manifold

    s = make_mesh_sample(2, family, "multi")
    solid = program_to_manifold(s.program)
    assert len(solid.decompose()) == 2
    assert volume_iou(solid, s.mesh) == pytest.approx(1.0, abs=1e-9)
    assert len(s.program) == 2 * len(generate(2, family).program)
    assert s.mesh.is_watertight


def test_explicit_holes_and_translate_program():
    from cadflash.core.dsl import Action

    prog = generate(0, "plate_holes").program
    ex = explicit_holes(prog)
    assert all(a.params.get("z0") is not None for a in ex if a.op == "hole")
    assert volume_iou(program_to_trimesh(prog), program_to_trimesh(ex)) == pytest.approx(1.0, abs=1e-12)
    moved = translate_program(ex, [10.0, -5.0, 2.0])
    a, b = program_to_trimesh(ex), program_to_trimesh(moved)
    assert np.allclose(b.bounds, a.bounds + np.array([10.0, -5.0, 2.0]))
    fil = [Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 0, "cy": 0, "w": 10, "h": 8},
                              "z0": 0, "z1": 2, "mode": "add"}), Action("fillet", {"step": 0, "r": 1.0})]
    assert translate_program(fil, [1, 0, 0], step_offset=3)[1].params["step"] == 3
