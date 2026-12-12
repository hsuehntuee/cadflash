"""Faces onto mesh planes after the loop (M4 package W, contract K23: ``face_land.land_faces``)."""
import numpy as np
import pytest

from cadflash.core.dsl import Action

m3d = pytest.importorskip("manifold3d")

from cadflash.track_a.face_land import land_faces, mesh_planes, program_faces  # noqa: E402
from cadflash.track_a.mesh_kernel import manifold_to_trimesh, program_to_manifold, volume_iou  # noqa: E402

MF = 0.5


def ext(prof, z0, z1, mode="add", plane="XY"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def rect(cx, cy, w, h):
    return {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h}


def mesh_of(program):
    return manifold_to_trimesh(program_to_manifold(program))


BLOCK = [ext(rect(0, 0, 60, 40), 0, 20)]


def test_contract_shape():
    prog, log = land_faces(BLOCK, mesh_of(BLOCK), min_feature=MF)
    assert set(log) >= {"moved", "judgements", "iou_before", "iou_after"}
    assert [a.key() for a in prog] == [a.key() for a in BLOCK]  # on its planes already: nothing to do
    assert log["moved"] == [] and log["iou_before"] == pytest.approx(1.0)


def test_mesh_planes_have_orientations():
    P = mesh_planes(mesh_of(BLOCK))
    assert [(round(o, 6), s) for o, s, _ in P[2]] == [(0.0, -1), (20.0, 1)]
    assert [(round(o, 6), s) for o, s, _ in P[0]] == [(-30.0, -1), (30.0, 1)]


def test_program_faces_of_rect_cut_and_polygon():
    poly = {"type": "polygon", "points": [[0, 0], [10, 0], [10, 5], [4, 8], [0, 5]]}
    faces = program_faces([ext(rect(0, 0, 10, 4), 0, 2), ext(poly, 1, 2, "cut")])
    got = {(f["i"], f["name"]): (f["axis"], round(f["value"], 6), f["normal"]) for f in faces}
    assert got[(0, "z1")] == (2, 2.0, 1) and got[(0, "z0")] == (2, 0.0, -1)
    assert got[(0, "u0")] == (0, -5.0, -1) and got[(0, "v1")] == (1, 2.0, 1)
    # a cut's floor looks up (+z at z0), its outline faces look inward
    assert got[(1, "z0")] == (2, 1.0, 1) and got[(1, "z1")] == (2, 2.0, -1)
    assert got[(1, "e0")] == (1, 0.0, 1)  # bottom edge of the pocket outline: material below it faces +y
    assert got[(1, "e1")] == (0, 10.0, -1)
    assert (1, "e2") not in got  # a slanted edge does not move


def test_face_off_by_less_than_min_feature_lands_and_iou_rises():
    target = mesh_of(BLOCK)
    prog = [ext(rect(0, 0, 60, 40), 0, 19.8)]
    new, log = land_faces(prog, target, min_feature=MF)
    assert new[0].params["z1"] == pytest.approx(20.0)
    assert log["iou_after"] > log["iou_before"]
    assert volume_iou(new, target) == pytest.approx(1.0, abs=1e-9)
    assert len(log["moved"]) == 1 and log["moved"][0]["faces"][0]["to"] == pytest.approx(20.0)
    # a face further off than min_feature stays where it is
    far = [ext(rect(0, 0, 60, 40), 0, 19.0)]
    new2, log2 = land_faces(far, target, min_feature=MF)
    assert [a.key() for a in new2] == [a.key() for a in far] and log2["moved"] == []


def test_all_faces_on_one_plane_move_together():
    target = mesh_of([ext(rect(-15, 0, 30, 40), 0, 20), ext(rect(15, 0, 30, 40), 0, 20)])
    prog = [ext(rect(-15, 0, 30, 40), 0, 19.8), ext(rect(15, 0, 30, 40), 0, 19.8)]
    new, log = land_faces(prog, target, min_feature=MF)
    assert [a.params["z1"] for a in new] == [pytest.approx(20.0), pytest.approx(20.0)]
    assert len(log["moved"]) == 1 and len(log["moved"][0]["faces"]) == 2


def test_the_two_faces_of_a_wall_move_as_a_pair():
    base = ext(rect(0, 0, 60, 40), 0, 5)
    target = mesh_of([base, ext(rect(10.5, 0, 1.0, 40), 5, 25)])  # a 1 mm wall, x 10..11
    prog = [base, ext(rect(10.8, 0, 1.0, 40), 5, 25)]  # placed 0.3 mm off as a whole
    new, log = land_faces(prog, target, min_feature=MF)
    w = new[1].params["profile"]
    assert w["cx"] == pytest.approx(10.5) and w["w"] == pytest.approx(1.0)
    first = log["moved"][0]
    assert first["pair"] is True and sorted(f["name"] for f in first["faces"]) == ["u0", "u1"]
    assert volume_iou(new, target) == pytest.approx(1.0, abs=1e-9)
    # with pairs off, the faces move one at a time and still end on the planes
    new2, log2 = land_faces(prog, target, min_feature=MF, pairs=False)
    assert not any(m["pair"] for m in log2["moved"])
    assert new2[1].params["profile"]["cx"] == pytest.approx(10.5)


def test_max_judgements_bounds_the_judgements():
    target = mesh_of([ext(rect(0, 0, 60, 40), 0, 20), ext(rect(0, 0, 10, 10), 20, 30)])
    prog = [ext(rect(0.2, 0.1, 60.3, 40.2), 0.1, 19.8), ext(rect(0.3, -0.2, 10.2, 9.7), 19.8, 30.3)]
    for n in (0, 1, 3):
        new, log = land_faces(prog, target, min_feature=MF, max_judgements=n)
        assert log["judgements"] <= n
        assert log["stopped"] == "work" or log["judgements"] < n
    _, full = land_faces(prog, target, min_feature=MF)
    assert full["judgements"] > 3 and full["stopped"] is None


def test_a_second_call_changes_nothing():
    target = mesh_of([ext(rect(0, 0, 60, 40), 0, 20), ext(rect(0, 0, 10, 10), 20, 30)])
    prog = [ext(rect(0.2, 0.1, 60.3, 40.2), 0.1, 19.8), ext(rect(0.3, -0.2, 10.2, 9.7), 19.8, 30.3)]
    once, log1 = land_faces(prog, target, min_feature=MF)
    assert log1["moved"] and log1["iou_after"] > log1["iou_before"]
    twice, log2 = land_faces(once, target, min_feature=MF)
    assert [a.key() for a in twice] == [a.key() for a in once]
    assert log2["moved"] == []


def test_deadline_in_the_past_changes_nothing():
    target = mesh_of(BLOCK)
    prog = [ext(rect(0, 0, 60, 40), 0, 19.8)]
    new, log = land_faces(prog, target, min_feature=MF, deadline=0.0)
    assert [a.key() for a in new] == [a.key() for a in prog] and log["stopped"] == "clock"


def _perturbed(program, rng, mf):
    """Every z0 / z1 and every rect side moved by up to 0.6 min_feature."""
    out = []
    for a in program:
        p = dict(a.params)
        if a.op == "extrude":
            p["z0"] = round(float(p["z0"]) + rng.uniform(-0.6, 0.6) * mf, 4)
            p["z1"] = round(float(p["z1"]) + rng.uniform(-0.6, 0.6) * mf, 4)
            if p["z1"] <= p["z0"]:
                p["z1"] = round(p["z0"] + 0.5, 4)
            prof = dict(p["profile"])
            if prof["type"] == "rect":
                prof["cx"] = round(float(prof["cx"]) + rng.uniform(-0.3, 0.3) * mf, 4)
                prof["w"] = round(max(0.5, float(prof["w"]) + rng.uniform(-0.6, 0.6) * mf), 4)
            p["profile"] = prof
        out.append(Action(a.op, p))
    return out


@pytest.mark.parametrize("seed", [100, 101])
def test_never_returns_a_lower_iou_on_generated_parts(seed):
    from cadflash.track_a.cleanliness import default_min_feature
    from cadflash.track_a.generator import FAMILIES
    from cadflash.track_a.meshgen import make_mesh_sample

    rng = np.random.default_rng(seed)
    moved = 0
    for family in FAMILIES[:6]:
        smp = make_mesh_sample(seed, family, "clean")
        mf = default_min_feature(np.asarray(smp.mesh.bounds))
        prog = _perturbed([a for a in smp.program if a.op != "stop"], rng, mf)
        before = volume_iou(prog, smp.mesh)
        new, log = land_faces(prog, smp.mesh, min_feature=mf)
        after = volume_iou(new, smp.mesh)
        assert after >= before - 1e-9, (family, seed)
        assert log["iou_after"] >= log["iou_before"]
        assert log["iou_before"] == pytest.approx(before, abs=1e-6)
        moved += bool(log["moved"])
    assert moved >= 3
