"""Feature recall and precision (decision 0020): kinds, tolerances, frames."""
import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.track_a.featurematch import (
    COMPATIBLE,
    adds_box,
    feature_match,
    match_features,
    program_features,
)
from cadflash.track_a.generator import FAMILIES, generate


def ext(prof, z0, z1, mode="add", plane="XY"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def rect(cx, cy, w, h, **k):
    return {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h, **k}


def hole(cx, cy, r, plane="XY", **k):
    return Action("hole", {"plane": plane, "cx": cx, "cy": cy, "r": r, **k})


PLATE = [ext(rect(0, 0, 80, 50), 0, 6), hole(-30, -15, 3), hole(30, 15, 3)]


@pytest.mark.parametrize("family", FAMILIES)
def test_ground_truth_matches_itself(family):
    prog = generate(1, family).program
    r = feature_match(prog, prog)
    assert r["recall"] in (None, 1.0) and r["precision"] in (None, 1.0)
    assert r["missed"] == []


def test_kinds_of_features():
    prog = PLATE + [ext({"type": "circle", "cx": 0, "cy": 0, "r": 5}, 6, 10),
                    ext(rect(20, -10, 10, 8), 3, 7, "cut"), Action("fillet", {"step": 0, "r": 4.0}),
                    ext({"type": "circle", "cx": -10, "cy": 10, "r": 2}, -1, 7, "cut")]
    kinds = sorted(f.kind for f in program_features(prog))
    assert kinds == ["boss", "fillet", "hole", "hole", "hole", "pocket"]
    assert set(COMPATIBLE) == {"hole", "boss", "pocket", "fillet", "revolve"}  # revolve: M4 (contract K22)


def test_tolerance_is_0_1_mm_or_1_percent():
    near = [PLATE[0], hole(-30.05, -15, 3), hole(30, 15, 3.04)]
    assert feature_match(PLATE, near)["recall"] == 1.0
    off = [PLATE[0], hole(-30.3, -15, 3), hole(30, 15, 3)]
    r = feature_match(PLATE, off)
    assert r["recall"] == 0.5 and r["precision"] == 0.5 and len(r["missed"]) == 1
    # a long slot gets 1% of its length: 0.5 mm on a 50 mm slot
    slot = [PLATE[0], ext(rect(0, 0, 50, 6), -1, 7, "cut")]
    slot2 = [PLATE[0], ext(rect(0.3, 0, 50, 6), -1, 7, "cut")]
    assert feature_match(slot, slot2)["recall"] == 1.0


def test_overshoot_of_cuts_does_not_matter():
    a = [PLATE[0], ext(rect(0, 0, 20, 10), 3, 7, "cut")]
    b = [PLATE[0], ext(rect(0, 0, 20, 10), 3, 6.4, "cut")]
    assert feature_match(a, b)["recall"] == 1.0
    # a through hole and a blind hole through the whole plate are the same hole
    c = [PLATE[0], hole(-30, -15, 3, z0=-0.5, z1=6.5), hole(30, 15, 3)]
    assert feature_match(PLATE, c)["recall"] == 1.0
    # the floor of a pocket does matter
    d = [PLATE[0], ext(rect(0, 0, 20, 10), 2, 7, "cut")]
    assert feature_match(a, d)["recall"] == 0.0


def test_overshoot_is_judged_against_the_material_the_cut_reaches():
    """A pocket that overshoots the block by 1 mm, cut before a taller boss elsewhere, is the
    same pocket as one that stops at the block's top and is cut after the boss (the part's box
    is taller than the block because of the boss, so clipping to it alone is not enough)."""
    block = ext(rect(0, 0, 90, 66), 0, 22.5)
    boss = ext({"type": "circle", "cx": 22.5, "cy": 0, "r": 14.5}, 22.5, 32.5)
    gt = [block, ext(rect(-22.5, 0, 24.5, 30.5), 11, 23.5, "cut"), boss]
    res = [block, boss, ext(rect(-22.5, 0, 24.5, 30.5), 11, 22.5, "cut")]
    fm = feature_match(gt, res)
    assert fm["recall"] == 1.0 and fm["precision"] == 1.0
    # a cut that reaches no material made before it is no feature at all
    assert [f.kind for f in program_features([ext(rect(0, 0, 5, 5), 0, 1, "cut"), block])] == []


def test_kind_and_shape_must_be_compatible():
    as_cut = [PLATE[0], ext({"type": "circle", "cx": -30, "cy": -15, "r": 3}, -1, 7, "cut"), hole(30, 15, 3)]
    assert feature_match(PLATE, as_cut)["recall"] == 1.0  # a circle cut is a hole
    square = [PLATE[0], ext(rect(-30, -15, 6, 6), -1, 7, "cut"), hole(30, 15, 3)]
    assert feature_match(PLATE, square)["recall"] == 0.5  # a square pocket is not a hole


def test_extra_features_lower_precision_only():
    more = PLATE + [hole(0, 0, 2), hole(10, 0, 2)]
    r = feature_match(PLATE, more)
    assert r["recall"] == 1.0 and r["precision"] == pytest.approx(0.5)
    empty = feature_match(PLATE, [])
    assert empty["recall"] == 0.0 and empty["precision"] is None


def test_one_to_one():
    twice = [PLATE[0], hole(-30, -15, 3), hole(-30, -15, 3)]
    r = feature_match([PLATE[0], hole(-30, -15, 3)], twice)
    assert r["matched"] == 1 and r["precision"] == 0.5


def test_fillet_radius_and_footprint():
    a = [ext(rect(0, 0, 60, 40), 0, 5), Action("fillet", {"step": 0, "r": 6.0})]
    assert feature_match(a, [ext(rect(0, 0, 60, 40, corner_r=6.05), 0, 5)])["recall"] == 1.0
    assert feature_match(a, [ext(rect(0, 0, 60, 40, corner_r=7.0), 0, 5)])["recall"] == 0.0
    assert feature_match(a, [ext(rect(0, 0, 60, 40), 0, 5)])["recall"] == 0.0


def test_frames():
    """A result in another frame matches once ``gt_to_result`` maps the ground truth there."""
    P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)  # x->z, y->x, z->y
    # the plate seen in the result frame: its normal (z) is now y, i.e. plane XZ with (u, v) = (x, z)
    res = [ext(rect(0, 0, 50, 80), 0, 6, plane="XZ"), hole(-15, -30, 3, plane="XZ"), hole(15, 30, 3, plane="XZ")]
    assert feature_match(PLATE, res, gt_to_result=P)["recall"] == 1.0
    assert feature_match(PLATE, res)["recall"] == 0.0
    box = adds_box(PLATE, P)
    assert np.allclose(box, [[-25, 0, -40], [25, 6, 40]])


def test_match_features_empty():
    r = match_features([], [])
    assert r["recall"] is None and r["precision"] is None and r["matched"] == 0


def test_rotation_about_the_axis_keeps_round_features_matched():
    """A flange returned rotated about its axis by 31 degrees (what the alignment of a round part
    may do) matches once the rotation is given: round boxes do not grow under the rotation."""
    gt = generate(0, "flange").program
    a = np.radians(31.0)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    res = []
    for act in gt:
        p = dict(act.params)
        if act.op == "hole":
            p["cx"], p["cy"] = (Rz[:2, :2] @ np.array([p["cx"], p["cy"]])).tolist()
        else:
            prof = dict(p["profile"])
            prof["cx"], prof["cy"] = (Rz[:2, :2] @ np.array([prof["cx"], prof["cy"]])).tolist()
            p["profile"] = prof
        res.append(Action(act.op, p))
    assert feature_match(gt, res, gt_to_result=Rz)["recall"] == 1.0
    assert feature_match(gt, res)["recall"] < 1.0


def test_an_axis_aligned_box_matches_along_any_axis():
    body = ext(rect(0, 0, 80, 50), 0, 6)
    gt = [body, ext(rect(20, 0, 10, 8), 6, 18)]  # box x 15..25, y -4..4, z 6..18 along z
    # the same box extruded along x (plane YZ: u = y, v = z, w = x)
    res = [body, ext(rect(0, 12, 8, 12), 15, 25, plane="YZ")]
    assert feature_match(gt, res)["recall"] == 1.0
    # a cylinder is not a box: its axis still matters
    cyl = [body, ext({"type": "circle", "cx": 20, "cy": 0, "r": 4}, 6, 18)]
    cyl_x = [body, ext({"type": "circle", "cx": 0, "cy": 12, "r": 4}, 16, 24, plane="YZ")]
    assert feature_match(cyl, cyl_x)["recall"] == 0.0
    # a rounded or rotated rect keeps its axis
    rounded = [body, ext(rect(20, 0, 10, 8, corner_r=1.0), 6, 18)]
    assert feature_match(rounded, res)["recall"] < 1.0


def test_box_rule_survives_a_frame_with_rounding_noise():
    body = ext(rect(0, 0, 80, 50), 0, 6)
    gt = [body, ext(rect(20, 0, 10, 8), 6, 18)]
    P = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # z -> x, x -> -z
    noisy = P + 5e-9 * np.array([[1, -1, 0], [0, 0, 1], [-1, 0, 1]])
    mapped = program_features(gt, M=noisy)
    assert [f.extra["box_solid"] for f in mapped] == [True]
    # mapped (x, y, z) -> (-z, y, x): body x -6..0, boss x -18..-6, y -4..4, z 15..25, both along x
    res = [ext(rect(0, 0, 50, 80), -6, 0, plane="YZ"), ext(rect(0, 20, 8, 10), -18, -6, plane="YZ")]
    assert feature_match(gt, res, gt_to_result=noisy)["recall"] == 1.0
