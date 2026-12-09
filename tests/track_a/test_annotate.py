"""Design-intent annotations (contract K5)."""
from __future__ import annotations

import math

import pytest

from cadflash.core.dsl import Action
from cadflash.track_a.annotate import annotate
from cadflash.track_a.generator import FAMILIES, generate

KINDS = {"equal_radius", "equal_depth", "bolt_circle", "row", "mirror"}


def ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def hole(cx, cy, r, z0=None, z1=None, plane="XY"):
    p = {"plane": plane, "cx": cx, "cy": cy, "r": r}
    if z0 is not None:
        p["z0"], p["z1"] = z0, z1
    return Action("hole", p)


def groups(prog, kind):
    return [g for g in annotate(prog)["groups"] if g["kind"] == kind]


@pytest.mark.parametrize("seed", range(8))
def test_flange_bolt_circle(seed):
    prog = generate(seed, "flange").program
    bolt = [i for i, a in enumerate(prog) if a.op == "hole" and (a.params["cx"] or a.params["cy"])]
    bc = groups(prog, "bolt_circle")
    assert len(bc) == 1
    g = bc[0]
    assert sorted(g["members"]) == bolt
    v = g["values"]
    assert v["count"] == len(bolt)
    assert v["centre"] == [0.0, 0.0]  # the disc's centre, not the centroid
    for i, rho in zip(g["members"], v["radii"]):
        assert math.hypot(prog[i].params["cx"], prog[i].params["cy"]) == pytest.approx(rho)
    assert v["diameter"] == pytest.approx(2 * sum(v["radii"]) / len(v["radii"]))
    assert 0.0 <= v["start_angle"] < 360.0
    er = [x for x in groups(prog, "equal_radius") if set(x["members"]) == set(bolt)]
    assert er and er[0]["values"]["d"] == pytest.approx(2 * prog[bolt[0]].params["r"])


def test_rows_and_mirrors():
    plate = ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 100, "h": 60}, 0, 5)
    row = [plate] + [hole(-30 + 15 * k, 10, 2) for k in range(5)]
    g = groups(row, "row")
    assert len(g) == 1 and g[0]["members"] == [1, 2, 3, 4, 5]
    assert g[0]["values"]["pitch"] == pytest.approx(15.0)
    assert g[0]["values"]["direction"] == [1.0, 0.0]
    assert g[0]["values"]["start"] == [-30.0, 10.0]
    corners = [plate] + [hole(sx * 40, sy * 20, 3) for sx in (-1, 1) for sy in (-1, 1)]
    m = groups(corners, "mirror")
    by_axis = {x["values"]["axis"]: x for x in m}
    assert set(by_axis) == {"x", "y"}
    assert by_axis["x"]["values"]["spacing"] == pytest.approx(80.0)
    assert by_axis["y"]["values"]["spacing"] == pytest.approx(40.0)
    assert sorted(by_axis["x"]["members"]) == [1, 2, 3, 4]
    assert not groups(corners, "bolt_circle")  # a non-square rectangle is not a circle of even spacing


def test_uneven_holes_are_not_patterns():
    plate = ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 100, "h": 60}, 0, 5)
    prog = [plate, hole(-30, 10, 2), hole(-11, 10, 2), hole(20, 10, 2), hole(7, -22, 2.5)]
    assert not groups(prog, "row")
    assert not groups(prog, "bolt_circle")
    assert [g["members"] for g in groups(prog, "equal_radius")] == [[1, 2, 3]]


def test_equal_depth_blind_cuts_only():
    plate = ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 100, "h": 60}, 0, 10)
    prog = [plate, hole(-30, 0, 2, 6, 10), hole(30, 0, 3, 6, 10), hole(0, 0, 3, -1, 11),
            ext("XY", {"type": "rect", "cx": 0, "cy": 20, "w": 20, "h": 8}, 6, 11, "cut")]
    g = groups(prog, "equal_depth")
    assert len(g) == 1 and g[0]["members"] == [1, 2] and g[0]["values"]["depth"] == pytest.approx(4.0)


@pytest.mark.parametrize("family", FAMILIES)
def test_deterministic_and_well_formed(family):
    for seed in range(8):
        prog = generate(seed, family).program
        a1, a2 = annotate(prog), annotate([a.to_dict() for a in prog])
        assert a1 == a2
        for g in a1["groups"]:
            assert g["kind"] in KINDS
            assert g["members"] and all(0 <= m < len(prog) for m in g["members"])
            assert isinstance(g["values"], dict)


def test_empty_and_invalid_inputs():
    assert annotate([]) == {"groups": []}
    assert annotate([hole(0, 0, 1)])["groups"] == []
    # a fillet that points nowhere: what can still be read is returned
    assert isinstance(annotate([Action("fillet", {"step": 3, "r": 1.0})]), dict)
