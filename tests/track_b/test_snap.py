import math

import numpy as np

from cadflash.track_b import geom
from cadflash.track_b.geom import arc, circle, line
from cadflash.track_b.snap import SnapContext, apply_snap, find_pending

CTX = SnapContext(join_tol=3.0, centre_tol=1.0)


def _gaps(ents):
    return [d for *_, d in geom.endpoint_pairs(ents, CTX.join_tol)]


def test_axis():
    ents = [line(0, 0, 50, 1.0), line(10, 0, 10.5, 40), line(0, 0, 30, 30)]
    pend = find_pending(ents, CTX)
    assert pend["axis"][0]["ids"] == [0, 1]
    out = apply_snap(ents, "axis", [0, 1], CTX)
    assert out[0].params["y1"] == out[0].params["y2"]
    assert out[1].params["x1"] == out[1].params["x2"]
    assert out[2] == ents[2]
    assert "axis" not in find_pending(out, CTX)


def test_weld_closes_square_to_zero_gap():
    ents = [line(0.3, 0.2, 49.5, -0.1), line(50.2, 0.4, 50.1, 29.6), line(49.6, 30.3, 0.4, 29.8), line(-0.2, 30.1, 0.1, 0.5)]
    assert not geom.chain_loops(ents, 1e-9)[0]["closed"]
    out = apply_snap(ents, "weld", range(4), CTX)
    loops = geom.chain_loops(out, 1e-9)
    assert len(loops) == 1 and loops[0]["closed"]
    assert max(_gaps(out)) < 1e-9


def test_weld_line_arc_crossing():
    # a line meeting an arc at about 90 degrees, end points 0.45 apart
    ents = [line(0.3, -30, 0.2, -10.4), arc(0, 0, 10, 180, 270)]
    out = apply_snap(ents, "weld", [0, 1], CTX)
    p_line = geom.endpoints(out[0])[1]
    p_arc = geom.endpoints(out[1])[1]
    assert np.linalg.norm(p_line - p_arc) < 1e-9
    assert abs(np.hypot(*p_line) - 10) < 1e-9
    # the line keeps its direction: the joint is the secant intersection
    d0 = np.subtract(*geom.endpoints(ents[0])[::-1])
    d1 = np.subtract(*geom.endpoints(out[0])[::-1])
    assert abs(d0[0] * d1[1] - d0[1] * d1[0]) / (np.linalg.norm(d0) * np.linalg.norm(d1)) < 1e-9


def test_tangent_rebuilds_exact_fillet():
    # two axis lines and a fillet arc that is ~2 deg off tangency and slightly mis-centred
    ents = [line(0, 0, 40.2, 0), arc(40.3, 10.2, 10, 268, 2), line(50, 10.1, 50, 40)]
    ents = apply_snap(ents, "weld", [0, 1, 2], CTX)
    assert find_pending(ents, CTX).get("tangent")
    out = apply_snap(ents, "tangent", [1], CTX)
    a = out[1].params
    assert abs(a["cx"] - 40) < 1e-9 and abs(a["cy"] - 10) < 1e-9
    assert max(_gaps(out)) < 1e-9
    assert "tangent" not in find_pending(out, CTX)


def test_equal_radius_and_concentric():
    ents = [circle(0, 0, 5.0), circle(20, 0, 5.05), circle(40, 0, 4.97), arc(40.3, 0.2, 9, 0, 180)]
    pend = find_pending(ents, CTX)
    g = pend["equal_radius"][0]
    out = apply_snap(ents, "equal_radius", g["ids"], CTX, g["value"])
    assert len({round(out[i].params["r"], 12) for i in g["ids"]}) == 1
    c = find_pending(out, CTX)["concentric"][0]
    assert sorted(c["ids"]) == [2, 3]
    out2 = apply_snap(out, "concentric", c["ids"], CTX)
    assert (out2[2].params["cx"], out2[2].params["cy"]) == (40.3, 0.2)  # the circle moves onto the arc
    assert out2[3] == out[3]


def test_snap_is_atomic():
    ents = [line(0, 0, 50, 1.0)]
    before = [e.to_dict() for e in ents]
    apply_snap(ents, "axis", [0], CTX)
    assert [e.to_dict() for e in ents] == before
    try:
        apply_snap(ents, "axis", [5], CTX)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
