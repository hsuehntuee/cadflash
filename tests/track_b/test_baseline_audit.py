"""Hough baseline, DXF audit and the LWPOLYLINE bulge round trip."""
import math

import ezdxf
import numpy as np

from cadflash.track_b import geom
from cadflash.track_b.baseline import (
    _merge_collinear,
    hough_baseline,
    potrace_available,
    run_hough_baseline,
    run_polyline_baseline,
)
from cadflash.track_b.dxf_io import audit_dxf, bulge_to_arc, write_dxf
from cadflash.track_b.generator import filleted_polygon, generate, stadium
from cadflash.track_b.geom import circle
from cadflash.track_b.metrics import part_diagonal
from cadflash.track_b.preprocess import preprocess


def test_hough_baseline_finds_lines_and_circles():
    s = generate(0, "plate_rect_window", 0)
    t = preprocess(s.image)
    ents = hough_baseline(t, s.mm_per_px)
    ops = {e.op for e in ents}
    assert "line" in ops
    diag = part_diagonal(s.entities)
    h = run_hough_baseline(t, s.mm_per_px, s.entities, diag)
    p = run_polyline_baseline(t, s.mm_per_px, s.entities, diag)
    assert {"name", "entities", "ms", "gt_f1"} <= set(h)
    assert h["name"] == "hough" and 0.0 <= h["gt_f1"] <= 1.0
    assert h["gt_f1"] > p["gt_f1"]  # merged Hough lines beat one line per polygon vertex


def test_hough_circles_on_flange():
    s = generate(0, "flange_ring_bolt_circle", 0)
    t = preprocess(s.image)
    ents = hough_baseline(t, s.mm_per_px)
    circles = [e for e in ents if e.op == "circle"]
    assert len(circles) >= len([e for e in s.entities if e.op == "circle"]) - 1


def test_merge_collinear():
    segs = np.array([[0, 0, 40, 0], [42, 0.5, 90, 0.4], [0, 10, 0, 50]], float)
    out = _merge_collinear(segs, 2.0)
    assert len(out) == 2
    long = max(out, key=lambda s: abs(s[2] - s[0]))
    assert abs(long[0] - 0) < 0.1 and abs(long[2] - 90) < 1.0


def test_potrace_optional():
    assert potrace_available() in (True, False)  # not installed here; must not raise


def _part():
    return (filleted_polygon([(0, 0), (100, 0), (100, 60), (60, 60), (60, 30), (0, 30)], [0, 10, 0, 5, 8, 0])
            + stadium(150, 30, 60, 20) + [circle(80, 15, 6)])


def test_audit_counts_and_closure(tmp_path):
    ents = _part()
    p = tmp_path / "a.dxf"
    write_dxf(p, ents)
    a = audit_dxf(p)
    n_lines = sum(e.op == "line" for e in ents)
    n_arcs = sum(e.op == "arc" for e in ents)
    assert a["entities"] == {"ARC": n_arcs, "CIRCLE": 1, "LINE": n_lines}
    assert a["layers"] == ["CUT"] and a["dxfversion"] == "AC1024"
    assert a["loops"] == 3 and a["closed_loops"] == 3 and a["all_closed"]
    x0, y0, x1, y1 = geom.bounds(ents)
    assert np.allclose(a["bbox_mm"], [x0, y0, x1, y1], atol=1e-5)
    # an open chain is reported as such
    q = tmp_path / "b.dxf"
    write_dxf(q, ents[:-1][1:])
    b = audit_dxf(q)
    assert not b["all_closed"] and b["open_chains"] >= 1


def test_polyline_output_bulges_round_trip(tmp_path):
    """--polyline: closed LWPOLYLINEs whose bulges, converted back to arcs, equal the entities."""
    ents = _part()
    p = tmp_path / "p.dxf"
    write_dxf(p, ents, polyline=True)
    a = audit_dxf(p)
    assert a["entities"] == {"CIRCLE": 1, "LWPOLYLINE": 2} and a["all_closed"]
    msp = ezdxf.readfile(str(p)).modelspace()
    polys = [e for e in msp if e.dxftype() == "LWPOLYLINE"]
    assert all(e.closed for e in polys)
    rebuilt = []
    for pl in polys:
        pts = list(pl.get_points("xyb"))
        for i, (x, y, b) in enumerate(pts):
            x2, y2, _ = pts[(i + 1) % len(pts)]
            if abs(b) < 1e-12:
                rebuilt.append(geom.line(x, y, x2, y2))
            else:
                cx, cy, r, a0, a1 = bulge_to_arc((x, y), (x2, y2), b)
                rebuilt.append(geom.arc(cx, cy, r, a0, a1))
    src = [e for e in ents if e.op != "circle"]
    assert sorted(e.op for e in rebuilt) == sorted(e.op for e in src)
    for e in src:  # every source entity has an identical rebuilt one (lines undirected)
        best = min(_dist(e, r) for r in rebuilt if r.op == e.op)
        assert best < 1e-6, (e, best)


def _dist(a, b) -> float:
    if a.op == "line":
        A, B = geom.endpoints(a), geom.endpoints(b)
        return min(max(np.linalg.norm(A[0] - B[0]), np.linalg.norm(A[1] - B[1])),
                   max(np.linalg.norm(A[0] - B[1]), np.linalg.norm(A[1] - B[0])))
    p, q = a.params, b.params
    da = lambda u, v: abs((u - v + 180.0) % 360.0 - 180.0)  # noqa: E731
    return max(abs(p["cx"] - q["cx"]), abs(p["cy"] - q["cy"]), abs(p["r"] - q["r"]),
               math.radians(da(p["a0"], q["a0"])) * p["r"], math.radians(da(p["a1"], q["a1"])) * p["r"])


def test_bulge_to_arc_quarter():
    cx, cy, r, a0, a1 = bulge_to_arc((1, 0), (0, 1), math.tan(math.radians(90) / 4))
    assert abs(cx) < 1e-9 and abs(cy) < 1e-9 and abs(r - 1) < 1e-9 and abs(a0) < 1e-6 and abs(a1 - 90) < 1e-6
    cx, cy, r, a0, a1 = bulge_to_arc((0, 1), (1, 0), -math.tan(math.radians(90) / 4))  # clockwise
    assert abs(cx) < 1e-9 and abs(r - 1) < 1e-9 and abs(a0) < 1e-6 and abs(a1 - 90) < 1e-6
    assert bulge_to_arc((0, 0), (1, 0), 0.0) is None
