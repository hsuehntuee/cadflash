import math

import numpy as np

from cadflash.track_b import geom
from cadflash.track_b.fitting import SegParams, fit_circle, fit_line, resample_closed, segment_loop
from cadflash.track_b.generator import filleted_polygon


def test_line_exact_recovery():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 200)[:, None]
    a, b = np.array([3.0, -2.0]), np.array([80.0, 41.0])
    pts = a + t * (b - a) + rng.normal(0, 0.02, (200, 2))
    f = fit_line(pts)
    d = (b - a) / np.linalg.norm(b - a)
    assert abs(abs(f["d"] @ d) - 1) < 1e-5
    assert f["rms"] < 0.03
    # centroid lies on the true line
    n = np.array([-d[1], d[0]])
    assert abs((f["c"] - a) @ n) < 0.01


def test_circle_exact_recovery():
    rng = np.random.default_rng(1)
    th = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    pts = np.stack([12 + 30 * np.cos(th), -7 + 30 * np.sin(th)], 1) + rng.normal(0, 0.03, (300, 2))
    f = fit_circle(pts)
    assert np.allclose(f["c"], [12, -7], atol=0.01)
    assert abs(f["r"] - 30) < 0.01


def test_quarter_arc_recovery():
    rng = np.random.default_rng(2)
    th = np.radians(np.linspace(20, 110, 120))
    pts = np.stack([5 + 18 * np.cos(th), 9 + 18 * np.sin(th)], 1) + rng.normal(0, 0.02, (120, 2))
    f = fit_circle(pts, tol=0.1)
    assert np.allclose(f["c"], [5, 9], atol=0.05)
    assert abs(f["r"] - 18) / 18 < 0.003


def test_rounded_rectangle_splits_into_4_lines_and_4_arcs():
    ents = filleted_polygon([(0, 0), (100, 0), (100, 60), (0, 60)], [10.0] * 4)
    pts = np.concatenate([geom.sample(e, 0.25)[:-1] for e in ents])
    rng = np.random.default_rng(3)
    P = resample_closed(pts + rng.normal(0, 0.03, pts.shape), 0.5)
    sp = SegParams(sigma=0.1, min_len=2.0, trim=0.5, max_r=600.0, min_r=1.0)
    segs = segment_loop(P, sp)
    kinds = sorted(s.kind for s in segs)
    assert kinds == ["arc"] * 4 + ["line"] * 4
    for s in segs:
        if s.kind == "arc":
            assert abs(s.arc["r"] - 10.0) < 0.2
            assert 80 < s.arc["sweep"] < 100


def test_full_circle_loop_is_one_circle():
    th = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    P = np.stack([40 * np.cos(th), 40 * np.sin(th)], 1)
    segs = segment_loop(P, SegParams(sigma=0.1, min_len=2.0, trim=0.5, max_r=600.0, min_r=1.0))
    assert len(segs) == 1 and segs[0].kind == "circle"
    assert abs(segs[0].circle["r"] - 40) < 1e-3
