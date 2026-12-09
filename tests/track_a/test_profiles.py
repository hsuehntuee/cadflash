import numpy as np
import pytest

from cadflash.track_a.profiles import inside, polygon_area, profile_bounds


def pts(*xy):
    a = np.array(xy, dtype=float)
    return a[:, 0], a[:, 1]


def test_rect_axis_aligned():
    p = {"type": "rect", "cx": 1, "cy": 2, "w": 4, "h": 2}
    u, v = pts((1, 2), (2.9, 2.9), (3.1, 2), (1, 3.1), (-0.9, 1.1))
    assert inside(u, v, p).tolist() == [True, True, False, False, True]


def test_rect_rotated_45():
    p = {"type": "rect", "cx": 0, "cy": 0, "w": 2, "h": 2, "rot": 45}
    # corners of the rotated square sit on the axes at distance sqrt(2)
    u, v = pts((1.4, 0), (1.42, 0), (0.8, 0.8), (0.7, 0.7), (0, -1.41))
    assert inside(u, v, p).tolist() == [True, False, False, True, True]


def test_rounded_rect_corner():
    p = {"type": "rect", "cx": 0, "cy": 0, "w": 10, "h": 10, "corner_r": 2}
    # corner circle centre (3, 3), radius 2: (4.9, 4.9) is outside, (4.4, 4.4) inside, edge mid inside
    u, v = pts((4.9, 4.9), (4.4, 4.4), (4.99, 0), (0, -4.99), (4.5, 4.5))
    assert inside(u, v, p).tolist() == [False, True, True, True, False]


def test_circle():
    p = {"type": "circle", "cx": 1, "cy": 1, "r": 2}
    u, v = pts((1, 1), (3, 1), (3.01, 1), (2.41, 2.41), (2.42, 2.42))
    assert inside(u, v, p).tolist() == [True, True, False, True, False]


def test_polygon_triangle_and_concave_L():
    tri = {"type": "polygon", "points": [[0, 0], [4, 0], [0, 4]]}
    u, v = pts((1, 1), (2.1, 2.1), (1.9, 1.9), (-0.1, 1))
    assert inside(u, v, tri).tolist() == [True, False, True, False]
    L = {"type": "polygon", "points": [[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]]}
    u, v = pts((0.5, 3.5), (3.5, 0.5), (2, 2), (0.5, 0.5))
    assert inside(u, v, L).tolist() == [True, True, False, True]
    assert polygon_area(L["points"]) == pytest.approx(7.0)


def test_rounded_polygon_matches_rounded_rect():
    sq = {"type": "polygon", "points": [[-5, -5], [5, -5], [5, 5], [-5, 5]], "corner_r": 2}
    rr = {"type": "rect", "cx": 0, "cy": 0, "w": 10, "h": 10, "corner_r": 2}
    g = np.linspace(-6, 6, 241)
    U, V = np.meshgrid(g, g, indexing="ij")
    a, b = inside(U, V, sq), inside(U, V, rr)
    assert (a != b).mean() < 0.002
    # clockwise input is accepted and treated the same
    cw = {"type": "polygon", "points": sq["points"][::-1], "corner_r": 2}
    assert np.array_equal(inside(U, V, cw), a)


def test_profile_bounds():
    assert profile_bounds({"type": "circle", "cx": 1, "cy": 2, "r": 3}) == (-2, -1, 4, 5)
    b = profile_bounds({"type": "rect", "cx": 0, "cy": 0, "w": 2, "h": 2, "rot": 45})
    assert b[2] == pytest.approx(2 ** 0.5)


# ---------------------------------------------------------------- M1: concave polygons

L_PTS = [[0, 0], [10, 0], [10, 3], [3, 3], [3, 10], [0, 10]]


def test_concave_polygon_bounds_and_inside():
    p = {"type": "polygon", "points": L_PTS}
    assert profile_bounds(p) == (0, 0, 10, 10)
    u, v = pts((1, 9), (9, 1), (5, 5), (2.9, 2.9), (3.1, 3.1))
    assert inside(u, v, p).tolist() == [True, True, False, True, False]
    # corner rounding only removes area: the bounds stay valid
    assert profile_bounds(dict(p, corner_r=1.0)) == (0, 0, 10, 10)


def test_corner_r_rounds_convex_corners_only():
    """corner_r on a concave polygon = morphological opening by a disk: convex corners round,
    the reflex corner at (3, 3) stays sharp."""
    from scipy import ndimage

    p = {"type": "polygon", "points": L_PTS, "corner_r": 1.0}
    g = np.linspace(-0.5, 10.5, 441) + 1.234e-4  # off the edges: on-edge points are a convention
    U, V = np.meshgrid(g, g, indexing="ij")
    sharp = inside(U, V, {"type": "polygon", "points": L_PTS})
    rounded = inside(U, V, p)
    assert not (rounded & ~sharp).any()
    # convex corner (10, 0): the corner point is cut off, a point 1.5 in is kept
    u, v = pts((9.95, 0.05), (9.0, 1.0), (0.05, 9.95), (0.05, 0.05))
    assert inside(u, v, p).tolist() == [False, True, False, False]
    # reflex corner (3, 3): material right next to it is kept on both sides
    u, v = pts((3.05, 2.95), (2.95, 3.05), (2.95, 2.95))
    assert inside(u, v, p).tolist() == [True, True, True]
    # raster opening with a disk of the same radius agrees almost everywhere
    step = g[1] - g[0]
    rr = int(round(1.0 / step))
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    disk = xx * xx + yy * yy <= rr * rr
    opened = ndimage.binary_opening(sharp, structure=disk)
    assert (opened != rounded).mean() < 0.003


def test_crossing_fast_path_matches_general_path():
    from cadflash.track_a.profiles import _crossing

    rng = np.random.default_rng(3)
    u = (np.arange(40) + 0.5)[:, None]
    v = (np.arange(30) + 0.5)[None, :]
    for _ in range(200):
        n = rng.integers(3, 17)
        P = rng.uniform(-3, 43, (n, 2)).round(int(rng.integers(0, 3)))
        if rng.uniform() < 0.3:
            P[:, 1] = np.round(P[:, 1]) + 0.5  # vertices exactly on sample rows
        U, V = np.broadcast_arrays(u, v)
        assert np.array_equal(_crossing(u, v, P), _crossing(U.copy(), V.copy(), P))


def test_large_radius_keeps_polygon_sharp():
    p = {"type": "polygon", "points": L_PTS, "corner_r": 4.0}  # inner polygon degenerates
    g = np.linspace(0, 10, 101)
    U, V = np.meshgrid(g, g, indexing="ij")
    assert np.array_equal(inside(U, V, p), inside(U, V, {"type": "polygon", "points": L_PTS}))
