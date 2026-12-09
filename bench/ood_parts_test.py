"""Out-of-family parts, held-out ``test`` set (decision 0020, item 5).

Written by the benchmark package before the other M2 packages tuned anything. The other
packages do not open, run or look at results of this file until their final report; the lead
runs it (``bench/bench_ood.py --set test --i-am-the-lead``). Nothing may be tuned on it: if a
part turns out to be wrong it is replaced by a new part, not edited after its result is known.

``PARTS``: ``(name, group, build, ideal_ops)`` as in ``ood_parts_dev.py`` (22 parts: 15
``in_dsl``, 7 ``out_dsl``). ``FEATURES``: the hand-written feature list of every part.
These are parts we drew, not parts from the world.
"""
from __future__ import annotations

import math

from ood_build import (
    box,
    cyl_x,
    cyl_y,
    cyl_z,
    feature,
    hull,
    hull_points,
    prism_x,
    prism_y,
    prism_z,
    regular_polygon,
    rounded_rect_z,
    sphere,
    _m,
)

SET = "test"


# ---------------------------------------------------------------- in the operation set

def stepped_bore_support():
    body = box(0, 0, 0, 60, 40, 30)
    body -= cyl_z(30, 20, 6, -1, 31)
    body -= cyl_z(30, 20, 10, 18, 31)
    return body


def clevis():
    body = prism_y([(0, 0), (40, 0), (40, 36), (30, 36), (30, 10), (10, 10), (10, 36), (0, 36)], 0, 24)
    return body - cyl_x(12, 26, 4, -1, 41)


def square_flange_boss():
    body = box(-35, -35, 0, 35, 35, 8) + cyl_z(0, 0, 16, 8, 28)
    body -= cyl_z(0, 0, 9, -1, 29)
    for sx in (-1, 1):
        for sy in (-1, 1):
            body -= cyl_z(sx * 26, sy * 26, 3.5, -1, 9)
    return body


def double_pocket_block():
    body = box(0, 0, 0, 100, 50, 25)
    body -= box(10, 10, 15, 45, 40, 26)
    body -= box(55, 15, 8, 90, 35, 26)
    return body


def tee_bracket():
    body = prism_y([(0, 0), (70, 0), (70, 8), (39, 8), (39, 50), (31, 50), (31, 8), (0, 8)], 0, 40)
    for x in (12, 58):
        body -= cyl_z(x, 20, 3, -1, 9)
    body -= cyl_x(20, 38, 4, 30, 40)
    return body


def comb():
    body = box(0, 0, 0, 80, 40, 10)
    for k in range(5):
        x = 10 + 15 * k
        body -= box(x - 2, 20, -1, x + 2, 41, 11)
    return body


def staircase_block():
    return prism_x([(0, 0), (60, 0), (60, 10), (40, 10), (40, 20), (20, 20), (20, 30), (0, 30)], 0, 40)


def shaft_with_flats():
    body = cyl_z(0, 0, 15, 0, 50) - cyl_z(0, 0, 5, -1, 51)
    body -= box(11, -20, 20, 20, 20, 51)
    body -= box(-20, -20, 20, -11, 20, 51)
    return body


def angle_with_slot():
    body = box(0, 0, 0, 80, 40, 6) + box(0, 0, 0, 80, 6, 40)
    body -= rounded_rect_z(40, 24, 40, 8, 4, -1, 7)
    for x in (15, 65):
        body -= cyl_y(x, 25, 3, -1, 7)
    return body


def picture_frame():
    body = box(0, 0, 0, 90, 70, 5) - box(15, 15, -1, 75, 55, 6)
    for x, y in ((7, 7), (83, 7), (7, 63), (83, 63)):
        body -= cyl_z(x, y, 2.5, -1, 6)
    return body


def bearing_cap():
    body = cyl_y(0, 0, 30, 0, 30) - box(-31, -1, -31, 31, 31, 0)
    body += box(-45, 0, 0, 45, 30, 8)
    body -= cyl_y(0, 0, 18, -1, 31)
    for x in (-38, 38):
        body -= cyl_z(x, 15, 3.5, -1, 9)
    return body


def three_way_spacer():
    body = box(0, 0, 0, 50, 50, 50)
    body -= cyl_z(15, 15, 5, -1, 51)
    body -= cyl_x(35, 35, 5, -1, 51)
    body -= cyl_y(35, 15, 5, -1, 51)
    return body


def cross_rib_plate():
    body = box(0, 0, 0, 80, 80, 5)
    body += box(37, 0, 5, 43, 80, 20)
    body += box(0, 37, 5, 80, 43, 20)
    return body


def hex_socket_head():
    body = cyl_z(0, 0, 12, 0, 10) + cyl_z(0, 0, 6, -30, 0)
    return body - prism_z(regular_polygon(6, 5.2), 4, 11)


# ---------------------------------------------------------------- outside the operation set

def countersunk_bar():
    body = box(0, 0, 0, 120, 25, 10)
    for x in (20, 60, 100):
        body -= cyl_z(x, 12.5, 3, -1, 11)
        body -= cyl_z(x, 12.5, 3, 7, 10.001, r_top=6)
    return body


def frustum_block():
    return hull_points([[0, 0, 0], [60, 0, 0], [60, 40, 0], [0, 40, 0],
                        [15, 10, 25], [45, 10, 25], [45, 30, 25], [15, 30, 25]]) - cyl_z(30, 20, 5, -1, 26)


def ball_knob():
    return cyl_z(0, 0, 6, 0, 20) + sphere(0, 0, 28, 12) - cyl_z(0, 0, 2.5, -1, 15)


def tilted_slot_block():
    body = box(0, 0, 0, 70, 50, 20)
    cutter = box(-30, -4, -15, 30, 4, 15).rotate([0, 0, 25]).translate([35, 25, 20])
    return body - cutter


def torus_ring():
    m = _m()
    cs = m.CrossSection.circle(5, 48).translate([20, 0])
    return m.Manifold.revolve(cs, 96)


def rounded_box_edges():
    r = 5.0
    bottom = [cyl_z(x, y, r, 0, 30 - r) for x in (r, 70 - r) for y in (r, 45 - r)]  # vertical edges
    top = [sphere(x, y, 30 - r, r, 48) for x in (r, 70 - r) for y in (r, 45 - r)]  # top edges and corners
    body = hull(*(bottom + top))
    return body - box(10, 10, 10, 60, 35, 31)


def cone_nozzle():
    body = cyl_z(0, 0, 14, 0, 8) + cyl_z(0, 0, 14, 8, 40, r_top=5)
    return body - cyl_z(0, 0, 3, -1, 41)


def star_plate():
    pts = []
    for k in range(10):
        a = 2 * math.pi * k / 10
        pts.append((30 * math.cos(a), 30 * math.sin(a)))
        b = a + math.pi / 10
        pts.append((18 * math.cos(b), 18 * math.sin(b)))
    return prism_z(pts, 0, 6) - cyl_z(0, 0, 5, -1, 7)


PARTS = [
    ("stepped_bore_support", "in_dsl", stepped_bore_support, 3),
    ("clevis", "in_dsl", clevis, 2),
    ("square_flange_boss", "in_dsl", square_flange_boss, 7),
    ("double_pocket_block", "in_dsl", double_pocket_block, 3),
    ("tee_bracket", "in_dsl", tee_bracket, 4),
    ("comb", "in_dsl", comb, 6),
    ("staircase_block", "in_dsl", staircase_block, 1),
    ("shaft_with_flats", "in_dsl", shaft_with_flats, 4),
    ("angle_with_slot", "in_dsl", angle_with_slot, 5),
    ("picture_frame", "in_dsl", picture_frame, 6),
    ("bearing_cap", "in_dsl", bearing_cap, 6),
    ("three_way_spacer", "in_dsl", three_way_spacer, 4),
    ("cross_rib_plate", "in_dsl", cross_rib_plate, 3),
    ("hex_socket_head", "in_dsl", hex_socket_head, 3),
    ("countersunk_bar", "out_dsl", countersunk_bar, None),
    ("frustum_block", "out_dsl", frustum_block, None),
    ("ball_knob", "out_dsl", ball_knob, None),
    ("tilted_slot_block", "in_dsl", tilted_slot_block, 2),
    ("torus_ring", "out_dsl", torus_ring, None),
    ("rounded_box_edges", "out_dsl", rounded_box_edges, None),
    ("cone_nozzle", "out_dsl", cone_nozzle, None),
    ("star_plate", "out_dsl", star_plate, None),
]

FEATURES = {
    "stepped_bore_support": [feature("body", "z", size=[60, 40, 30]), feature("hole", "z", d=12, at=[30, 20]),
                             feature("counterbore", "z", d=20, depth=12, at=[30, 20])],
    "clevis": [feature("body", "y", profile="U 40x36, slot 20x26", length=24), feature("hole", "x", d=8, at=[12, 26])],
    "square_flange_boss": [feature("body", "z", size=[70, 70, 8]), feature("boss", "z", d=32, h=20),
                           feature("hole", "z", d=18)]
    + [feature("hole", "z", d=7, at=[sx * 26, sy * 26]) for sx in (-1, 1) for sy in (-1, 1)],
    "double_pocket_block": [feature("body", "z", size=[100, 50, 25]), feature("pocket", "z", size=[35, 30], depth=10),
                            feature("pocket", "z", size=[35, 20], depth=17)],
    "tee_bracket": [feature("body", "y", profile="T 70x50, t 8", length=40)]
    + [feature("hole", "z", d=6, at=[x, 20]) for x in (12, 58)] + [feature("hole", "x", d=8, at=[20, 38])],
    "comb": [feature("body", "z", size=[80, 40, 10])]
    + [feature("pocket", "z", size=[4, 20], at=[10 + 15 * k, 30], through=True) for k in range(5)],
    "staircase_block": [feature("body", "x", profile="3 steps of 20 x 10", length=40)],
    "shaft_with_flats": [feature("body", "z", d=30, h=50), feature("hole", "z", d=10),
                         feature("pocket", "x", note="flat at x = 11, z 20..50"),
                         feature("pocket", "x", note="flat at x = -11, z 20..50")],
    "angle_with_slot": [feature("body", "z", size=[80, 40, 6]), feature("boss", "y", size=[80, 6, 40]),
                        feature("slot", "z", length=40, width=8, at=[40, 24])]
    + [feature("hole", "y", d=6, at=[x, 25]) for x in (15, 65)],
    "picture_frame": [feature("body", "z", size=[90, 70, 5]), feature("pocket", "z", size=[60, 40], through=True)]
    + [feature("hole", "z", d=5, at=list(p)) for p in ((7, 7), (83, 7), (7, 63), (83, 63))],
    "bearing_cap": [feature("boss", "y", d=60, half=True, length=30), feature("body", "z", size=[90, 30, 8]),
                    feature("hole", "y", d=36)] + [feature("hole", "z", d=7, at=[x, 15]) for x in (-38, 38)],
    "three_way_spacer": [feature("body", "z", size=[50, 50, 50]), feature("hole", "z", d=10, at=[15, 15]),
                         feature("hole", "x", d=10, at=[35, 35]), feature("hole", "y", d=10, at=[35, 15])],
    "cross_rib_plate": [feature("body", "z", size=[80, 80, 5]), feature("rib", "z", size=[6, 80, 15]),
                        feature("rib", "z", size=[80, 6, 15])],
    "hex_socket_head": [feature("body", "z", d=24, h=10), feature("boss", "z", d=12, h=30, note="shank below"),
                        feature("pocket", "z", shape="hexagon", r=5.2, depth=6)],
    "countersunk_bar": [feature("body", "z", size=[120, 25, 10])]
    + [feature("countersink", "z", d=6, d_top=12, at=[x, 12.5]) for x in (20, 60, 100)],
    "frustum_block": [feature("body", "z", shape="frustum 60x40 to 30x20", h=25), feature("hole", "z", d=10)],
    "ball_knob": [feature("boss", "z", d=12, h=20), feature("sphere", "z", r=12, at=[0, 0, 28]),
                  feature("hole", "z", d=5, depth=15)],
    "tilted_slot_block": [feature("body", "z", size=[70, 50, 20]),
                          feature("pocket", "z", size=[60, 8], rot_deg=25, depth=15, note="rotated about z")],
    "torus_ring": [feature("revolve", "z", r_major=20, r_minor=5)],
    "rounded_box_edges": [feature("body", "z", size=[70, 45, 30]), feature("fillet3d", "all", r=5),
                          feature("pocket", "z", size=[50, 25], depth=20)],
    "cone_nozzle": [feature("body", "z", d=28, h=8), feature("cone", "z", d0=28, d1=10, h=32), feature("hole", "z", d=6)],
    "star_plate": [feature("body", "z", shape="10-point star, 20 corners", r_out=30, r_in=18, h=6),
                   feature("hole", "z", d=10)],
}
