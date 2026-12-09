"""Out-of-family parts, ``dev`` set (decision 0020, item 5): the 14 parts of the probe
``a_ood_v0`` (unchanged) and 8 more. Packages may run, view and tune on these.

``PARTS``: ``(name, group, build, ideal_ops)`` (22 parts: 15 ``in_dsl``, 7 ``out_dsl``); ``group`` is ``in_dsl`` (the operation set can
express the part exactly; ``ideal_ops`` is the shortest program we know) or ``out_dsl`` (it
cannot: chamfers, cones, spheres, 3D fillets, angled holes, profiles with more than 16 corners;
``ideal_ops`` is None). ``FEATURES``: the hand-written feature list of every part.

These are parts we drew, not parts from the world.
"""
from __future__ import annotations

import math

import numpy as np

from ood_build import (
    _m,
    box,
    cyl_x,
    cyl_y,
    cyl_z,
    feature,
    prism_x,
    prism_y,
    prism_z,
    regular_polygon,
    rounded_rect_z,
    slot_z,
    sphere,
)

SET = "dev"


# ---------------------------------------------------------------- the 14 parts of a_ood_v0

def u_channel():
    body = prism_y([(0, 0), (60, 0), (60, 40), (52, 40), (52, 8), (8, 8), (8, 40), (0, 40)], 0, 80)
    for y in (20, 60):
        body -= cyl_x(y, 26, 4, -1, 61)
    return body


def t_slot_plate():
    body = box(0, 0, 0, 90, 60, 8)
    body -= prism_z([(35, 10), (55, 10), (55, 30), (70, 30), (70, 42), (20, 42), (20, 30), (35, 30)], -1, 9)
    for x, y in ((8, 8), (82, 8), (8, 52), (82, 52)):
        body -= cyl_z(x, y, 3, -1, 9)
    return body


def hex_standoff():
    pts = [(12 * math.cos(math.radians(60 * k)), 12 * math.sin(math.radians(60 * k))) for k in range(6)]
    return prism_z(pts, 0, 30) - cyl_z(0, 0, 4, -1, 31)


def enclosure():
    body = box(0, 0, 0, 80, 60, 30) - box(3, 3, 3, 77, 57, 31)
    for x, y in ((8, 8), (72, 8), (8, 52), (72, 52)):
        body += cyl_z(x, y, 5, 3, 24)
        body -= cyl_z(x, y, 1.6, 6, 31)
    body -= box(30, -1, 12, 50, 4, 22)
    return body


def pillow_block():
    body = box(0, 0, 0, 100, 40, 10) + box(30, 0, 10, 70, 40, 50)
    body += cyl_y(50, 50, 20, 0, 40)
    body -= cyl_y(50, 50, 11, -1, 41)
    for x in (12, 88):
        body -= cyl_z(x, 20, 4.5, -1, 11)
    return body


def gusset_bracket():
    body = box(0, 0, 0, 60, 50, 6) + box(0, 0, 0, 6, 50, 50)
    body += prism_y([(6, 6), (45, 6), (6, 45)], 22, 28)
    for y in (12, 38):
        body -= cyl_z(42, y, 3.5, -1, 7)
        body -= cyl_x(y, 36, 3.5, -1, 7)
    return body


def cross_drilled_block():
    body = box(0, 0, 0, 50, 40, 30)
    body -= cyl_z(25, 20, 8, -1, 31)
    body -= cyl_x(20, 15, 5, -1, 51)
    body -= cyl_y(25, 15, 4, -1, 41)
    return body


def chamfered_block():
    c = 5.0
    body = prism_y([(0, 0), (70, 0), (70, 25 - c), (70 - c, 25), (c, 25), (0, 25 - c)], 0, 50)
    # chamfer the two remaining top edges too (the y = 0 and y = 50 ones): no longer one prism
    wedge = _m().Manifold.hull_points(np.array(
        [[-1, -1, 25 - c], [71, -1, 25 - c], [-1, c, 26], [71, c, 26], [-1, -1, 26], [71, -1, 26]], dtype=np.float64))
    body -= wedge
    body -= wedge.mirror([0, 1, 0]).translate([0, 50, 0])
    body -= cyl_z(35, 25, 6, -1, 26)
    return body


def countersunk_plate():
    body = box(0, 0, 0, 80, 50, 8)
    for x, y in ((12, 12), (68, 12), (12, 38), (68, 38)):
        body -= cyl_z(x, y, 2.8, -1, 9)
        body -= cyl_z(x, y, 2.8, 5, 8.001, r_top=5.8)
    return body


def tapered_knob():
    body = cyl_z(0, 0, 18, 0, 6) + cyl_z(0, 0, 12, 6, 22, r_top=8)
    body += _m().Manifold.sphere(9, 96).translate([0, 0, 24])
    body -= cyl_z(0, 0, 3, -1, 12)
    return body


def rounded_block_3d():
    r = 4.0
    pts = [_m().Manifold.sphere(r, 32).translate([x, y, z])
           for x in (r, 60 - r) for y in (r, 40 - r) for z in (r, 20 - r)]
    body = _m().Manifold.batch_hull(pts)
    return body - cyl_z(30, 20, 7, -1, 21)


def angled_hole_block():
    body = box(0, 0, 0, 60, 40, 30)
    drill = _m().Manifold.cylinder(80, 5, 5, 96).translate([0, 0, -40]).rotate([0, 30, 0]).translate([30, 20, 15])
    return body - drill


def gear_blank():
    pts = []
    teeth = 12
    for k in range(teeth):
        a = 2 * math.pi * k / teeth
        w = 2 * math.pi / teeth
        for da, rr in ((-0.25 * w, 24), (-0.12 * w, 30), (0.12 * w, 30), (0.25 * w, 24)):
            pts.append((rr * math.cos(a + da), rr * math.sin(a + da)))
    return prism_z(pts, 0, 10) - cyl_z(0, 0, 6, -1, 11)


def ribbed_heatsink():
    body = box(0, 0, 0, 60, 40, 4)
    for k in range(7):
        x = 2 + k * 9.0
        body += box(x, 0, 4, x + 2.5, 40, 22)
    return body


# ---------------------------------------------------------------- new dev parts (M2)

def flanged_bushing():
    return cyl_z(0, 0, 22, 0, 5) + cyl_z(0, 0, 12, 5, 25) - cyl_z(0, 0, 7, -1, 26)


def counterbored_plate():
    body = box(0, 0, 0, 70, 40, 10)
    for x in (15, 55):
        body -= cyl_z(x, 20, 3.3, -1, 11)
        body -= cyl_z(x, 20, 5.5, 6, 11)
    return body


def keyed_hub():
    body = cyl_z(0, 0, 20, 0, 18) - cyl_z(0, 0, 8, -1, 19)
    return body - box(-2.5, 6, -1, 2.5, 11, 19)


def slotted_plate():
    body = box(0, 0, 0, 100, 50, 6)
    for y in (12, 38):
        body -= slot_z(25, y, 75, y, 4, -1, 7)
    return body


def rounded_pocket_tray():
    body = box(0, 0, 0, 90, 60, 18)
    return body - rounded_rect_z(45, 30, 70, 40, 8, 4, 19)


def l_bracket_ribbed():
    body = prism_x([(0, 0), (50, 0), (50, 6), (6, 6), (6, 45), (0, 45)], 0, 60)
    for x0 in (8, 48):
        body += prism_x([(6, 6), (32, 6), (6, 32)], x0, x0 + 4)
    for x in (20, 40):
        body -= cyl_z(x, 34, 3, -1, 7)
    return body


def domed_cap():
    body = cyl_z(0, 0, 20, 0, 12) + (sphere(0, 0, 12, 20) - box(-25, -25, -20, 25, 25, 12))
    return body - cyl_z(0, 0, 16, -1, 10)


def drilled_hex_bar():
    body = prism_x(regular_polygon(6, 10, 0, 0, math.radians(30)), 0, 60)
    body -= cyl_x(0, 0, 4, -1, 61)
    body -= cyl_z(30, 0, 2.5, -11, 11)
    return body


PARTS = [
    ("u_channel", "in_dsl", u_channel, 3),
    ("t_slot_plate", "in_dsl", t_slot_plate, 6),
    ("hex_standoff", "in_dsl", hex_standoff, 2),
    ("enclosure", "in_dsl", enclosure, 11),
    ("pillow_block", "in_dsl", pillow_block, 6),
    ("gusset_bracket", "in_dsl", gusset_bracket, 6),
    ("cross_drilled_block", "in_dsl", cross_drilled_block, 4),
    ("ribbed_heatsink", "in_dsl", ribbed_heatsink, 8),
    ("chamfered_block", "out_dsl", chamfered_block, None),
    ("countersunk_plate", "out_dsl", countersunk_plate, None),
    ("tapered_knob", "out_dsl", tapered_knob, None),
    ("rounded_block_3d", "out_dsl", rounded_block_3d, None),
    ("angled_hole_block", "out_dsl", angled_hole_block, None),
    ("gear_blank", "out_dsl", gear_blank, None),
    # added in M2
    ("flanged_bushing", "in_dsl", flanged_bushing, 3),
    ("counterbored_plate", "in_dsl", counterbored_plate, 5),
    ("keyed_hub", "in_dsl", keyed_hub, 3),
    ("slotted_plate", "in_dsl", slotted_plate, 5),
    ("rounded_pocket_tray", "in_dsl", rounded_pocket_tray, 3),
    ("l_bracket_ribbed", "in_dsl", l_bracket_ribbed, 5),
    ("domed_cap", "out_dsl", domed_cap, None),
    ("drilled_hex_bar", "in_dsl", drilled_hex_bar, 3),
]

FEATURES = {
    "u_channel": [feature("body", "y", profile="U 60x40, walls 8"), feature("hole", "x", d=8, at=[20, 26]),
                  feature("hole", "x", d=8, at=[60, 26])],
    "t_slot_plate": [feature("body", "z", size=[90, 60, 8]), feature("pocket", "z", shape="T", through=True)]
    + [feature("hole", "z", d=6, at=list(p)) for p in ((8, 8), (82, 8), (8, 52), (82, 52))],
    "hex_standoff": [feature("body", "z", shape="hexagon", r=12, h=30), feature("hole", "z", d=8, at=[0, 0])],
    "enclosure": [feature("body", "z", size=[80, 60, 30]), feature("pocket", "z", size=[74, 54], depth=27)]
    + [feature("boss", "z", d=10, at=list(p), h=21) for p in ((8, 8), (72, 8), (8, 52), (72, 52))]
    + [feature("hole", "z", d=3.2, at=list(p), depth=25) for p in ((8, 8), (72, 8), (8, 52), (72, 52))]
    + [feature("pocket", "y", size=[20, 10], at=[40, 17], note="window in the front wall")],
    "pillow_block": [feature("body", "z", size=[100, 40, 10]), feature("boss", "z", size=[40, 40, 40]),
                     feature("boss", "y", d=40, at=[50, 50]), feature("hole", "y", d=22, at=[50, 50]),
                     feature("hole", "z", d=9, at=[12, 20]), feature("hole", "z", d=9, at=[88, 20])],
    "gusset_bracket": [feature("body", "z", size=[60, 50, 6]), feature("boss", "x", size=[6, 50, 50]),
                       feature("rib", "y", shape="triangle 39", t=6)]
    + [feature("hole", "z", d=7, at=[42, y]) for y in (12, 38)] + [feature("hole", "x", d=7, at=[y, 36]) for y in (12, 38)],
    "cross_drilled_block": [feature("body", "z", size=[50, 40, 30]), feature("hole", "z", d=16, at=[25, 20]),
                            feature("hole", "x", d=10, at=[20, 15]), feature("hole", "y", d=8, at=[25, 15])],
    "ribbed_heatsink": [feature("body", "z", size=[60, 40, 4])]
    + [feature("rib", "z", size=[2.5, 40, 18], at=[2 + 9 * k, 0]) for k in range(7)],
    "chamfered_block": [feature("body", "y", size=[70, 50, 25]), feature("chamfer", "y", size=5, edges=4),
                        feature("hole", "z", d=12, at=[35, 25])],
    "countersunk_plate": [feature("body", "z", size=[80, 50, 8])]
    + [feature("countersink", "z", d=5.6, d_top=11.6, at=list(p)) for p in ((12, 12), (68, 12), (12, 38), (68, 38))],
    "tapered_knob": [feature("boss", "z", d=36, h=6), feature("cone", "z", d0=24, d1=16, h=16),
                     feature("sphere", "z", r=9, at=[0, 0, 24]), feature("hole", "z", d=6, depth=12)],
    "rounded_block_3d": [feature("body", "z", size=[60, 40, 20]), feature("fillet3d", "all", r=4),
                         feature("hole", "z", d=14, at=[30, 20])],
    "angled_hole_block": [feature("body", "z", size=[60, 40, 30]), feature("angled_hole", "other", d=10, tilt_deg=30)],
    "gear_blank": [feature("body", "z", shape="12-tooth gear, 48 corners", r_root=24, r_tip=30, h=10),
                   feature("hole", "z", d=12, at=[0, 0])],
    "flanged_bushing": [feature("body", "z", d=44, h=5), feature("boss", "z", d=24, h=20), feature("hole", "z", d=14)],
    "counterbored_plate": [feature("body", "z", size=[70, 40, 10])]
    + [f for x in (15, 55) for f in (feature("hole", "z", d=6.6, at=[x, 20]),
                                      feature("counterbore", "z", d=11, depth=4, at=[x, 20]))],
    "keyed_hub": [feature("body", "z", d=40, h=18), feature("hole", "z", d=16), feature("pocket", "z", size=[5, 5],
                                                                                         note="keyway")],
    "slotted_plate": [feature("body", "z", size=[100, 50, 6])]
    + [feature("slot", "z", length=50, width=8, at=[50, y]) for y in (12, 38)],
    "rounded_pocket_tray": [feature("body", "z", size=[90, 60, 18]),
                            feature("pocket", "z", size=[70, 40], depth=14, corner_r=8)],
    "l_bracket_ribbed": [feature("body", "x", profile="L 50x45, t 6", length=60),
                         feature("rib", "x", shape="triangle 26", t=4, at=8), feature("rib", "x", shape="triangle 26",
                                                                                      t=4, at=48)]
    + [feature("hole", "z", d=6, at=[x, 34]) for x in (20, 40)],
    "domed_cap": [feature("body", "z", d=40, h=12), feature("dome", "z", r=20), feature("pocket", "z", d=32, depth=10)],
    "drilled_hex_bar": [feature("body", "x", shape="hexagon", r=10, length=60), feature("hole", "x", d=8),
                        feature("hole", "z", d=5, at=[30, 0])],
}
