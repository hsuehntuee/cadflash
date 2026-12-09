"""Exact triangle-mesh fixtures for the Track A search (built with manifold3d).

Each fixture is a prismatic part a person would model in a handful of operations. ``FIXTURES``
maps a name to ``(builder, ideal_ops, note)``; ``build(name)`` returns a ``trimesh.Trimesh``.
``write_fixture(name, path)`` writes an STL for ``MeshToCadEnv.from_mesh``.

The ideal op count is what a person would draw with the M1 DSL (extrude with rect, circle or
concave polygon; through holes; no patterns).

Used by tests/track_a/test_search_m1.py, tests/track_a/test_mesh_hints.py and
``bench/bench_a.py --mesh-fixtures``. Callers guard with ``pytest.importorskip("manifold3d")``.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["FIXTURES", "build", "write_fixture", "to_trimesh"]

SEG_SMALL = 48
SEG_LARGE = 64


def to_trimesh(part):
    import trimesh

    me = part.to_mesh()
    return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts))


def _poly_extrude(points, z0, z1, plane="XY"):
    """Extrude a CCW polygon given in plane coordinates (u, v) from z0 to z1 along the plane normal.
    Plane axes follow ``track_a.ops.PLANE_AXES``: XY (x, y, z), XZ (x, z, y), YZ (y, z, x)."""
    import manifold3d as m

    cs = m.CrossSection([np.asarray(points, dtype=np.float64)])
    solid = m.Manifold.extrude(cs, z1 - z0).translate([0, 0, z0])
    ua, va, na = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}[plane]
    M = np.zeros((3, 4))
    M[ua, 0] = M[va, 1] = M[na, 2] = 1.0  # world[ua] = u, world[va] = v, world[na] = n
    return solid.transform(M)


def _cyl_z(cx, cy, r, z0, z1, seg=SEG_SMALL):
    import manifold3d as m

    return m.Manifold.cylinder(z1 - z0, r, r, seg).translate([cx, cy, z0])


def bracket():
    """The M0 report's bracket: plate with four r=3 holes, a rib, one r=8 hole along X."""
    import manifold3d as m

    plate = m.Manifold.cube([80, 50, 6])
    for x, y in [(10, 10), (70, 10), (10, 40), (70, 40)]:
        plate -= m.Manifold.cylinder(10, 3, 3, 48).translate([x, y, -2])
    rib = m.Manifold.cube([6, 50, 30]).translate([37, 0, 6])
    part = plate + rib - m.Manifold.cylinder(20, 8, 8, 64).rotate([0, 90, 0]).translate([30, 25, 22])
    return part


def l_bracket():
    """L-shaped body (one concave 6-point outline on YZ, extruded along X), two base holes along Z
    and one wall hole along Y."""
    import manifold3d as m

    pts = [[0, 0], [40, 0], [40, 6], [6, 6], [6, 45], [0, 45]]
    body = _poly_extrude(pts, 0, 60, "YZ")
    for x in (15, 45):
        body -= _cyl_z(x, 24, 3.5, -1, 7)
    wall_hole = m.Manifold.cylinder(8, 4, 4, SEG_SMALL).rotate([-90, 0, 0]).translate([30, -1, 28])
    return body - wall_hole


def u_channel():
    """U-channel (one concave 8-point outline on XZ, extruded along Y) with two floor holes."""
    pts = [[0, 0], [50, 0], [50, 30], [44, 30], [44, 6], [6, 6], [6, 30], [0, 30]]
    body = _poly_extrude(pts, 0, 70, "XZ")
    for y in (20, 50):
        body -= _cyl_z(25, y, 4, -1, 7)
    return body


def flange():
    """Disc with a hub, a through bore and a bolt circle of four holes."""
    disc = _cyl_z(0, 0, 40, 0, 8, SEG_LARGE * 2)
    hub = _cyl_z(0, 0, 20, 8, 20, SEG_LARGE)
    part = disc + hub - _cyl_z(0, 0, 10, -1, 21, SEG_LARGE)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        part -= _cyl_z(30 * math.cos(a), 30 * math.sin(a), 4, -1, 9)
    return part


def stepped_block():
    """Three stacked rectangular tiers and a through hole in the top tier."""
    import manifold3d as m

    t1 = m.Manifold.cube([80, 60, 10])
    t2 = m.Manifold.cube([50, 40, 10]).translate([10, 8, 10])
    t3 = m.Manifold.cube([24, 20, 10]).translate([20, 15, 20])
    return t1 + t2 + t3 - _cyl_z(32, 25, 4, -1, 31)


def plate_pocket_boss():
    """Thick plate with a rectangular pocket and a round boss on top."""
    import manifold3d as m

    plate = m.Manifold.cube([90, 60, 12])
    pocket = m.Manifold.cube([30, 30, 7]).translate([10, 15, 6])
    boss = _cyl_z(65, 30, 12, 12, 22, SEG_LARGE)
    return plate - pocket + boss


def filleted_plate():
    """Plate with all four vertical corners rounded (r = 6) and two through holes."""
    import manifold3d as m

    r = 6.0
    cs = m.CrossSection.square([70 - 2 * r, 40 - 2 * r]).translate([r, r]).offset(r, m.JoinType.Round, 2.0, 96)
    part = m.Manifold.extrude(cs, 5.0)
    for x in (15, 55):
        part -= _cyl_z(x, 20, 3, -1, 6)
    return part


def counterbore_block():
    """Block with a counterbored through hole: r = 3 through, r = 6 to a depth of 5 from the top."""
    import manifold3d as m

    block = m.Manifold.cube([40, 40, 16])
    return block - _cyl_z(20, 20, 3, -1, 17, SEG_LARGE) - _cyl_z(20, 20, 6, 11, 17, SEG_LARGE)


FIXTURES = {
    "bracket": (bracket, 7, "plate + rib + 4 Z holes r=3 + 1 X hole r=8"),
    "l_bracket": (l_bracket, 4, "concave 6-pt body + 2 Z holes + 1 Y hole"),
    "u_channel": (u_channel, 3, "concave 8-pt body + 2 Z holes"),
    "flange": (flange, 7, "disc + hub + bore + 4 bolt holes"),
    "stepped_block": (stepped_block, 4, "3 tiers + 1 hole"),
    "plate_pocket_boss": (plate_pocket_boss, 3, "plate + rect pocket + round boss"),
    "filleted_plate": (filleted_plate, 4, "plate + corner fillet r=6 + 2 holes"),
    "counterbore_block": (counterbore_block, 3, "block + through hole r=3 + counterbore r=6 depth 5"),
}


def build(name: str):
    return to_trimesh(FIXTURES[name][0]())


def write_fixture(name: str, path) -> str:
    build(name).export(str(path))
    return str(path)
