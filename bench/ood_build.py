"""Builders for the out-of-family parts (``bench/ood_parts_dev.py``, ``bench/ood_parts_test.py``).

Every part is built directly with manifold3d, never through the cadflash DSL, so the parts are
not shaped by the operation set. Units are mm; circles use 96 segments unless a part says
otherwise.
"""
from __future__ import annotations

import math

import numpy as np

SEG = 96


def _m():
    import manifold3d

    return manifold3d


def box(x0, y0, z0, x1, y1, z1):
    return _m().Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(cx, cy, r, z0, z1, r_top=None, seg=SEG):
    return _m().Manifold.cylinder(z1 - z0, r, r if r_top is None else r_top, seg).translate([cx, cy, z0])


def cyl_x(cy, cz, r, x0, x1, seg=SEG):
    return _m().Manifold.cylinder(x1 - x0, r, r, seg).rotate([0, 90, 0]).translate([x0, cy, cz])


def cyl_y(cx, cz, r, y0, y1, seg=SEG):
    return _m().Manifold.cylinder(y1 - y0, r, r, seg).rotate([-90, 0, 0]).translate([cx, y0, cz])


def prism_z(points, z0, z1):
    """Extrude an (x, y) polygon (counter-clockwise) from z0 to z1."""
    cs = _m().CrossSection([np.asarray(points, dtype=np.float64)])
    return cs.extrude(z1 - z0).translate([0, 0, z0])


def prism_y(points_xz, y0, y1):
    """Extrude an (x, z) polygon along +y."""
    pts = [(x, -z) for x, z in points_xz][::-1]  # keep CCW after the mirror
    return prism_z(pts, 0.0, y1 - y0).rotate([-90, 0, 0]).translate([0, y0, 0])


def prism_x(points_yz, x0, x1):
    """Extrude a (y, z) polygon (counter-clockwise in y, z) along +x."""
    cs = _m().CrossSection([np.asarray(points_yz, dtype=np.float64)])
    solid = cs.extrude(x1 - x0)  # local (u, v, w) = (y, z, x)
    T = np.array([[0.0, 0.0, 1.0, x0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    return solid.transform(T)


def rounded_rect_z(cx, cy, w, h, r, z0, z1, seg=SEG):
    """A w x h rectangle with corner radius r, extruded along z."""
    m = _m()
    cs = m.CrossSection.square([w - 2 * r, h - 2 * r]).translate([cx - w / 2 + r, cy - h / 2 + r])
    cs = cs.offset(r, m.JoinType.Round, 2.0, seg)
    return cs.extrude(z1 - z0).translate([0, 0, z0])


def slot_z(x0, y0, x1, y1, r, z0, z1):
    """A stadium slot (hull of two circles) from (x0, y0) to (x1, y1), extruded along z."""
    return _m().Manifold.batch_hull([cyl_z(x0, y0, r, z0, z1), cyl_z(x1, y1, r, z0, z1)])


def sphere(cx, cy, cz, r, seg=SEG):
    return _m().Manifold.sphere(r, seg).translate([cx, cy, cz])


def hull(*solids):
    return _m().Manifold.batch_hull(list(solids))


def hull_points(points):
    return _m().Manifold.hull_points(np.asarray(points, dtype=np.float64))


def regular_polygon(n, r, cx=0.0, cy=0.0, phase=0.0):
    return [(cx + r * math.cos(phase + 2 * math.pi * k / n), cy + r * math.sin(phase + 2 * math.pi * k / n))
            for k in range(n)]


def feature(kind: str, axis: str = "z", **values) -> dict:
    """One entry of a hand-written feature list: kind, axis and the defining numbers (mm)."""
    return {"kind": kind, "axis": axis, **values}
