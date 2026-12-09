# 0021. `corner_r` on a polygon is the morphological opening

Status: accepted (amends decision 0017, item 1)
Date: 2026-12-09

## Context
`profiles.inside_polygon` rounds a polygon by offsetting every edge inward by `corner_r`,
intersecting neighbouring offset edges, and taking everything within `corner_r` of that inner
polygon. Its docstring calls this the opening by a disk. Package C found that it is not, at
sharp corners: a triangle of area 15 with `corner_r` 5 comes out with area 30, and a 16-point
star of area 1,286 with `corner_r` 12 comes out with area 1,465. The mesh kernel copies the
executor's behaviour (including a clip to the bounding box) so the two agree, but OpenSCAD's
`offset` and CadQuery's `offset2D` compute the true opening, so the exported files differ from
the program in exactly these cases.

## Decision
`corner_r` on a polygon means the true opening: erode by `r`, then dilate by `r`. The result is
never larger than the polygon; convex corners are rounded, concave corners stay sharp; if the
erosion is empty the profile stays sharp and validation reports it. The executor, the kernel
and both code generators implement this one definition, and a test compares areas across all of
them on the two cases above. The change is made in M2 by the package that owns the executor and
the kernel.

## Consequences
- Programs whose rounding was sane are unchanged (the two definitions agree there); the M1
  benchmark numbers are re-run after the change to confirm.
- The bounding-box clip in the executor and the kernel is removed.
