# 0037. No new operation kinds in M3: the dev failures are prismatic

Status: accepted (amends decision 0035 item 10 and the M3 row of the SPEC)
Date: 2026-12-10

## Context
Decision 0035 item 10 said that M3 would add operation kinds (chamfer, countersink, counterbore,
revolve) chosen by count from a "phase 0" classification of the unexplained volume, run before
the other packages start. Two things changed. The packages of M3 run in parallel, so a phase
that everybody waits for costs a whole round. And the lead could measure a cheaper proxy at
once.

`python bench/surface_shares.py` classifies every triangle of the 23 dev files, in the aligned
frame, by its normal (4 degree tolerance): `axis` (a principal plane), `wall` (the side of an
extrusion along a principal axis: slanted planes and cylinders), `compound` (anything else:
cones, spheres, tori, draft, free form, chamfers on edges that are not axis-parallel). The M2
operation set (extrusions and holes on three planes, polygon profiles with rounded corners)
makes `axis` and `wall` faces and nothing else. Result
(`cadflash_out/bench/m3_surface_shares_dev.json`, table in `docs/plan-m3.md` section 2):

- 12 of the 23 dev files fail at exact IoU 0.97.
- 8 of those 12 have less than 1% of their surface in `compound`.
- 4 have 2% or more (`thingi_145331` 29.3%, `thingi_77335` 6.1%, `thingi_37272` 4.7%,
  `thingi_709758` 2.2%); 2 have 5% or more.
- 8 of the 12 have at least 2% of their surface in walls along two different axes.
- All 23 files have one body.

Limits of the measurement: it is a share of surface, not of missing volume; a countersink is a
small surface and a smaller volume; a cylinder about an axis and a slanted plane both count as
`wall`.

## Options
1. Keep the plan: build chamfer, countersink or counterbore, and revolve end to end (operation,
   voxel executor, exact kernel, CadQuery, OpenSCAD, STEP, parameters, proposals, generator).
   Large, touches every layer, and by the count above it could lift at most 2 to 4 dev files,
   while lengthening the search that is already too slow.
2. Add nothing; spend the milestone on the prismatic failures, time, cleanliness and CI.
3. Add one cheap kind (cone holes) for show.

## Decision
Option 2.
1. M3 adds no operation kind. The rule of 0035 item 10 (a kind enters only if it accounts for
   the residual on at least 3 dev files, or is the difference between failure and success on at
   least 2) stays, and is applied after M3 to the residual-volume table of package A
   (`classify_residual`, contract K15), not before.
2. Package B's first accuracy task is the prismatic residual: for each failing dev file, what
   the missing volume is, starting with profiles on a second plane and walls along two axes.
3. The residual kinds are `prismatic`, `cone`, `curved`, `small_features`, `thin_wall`,
   `extra_body`, `unknown`. `prismatic` is the one that measures our own search.
4. The target "out-of-family parts outside the operation set: at least 10/14" of the draft is
   dropped; the row is still reported.
5. Revolve and cone features are the first candidates for M4, to be decided on the residual
   table and, if the owner approves it, on the larger real set.

## Consequences
- The M3 package for operations becomes a kernel package (compatibility, safety, speed,
  verified exports on real results).
- The README keeps saying: prismatic parts; cones, spheres and free-form faces are reported as
  unexplained, with their kind from M3 on.
- If package A's table contradicts the surface proxy (a kind holds the residual of 3 or more
  dev files), the lead reopens this decision in the M3 review.
