# 0017. DSL and search extensions in M1

Status: accepted
Date: 2026-12-09

## Context
Two limits of the M0 search show up on real parts: polygon profiles are convex hulls of at most
8 points, so an L- or U-shaped body becomes several boxes; and `beam > 1` raises
`NotImplementedError`.

## Decision
1. **Polygon profiles**: 3 to 16 points, simple, counter-clockwise, **may be concave**. The fitter
   adds a contour-tracing fit (boundary of the component, simplified with Douglas-Peucker,
   edges snapped to the axes when within 3 degrees). `corner_r` keeps its meaning on convex
   corners; concave corners stay sharp.
2. **Beam** is defined as lookahead: with `beam=B, depth=D` the policy expands the `B` best
   verified candidates `D` steps ahead with the voxel executor and returns the first action of
   the sequence with the best `IoU - lambda * length` (`lambda = 0.002`). `beam=1` is the greedy
   policy. Default stays greedy until the benchmark shows lookahead pays for its time.
3. No new operations (revolve, chamfer, patterns, angled planes) in M1; they stay in M3.
4. The model codec is not extended in M1 (decision 0005); it keeps rejecting what it cannot encode.

## Consequences
- `track_a/ops.py` validation, the three code generators and the mesh kernel must accept
  concave polygons with up to 16 points.
- One-body programs get shorter (an L-bracket is one extrude), which is also what a person
  would draw.
