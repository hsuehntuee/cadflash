# 0006. M1 is re-scoped: real meshes, exactness, and the demo

Status: accepted
Date: 2026-12-09

## Context
The SPEC's M1 mixed eleven items (live WebSocket UI, GIF, pose alignment, STEP, Track B
perspective, nestcut round trip, baselines, CI, README). Several need downloads (CadQuery,
mesh2cad, potracer, real STLs, nestcut) that are not allowed without the owner. Meanwhile a
30-second experiment showed the real weakness: on an exact mesh the M0 loop is ten times slower
and much less accurate than on its own voxel targets, and it cannot handle a rotated part.

## Options
1. Keep the SPEC's M1 and stub out everything that needs a download.
2. Jump to model training.
3. Re-scope M1 to what makes the product true on real input and can be done offline: mesh-aware
   search, pose alignment, an exact mesh kernel (manifold3d is already installed), an honest mesh
   benchmark, a viewer with no network dependency, the hero GIF, and Track B speed/robustness.

## Decision
Option 3. M1 is "works on meshes it did not generate, exactly and fast, and looks the part".
Details and work packages are in `docs/plan-m1.md`. Moved out of M1: STEP verification
(needs CadQuery), external baselines (mesh2cad, potracer), real downloaded STLs and photos,
nestcut round trip, CI on GitHub. They are queued as "M1.5, after owner approvals".

## Consequences
- SPEC section 10 is rewritten.
- M1 has five packages with disjoint files; nobody edits `core/`, `model/` or
  `track_a/generator.py`.
