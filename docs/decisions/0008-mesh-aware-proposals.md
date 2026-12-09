# 0008. Propose from the mesh, verify on voxels

Status: accepted
Date: 2026-12-09

## Context
The M0 search sees only a 64^3 grid. On a mesh whose faces do not fall on voxel boundaries the
cross-sections wobble by a voxel, slabs split, and dimensions come out as 5.9 instead of 6.0.
But a mesh from CAD carries the answer almost exactly: large planar faces give the sketch-plane
offsets, and bands of triangles with normals perpendicular to an axis and at a constant distance
from a line give cylinders (holes and bosses) with exact centre and radius.

## Options
1. Raise the resolution (128^3): 8 times the voxels, still not exact.
2. Train a network to do it: see decision 0005.
3. Extract "hints" from the mesh once (planes per axis, axis-aligned cylinders) and let the
   search use them: snap `z0`/`z1` to hint planes, propose holes and bosses directly from
   cylinders, and keep the voxel IoU as the judge of every proposal.

## Decision
Option 3. New module `track_a/mesh_hints.py` with `extract_hints(mesh) -> dict`:

```python
{"planes": {0: [offsets in mm, ascending], 1: [...], 2: [...]},      # axis index -> offsets
 "plane_area": {0: [...], 1: [...], 2: [...]},                       # same order, mm^2
 "cylinders": [{"axis": 0|1|2, "cu": float, "cv": float, "r": float, # (cu, cv) in plane coords of
                "n0": float, "n1": float, "concave": bool,           # that axis' plane; n0..n1 extent
                "area_frac": float}]}                                # covered fraction of the full band
```

`concave` means the surface normals point toward the axis (a hole). Plane coordinates follow
`PLANE_AXES` in `track_a/ops.py`. The env exposes the dict as `obs.extra_info["mesh_hints"]`
(None when the target is not a mesh). The search works without hints exactly as before.

## Consequences
- Dimensions of recovered features can be exact to the mesh, not to half a voxel.
- The voxel verifier still guards against wrong hints (noisy meshes, fillets read as cylinders).
- Angled planes and non-axis cylinders are ignored in M1.
