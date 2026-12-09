# 0009. Pose alignment and the output frame

Status: accepted
Date: 2026-12-09

## Context
The M0 loop assumes an axis-aligned mesh. Measured today: the same bracket rotated by 27 degrees
about a skew axis drops from IoU 0.968 to 0.842 and takes 15 s. Downloaded STLs are usually
aligned, scans and re-exports often are not.

## Options
1. PCA of vertices: cheap, wrong for L-shapes and plates with off-centre features.
2. Area-weighted face-normal clustering: the three dominant mutually perpendicular normal
   directions define the frame. Robust for prismatic parts, which is our scope.
3. Minimum-volume oriented bounding box: good fallback for parts with few flat faces.

## Decision
Option 2 with option 3 as fallback, in new module `track_a/align.py`:
`align_mesh(mesh) -> (R, info)` with the convention `p_aligned = R @ p_input`, `R` a proper
rotation (det +1), chosen among the 24 axis-relabelings to be the one closest to identity so an
already-aligned mesh is left untouched (`R = I` when the dominant normals are within 0.5 degrees
of the axes). No translation.

Output frame: the program, the script, `model.stl` and all trace payloads are in the **aligned**
frame. `frame.json` in the output directory records `{"rotation": 3x3, "aligned": bool,
"convention": "p_aligned = rotation @ p_input"}`, and `run.start.data.input.align` carries the
same. A straightened part is what a person wants to edit; the rotation is there for anyone who
needs to map back.

## Consequences
- `mesh2cad` gets `--no-align`.
- The benchmark applies `frame.json` before comparing with the input mesh.
- Parts with no dominant flat faces (organic shapes) get the bounding-box fallback and a warning.
