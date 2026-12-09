# 0027. Editing the result: a parameter table, live preview, export of the edited part

Status: accepted
Date: 2026-12-09

## Context
"Editable CAD" is the product claim. Today the viewer lets the user change any number of any
operation and re-runs the voxel executor (blocky preview, no export of the edited part). The
numbers are raw (`cx`, `z0`), a bolt circle of six holes is six unrelated radii, and the edited
program cannot be saved. The competing tool (decision 0030) already has `params` and `edit`
commands for its scripts.

## Options
1. Leave editing to CadQuery or OpenSCAD: the user edits `model.py`.
2. Edit raw operation parameters in the viewer (what exists), add export.
3. A parameter table: named parameters, shared ones once, a small set of derived relations,
   edited in the viewer with an exact live preview and exported in every format; the same table
   is the head of `model.py` and `model.scad` and is reachable from the command line.

## Decision
Option 3.

### Parameter table (`cadflash.track_a.params`, written as `params.json`)
```json
{"version": 1,
 "params": [
   {"name": "plate_thickness", "value": 6.0, "unit": "mm", "kind": "depth",
    "min": 0.4, "max": 60.0, "shared": false, "label": "plate: thickness"},
   {"name": "mount_hole_d", "value": 6.0, "unit": "mm", "kind": "diameter",
    "min": 0.4, "max": 40.0, "shared": true, "label": "4 mounting holes: diameter"},
   {"name": "bolt_circle_d", "value": 50.0, "unit": "mm", "kind": "diameter",
    "min": 10.0, "max": 76.0, "shared": true, "label": "bolt circle: diameter"}
 ],
 "refs": [
   {"step": 0, "path": ["z1"], "const": 0.0, "terms": [["plate_thickness", 1.0]]},
   {"step": 3, "path": ["r"], "const": 0.0, "terms": [["mount_hole_d", 0.5]]},
   {"step": 3, "path": ["cx"], "const": 0.0, "terms": [["bolt_circle_d", 0.5, "cos", 45.0]]},
   {"step": 3, "path": ["cy"], "const": 0.0, "terms": [["bolt_circle_d", 0.5, "sin", 45.0]]}
 ],
 "groups": [{"kind": "bolt_circle", "members": [3, 4, 5, 6], "params": ["bolt_circle_d"]}]}
```
- A parameter is a named number with a kind (`length`, `depth`, `diameter`, `radius`,
  `position`, `angle`), limits and a label. A reference sets one number of the program:
  `value = const + sum(coef * param [* cos or sin of a fixed angle in degrees])`. This one form
  covers thickness (`z1 = z0 + t`), diameter (`r = d / 2`), a rectangle given by its edges, and
  bolt circles. It is evaluated by a few lines of arithmetic in Python, JavaScript, CadQuery
  scripts and OpenSCAD alike; nothing is ever evaluated as code. A number of the program that
  no reference names stays a literal.
- What a person edits is what a person measures: thickness (not `z1`), diameter (not `r`),
  width and height, position of a feature relative to the part's edges or centre.
- Shared parameters come from the annotations (equal radii, equal depths, bolt circles, rows,
  mirror pairs). Sharing is kept only if applying the table reproduces the program within
  1e-6 mm; a group can be split again in the viewer ("unlink").
- `apply_params(program, table, {"name": value}) -> program` is pure and validated: the result
  must pass `ops.py` validation; limits are enforced; the error names the parameter.
- Names are deterministic (same program, same names) and unique.
- Not in M2: changing the count of a pattern, adding or deleting operations in the viewer,
  free expressions between parameters, constraints solving. These are recorded as M3 candidates.

### Viewer
- A **Parameters** panel replaces the raw number grid as the default (the raw view stays under
  "all numbers"): one row per parameter with a number field and a slider inside its limits;
  shared parameters show how many features they drive; hovering a row highlights the features
  in the 3D view.
- Live preview: an edit calls `POST /api/execute` with `{program, params, values, preview: "mesh"}`;
  the server applies the table, builds the exact kernel mesh and returns it with the volume, the
  cleanliness report (decision 0025) of the edited program and warnings (an operation that no
  longer changes the solid, a body that fell apart, a value outside its limits). Target round trip:
  at most 150 ms for a 12-operation part on the reference laptop, measured and reported. The
  voxel preview remains the fallback when manifold3d is missing.
- A toggle shows the edited part against the original target (ghost), since after an edit the
  target is no longer the goal.
- **Export edited**: `POST /api/export` returns a zip with `program.json`, `params.json`,
  `model.py`, `model.scad`, `model.stl` and, when CadQuery is installed, `model.step`. Reset
  restores the recovered values.
- A shared `replay.html` (no server) shows the parameter table read-only and says how to edit
  (`cadflash ui`). Editing inside the single file would need the kernel in the browser; that is
  an M3 candidate, not promised.

### Command line and scripts
- `cadflash edit OUT --list` and `cadflash edit OUT --set name=value ... -o OUT2` (decision 0032).
- `model.py` and `model.scad` begin with the same named parameters, one line each, and build
  the part from them, so editing the script and editing in the viewer are the same act.

## Consequences
- The server gains two request shapes; inputs are validated as today (size limits, finite
  numbers, no paths from the client).
- A test for every benchmark part: apply the table unchanged and get the identical solid; change
  each parameter by 5% inside its limits and get a valid single solid or a reported warning.
- The hero demo's edit scene (SPEC 1.4, 8.5 to 10.5 s) becomes real: change a hole diameter in
  the panel, the exact part updates.
