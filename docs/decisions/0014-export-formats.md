# 0014. Export formats

Status: accepted (STEP verification proposed, awaiting owner approval to install CadQuery)
Date: 2026-12-09

## Context
"Editable CAD" has to mean files people can open. Today: `program.json`, a CadQuery script
that has never been executed here, and a blocky STL.

## Decision
| Output | How | Status after M1 |
|---|---|---|
| `program.json` | DSL | tested |
| `model.py` (CadQuery script, parameters named at the top) | text codegen | generated; executed only where CadQuery is installed |
| `model.stl` | manifold3d kernel when available, voxel mesh otherwise | exact and tested |
| `model.scad` (OpenSCAD) | text codegen | generated and structurally tested; labelled experimental until someone runs it in OpenSCAD |
| `model.step` | CadQuery | unchanged; untested until the owner approves the CadQuery install |
| `frame.json` | alignment rotation | tested |

OpenSCAD is added because it is the editable format of a large part of the maker audience and
costs one small text generator. FreeCAD macros, build123d and 3MF are not added in M1.

## Consequences
- README must say which outputs were executed in tests and which were only generated.
- Polygon profiles may now have up to 16 points and be concave (decision 0017); all three code
  generators must handle that.
