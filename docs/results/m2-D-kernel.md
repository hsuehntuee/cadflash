# M2 package D-kernel: exact judge, parametric scripts, verified STEP and OpenSCAD

Date: 2026-12-09. Machine: the reference laptop (i9-13900H, 24 GB, Windows 11, Python 3.12),
CadQuery 2.8.0, manifold3d 3.5.5, OpenSCAD in its standard Windows install location (found by
`find_openscad`, not on `PATH`). **Every timing below was taken while the other M2 packages were
running their own jobs on the same machine** (eight or more Python processes, about 3.4 GB of
24 GB free); they are provisional and the lead re-measures after the merge.

## What was built

| File | What |
|---|---|
| `src/cadflash/track_a/mesh_kernel.py` | `ExactJudge` and `JudgeUnavailable` (contract K2); polygon `corner_r` as the true opening (decision 0021), bounding-box clip removed |
| `src/cadflash/track_a/profiles.py`, `executor.py` | exact opening test for rounded polygons in the voxel executor (cached pieces, fast for 64 points) |
| `src/cadflash/track_a/ops.py` | polygon limit 3..64 points (was 16); validation otherwise unchanged |
| `src/cadflash/track_a/codegen_cq.py`, `codegen_scad.py` | `params=` (contract K5): one line per parameter at the top of the script, every referenced number written as its expression; fixed helpers (below); "experimental" removed from the OpenSCAD header |
| `src/cadflash/track_a/export.py` | `export_program(..., *, step=True, params=None)`, `export_step`, `find_openscad`, `run_cadquery_script`; `step=False` never imports CadQuery; `grid=None` allowed with manifold3d; measurement commands (`python -m cadflash.track_a.export export|judge|step|scad`) |
| `tests/track_a/test_export_m2.py` | M1 golden outputs, parameter tables in both scripts, export contract, polygon limit, cross-implementation opening areas |
| `tests/track_a/test_step_cq.py` (marker `cad`) | every operation/profile kind and the six families, seeds 0-7: execute `model.py`, one valid solid, STEP written and read back, volume vs kernel at 256 segments <= 0.1%; also with parameter tables, after editing a parameter line, and with package E's own table when present |
| `tests/track_a/test_scad_render.py` (marker `scad`, full set `slow`) | render `model.scad` with OpenSCAD, watertight, volume vs kernel <= 0.5% |
| `tests/track_a/test_generator_hashes.py` | seeds 0-31 of the six families (program, target grid, frame) hashed |
| `tests/track_a/test_mesh_kernel.py` | judge equals `volume_iou` within 1e-9, prefix cache, open mesh -> `JudgeUnavailable`, residual box of a missing hole, kernel vs voxel executor in two frames |

## Commands and results

Package test files (STEP and OpenSCAD tests not skipped):

```
.venv/Scripts/python -m pytest -q tests/track_a/test_mesh_kernel.py tests/track_a/test_export_m1.py \
  tests/track_a/test_export_m2.py tests/track_a/test_executor.py tests/track_a/test_profiles.py \
  tests/track_a/test_generator_codegen.py tests/track_a/test_generator_hashes.py
-> 154 passed in 93.7 s
.venv/Scripts/python -m pytest -q tests/track_a/test_step_cq.py tests/track_a/test_scad_render.py
-> 129 passed in 121.8 s (0 skipped; includes the slow full OpenSCAD set, 27.0 s)
```

STEP and OpenSCAD agreement with the kernel (manifold3d at 256 segments per circle), 62
programs: the 48 generated parts (six families, seeds 0-7) and the 14 hand-written programs of
`test_export_m2.OP_CASES` (rect with rot and corner_r, circle, concave polygon with corner_r,
64-point polygon, hole through and blind, fillet, add and cut on XY/XZ/YZ):

```
PYTHONPATH=src .venv/Scripts/python -m cadflash.track_a.export step
PYTHONPATH=src .venv/Scripts/python -m cadflash.track_a.export scad
```

| Output | n | one valid solid / watertight | max relative volume difference | median | worst |
|---|---|---|---|---|---|
| STEP (CadQuery, written and read back) | 62 | 62/62 | 1.00e-4 | 2.0e-6 | `flange-4` |
| OpenSCAD render to STL | 62 | 62/62 | 6.14e-4 | 1.2e-5 | `flange-3` |

Limits asserted in the tests: 1e-3 (STEP), 5e-3 (OpenSCAD).

Exact judge (12-operation program, target of 5,028 triangles, 60 programs that differ in the
last operation, the search's use):

```
PYTHONPATH=src .venv/Scripts/python -m cadflash.track_a.export judge
```

| Measure | Value |
|---|---|
| `ExactJudge(target)` construction | 152 ms |
| first `.iou` (builds every prefix) | 748 ms |
| `.iou` after the first call, median / p90 | **10.9 ms** / 66.2 ms |
| `volume_iou(program_to_manifold(p), target)` from scratch, median | 336 ms |
| max \|judge - volume_iou\| on 10 of these programs | 1.3e-13 |

Export without STEP (`export_program(..., step=False)`, grid `None`, 48 clean generated parts,
3 repeats, after 3 warm-up exports):

```
PYTHONPATH=src .venv/Scripts/python -m cadflash.track_a.export export
```

| Measure | Value |
|---|---|
| median / p90 / max | **13.2 ms** / 36.6 ms / 315 ms (n = 144) |
| `cadquery` in `sys.modules` afterwards | False |

STEP cost, for reference (one process, 12 generated parts, two per family): `import cadquery`
4,009 ms once; `export_step` median 256 ms, max 2,034 ms per part.

Regression benchmark:

```
.venv/Scripts/python bench/bench_mesh.py --seeds 8 --variants clean rotated
-> clean 48/48, rotated 47/48: l_bracket-0-rotated crashed with
   "MemoryError: Unable to allocate 23.6 MiB" (the machine was out of memory, IoU 1.0000 at the crash)
.venv/Scripts/python bench/bench_mesh.py --seeds 8 --variants rotated --families l_bracket
-> rotated l_bracket 8/8 (min IoU 0.9965)
```

So 96/96 parts succeed, but not in one run; the lead's run on an idle machine is the one to quote.
The end-to-end medians of that run (841 ms clean, 2,232 ms rotated) were taken under heavy load
and say nothing about speed.

Golden outputs were checked against commit `1f6367f` itself: its `src/` was extracted with
`git archive 1f6367f src` into `cadflash_out/`, and the generator hashes (seeds 0-31, six
families) and the full-file hashes of `program_to_cadquery` and `program_to_openscad` on seeds
0-7 computed there equal the tables in `test_generator_hashes.py` and `test_export_m2.py`.

## What had to be fixed in the generators

Running the M1 `model.py` of the 48 generated parts with CadQuery 2.8 (a throw-away script
with `PYTHONPATH` set to the extracted M1 `src/`): 37 built a solid within 0.1% of the kernel, **11 raised** (all 8
`plate_slot_rounded`, 3 `block_pocket_boss`) with `ValueError: Selection is needed to match
vertices to faces`. Fixes:

1. CadQuery `rect`: `reset()` before selecting the sketch vertices to fillet (the 11 failures);
   a fully rounded rectangle is written as a slot or circle.
2. CadQuery `polygon` with `corner_r`: `offset2D` failed on concave polygons and does not give
   the opening; replaced by `opened_polygon` (erode with edge capsules, dilate with capsules and
   corner arcs, intersect with the polygon).
3. OpenSCAD `polygon_2d`: `offset(r) offset(delta = -r)` (mitred erosion) became
   `offset(r) offset(r = -r)`, the true opening.
4. Executor and kernel: `corner_r` on a polygon is the true opening (decision 0021) instead of
   offset-edge intersection plus a bounding-box clip; a radius whose erosion is empty keeps the
   polygon sharp everywhere.

The six generator families' programs and targets did not change (hash test, seeds 0-31).

## Done criteria

| Criterion | Status |
|---|---|
| package tests pass, STEP and OpenSCAD tests not skipped | pass (154 + 129) |
| STEP: one valid solid, read back, <= 0.001 on families seeds 0-7 and per-kind programs | pass (max 1.0e-4) |
| OpenSCAD <= 0.005 on >= 12 programs covering every kind | pass (default set 26 renders, full generator set 48; max 6.1e-4 over 62) |
| `ExactJudge`, `JudgeUnavailable` import; equals `volume_iou` within 1e-9; open mesh; missing-hole box | pass |
| `step=False` leaves CadQuery unimported (subprocess test); `export_step` writes `model.step` | pass |
| params=None byte-identical to `1f6367f` | **see below** |
| with params: one line per parameter; editing a parameter line in `model.py` matches the edited program within 0.1% | pass |
| 64 points validate, 65 do not; voxel / kernel / CadQuery / OpenSCAD opening areas within 1% / exact / 0.1% / 0.5% | pass |
| generator hashes seeds 0-31 unchanged | pass |
| export without STEP <= 25 ms median; judge `.iou` <= 15 ms median | pass, provisional (13.2 ms, 10.9 ms, under load) |
| `bench_mesh.py --seeds 8 --variants clean rotated` 96/96 | 95/96 in one run (one out-of-memory crash), the crashed family 8/8 on re-run; re-measure on an idle machine |

**A criterion that cannot hold as worded.** "With params=None the output is byte-identical to
commit `1f6367f`" conflicts with "fix the generators where the STEP test fails": the M1 helper
functions raise in CadQuery 2.8 on 11 of 48 parts, and the M1 OpenSCAD polygon helper computes
a different set than decision 0021. The test therefore asserts: every generated file without a
table is byte-identical to the M1 file outside the header and the helper block (golden hashes
of `1f6367f`, all 48 samples, both languages); the CadQuery header is unchanged; inside the
helper blocks exactly the documented helpers changed (`rect`, `polygon`; added `_v`, `_disk`,
`_capsule`, `_near_arc`, `opened_polygon`; OpenSCAD `polygon_2d`), and the OpenSCAD header lost
"experimental". The full-file M1 hashes are kept in the test and are asserted automatically for
any language whose helpers and header match M1 again. The lead decides whether this wording is
accepted.

## What did not work or is left

- The full test suite was run on the shared tree; failures in files of other packages are listed
  in the final report of this package, not fixed here.
- Judge p90 (66 ms) is far above its median (10.9 ms). The cause was not measured (machine load
  or holes that touch more of the 27 target cells are the candidates [E]); not tuned further.
- `rounding_applies` keeps a polygon sharp when its erosion is empty; validation does not yet
  reject such a `corner_r`, it is written as `0` with a comment in both scripts.
