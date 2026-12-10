# M3 package D-kernel: manifold3d compatibility, checked booleans, cheaper judge, exports on real results

Date: 2026-12-10. Machine: the reference laptop (Windows 11, Python 3.12), manifold3d 3.5.5,
CadQuery 2.8.0, OpenSCAD found by `find_openscad` (not on `PATH`). **Every timing below was
taken while the other five M3 packages ran their own jobs on the same machine** (CPU load 85 to
95%, 14 Python processes, 4.5 GB free, read with `psutil` before and after the judge runs).
Timings are provisional; counts (booleans, vertices) do not depend on the load.

## What was built

| File | What |
|---|---|
| `src/cadflash/track_a/mesh_kernel.py` | compatibility check, checked booleans (K19), operand validation, new `ExactJudge` internals with a vertex-bounded cache and `stats` |
| `src/cadflash/track_a/export.py` | STL writer made safe for every reader: zero-volume slivers dropped, short edges welded jointly, cap triangles flipped, touching parts separated within the reader's merge distance |
| `tests/track_a/test_kernel_m3.py` | compatibility with a stand-in module, K19, judge equality and cache bounds, STL writer helpers, two- and three-body programs through STL / STEP / OpenSCAD, the 23 dev files through all three exports (markers `real`, `slow`, `cad`, `scad`) |

No operation kind was added and the program format is unchanged (decisions 0037, 0038):
`ops.py`, `executor.py`, `profiles.py`, `generator.py`, `codegen_cq.py` and `codegen_scad.py`
are not modified, so `model.py` and `model.scad` are byte-identical to M2 for every program, and
`tests/track_a/test_generator_hashes.py` is unchanged.

### 1. manifold3d compatibility (decision 0036)

- The even-odd fill rule is looked up in one helper, `_even_odd_rule(m)`: `m.FillRule.EvenOdd`
  (3.x), else `m.CrossSection.FillRule.EvenOdd`, else `None`. `FillRule` occurs nowhere else in
  the module (a test reads the source and checks this).
- On first use the kernel checks the installed module for everything it calls (module
  attributes, `Manifold` and `CrossSection` methods, `Error.NoError`, `JoinType.Round`, the fill
  rule) and its major version. When something is missing, or the major version is not 3, every
  entry point raises the same `ManifoldUnsupported` (a subclass of `ImportError`) with one
  message, e.g. `manifold3d 4.0.0 is not supported by the cadflash exact kernel (it lacks the
  even-odd fill rule); install a supported version: pip install "manifold3d>=3,<4"`.
  `kernel_error()` returns the message without raising; `ExactJudge(...).ok` is `False` with
  that message as `.reason`.
- No port to manifold3d 4 was guessed: it is not installed here and may not be downloaded.
- Tests monkeypatch `mesh_kernel._m3d` with a stand-in built from the real module minus
  `FillRule` (version 4.0.0), minus `JoinType`, with version 4.1.2, and with version 3.9.0
  (accepted).

### 2. Checked booleans (contract K19)

- `solid_ok(solid) -> bool`: a manifold3d `Manifold`, status `NoError`, not empty, finite
  bounding box. Never raises (None, strings, trimesh meshes, invalid and empty solids give False).
- `checked_volume(fn, *, operands=()) -> float | None`: runs the thunk and returns the volume of
  the solid it returns (0 for an empty one) or the number it returns; `None` for a solid with an
  error status, a non-finite number, any exception, or an invalid operand (then the thunk is
  never run).
- Every boolean entry point validates its operands before the native call:
  `mesh_to_manifold` (finite coordinates, an `(n, 3)` index array in range, a passed-in
  Manifold must be valid), `_cross_section` (at least three finite 2D points, finite
  `corner_r`), `_prism` (finite extrusion limits; the built prism must be valid),
  `volume_iou` (both solids valid), `ExactJudge` (the target must pass `solid_ok`).

What this can and cannot prevent: malformed input (NaN or infinite coordinates, indices out of
range, a mesh manifold3d reports as invalid, an empty or invalid solid) is now refused in Python
with `None`, `False` or a `ValueError` before it reaches native code. A fault inside manifold3d
on valid input (the access violation seen in M2 at `(s ^ target).volume()` under memory
pressure) ends the process before Python sees it; no check made beforehand can catch it. What
the kernel does against that case is to use less memory (section 3) and to run fewer booleans.

### 3. ExactJudge

The M2 judge kept each program prefix as up to 27 cell pieces and paid two or three booleans
per touched cell. The M3 judge keeps one solid `C`, its volume `V` and its volume inside the
target `I` per prefix and updates them from the change alone: an add of prism `A` adds
`D = A - C` (`V += vol(D)`, `I += vol(D & T)`), a cut removes `R = A & C`. `D & T` is taken with
the target cells whose boxes meet `D` (or with the whole target when that is cheaper), and a cut
that removes nothing keeps the solid. `solid()` reads the same cache (the second cache of full
solids is gone). The prefix cache is bounded by entries (`cache_size`, 512) and by the vertices
of the distinct solids it holds (`cache_vertices`, default 100,000, about 45 MB [E] at about
445 bytes per vertex [E]); least recently used prefixes go first. `stats` gives `calls`,
`volume_hits`, `prefix_hits`, `ops_applied`, `cell_booleans` (= `solid_booleans` +
`target_booleans`), `cache_vertices`, `peak_cache_vertices`, `evictions`. Public methods and
their results are unchanged.

Before / after on the same fixed programs, M2 judge = `git show 9a3988d:src/cadflash/track_a/mesh_kernel.py`
with counters added (scratch copy under `cadflash_out/`, not in the repository):

```
python cadflash_out/m3-D/judge_bench.py {m2,m3} {gen,real,stress} out.json   # m2 and m3 run side by side
```

Workloads: `gen` = the 48 generated programs of seeds 0-7 (six families) against their own
solid at 64 segments, every prefix plus four variants of each last operation (994 judged
programs); `real` = the 23 dev programs of one default conversion against their aligned target,
same pattern (1157); `stress` = three long dev programs, 40 rounds that each change one early
operation and judge every prefix after it (2363).

| Workload | booleans M2 | booleans M3 | peak cache vertices M2 | M3 | peak RSS M2 | M3 | judge time M2 | M3 (under load) |
|---|---|---|---|---|---|---|---|---|
| gen (994) | 20,095 | **2,833** | 38,136 | 34,560 | 136.7 MB | 135.0 MB | 39.1 s | 19.3 s |
| real (1157) | 17,977 | **3,999** | 45,660 | 36,328 | 135.5 MB | 131.9 MB | 34.3 s | 12.3 s |
| stress (2363) | 33,281 | **8,141** | 186,129 | **99,999** (cap) | 205.5 MB | **162.4 MB** | 84.1 s | 16.2 s |

"Booleans" counts every native boolean run to judge (M2: cell booleans and target-cell
intersections; M3: `cell_booleans`). Answers: largest difference between M2 and M3 IoU over all
4,514 judged programs 1.5e-9 (`real`), 1.5e-11 (`gen`); `residual_boxes` fractions identical.
The vertex cap evicted 986 prefixes on `stress` and none on the other two. The test
`test_exact_judge_equals_volume_iou_on_48_generated_programs` asserts `|judge.iou - volume_iou|
<= 1e-9` for every prefix of the 48 programs and at most 4 booleans per applied operation.

### 4. Exports on real results

`tests/track_a/test_kernel_m3.py` converts each of the 23 dev files with `run_mesh2cad(...,
step=False)` (default settings, two worker processes) into a temporary folder, then checks
(a) STEP from the program's CadQuery script (with its parameter table): valid solids, volume
within 0.1% of the kernel at 256 segments; (b) OpenSCAD render of `model.scad`: closed and
consistently oriented, volume within 0.5%; (c) `model.stl` read back: watertight, IoU with the
program's solid at least 0.998, signed volume within 1e-4. Also one generated two-body program
(`make_mesh_sample(0, "l_bracket", "multi")`) and one three-body program (three disjoint copies of
an L-bracket) through STL, STEP (one solid per body) and OpenSCAD (one piece per body).

Per-file results of one conversion run (the programs of the test run, re-checked with
`python cadflash_out/m3-D/check_exports.py <runs> exports_after.json`, a scratch script that
calls the test's own helpers):

| File | ops | STEP solids | STEP rel. error | OpenSCAD closed | OpenSCAD rel. error | STL read-back IoU | STL volume rel. error |
|---|---|---|---|---|---|---|---|
| `thingi_107066` | 14 | 1 | 4.3e-06 | yes | 2.7e-05 | 1.000000 | 2.1e-08 |
| `thingi_107068` | 4 | 1 | 6.4e-11 | yes | 2.8e-07 | 1.000000 | 6.6e-08 |
| `thingi_129107` | 4 | 2 | 1.6e-11 | yes | 3.5e-07 | 1.000000 | 6.0e-08 |
| `thingi_145331` | 3 | 1 | 1.1e-11 | yes | 1.1e-11 | 1.000000 | 2.0e-07 |
| `thingi_153951` | 15 | 1 | 3.6e-07 | yes | 1.6e-06 | 0.999995 | 4.1e-06 |
| `thingi_190249` | 3 | 1 | 8.3e-07 | yes | 6.9e-06 | 0.999994 | 5.8e-06 |
| `thingi_265592` | 4 | 1 | 6.5e-08 | yes | 1.6e-07 | 1.000000 | 6.6e-08 |
| `thingi_37272` | 16 | 1 | 3.2e-06 | yes | 2.0e-05 | 0.999148 | 1.1e-07 |
| `thingi_40631` | 24 | 1 | 9.5e-08 | yes | 7.6e-10 | 0.999988 | 1.2e-05 |
| `thingi_42839` | 6 | 1 | 7.2e-12 | yes | 1.1e-08 | 1.000000 | 6.5e-10 |
| `thingi_43780` | 7 | 1 | 3.5e-10 | yes | 1.4e-07 | 0.999988 | 1.2e-05 |
| `thingi_46529` | 20 | 1 | 2.1e-04 | yes | 1.3e-03 | 1.000000 | 9.6e-10 |
| `thingi_497408` | 13 | 1 | 6.7e-05 | yes | 4.1e-04 | 0.999999 | 6.0e-08 |
| `thingi_57854` | 3 | 1 | 3.9e-07 | yes | 2.4e-06 | 1.000000 | 2.0e-09 |
| `thingi_59492` | 4 | 1 | 7.8e-11 | yes | 7.8e-11 | 1.000000 | 7.1e-09 |
| `thingi_65002` | 10 | 1 | 2.3e-06 | yes | 1.4e-05 | 0.999991 | 1.9e-06 |
| `thingi_65004` | 14 | 1 | 1.9e-06 | yes | 3.1e-05 | 1.000000 | 1.8e-07 |
| `thingi_69264` | 5 | 1 | 1.1e-07 | yes | 4.4e-05 | 0.999999 | 3.0e-07 |
| `thingi_70921` | 20 | 1 | 6.0e-07 | yes | 4.0e-06 | 0.999690 | 7.8e-07 |
| `thingi_709758` | 18 | 1 | 7.5e-05 | yes | 4.6e-04 | 0.999999 | 7.7e-09 |
| `thingi_77335` | 5 | 1 | 5.4e-06 | yes | 3.3e-05 | 1.000000 | 1.6e-09 |
| `thingi_85826` | 4 | 1 | 9.8e-05 | yes | 6.0e-04 | 1.000000 | 3.1e-09 |
| `thingi_91223` | 1 | 1 | 1.8e-10 | yes | 4.9e-08 | 1.000000 | 6.5e-08 |

Largest errors: STEP 2.1e-4 (`thingi_46529`, limit 1e-3); OpenSCAD 1.3e-3 (`thingi_46529`, limit 5e-3); STL read-back IoU 0.999148 (`thingi_37272`, limit 0.998); STL volume 1.2e-5 (`thingi_43780`, limit 1e-4). All STEP solids valid; no STEP or OpenSCAD error. `thingi_129107` is a two-body result (two STEP solids).

Fixes the real programs needed, all in `export.py` (the STL; STEP and OpenSCAD passed on every
file without a change):

1. `thingi_107066`, `thingi_107068`, `thingi_65004`, `thingi_497408` (earlier runs): the STL
   read back by trimesh was not watertight. manifold3d leaves edges of about 1e-9 mm; a reader
   that merges vertices within its tolerance collapses them but keeps the zero-area triangles.
   `weld_short_edges` collapses every group of vertices joined by edges shorter than the reader
   merge distance (`max(1e-6, 1e-7 * max|coordinate|)`), jointly, and leaves out only the groups
   at edges where the joint collapse would break the closed oriented structure.
2. `thingi_107066` (a later program): a closed piece 2e-9 mm thick (two triangle fans) next to
   the solid. Such pieces hold no volume and no reader can keep them closed; they are dropped.
3. Cap triangles (a vertex within the merge distance of the opposite edge) become zero-area
   triangles in float32; they are removed by flipping that edge.
4. `separate_touching` now separates copies of a vertex that lie within the merge distance, not
   only at the same float32 position.

`model.stl` changes by these fixes only where the kernel output had such slivers; the surface
moves by less than the merge distance.

**A limit found on `thingi_65004`.** One program had faces 2e-9 mm apart (a top face whose
vertices sit at z = 24.7239 and at 2.2e-9 below it). manifold3d resolves that solid differently
as soon as its tolerance is that of float32: `solid.set_tolerance(1e-6)` of the program's own
solid has 0.5% more volume (65.6 mm^3, the volume of one hole), and so has any float32 copy of
it read back by manifold3d, while the file's own signed volume (computed without manifold3d)
is within 1.9e-6 of the exact solid. The STL cannot do better: STL is float32 by format. The
same happens, smaller, on `thingi_37272`: the exact solid and `solid.set_tolerance(1e-7)` have
IoU 0.99915 (one run's program), the read-back of the STL 0.99915 against the exact solid and
0.99980 against the solid at float32 tolerance; another run's program of that file read back at
0.99779 against the exact solid. The read-back test therefore accepts a file that matches either
the exact solid or the solid at the file's resolution (`set_tolerance(max(1e-6, 1.2e-7 *
max|coordinate|))`) within 0.002 IoU; the signed-volume check, which does not go through
manifold3d, is always against the exact solid (largest error 1.2e-5). Such programs have
near-coincident faces in the sense of package E's clean-up; see the request below.

OpenSCAD: 9 of the 23 renders are not `is_watertight` for trimesh, because OpenSCAD writes an
edge where two parts of the solid touch with four faces after merging vertices. Every render is
closed and consistently oriented (each directed edge balanced by its reverse), which the test
asserts.

### 5. Golden values

`test_generator_hashes.py`, `test_export_m1.py`, `test_export_m2.py` (M1 and M2 golden outputs,
both script languages) pass unchanged; `git diff tests/track_a/test_generator_hashes.py` is empty.

## Commands and results

```
.venv/Scripts/python -m pytest -q tests/track_a/test_executor.py tests/track_a/test_export_m1.py \
  tests/track_a/test_export_m2.py tests/track_a/test_generator_codegen.py tests/track_a/test_generator_hashes.py \
  tests/track_a/test_mesh_kernel.py tests/track_a/test_profiles.py tests/track_a/test_scad_render.py \
  tests/track_a/test_step_cq.py tests/track_a/test_kernel_m3.py -m "slow or not slow"
```

```
-> 373 passed in 332.8 s, 0 skipped (real, cad and scad tests ran; under load)
.venv/Scripts/python -m pytest -q          # whole default tier, the shared tree at that moment
-> 1189 passed, 126 deselected in 446.0 s (under load)
.venv/Scripts/python tools/lint_local.py src/cadflash/track_a/mesh_kernel.py src/cadflash/track_a/export.py tests/track_a/test_kernel_m3.py
-> 0 findings; the three files also parse with a Python 3.10 interpreter (ast.parse)
```

Earlier runs of the first command failed on one STL read-back each (`thingi_107066`,
`thingi_65004`, `thingi_37272`, different programs per run); each led to a fix in section 4.

Cost of the safer STL writer: `weld_short_edges` + `separate_touching` take 2 to 5 ms per
generated part (48 parts, seeds 0-7; M2's `separate_touching` alone 0.7 ms), measured with a
scratch script under load. `PYTHONPATH=src python -m cadflash.track_a.export export` (export
without STEP, 48 parts x 3) gave median 43.7 ms, p90 201 ms, max 2,857 ms on the loaded machine
(M2, also under load: 13.2 ms); this needs the lead's idle re-measure before any conclusion.

## Requests to other packages

- **E-cleanup** (and B): programs whose faces lie within about 1e-6 mm of each other (seen on
  `thingi_65004`: a top face split between z = 24.7239 and 2.2e-9 below) give a solid that
  manifold3d resolves 0.5% differently at float32 tolerance. Snapping near-coincident
  coordinates in the program (the near-coincident-face unification of the plan) removes the
  cause. `mesh_kernel.solid_ok` and `checked_volume` are ready for the guarded import of K19.
- **A-measure**: a read-back check of `model.stl` in `bench_real.py` should compare with
  manifold3d's read of the exact solid at float32 tolerance when the two differ (as
  `test_kernel_m3._stl_check` does), or it will report the `thingi_65004` case as an STL error.

## What was not done

- No port to manifold3d 4 (not installed, not downloadable); the kernel refuses it with one message.
- A native fault on valid input cannot be caught from Python (section 2).
- Judge timings were taken under load (85 to 95% CPU); only the boolean and vertex counts are
  firm. The lead's idle re-measure is the one to quote.
- The dev conversions change from run to run while packages B, C and E change the search, so
  the table above is of one run; the test re-runs the conversion each time.
