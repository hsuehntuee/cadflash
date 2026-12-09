# M1 package A-search: mesh hints, concave profiles, speed, lookahead

Date: 2026-12-09. Machine: Intel Core i9-13900H laptop (RTX 4050 unused), Windows 11, Python
3.12.3, numpy 2.2.6, scipy 1.15.2, trimesh 4.10.1, manifold3d installed. Base commit `b4e3c87`
(M0) plus the uncommitted M1 work of all five packages in the same tree (the mesh-fixture runs use
package B's in-progress front end: repair, alignment, voxeliser). Every number below comes from a
command quoted next to it; nothing is estimated unless marked [E].

## 1. Result in one table

| Metric | M0 (plan, seeds 0-3) | M0 today (seeds 0-7, same session) | **M1 (seeds 0-7)** | Hard target |
|---|---|---|---|---|
| synthetic mean / min IoU | 0.9988 / 0.9944 | 0.9986 / 0.9944 | **0.9988 / 0.9944** | >= 0.998 / >= 0.990 |
| observe per step, median | 16.6 ms | 17.8 ms | **5.1 ms**; 6.4 ms right after the test suite | <= 8 ms |
| decide per step, median (p90) | 9.8 (58.5) ms | 9.3 (42.9) ms | **5.8 (17.4) ms** | |
| loop total per part, median (max) | 164.2 (520.2) ms | 167.0 (499.2) ms | **86.1 (249.0) ms**; 99.4 ms right after the test suite | <= 100 ms |
| bracket mesh (hints): voxel IoU, steps | 0.968, 11 | 0.9679, 11 | **1.0000, 7** (ideal 7) | >= 0.99, <= 8 |
| bracket plate thickness / hole radius error (before snapping) | not measured | not measured | **0.000 / 0.000 mm** (M1 without hints: 0.67 / 0.10 mm) | <= 0.05 mm |
| mesh fixtures within ideal + 1 steps and IoU >= 0.99 | | 3 of 8 (M0 code) | **8 of 8** (with and without hints) | 5 of 6 |

M0 today = `cadflash_out/a_search/m0src` (a `git archive b4e3c87` copy) run with its own
`bench/bench_a.py --seeds 8` right before the M1 run. Timing caveat (section 6): this laptop loses
about half its single-thread speed after a few seconds of load and other agents shared it; one M1
run of the same command straight after the 3-minute test suite gave 120.4 ms loop total and
7.1 ms observe (M0 was not re-run in that state; the generator, which did not change, took 11.1 ms
instead of 8.4 ms, i.e. the machine was ~30% slower); the very last run, also straight after the
final test suite and pasted in section 7, gave 99.4 ms and 6.4 ms with the generator at 10.3 ms.

## 2. What was built

| File | What |
|---|---|
| `src/cadflash/track_a/mesh_hints.py` (new) | `extract_hints(mesh)`: axis planes (1 degree, grouped at 1e-3 of the diagonal, area-weighted, tiny groups dropped) and axis cylinders (faces perpendicular to an axis within 2 degrees, not themselves planar, connected across edges turning < 40 degrees, Kasa circle fit with RMS < 1% r, radial normals, span >= 5 degrees; split bands of one cylinder merged). Output exactly the decision-0008 dict. numpy/scipy only. |
| `src/cadflash/track_a/fitting.py` (new) | All 2D fitting moved out of the policy: circle, rect, PCA rect, convex hull (own monotone chain: scipy's Qhull opens a temp file per call on Windows, ~1 ms), and the new **contour fit**: outer boundary traced in index space (vectorised edge linking), Douglas-Peucker on edge midpoints, per-edge total-least-squares lines, lines within 3 degrees of an axis made axis-parallel, near-parallel neighbours (< 4 degrees) merged and refitted, vertices re-intersected; <= 16 points, CCW, simple. `FitCache` memoises fits by component bytes. |
| `src/cadflash/track_a/search_policy.py` | Rewritten around the M0 algorithm (see its docstring): exact `GainEvaluator` without 3D temporaries (direct box sums, prefix sums focused on the action being refined, window replay for fillets), cached scans, lazily bounded fitting, slab extension, mesh hints (snapped twins, cylinder proposals, locked refinement, landing on hints), value ranking, lookahead beam. All M0 keywords kept; new: `beam`, `depth`, `hints` (None = read `obs.extra_info["mesh_hints"]`, False = off). `k` default 12 -> 8 (no quality change on tuning seeds, 7-8% faster). |
| `src/cadflash/track_a/ops.py` | Polygons 3..16 points, CCW, **simple** (new exact check `polygon_is_simple`), concave allowed. |
| `src/cadflash/track_a/profiles.py` | Concave polygons: crossing-number test (exact for any simple polygon), new grid fast path (identical results, tested), `corner_r` = opening by a disk: convex corners rounded, reflex corners sharp; degenerate or self-intersecting inner polygon keeps the profile sharp. Documented in the module docstring. |
| `src/cadflash/track_a/executor.py` | **Sample points** = centre + `SAMPLE_OFFSET` (1.2e-4, 2.7e-4, 1.4e-4 voxel), the same offsets as package B's voxeliser (`voxelize._NUDGE3`, tested equal). `execute_window` for corner-local fillet scoring. |
| `bench/bench_a.py` | `--json`, `--seeds`, `--seed0`, `--mesh-fixtures`, `--no-hints`, `--no-align`, `--beam`, `--depth`; old printed lines kept. |
| `tests/track_a/meshparts.py` (new) | 8 manifold3d fixtures with ideal op counts: bracket 7, L-bracket (6-pt concave body) 4, U-channel (8-pt) 3, flange (disc, hub, bore, 4-bolt circle) 7, stepped block 4, plate with pocket and boss 3, filleted plate 4, counterbore block 3. |
| `tests/track_a/test_search_m1.py`, `test_mesh_hints.py` (new); `test_executor.py`, `test_profiles.py`, `test_end_to_end.py` | 31 new tests in the two new files plus reference-implementation tests for the executor, concave profile tests and the beam test that replaced `test_beam_not_implemented`. |

### The executor change other packages should know about

The first hint runs scored the *exact* bracket program at voxel IoU 0.988: 162 voxels differed from
the voxelised mesh, all at sample points lying exactly on a face (the rib top z = 36 mm is a plane of
voxel centres with pitch 4/3 mm; the holes' circles pass through centres). The executor tested
centres with closed intervals, the voxeliser casts rays through centre + offset. With both using the
same offset points the exact program reproduces the voxelised mesh voxel for voxel (0 of 13,966
differ) and boundary cases are decided half-open in +x, +y, +z. Synthetic targets are built by the
executor itself, so they stay self-consistent; the full suite passes. If package B changes
`_NUDGE3`, `executor.SAMPLE_OFFSET` must change with it (`test_sample_offset_matches_the_voxeliser`).

## 3. Mesh fixtures

`python bench/bench_a.py --mesh-fixtures` (default: hints on, beam 1, the env's own alignment,
which is the identity on these axis-aligned parts). Loop time is the closed loop without export.

| Fixture (ideal ops) | M0 code: IoU / steps | M1 no hints: IoU / steps | **M1 hints: IoU / steps** | M1 hints beam 3 depth 2 | M1 no hints beam 3 |
|---|---|---|---|---|---|
| bracket (7) | 0.9679 / 11 | 0.9993 / 7 | **1.0000 / 7** | 1.0000 / 7 | 0.9993 / 7 |
| l_bracket (4) | 0.9840 / 5 | 1.0000 / 4 | **1.0000 / 4** | 1.0000 / 4 | 1.0000 / 4 |
| u_channel (3) | 0.9992 / 5 | 0.9992 / 3 | **1.0000 / 3** | 1.0000 / 3 | 0.9992 / 3 |
| flange (7) | 0.9518 / 11 | 1.0000 / 7 | **0.9964 / 7** | 0.9964 / 7 | 1.0000 / 7 |
| stepped_block (4) | 1.0000 / 7 | 1.0000 / 5 | **1.0000 / 5** | 1.0000 / 4 | 1.0000 / 4 |
| plate_pocket_boss (3) | 0.9994 / 3 | 0.9994 / 3 | **1.0000 / 3** | 1.0000 / 3 | 0.9994 / 3 |
| filleted_plate (4) | 0.9960 / 4 | 0.9960 / 4 | **1.0000 / 4** | 1.0000 / 4 | 0.9960 / 4 |
| counterbore_block (3) | 0.9997 / 3 | 1.0000 / 3 | **1.0000 / 3** | 1.0000 / 3 | 1.0000 / 3 |
| total steps (ideal 35) | 49 | 36 | **36** | 35 | 35 |
| median loop ms | 438.5 (M0 front end) | 93.6 | **85.9** | 383.9 | 487.1 |

Sources: M0 = `cadflash_out/a_search/m0_fixtures.py` with `PYTHONPATH` on the M0 copy (M0 policy
and M0 front end); the others are `bench_a.py --mesh-fixtures [--no-hints] [--beam 3 --depth 2]`,
JSON in `cadflash_out/bench/a_mesh_fixtures_m1*.json`.

What the hints buy is exact numbers, not voxels. Bracket program before parameter snapping
(`a_mesh_fixtures_m1.json` vs `a_mesh_fixtures_m1_nohints.json`):

| | with hints | without hints |
|---|---|---|
| plate | XY rect 80 x 50, z 0..6 | XY rect 80 x 50.667, z -0.667..6 |
| rib | YZ rect 50 x 30, x 37..43 | YZ rect 50.667 x 29.333, x 37.333..42.667 |
| Z holes | r 3.0 at (10,10) (70,10) (10,40) (70,40) | r 3.10 / 3.01 at y 10.14 / 39.67 |
| X hole | r 8.0 at (y 25, z 22) | r 7.96 |

The L-bracket body is one 6-point concave polygon on YZ, (0,0) (40,0) (40,6) (6,6) (6,45) (0,45),
x 0..60; the U-channel body is one 8-point polygon; the flange disc and hub come out exact
(r 40 over z 0..8, r 20 over z 8..20; voxel IoU 0.9964 because the mesh is a 64-gon and 72 voxel
samples lie between the 64-gon and the true circle; without hints a 16-point polygon that hugs the
64-gon's voxels scores 1.0000); the filleted plate gets `fillet r=6.0` from the quarter-band hint radii;
the counterbore is `cut circle r=6 z 11..16` plus `hole r=3`.

`extract_hints` timing (`cadflash_out/a_search/hints_timing1.py`, fresh process per mesh,
median of 5 after one warm-up): icosphere(5) 20,480 triangles 7.6 ms; bracket subdivided twice
17,152 triangles 12.8 ms; bracket + L-bracket subdivided twice 26,880 triangles 20.3 ms; flange
subdivided twice 28,928 triangles 22.3 ms. Inside a long, thermally throttled process the same
26,880-triangle mesh took 40-60 ms; the test guards min-of-5 < 2 x 30 ms x n/20,000.

## 4. Commands

```
.venv/Scripts/python -m pytest -q
.venv/Scripts/python bench/bench_a.py --seeds 8 --json cadflash_out/bench/a_synth_m1.json
.venv/Scripts/python bench/bench_a.py --mesh-fixtures --json cadflash_out/bench/a_mesh_fixtures_m1.json
.venv/Scripts/python bench/bench_a.py --mesh-fixtures --no-hints --json cadflash_out/bench/a_mesh_fixtures_m1_nohints.json
.venv/Scripts/python bench/bench_a.py --mesh-fixtures --beam 3 --depth 2 --json cadflash_out/bench/a_mesh_fixtures_m1_beam3.json
.venv/Scripts/python bench/bench_a.py --mesh-fixtures --no-hints --beam 3 --depth 2
# M0 baseline (git archive b4e3c87 src bench | tar -x -C cadflash_out/a_search/m0src)
cd cadflash_out/a_search/m0src && PYTHONPATH=src ../../../.venv/Scripts/python bench/bench_a.py --seeds 8
PYTHONPATH=<abs>/cadflash_out/a_search/m0src/src .venv/Scripts/python cadflash_out/a_search/m0_fixtures.py
# profile (24 parts: seeds 100-103 x 6 families, no export)
.venv/Scripts/python cadflash_out/a_search/prof.py cumtime
```

Tuning used seeds 100..107 only (`synth_rows.py 100 8`, `ab.py 100 108 ...`); reported numbers
are seeds 0..7. No code branches on a seed or a family name.

## 5. Profile (cProfile, same 24 tuning parts, no export)

| | M0 | M1 |
|---|---|---|
| whole loop | 6.28 s | 1.74 s |
| `decide` | 5.43 s | 1.20 s |
| scan + detect | 2.85 s (`_fits` 1.21, `scan_slabs` 0.69, `ndimage.label` 0.35, `sum_labels` 0.27) | 0.54 s (`scan_slabs` 0.27, fits 0.15) |
| refine | 1.99 s (deepcopy 0.41, `REGISTRY.validate` 0.29) | 0.38 s |
| gain evaluations | 1.55 s for 5,660 calls (`executor.region` 1.23 s) | 0.42 s for 3,304 calls |
| verify | (inside decide) | 0.24 s |
| `dsl.jsonable` | 0.57 s (policy rounding + trace) | 0.19 s (mostly trace emission in `core`) |

Where the time went and what removed it:
1. Gain evaluation built a 3D broadcast region per candidate. Now: column sums over the action's
   box (`_sums`), prefix sums around the action being refined (int8, a layer loop is ~3x faster
   than `np.cumsum` on axis 0), the 2D mask memoised per profile object (z moves reuse it), and a
   fillet replayed only inside the box of the corners it changes (`execute_window`).
2. Fitting: every slab re-fitted every component every step. Now fits are cached by component
   bytes, components by cross-section bytes, scans by residual content, and components are fitted
   lazily in order of an upper bound of their prior until 1.5 k proposals beat everything left.
3. `binary_fill_holes` per axis -> one labelling pass with the planar structure (identical result,
   tested), skipped entirely when the residual did not change (scan cache).
4. `_raster_iou`: the rect fit is the crop, so its IoU is area / crop area; circles in closed form;
   polygons through the vectorised crossing test (all edges at once, `searchsorted` per row).
5. Refinement: no deepcopy/validate per move, rect edges move one at a time, axis-parallel faces
   only move by whole pitches (a fraction crosses no new sample plane), line search per path,
   polygon axis-parallel edges move as a unit.
6. Keys: `_round_action`/`_key` produce exactly `Action.key()` without the generic `jsonable`
   dispatch (tested equal).

The task suggested re-scanning only slabs that intersect the last action's box. The content-keyed
caches give most of that for less code (a cut leaves `missing` unchanged, a clean add leaves `extra`
unchanged; unchanged cross-sections hit the component and fit caches); a true incremental scan
is listed below as not done.

## 6. What did not work, or is not done

- **Closed boundary tests vs the voxeliser** (section 2): exact hint values scored worse than
  voxel fits until the executor sampled the same offset points.
- **Snapped twins with a 1e-4 tolerance** lost to raw fits by a few voxels (before the offset
  fix, one Z-hole column of the bracket target was solid at a 48-gon vertex). Twins now win
  unless they lose more than min(10% of the gain, eps/2).
- **One-sided slab extension** (coverage only) made an XZ silhouette of block + pocket + boss
  extrude across the whole part (block_pocket_boss seed 103: 10 steps, IoU 0.998). Fixed with a
  5% spill limit; a spill counted over the whole layer then stopped a bore from joining across a
  layer where an unrelated ring sat (synthetic flange seed 0: 9 steps, IoU 0.991); spill is now
  counted next to the cross-section only.
- **Greedy staircase silhouettes**: the stepped-block fixture still takes 5 greedy steps (ideal 4):
  the XZ staircase polygon over the upper tier's width gains more than the bottom slab, then two
  strips fill the rest. Lookahead (beam 3) finds 4. Ranking by gain x net precision and counting
  enclosed-hole voxels as neutral fixed the other cases of this kind on the tuning seeds.
- **Exact circles lose voxels to fitted polygons on tessellated meshes**: on the flange the hub's
  exact r = 20 circle scores 0.0026 IoU below a 16-point contour polygon that hugs the 64-gon's
  voxels, so both the greedy ranking and the lookahead picked the polygon. Hint-based or snapped
  candidates now tie with the leader when within min(10% of its gain, 2 eps), and the lookahead
  keeps such a greedy choice on a near-tie. Cost: the flange ends at voxel IoU 0.9964 instead of
  1.0000, with the right program.
- **IoU-only refinement** accepted layers that are one third wrong early in an episode. A move
  that adds wrong voxels must now add 1.5x as many right ones; on tuning seeds the ratio (0, 1,
  1.5, 2) made no difference (210-211 steps), it is kept as a guard.
- **Moving one polygon vertex coordinate** tilted axis-parallel edges and wasted evaluations;
  replaced by moving such edges as a unit.
- **Rounding to 4 dp after refinement** could merge two polygon vertices; the env rejected the
  action (`exec_failed`). Refined actions are validated after rounding.
- **Full-grid prefix sums per decision** (first version of the evaluator) cost ~2 ms each and more
  than they saved; replaced by box sums plus focused prefix sums.
- Knobs that changed nothing measurable on tuning seeds: contour gate (min area 12/30, convex
  score 0.97/0.93/0.90), polygon refinement passes (1/2/3), `max_slabs` 24/16/12/10 (3-5% time).
- **Lookahead is not free**: beam 3 depth 2 costs ~3.7x the loop time on synthetic parts with the
  same total steps there (199 vs 199, seeds 0-7, `ab.py 0 8 '{}' '{"beam": 3, "depth": 2}'`), and
  ~6x on the fixtures where it saves one step (stepped block). Default stays greedy (decision 0017).
- **Timing on this laptop**: single-thread speed drops to about half after a few seconds of load
  (a pure-Python loop took 1.0 s cold and 1.8 s a few seconds later in the same process), and other
  agents were running tests at the same time. Importing trimesh (1-2 s of CPU) before a short
  benchmark therefore made it look 2-3x slower. Comparisons were made back-to-back in long runs
  or by alternating configurations part by part in one process (`ab.py`).
- **Not done**: a true incremental scan (re-label only layers inside the last action's box); noisy
  meshes give few or no hints (faces are no longer within 1 or 2 degrees) and were not tuned for;
  angled planes and non-axis cylinders are ignored (decision 0008).

## 7. Done criteria (checked by running the commands in section 4)

| Criterion | Result |
|---|---|
| full suite passes, new tests not skipped | 468 passed, 1 skipped (CadQuery), see below; `test_search_m1.py` + `test_mesh_hints.py`: 31 passed, 0 skipped |
| synthetic: mean >= 0.998, min >= 0.990, loop <= 100 ms, observe <= 8 ms | 0.9988 / 0.9944 / 86.1 ms / 5.1 ms; final run after the test suite 99.4 ms / 6.4 ms; one hot run 120.4 / 7.1 ms (section 1) |
| `--mesh-fixtures`: >= 6 rows; bracket IoU >= 0.99, <= 8 steps with hints; >= 5 of 6 within ideal + 1 | 8 rows; bracket 1.0000 / 7; 8 of 8 (lowest IoU: flange 0.9964) |
| bracket test: plate z1 - z0 = 6.0 +- 0.05, four Z holes r = 3 +- 0.05 at the four centres +- 0.05, read from the chosen actions | `test_bracket_with_hints_is_exact` (also checks the X hole r = 8) |
| `extract_hints` on the bracket: planes 0.0 and 6.0 on axis 2 within 1e-3; five concave cylinders r 3,3,3,3,8 within 0.01; L-bracket body one concave polygon, length <= ideal + 1 | `test_bracket_planes`, `test_bracket_cylinders`, `test_l_bracket_body_is_one_concave_polygon` |
| beam 3 depth 2 does not raise; IoU >= greedy - 0.001 per fixture; total length <= greedy | `test_m0_keywords_and_beam_construct`, `test_beam_is_never_worse_than_greedy_on_fixtures` (35 vs 36) |
| no `NotImplementedError` in `search_policy.py`; 12-pt concave polygon accepted, 17-pt rejected | grep finds nothing; `test_polygon_limits_in_the_dsl` |
| results file; `git status` only this package's paths | this file; A-search touched only its owned paths (other packages' files show up as theirs) |

### Output of the final runs

`.venv/Scripts/python -m pytest -q` (tail):
```
=========================== short test summary info ===========================
SKIPPED [1] tests\track_a\test_generator_codegen.py:61: could not import 'cadquery': No module named 'cadquery'
468 passed, 1 skipped, 3 warnings in 199.35s (0:03:19)
```

`.venv/Scripts/python bench/bench_a.py --seeds 8 --json cadflash_out/bench/a_synth_m1.json` (final run, straight after the test suite; the normal-state run with the same code before the last two hint-tie changes, which do not touch runs without hints, gave observe 5.1 ms and loop total 86.1 ms):
```
machine: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | Windows 11 | python 3.12.3 | numpy 2.2.6

family                mean IoU  min IoU  steps  gt ops
plate_holes             0.9991   0.9983    4.1     4.1
plate_slot_rounded      0.9986   0.9976    3.1     5.1
l_bracket               0.9979   0.9951    4.0     4.0
stepped_block           0.9996   0.9988    3.8     3.2
flange                  0.9981   0.9944    6.9     6.9
block_pocket_boss       0.9994   0.9967    3.0     3.4
all                     0.9988   0.9944

per step: observe median 6.4 ms, decide median 7.5 ms (p90 21.2)
per part: loop total median 99.4 ms, max 297.9 ms; generator median 10.3 ms
executor per op (64^3, median ms): extrude 0.338 (n=409), hole 0.288 (n=719)
voxelise box 12 tris: median 6.4 ms
voxelise icosphere 20480 tris: median 18.9 ms
voxelise icosphere 81920 tris: median 41.7 ms

wrote cadflash_out\bench\a_synth_m1.json
```

`.venv/Scripts/python bench/bench_a.py --mesh-fixtures` (final run):
```
machine: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | Windows 11 | python 3.12.3 | numpy 2.2.6
hints: yes, beam 1, depth 2

fixture              tris     IoU steps ideal hints ms  loop ms  status
bracket              1072  1.0000     7     7      2.7    101.2  converged
l_bracket             608  1.0000     4     4      5.5    107.4  converged
u_channel             420  1.0000     3     3      3.8     99.5  converged
flange               1808  0.9964     7     7     12.1    205.2  stopped
stepped_block         240  1.0000     5     4      2.8    174.6  converged
plate_pocket_boss     284  1.0000     3     3      3.5    120.2  converged
filleted_plate        788  1.0000     4     4     10.2    111.3  converged
counterbore_block     528  1.0000     3     3      4.6     97.9  converged

8/8 fixtures reach IoU >= 0.99 with steps <= ideal + 1; total steps 36 (ideal 35); median loop 109.4 ms
```

M0 baseline, same session (`cd cadflash_out/a_search/m0src && PYTHONPATH=src ../../../.venv/Scripts/python bench/bench_a.py --seeds 8`):
```
family                mean IoU  min IoU  steps  gt ops
plate_holes             0.9991   0.9983    4.1     4.1
plate_slot_rounded      0.9980   0.9959    3.1     5.1
l_bracket               0.9978   0.9951    4.6     4.0
stepped_block           0.9996   0.9987    3.6     3.2
flange                  0.9975   0.9944    7.4     6.9
block_pocket_boss       0.9998   0.9992    3.1     3.4
all                     0.9986   0.9944

per step: observe median 17.8 ms, decide median 9.3 ms (p90 42.9)
per part: loop total median 167.0 ms, max 499.2 ms; generator median 8.7 ms
executor per op (64^3, median ms): extrude 0.300 (n=625), fillet 1.019 (n=62), hole 0.251 (n=696)
```

## 8. Notes for the merge

- C-kernel / code generators: polygons now carry up to 16 points and may be concave;
  `corner_r` rounds convex corners only. The model codec is unchanged and still rejects > 5 points
  (`tests/model` pass).
- B-frontend: the policy reads `obs.extra_info["mesh_hints"]` when constructed with `hints=None`
  (the CLI default), so hints flow without further changes once the env provides them;
  `hints=False` switches them off. Keep `voxelize._NUDGE3 == executor.SAMPLE_OFFSET`.
- CLI: `make_policy("search", beam=.., depth=..)` can pass straight through to
  `GreedyResidualPolicy(**kw)`.

## After verification

The independent re-run of `bench_a.py --seeds 8` measured loop total median 81.3 ms (limit 100)
and observe median 4.8 ms (limit 8). Together with the 99.4 ms and 120.4 ms runs on a hot machine
above, the 100 ms limit has little headroom: treat it as met in a normal machine state only, and
re-measure on the merged tree before quoting it.
