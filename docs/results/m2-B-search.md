# M2 package B-search: resolution, thin walls, loop guards, noise, `unexplained`, ranker hook

Date: 2026-12-09. Machine: Intel Core i9-13900H laptop, Windows 11, Python 3.12.3. Base: the M1
tree (commit `1f6367f`) plus the uncommitted M2 work of all seven packages in the same tree.
Every number below comes from the command quoted next to it. **All timings are provisional**:
other packages ran their test suites and benchmarks on the same laptop during every
measurement (free memory went down to about 2 GB and the disk to under 2 GB free; one benchmark
run was lost to "no space left on device" and is not reported). The lead re-measures after the
merge.

## 1. Done criteria

| Criterion | Result | Met |
|---|---|---|
| owned tests (`test_search_m1/m2`, `test_mesh_hints`, `test_end_to_end`) pass | 74 passed (128 s, shared machine) | yes |
| full suite `.venv/Scripts/python -m pytest -q` | 1041 passed, 1 xfailed, 619 s (an interrupted earlier run had one failure in `tests/model/test_ranker.py`: its subprocess exited with 0xC0000142 while memory was exhausted; it passed in the full run) | yes |
| `bench_mesh.py --seeds 8 --variants clean rotated`: 96/96, >= 42/48 clean at IoU >= 0.999 | 96/96; 43/48 clean (and 43/48 rotated) at >= 0.999 | yes |
| six families x seeds 0-3 at res 64/96/128 through `run_mesh2cad`: exact IoU >= 0.97 everywhere, steps within 2 | `test_same_part_same_program_at_64_96_128` passes for all six families | yes |
| open box 100 x 70 x 26, 1.6 mm walls, and the 114 x 70 x 6 pocket plate at res 128: IoU >= 0.97, <= 6 operations | `test_thin_walled_parts_at_res_128` passes; the open box is block + pocket (2 operations, exact IoU >= 0.999, `test_open_box_is_block_and_pocket`) | yes |
| real dev at res 128: >= 12/23 at 0.97, none at `max_steps`, median operations <= 10 | **9/23** through the whole pipeline; **13/23** at the output of the search loop; 0 at `max_steps`; median operations 9 | **no** (success), yes (the other two) |
| crossing-holes probe (`cross_drilled_block`, `bench/ood_parts_dev.py`): <= 5 operations, IoU >= 0.995 | 4 operations (block + 3 holes), exact IoU 1.0000 | yes |
| `--variants noisy`: >= 44/48 with `volume_iou_vs_clean` >= 0.97 | 48/48 | yes |
| `bench_a.py --seeds 8`: mean/min IoU >= 0.998/0.990, median loop total <= 110 ms | 0.9987 / 0.9944, loop median 61.9 ms (provisional) | yes |
| `from cadflash.track_a.mesh_hints import thinnest_wall`; box wall within 0.05 mm | `test_thinnest_wall_of_the_open_box` (1.6 mm; pocket plate floor 3.0 mm) | yes |
| ranker reversed: same IoU within 0.002; `ranker=None` identical to no keyword | `test_reversed_ranker_costs_time_not_accuracy`, `test_ranker_none_is_identical_to_no_keyword` | yes |
| no operation below `min_feature` on the generated benchmark (seeds 0-7 clean); `unexplained` with the K6 keys on the final decision | `test_no_operation_below_min_feature_on_generated_benchmark`, `test_unexplained_on_the_final_decision` | yes |

## 2. What was built

`src/cadflash/track_a/search_policy.py`, `mesh_hints.py`, `fitting.py` (the module docstrings
describe the algorithm in full):

- **Resolution independence.** Every tolerance is in millimetres or a volume fraction: the
  reference length `ref = largest side / 64`, `min_feature`, the stop threshold
  `max(eps, min_feature^3 / part volume)`; component areas, contour simplification and corner
  radii in `fitting.py` scale with `ref / pitch`. Scans are cropped to the residual's bounding box
  and cached by content; components and fits are cached.
- **Exact judge in the loop.** When the target mesh is known (the env's hints carry it,
  `mesh_hints.hint_source`) and manifold3d is installed, the best few voxel candidates and every
  hint candidate are re-scored by their exact volume IoU gain against the mesh (incremental
  booleans on the current solid, `_Judge`). The exact gain decides the choice and the stop, so a
  wall thinner than a voxel is judged on the real surface. If every judged candidate fails, the
  candidates verification skipped are verified and judged (`_exact_fallback`). Package D's
  `ExactJudge` is not used; the policy's own judge needs only `mesh_kernel.action_to_manifold`.
- **Thin walls and pockets from the mesh.** `extract_hints` adds `walls` (pairs of
  opposite-facing hint planes whose faces overlap: walls and gaps with their thickness and box),
  `lines` (flat faces at an angle), `bounds` and `noise`. Walls thinner than 2.5 pitches become
  plate, rib and slot candidates. A two-step rollout compares "block, then pocket" with the greedy
  first step when the greedy add leaves a cavity (open box: 2 operations).
- **`thinnest_wall(hints, bounds=None)`** (K13).
- **Loop guards** (decision 0026): `min_feature` keyword (None = `max(0.4 mm, 0.4% diagonal)`);
  no candidate, refinement move or landed variant has a dimension below it (a corner radius
  below it is dropped from the profile); the stop threshold above; past 12 operations each further
  one must earn proportionally more.
- **`unexplained`** (K6): `policy.last_info["unexplained"]` and `decision.info["unexplained"]`
  after every decision (computed lazily on first access), and `meta["unexplained"]` on a stop:
  `{"missing_frac", "extra_frac", "boxes": [{"kind", "min", "max", "volume_mm3"}]}`, up to 8 boxes
  in mm in the aligned frame. `unexplained_regions(target, current, origin, pitch)` computes it
  from any grids. `last_info` also holds `min_feature`, `threshold`, `exact`, `ref_mm`, `stage`.
- **Holes and fillets.** One hole per hint cylinder over its full extent first (bands of one
  cylinder split by a crossing hole are merged, `parts` keeps them); the radius of an exact
  cylinder is refitted on its outermost vertices (the chord vertices where a crossing hole cuts
  it biased the fit low by 0.001 to 0.002 mm). Rounded rects and fully rounded slots
  (`rect_round` fit, corner arcs landed on partial hint cylinders); fillets from partial
  cylinders tangent to two hint planes.
- **Polygons on line hints.** Every polygon edge (also an axis-parallel one without a plane)
  snaps to a hint line of about the same direction and the vertices are re-intersected; a flat
  side of a single quad is now a line hint (the hexagon has 4 lines and 2 planes).
- **Noise.** The normal noise is estimated once (area-weighted median deviation from the nearest
  axis, only when the mesh has almost no coplanar neighbours); plane, cylinder and offset
  tolerances widen with it; normals are smoothed across edges turning less than 35 degrees;
  planes are area-weighted least squares; faces within 15 degrees of an axis that lie on a kept
  plane are planar (fewer cylinder candidates). In the search, through cuts are also proposed
  from the projection of the residual (`_through`): on a noisy mesh the layers of a hole differ
  too much to form one slab. A circle without a hint gets its centre and radius from a short
  exact line search (`_exact_circle`; on noisy plate seed 100 the hole radii went from 3.61 to
  4.01 mm against 4.0 true).
- **Ranker hook** (K7): `ranker(obs, candidates)` once per decision on the unverified candidates
  (each with `meta["prior"]`); verified in descending score, `verify_chunk` at a time; stop after
  the first chunk whose best gain beats both the threshold and the largest prior bound still
  unverified, else verify all. `ranker=None` keeps the M1 order. `make_policy("search", ranker=...,
  min_feature=...)` forwards both.
- **Beam** (`beam > 1`, opt-in): alternatives are now refined and landed like the greedy choice,
  rolled out with the exact judge, and must pay back in the rollout what their first step gives
  up (otherwise a two-step horizon preferred a rough first step: stepped block 7 instead of 5
  operations).
- `short_eps` (opt-in, default off): lower `eps` while the exact IoU is below 0.97 (section 3).

Tests: `tests/track_a/test_search_m2.py` (30 tests), `test_mesh_hints.py` (11),
`meshparts.FIXTURES_M2` (open box, pocket plate, crossing holes, hexagon standoff).

## 3. Real dev meshes at 128^3

```
.venv/Scripts/python bench/bench_real.py --split dev --res 128 --block-cadquery --no-surface-distance \
    --tag B_r128_final --json cadflash_out/b_m2/real_dev_r128_final.json
.venv/Scripts/python bench/bench_real.py --split dev --res 128 --src cadflash_out/m1_src/src --block-cadquery \
    --no-surface-distance --tag B_m1_r128 --json cadflash_out/b_m2/real_dev_r128_m1.json
.venv/Scripts/python cadflash_out/b_m2/score.py real 128 --jobs 3 --tag _eoff --kw '{"short_eps": null}'
```

The first command is the whole pipeline of the current tree (env, clean-up, export of the other
packages); the second the same at 128 on an export of the M1 tree; the third runs only
`MeshToCadEnv.from_mesh(res=128)` and the policy loop (3 files in parallel) and scores the loop's
program exactly against the mesh (`loop`), before the env's parameter snapping.

| Measure (23 dev files, res 128) | M1 tree | This package: loop output | This package: whole pipeline |
|---|---|---|---|
| exact IoU >= 0.97 | 9/23 | **13/23** | 9/23 |
| median exact IoU | 0.9545 | | 0.9636 |
| files at `max_steps` (32) | 2 | 0 | 0 |
| median operations | 10 | 10 | 9 |
| median loop ms | 0.9 s [1] | 4.4 s | 3.4 s [1] |

[1] the pipeline's `loop_ms` per file, both runs under load; the M1 loop is about 3 to 4 times
faster: most of the difference is the exact judge (booleans against the mesh on every decision).

Per file (`M1 @64` is the lead's table of `docs/plan-m2.md` section 2.2; the other columns are
from the commands above):

| File | M1 @64 exact | M1 @64 ops | loop exact | loop ops | loop status | loop ms | pipeline exact (model.stl) | pipeline program exact | pipeline ops | status | pipeline loop ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `thingi_107066` | 0.8762 | 10 | 0.9274 | 14 | stopped | 1454 | 0.9195 | 0.9195 | 14 | approximate | 3426 |
| `thingi_107068` | 0.9922 | 8 | 0.9912 | 4 | stopped | 800 | 0.9900 | 0.9900 | 4 | converged | 2008 |
| `thingi_129107` | 0.9278 | 14 | 0.9745 | 8 | stopped | 910 | 0.9651 | 0.9651 | 6 | approximate | 2198 |
| `thingi_145331` | 0.6090 | 28 | 0.8579 | 15 | stopped | 13792 | 0.8504 | 0.8510 | 15 | approximate | 13101 |
| `thingi_153951` | 0.3770 | 7 | 0.9730 | 11 | stopped | 4366 | 0.9472 | 0.9472 | 11 | approximate | 4406 |
| `thingi_190249` | 0.9776 | 3 | 0.9916 | 3 | stopped | 1872 | 0.9847 | 0.9897 | 3 | converged | 3055 |
| `thingi_265592` | 0.9826 | 6 | 0.9893 | 6 | stopped | 2018 | 0.9859 | 0.9859 | 6 | converged | 6835 |
| `thingi_37272` | 0.9473 | 13 | 0.9622 | 10 | stopped | 11194 | 0.9636 | 0.9636 | 9 | approximate | 19259 |
| `thingi_40631` | 0.9657 | 32 | 0.9601 | 22 | stopped | 9962 | 0.7125 | 0.9602 | 22 | approximate | 10691 |
| `thingi_42839` | 0.9514 | 11 | 0.9735 | 6 | stopped | 3255 | 0.9736 | 0.9741 | 7 | converged | 2880 |
| `thingi_43780` | 0.9808 | 12 | 0.9905 | 7 | stopped | 4058 | 0.9878 | 0.9878 | 7 | converged | 3346 |
| `thingi_46529` | 0.8945 | 19 | 0.9455 | 11 | stopped | 7237 | 0.9439 | 0.9439 | 11 | approximate | 4422 |
| `thingi_497408` | 0.6181 | 32 | 0.8273 | 20 | stopped | 10069 | 0.8760 | 0.8760 | 23 | approximate | 5487 |
| `thingi_57854` | 0.9825 | 9 | 0.9965 | 3 | stopped | 1914 | 0.9929 | 0.9929 | 3 | converged | 918 |
| `thingi_59492` | 0.9831 | 6 | 0.9992 | 5 | converged | 1605 | 0.9986 | 0.9986 | 5 | converged | 820 |
| `thingi_65002` | 0.5976 | 11 | 0.9703 | 13 | stopped | 6919 | 0.9634 | 0.9634 | 13 | approximate | 3380 |
| `thingi_65004` | 0.9655 | 12 | 0.9720 | 14 | stopped | 7773 | 0.9658 | 0.9658 | 13 | approximate | 3275 |
| `thingi_69264` | 0.9625 | 7 | 0.9814 | 6 | stopped | 4387 | 0.9808 | 0.9808 | 6 | converged | 1977 |
| `thingi_70921` | 0.7326 | 15 | 0.9075 | 20 | stopped | 7367 | 0.8945 | 0.8946 | 19 | approximate | 4712 |
| `thingi_709758` | 0.7794 | 19 | 0.7835 | 10 | stopped | 10265 | 0.7824 | 0.7824 | 10 | approximate | 4266 |
| `thingi_77335` | 0.9327 | 16 | 0.9564 | 15 | stopped | 8539 | 0.9379 | 0.9379 | 15 | approximate | 3476 |
| `thingi_85826` | 0.9884 | 4 | 0.9897 | 4 | stopped | 5412 | 0.9872 | 0.9872 | 3 | converged | 1781 |
| `thingi_91223` | 0.9059 | 10 | 0.9588 | 7 | stopped | 3244 | 0.9584 | 0.9584 | 8 | approximate | 1596 |

**Where the four files between loop and pipeline go** (153951, 129107, 65002, 65004 are >= 0.97
at the loop's output and below after it). Measured with `cadflash_out/b_m2/snaploss.py` and the
pipeline's `summary.json`:

1. `env.snap_program` (package C) rounds values that are not on a hint plane to a 1.0/0.5/0.1 mm
   grid under a **voxel** budget of 0.002. At 128^3 a 0.3 mm move is invisible in voxels but not
   on a 1 mm wall: `thingi_153951` 0.9730 -> 0.9462 (diagonal wall vertices 50.73 -> 51.0),
   `thingi_129107` 0.9745 -> 0.9587, `thingi_65002` 0.9732 -> 0.9662, `thingi_65004`
   0.9747 -> 0.9713 (these four from the run with `short_eps=0.001`). Reported to package C: the
   snap needs the exact judge as its guard when the mesh is known.
2. `model.stl` as written can score far below the program (`thingi_40631`: program 0.9602, file
   0.7125; in an earlier run `thingi_37272` program 0.9676, file 0.9101): nearly coincident faces
   of different operations merge when the file is read back (the summary says so in `notes`).
   Reported to packages C/D; on the search side, programs with near-coincident faces are what
   decision 0025's `near_coincident` counts, and the loop does not yet avoid them.

So the search package's own output reaches 13/23 (target 12) with median 10 operations and no
`max_steps`, but the measured end-to-end result is 9/23 and the criterion is **not met**.

`short_eps`: the same loop-level run with `short_eps=0.001` (lower `eps` while the exact IoU is
below 0.97) gave 14/23 at the loop with median 11 operations, and through the pipeline 9/23 with
median 12 operations (`bench_real.py ... --tag B_r128_c`); 0.0015 gave 13/23 and 11 operations.
It is therefore off by default.

## 4. Generated benchmark `a_mesh_v1`, clean and rotated

```
.venv/Scripts/python bench/bench_mesh.py --seeds 8 --variants clean rotated \
    --json cadflash_out/bench/a_mesh_v1_B.json --out cadflash_out/b_m2/bm_v1
```

| Variant | Success (exact IoU >= 0.97) | IoU >= 0.999 | Mean / min IoU per family (lowest) | Median end-to-end |
|---|---|---|---|---|
| clean | **48/48** | **43/48** (M1: 36/48) | l_bracket 0.9993 / 0.9965, plate_slot_rounded 0.9993 / 0.9984 | 690 ms |
| rotated | **48/48** | **43/48** (M1: 36/48) | same five parts | 954 ms |

Below 0.999: plate_slot_rounded seeds 0, 1, 7 (0.9986, 0.9989, 0.9984) and l_bracket seeds 2, 5
(0.9983, 0.9965), in both variants. Criterion (96/96 and >= 42/48) **met**. The end-to-end
medians include the other packages' clean-up and exact acceptance and were taken under load.
The same parts through the policy loop alone at 64^3 (`test_search_m2` fixture): the rounded
slot plate of seed 1 is exact (1.0000, rect r = 8 corners + rounded slot r = 4.5, 2 operations),
so the 0.9989 above is lost after the loop (snapping or tessellation of the written file).

## 5. Noise

```
.venv/Scripts/python bench/bench_mesh.py --seeds 8 --variants noisy --no-surface-distance \
    --json cadflash_out/b_m2/a_mesh_v1_B_noisy.json --out cadflash_out/b_m2/bm_noisy
```

| Measure (48 noisy parts, seeds 0-7) | M1 (`docs/results/m1-report.md`) | This tree |
|---|---|---|
| `volume_iou_vs_clean` >= 0.97 | 40/48 | **48/48** (mean 0.992, min 0.9793; 37/48 >= 0.99) |
| success against the noisy input | 33/48 | 43/48 |
| median end-to-end | 585 ms | 6,164 ms (under load; includes the other packages' passes and clean-up) |

Criterion (>= 44/48 against the noise-free part) **met**. Not successful against the input:
plate_slot_rounded seeds 0, 3, 6 (0.9600, 0.9693, 0.9682) and flange seeds 1, 4 (0.9636, 0.9669);
the benchmark's own ceiling (truth against its noisy input) has a minimum of 0.9698.
Two earlier runs of this command on tuning seeds 100+ died in package E's clean-up (section 8).

Hint quality on noisy meshes (`cadflash_out/b_m2/noisy_hints.py`, tests
`test_noise_is_estimated_once_and_planes_survive_it`): the large planes are found at the
noise-free offsets on every family tried (tolerance 3x the estimated offset noise); cylinders
mostly are not (the hole walls of a twice-subdivided noisy mesh break into short bands whose
normals are not radial enough). The search compensates with the projection proposals and the
exact circle search above.

Hint time, 7 repetitions, minimum (`cadflash_out/b_m2/hcmp.py`, M1 module and this one in the
same process, machine under load): exact 26,880-triangle mesh 50.8 ms (M1) vs 104.0 ms; noisy
18,944 triangles 69.6 ms (M1) vs 97.7 ms; on noisy plates with holes this version is faster than
M1 (e.g. 18,816 triangles: 320.9 vs 146.2 ms in an earlier pass). The brief's 40 ms on 18,880
noisy triangles is **not met** on this shared machine (the M1 report measured M1's hints at
22-26 ms on the 26,880-triangle mesh on an idle machine, so the load factor here is about 2 to 3).
The extra cost on exact meshes is the wall rasters and the second circle fit.

## 6. Synthetic regression (`bench_a.py`)

```
.venv/Scripts/python bench/bench_a.py --seeds 8 --json cadflash_out/b_m2/bench_a_B.json
```

| Metric | M1 report | This tree | Target |
|---|---|---|---|
| mean / min IoU | 0.9988 / 0.9944 | **0.9987 / 0.9944** | >= 0.998 / >= 0.990 |
| loop total per part, median (max) | 77.8 (242.2) ms | **61.9 (337.8) ms** | <= 110 ms |
| observe / decide per step, median | 4.9 / 5.7 ms | 6.3 / 4.4 ms (decide p90 14.4) | |

Met (provisional: the full test suite ran at the same time). This benchmark has no mesh, so the
exact judge is off; it checks that the voxel-only path kept its M1 behaviour and speed.

## 7. What did not work, and open items

- Real dev success through the pipeline stayed at 9/23 (section 3). Two thirds of the remaining
  gap is downstream of the search (snapping, file write); the rest are parts outside the
  prismatic vocabulary (`thingi_709758` cap 0.78, `thingi_145331` 0.85, `thingi_497408` 0.83 to
  0.88) or many small features (enclosures at 0.96 to 0.97 with 13 to 15 operations).
- `short_eps` (section 3) raised the loop's success by one file at the cost of a longer median
  program; off by default.
- The loop is 3 to 4 times slower per real file than M1 at the same resolution (exact booleans
  on every decision); the plan's speed target for real dev (median <= 1.5 s in-process) is not
  met by this package's loop alone under the load measured here.
- Noisy cylinders are rarely recovered as hints (section 5).
- Hints are about 2x M1's time on exact meshes (section 5).
- The previous run of this package (whose partial work this run continued) had guessed wrong
  expectations in three of its tests (slot radii, the `min_feature` hole test, the stop-rule
  test); they were corrected against measured behaviour, not loosened.

## 8. Reported to other packages

- **C (env.py)**: `snap_program` is voxel-guarded; on real meshes at 128 it costs up to 0.027
  exact IoU (section 3). Suggest the exact judge as guard when `env.mesh` is a valid manifold.
- **C/D (export)**: `model.stl` read back can lose up to 0.25 exact IoU against the program when
  faces nearly coincide (`thingi_40631`).
- **E (simplify.py)**: `cleanup_program` crashed the process twice with a Windows access violation
  inside manifold3d (`simplify.py` line 395, `iou` -> `(s ^ target).volume()`), both times on
  noisy generated parts (`bench_mesh.py --variants noisy`, seeds 100+); faulthandler trace in
  `cadflash_out/b_m2/noisy100_b.log`. Possibly memory pressure on the shared machine.
- **All**: the C: drive ran out of space during the session ("No space left on device" in a
  benchmark worker); my scratch outputs were removed after use.

## Follow-up after verification (lead fixes)

Three changes outside the search loop, then the same command as section 3
(`bench_real.py --split dev --res 128 --block-cadquery --no-surface-distance`):

- `env.finish` checks the voxel-guarded snap with exact booleans against the mesh. When the snap
  lost more than its 0.002 budget, or took a program at or above 0.97 below 0.97, the snap is
  redone with `ExactJudge.iou` as its guard (`snap_program(..., score=...)`), with the budget
  capped at `exact - 0.97` for such programs. The trace logs each redo.
- `export` moves vertices that the kernel keeps apart but that share a float32 position (pieces
  touching along an edge) by 1e-3 mm into their own piece (`separate_touching`). Before, a reader's
  vertex merge made a non-manifold edge that manifold3d read back 10% too large.
  `thingi_40631`'s model.stl now scores 0.9602, the same as its program (it was 0.7125).
- Connected components come from `track_a/labels.py`: numpy for small grids and graphs, the
  same labels as scipy. scipy.ndimage and scipy.sparse.csgraph are no longer imported at module
  level.

| Measure (23 dev files, res 128, whole pipeline) | Before (section 3) | After, run 1 | After, run 2 |
|---|---|---|---|
| exact IoU >= 0.97 | 9/23 | **12/23** | **12/23** |
| median exact IoU | 0.9636 | 0.9701 | 0.9701 |
| files at `max_steps` | 0 | 0 | 0 |
| median operations | 9 | 9 | 9 |
| median time | 2272 ms | 2929 ms | 7031 ms (machine under load) |

The margin is thin. `thingi_65002` passes at 0.9701 (loop 0.9703, after the capped exact snap and
clean-up). The files the snap had cost: 153951 0.9716, 129107 0.9755, 65002 0.9701, and
65004 0.9667, which is short already at the loop's output in these runs (0.9684).
