# M3 package B-search: results

Date: 2026-12-10. Owned files: `src/cadflash/track_a/{search_policy,mesh_hints,fitting,labels}.py`,
`tests/track_a/{test_search_m1,test_search_m2,test_search_m3,test_mesh_hints,test_labels,test_end_to_end,meshparts}.py`.

**Machine load.** Every number below was measured on the reference laptop (i9-13900H, Windows 11,
Python 3.12.3) while the other five M3 packages were building and benchmarking in the same tree.
CPU load read with `Get-CimInstance Win32_Processor` between runs was 13% to 60%. None of the
timings is an idle-machine number. Where the plan asks for an idle target, I give the exact-judge
counts next to the times. Counts do not depend on load.

## What was built

All of it is in `search_policy.py` unless another file is named. Module docstring: "M3 additions".

| Task | What | Where |
|---|---|---|
| 2 Deadline (K16) | `GreedyResidualPolicy(deadline=...)`: an absolute `time.perf_counter()` value. It is checked when a decision starts and before every exact judgement (`_Judge._check`). Past it, the decision is `stop` with `budget_exhausted: True` in `Decision.info`, `last_info` and the stop's meta. Every later decision is also a stop. | `decide`, `_budget_stop`, `_Judge._check` |
| 5 K7 | The verified set and the order in which it is resolved depend on the priors only. A ranker is called once per decision and only orders the measurements inside a chunk. Results are put back in prior order before `_resolve`. | `_verify` |
| 4 No extra bodies | An exactly judged winner that leaves the part with more bodies than before is skipped for the next candidate, unless the target has a separate body for each new one. Pieces closer than a rounding tolerance count as one body; a body belongs to the target bodies it overlaps. The cavity lookahead filters its candidates the same way. | `_Judge.creates_body`, `_first_clean` |
| 4 Faces on faces | A candidate face within `min_feature` of a program face or a hint plane lands on it, unless that costs more than a near tie (5e-4 relative) of the exact gain. | `_program_planes`, `_face_index`, `_land` |
| 3 Profiles on a second plane | When the target mesh is judged exactly and no rect/circle fits a slab component to 0.97, the mesh's exact plane section through the slab's middle is proposed as a polygon profile. It must cover 80% of the component, and its change to the middle layer must lie 85% inside the residual. | `mesh_hints.section_loops`, `fitting.simplify_loop`, `_section_profiles` |
| 1 Fewer exact judgements | (a) A judgement is reused on a later state when no action added since touches the candidate's box (`_Judge._reuse`). (b) `_land_values` does not judge a hint move that lowers the voxel IoU. (c) `_exact_circle` starts from the least-squares circle of the mesh's section through the layers where the target has the hole, and then searches with the fine step only. | `_Judge._reuse`, `_land_values`, `_section_circle`, `_hole_layers`, `fitting.fit_circle` |
| 1 Cheaper work, same answers | Target and current solid cropped once per box. Polygon masks of refinement moves recomputed only around the moved vertices. Polygon simplicity tested only for the moved edges. Hole filling of the scan recomputed only on changed layers. All four have equality tests. | `_Judge._box/_cropped`, `GainEvaluator._poly_mask`, `_simple_after_move`, `_fill_cached` |
| 6 Noisy inputs | Section loops are simplified only when they pass a box test, an area test and a coarse coverage test (`_coarse_cover`). `simplify_loop` decimates along the arc before Douglas-Peucker. On noisy flanges, Douglas-Peucker on thousands of 0.1 mm segments had been 2.4 s of one run. | `_section_loops`, `_simplified`, `fitting.simplify_loop` |
| stop rule | `short_eps` 0.001 is on by default, but only within `short_window` (0.025) below `success_iou`. The cavity lookahead runs while the program has fewer than `lookahead_ops` (4) operations. | `_context`, `_greedy` |

Every new behaviour has a switch for ablation: `sections`, `single_body`, `face_land`,
`land_vox_filter`, `circle_sections`, `short_eps=None`, `lookahead_ops`. `verify_chunk` is still
accepted.

Two of the new filters are measured rules, not bounds:

- **`_land_values` skips moves that lower the voxel IoU.** On five dev files (`calls` script
  below, the step instrumented), 0 of 152 such moves raised the exact gain, and they were 146 of
  the 155 exact judgements of that step.
- **The section circle replaces the half-pitch stage of the circle search.** The circle search
  keeps its quarter-pitch stage. A version without it lost bore radius on a noisy flange (r 7.0
  instead of 7.1), so the fine stage stays.

A bound on the exact gain from the voxel gain, as the plan suggested, did not help. The plain
bound `IoU_b <= (I_a + |A xor B|) / (U_a - |A xor B|)` cannot exclude a one-number move: such a
move only has to beat the current gain by 1e-6, and the bound is always looser than that.

## Tests

`tests/track_a/test_search_m3.py` (24 tests):

- Deadline in the past: the first decision is a stop, `budget_exhausted` True, 0 exact calls.
- A far deadline changes nothing.
- A deadline that passes between two exact judgements stops the decision and every later one.
- `make_policy` forwards the deadline.
- A reversed ranker and a random ranker give the programs of no ranker, decision for decision.
  This covers clean and noisy, seeds 0 to 7, all six families (`slow` in `tests/slow_tests.txt`,
  whole file with `-m "slow or not slow"`: 24 passed in 237 s).
- The ranker is called once per decision, and a ranker of the wrong length is an error.
- Equality of local simplicity, incremental polygon masks and incremental hole filling against
  the full computations.
- The curved YZ profile of `meshparts.saddle_block` comes from the section: IoU >= 0.995 and
  0.005 above the run with `sections=False`.
- `simplify_loop` returns a canonical simple polygon, and is fast and within tolerance on a
  6,000-point noisy loop.
- Extra bodies: a floating add and a splitting cut create a body. A touching add does not.
  `meshparts.two_posts` (two bodies) is converted with exactly its two bodies.
- Reused judgements equal fresh ones.
- Program faces join the landing planes.
- `fit_circle` on a noisy circle.
- The section circle of the bracket's hole: found in the plate layers; none where there is no
  hole; the circle search stays at least as good with <= 2 exact judgements.

`test_search_m2.py::test_short_eps_below_the_success_bar` was updated for the new default.

```
.venv/Scripts/python -m pytest -q tests/track_a/test_search_m1.py tests/track_a/test_search_m2.py \
    tests/track_a/test_search_m3.py tests/track_a/test_mesh_hints.py tests/track_a/test_labels.py \
    tests/track_a/test_end_to_end.py
```

Results: the non-slow tests pass. With `-m "slow or not slow"`, the owned M1/M2/hints/labels/e2e
files gave 79 passed in 145 s. Full suite, plain `pytest -q` at the end: 1205 passed, 126 deselected, 289 s (loaded).

## Real dev set (23 files)

```
.venv/Scripts/python bench/bench_real.py --split dev --block-cadquery --json cadflash_out/bench/m3_B_real_dev.json --tag m3B
```

Final run 2026-12-10 17:09, under load:

- Success: **16/23**; clean success **16/23**.
- Every M2 success still succeeds: 107068, 153951, 190249, 265592, 42839, 43780, 57854, 59492,
  65004, 69264, 85826.
- New successes: 129107, 40631, 46529, 65002, 91223.
- Median exact IoU: 0.9776.
- `cleanliness.bodies_extra` summed over 23 rows: **1** (thingi_497408, a failing file). M2: 18.
  An earlier run of the same tree that day gave 0.
- `loop_ms`: median **2,436 ms**, max **10,278 ms** (thingi_70921). M2 lead numbers, idle:
  median 1,979 ms, max 34.4 s on thingi_42839.

Exact judgements per part. These come from `_Judge.calls` summed over all judges of a run: one
process, the 23 dev files in turn after one warm-up file, M2 tree from `git archive HEAD src`.
The script is a scratch harness that wraps `_Judge.__init__` and calls `run_mesh2cad(..., step=False)`.

| | median exact calls / part | median loop_ms (same harness, loaded) | max loop_ms | parts >= 0.97 |
|---|---|---|---|---|
| M2 tree (`9a3988d`) | 127 | 2,944 | 14,674 | 11 |
| this package, first state (deadline, K7, bodies, sections, reuse) | 73 | 2,992 | 7,564 | 16 |
| final (plus voxel filter in `_land_values`, section circles, lazy sections) | **54** | 2,432 | 8,796 | 16 |

Exact calls fell by 57% in the median. Reused judgements, which make no boolean, are not counted.
Median `exact_calls` read from the traces of the final bench run: 40 (kept pass only).

The loop-time target is **not met**: median 2.4 s against a target of 800 ms; the max is under
12 s. The profile shows the exact judge is not the largest cost on most dev files. For
`thingi_42839` (cProfile, warm, one run):

- 70 exact judgements: 0.24 s.
- Scan (labels, hole filling, slab grouping at res 160): 1.0 s.
- Cavity-lookahead rollouts: 0.7 s.
- Voxel verification and refinement: about 1 s.

On `thingi_145331`, the first decision took 2.6 to 4 s. 2.56 s of it was the cavity lookahead: two
voxel rollouts that each refine a 36-point polygon with about 700 moves. Reaching 800 ms needs fewer
voxels per decision (a lower first resolution, package C) or a cheaper refinement. Neither was done
here.

### Per failing dev file: what is missing (task 3)

Residual from package A's `classify_residual` in the final JSON. Volumes are mm^3, as a share of
the target volume. "w/o" is the IoU if that kind were explained.

| File | IoU | Residual | Where / which planes | Cause and what would fix it |
|---|---|---|---|---|
| thingi_107066 | 0.934 | small_features 1,804 (6.5%), prismatic 110; w/o small_features 0.996 | Four extra strips 1.0 mm thick along the whole 151.5 mm length (X), at the Y = 0 and Y = -35.9 walls, in Z bands 0-4.3, 2.5-8.5, 11.5-20. An open enclosure with 1 mm walls seen from the end. | The walls are thinner than `min_feature` at the resolution used, so they are added as one solid slab. Prismatic: a profile on YZ extruded along X would explain it. Not fixed. [E] The section proposal needs a slab component whose middle section covers it; the wall probably does not form one at res 160 (not checked). |
| thingi_145331 | 0.820 | curved 2,050 (19%) | A free-form shell 93 x 57 x 4 mm; extra above, missing below. A curved thin plate. | Outside the operation set (decision 0037). |
| thingi_37272 | 0.964 | curved 2,341, small_features 729, cone 567; w/o curved 0.987 | Round side faces spanning the part (57 x 55 x 52), extra material where the curves are; cone strips 3 mm thick along 53 mm (chamfers). | Curved walls along two axes: a YZ profile with arcs (the saddle case) works on the test part. [E] Here the middle section probably does not cover 80% of the component, so it is not proposed (not checked). A second plane plus a chamfer. Not fixed. |
| thingi_497408 | 0.899 | small_features 1,869 (10%), thin_wall 79; w/o small_features 0.996 | Through-height (Z 20 mm) pieces 8-38 mm wide and under 1 mm thick, several places. The walls of a holder: thin vertical XY profiles. | Prismatic on XY, thin. The walls are near `min_feature` (decision 0026 forbids thinner operations), so voxels cannot place them; the section of the mesh would. Not fixed. [E] Probably because the components are split at res 160 (not checked). |
| thingi_70921 | 0.947 | small_features 1,143 (5%); w/o 0.999 | Missing and extra bands around the whole 96 x 82 rim, Z 0-15: the 1.3 mm walls of an enclosure, offset by a fraction of a millimetre. | Prismatic, walls along X and Y; near-coincident faces (12 pairs) show the walls placed twice. Fixed in part (0.937 -> 0.947); the rest needs the wall's two faces landed on the mesh's planes together. |
| thingi_709758 | 0.802 | cone 487 (9.3%), thin_wall 590 (11%) | A 45 x 45 x 9 conical cap; three 1 mm stepped rings as extra material. | Cone: outside the operation set. The stepped rings are the search approximating it with terraces. |
| thingi_77335 | 0.951 | small_features 51 (3.4%), curved 27; w/o small_features 0.982 | 38 x 38 x 1.8 mm thin disc: an extra 1.8 mm skin over the whole part, curved pockets. | A thin part (1.8 mm). [E] The voxel residual is probably mostly boundary. Prismatic in principle. Not fixed. |

Of the seven, five have most of their residual in walls or strips that are prismatic but thinner
than about two voxels at the resolution used: 107066, 497408, 70921, 77335, and part of 37272.
Two are outside the operation set: 145331 (free-form) and 709758 (cone). The general fix is
sections on wall components, i.e. the section proposal for components that are thinner than a
slab. It is the next step and was not attempted in this run.

## Generated parts (a_mesh_v2, seeds 0-7)

```
.venv/Scripts/python bench/bench_mesh.py --benchmark v2 --seeds 8 --variants clean rotated noisy --block-cadquery --score-workers 2 --json cadflash_out/bench/m3_B_v2.json
.venv/Scripts/python bench/bench_mesh.py --benchmark v2 --src cadflash_out/m2tree/src --seeds 8 --variants clean --block-cadquery --score-workers 2 --json cadflash_out/bench/m3B/v2_m2_clean_same_session.json
```

| variant | success | clean success | median time (M3) | M2 tree, same session |
|---|---|---|---|---|
| clean | **48/48** | 48/48 | 785 ms | 857 ms |
| rotated | **48/48** | 48/48 | 1,174 ms | - |
| noisy | **47/48** | 46/48 | 6,039 ms | - |

Clean and rotated clean success: 96/96. The clean-variant programs did not change against the M2
tree: op count and exact IoU are identical on all 48 parts.

The clean median is 785 ms against 857 ms for M2 in the same session, both under load. Not idle,
so the 260 ms target is not shown. The clean median `loop_ms` was 447 ms (M2 489 ms).

**Noisy 47/48 is below the 48/48 done criterion.** The failing part is `flange` noisy seed 6 at
0.965. Bisection shows the drop is not in this package:

- This package's files with package C's current `align.py` give 0.952.
- This package's files with the M2 `align.py` (everything else current) give **0.975, converged**.
- M2's four B files in the current tree also give 0.950.

`one_v2.py flange noisy 6 - '{"time_budget": 0}'` was run on copies of the tree under
`cadflash_out/`.

Noisy flanges are also close to the 20 s time budget (K18) under load: decisions of 1 to 3 s
against a 37k-triangle target, where one exact boolean costs 70 to 160 ms. In one run, seeds 3 and
4 stopped after two operations at the budget. They converged (0.980, 0.975) once the section
simplification was made lazy.

## Requests to other packages

- **C-frontend (`align.py`)**: the current alignment of `a_mesh_v2` noisy `flange` seed 6 costs
  0.023 exact IoU against the M2 `align.py`: 0.952 against 0.975 with this package's search and
  `time_budget=0`. Please compare the two frames on that part.
- **C-frontend (`cli.py`)**: the pass policy and the time budget use the wall clock, so a run
  under load can keep a different pass or stop early. Each run's `budget.exhausted` is in the
  summary, but the benchmark result changes with the machine's load (noisy flange 5/8 to 7/8 over three runs
  of this tree). A work-count budget, or a larger budget for `--res auto` passes,
  would make the benchmark reproducible.
- **D-kernel (`mesh_kernel._module_version`)**: 0.17 to 0.25 s on the first boolean of every
  process (`importlib.metadata`), inside the first decision's time.

## What did not work

- **A bound on the exact gain from the voxel gain.** See above: it is never tight enough to skip a
  one-number move.
- **Taking the section circle as final** (no line search): it lost the noisy flange bore radius
  (r 7.0 instead of 7.1, IoU lower). The quarter-pitch stage stays.
- **Sectioning through holes at the middle of the part's bounding box.** It misses holes in a
  plate under a tall rib. `_hole_layers` picks the layers where the voxels show the hole.
- **A memo of `refine` across states.** On four dev files it would have saved 0.05 to 0.44 s per
  file. The repeats are rare, because the cavity rollouts refine different candidates than the
  next decision. Not kept.
- **The loop-time target** (dev median <= 800 ms, clean median <= 260 ms) is not met. See the
  profile above for where the time goes.

## Lead follow-up after verification (2026-12-10)

Verification found noisy 47/48 (`flange` seed 6, IoU 0.9525, `approximate`, about 20 s), dev
median `loop_ms` 2,945 ms and clean median 702 ms, all measured under load.

**Noisy flange seed 6: fixed in `align.py` (package C's file, see `m3-C-frontend.md`).** Noisy
flanges have too little area on three perpendicular face directions, so `align_mesh` falls back to
the oriented box. A flange's outline is round: the box fixes the flange axis but its angle about
that axis is set by the noise. The M3 box gave 41 degrees about the axis on seed 6, trimesh's box in
M2 gave 16 degrees; the axis itself was within 0.1 degree in both. Turning the frame about the flange
axis alone moved the result of seed 6 between 0.953 and 0.975 (scratch runs with
`time_budget=0`: +5 deg 0.9725, +15 deg 0.9624, +25 deg 0.9526, -25 deg 0.9730). The fix keeps the
input's angle when the outline is round (largest over smallest bounding-rectangle area over a
0-90 degree sweep below 1.02; the eight noisy flanges measured 1.005 to 1.008). Of the 23 dev
files only `thingi_497408` reaches the box, at 1.21, so none of them changes frame.

```
.venv/Scripts/python bench/bench_mesh.py --benchmark v2 --seeds 8 --variants clean rotated noisy --block-cadquery --score-workers 2 --json cadflash_out/fix_m3/v2_fix.json
```

| variant | success | clean success | median time | median `loop_ms` |
|---|---|---|---|---|
| clean | 48/48 | 48/48 | 823 ms | 518 ms |
| rotated | 48/48 | 48/48 | 1,122 ms | 604 ms |
| noisy | **48/48** | 46/48 | 5,529 ms | 2,592 ms |

Noisy flanges, primary IoU (against the noise-free part), seeds 0-7: 0.9991, 0.9967, 0.9969,
0.9968, 0.9969, 0.9963, 0.9901, 0.9947; seed 6 is `converged`. Their `total_ms` is 12.8 to 19.6 s,
still close to the 20 s budget (none exhausted in this run). Machine load during this run was not
logged; no other job of mine ran beside it. `flange` clean seed 6 is not `exact` (feature recall
0.8, the boss is missed) in this run and in the builder's `m3_B_v2.json`: it predates this fix.

**Clean median, same session, quiet machine.** CPU load read just before: 39% before the M2 run
(the end of the previous benchmark's scoring), 5% before the M3 run.

```
.venv/Scripts/python bench/bench_mesh.py --benchmark v2 --src cadflash_out/m2tree/src --seeds 8 --variants clean --block-cadquery --score-workers 2 --json cadflash_out/fix_m3/v2_m2_clean.json
.venv/Scripts/python bench/bench_mesh.py --benchmark v2 --seeds 8 --variants clean --block-cadquery --score-workers 2 --json cadflash_out/fix_m3/v2_m3_clean.json
```

| tree | success | exact | median time | median `total_ms` | median `loop_ms` | median `cleanup_ms` |
|---|---|---|---|---|---|---|
| M2 (`9a3988d`) | 48/48 | 36/48 | 758 ms | 636 ms | 474 ms | 11.7 ms |
| M3 (this tree) | 48/48 | 35/48 | 797 ms | 792 ms | 498 ms | 29.4 ms |

The 260 ms clean target is **not met** on a quiet machine: the M3 clean median is 797 ms, no
faster than M2 (758 ms) in the same session. The loop is about 500 ms of it in both trees.

**Dev loop time, quiet machine** (CPU 5% to 19% before the run, 19% after):

```
.venv/Scripts/python bench/bench_real.py --split dev --block-cadquery --tag fix_m3 --json cadflash_out/fix_m3/real_dev.json
```

Success 16/23, clean success 14/23, `bodies_extra` sum 2, budget exhausted 0/23. `loop_ms`
median **3,357 ms**, max 8,268 ms. The 800 ms target is **not met**, and the gap is not machine
load: the quiet-machine median is higher than the loaded medians above (2,436 to 2,945 ms), within
run-to-run variation of the programs found. The evidence for the load-independent part of the work
is the exact-judge count in the table above (median 127 calls per part in M2, 54 now, measured by
the builder with a scratch harness and not re-measured here). Where the time goes is in the
profile above (scan, cavity lookahead, voxel refinement); reaching 800 ms needs those cheaper, which
is M4 work.
