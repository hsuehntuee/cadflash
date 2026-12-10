# M3 package C (front end): whole file, `partial`, time budget, finish once, pass policy, memory

Date: 2026-12-10. Plan: `docs/plan-m3.md` (sections 2, 3, 5, 6); decisions 0038, 0039.

**Load caveat.** Every timing below was taken on the reference laptop (i9-13900H, Windows 11) while
the five other M3 packages were running their own jobs on it. The CPU load printed before each run
is given with it (`(Get-CimInstance Win32_Processor).LoadPercentage`, or the `load` field the
benchmark writes). Timings are provisional; the lead re-measures after the merge. Accuracy numbers
depend on the other packages' files as they stood during the run (search, clean-up, kernel and
residual classifier were all being edited at the same time).

## What was built

| File | What |
|---|---|
| `src/cadflash/track_a/cli.py` | `--body whole\|largest\|each` (K17; `all` alias of `each`), status `partial` (K14), the K9 additions, `--time-budget` (K18) with a `_Budget` deadline, the loop stopped between decisions (`_Recorder`) and the deadline passed to the policy (K16), to `simplify.cleanup_program` and to `cleanliness.cleanliness_report` when they accept it; passes measured only (no files), finish stages run once on the kept pass (`env.complete_finish`) and the trace's `run.end` patched afterwards; acceptance of the read-back `model.stl` against the whole file; residual kinds (K15) written into `unexplained.regions`; optional stages after the acceptance started only when the budget holds their cost; one printed line when the budget ran out; the fallback pass at 64 after a pass at the top of the ladder removed. |
| `src/cadflash/track_a/env.py` | `prepare_mesh(body="whole")` with `MAX_BODIES = 8`, debris below `0.5 * min_feature` left out of the search target and counted (`dropped_small`), `PreparedMesh.score_mesh` (the whole file in the same frame); `split_bodies` on the union-find of `labels.graph_components`; `MeshToCadEnv.finish` split into `measure_only` (a pass) and `complete_finish(deadline=...)` (the kept pass), degrading snap first and clean-up second; `exact_of` memoises the exact IoU per program; snap bounded by its own deadline (`SNAP_MAX_S`) and scored in the window where the trial differs (`_WindowScore` on `VoxelExecutor.execute_window`); `_exact_residual` (K6 with plain booleans and the cached target, no `ExactJudge` for one call); `release()` of a finished pass; the executor's prefix cache bounded in bytes (`EXECUTOR_CACHE_BYTES = 120e6`). |
| `src/cadflash/track_a/align.py` | `oriented_box_rotation`: a numpy oriented bounding box (extreme points, candidate normals from face directions, principal axes and a Fibonacci sphere, smallest rectangle per normal, local refinement). M2 called trimesh's `bounding_box_oriented`, which imported trimesh, networkx and shapely. |
| `tests/track_a/test_frontend_m3.py` | 25 tests: two-, three-, nine-body and debris meshes in every body mode, K9 keys, budget exhausted on a dense part with outputs and a wall-time bound, no budget, deadline in the policy and the recorder, finish degrading in order, the printed line, `--help`, finish once (one export for two passes, valid trace), trace patch, window score equal to the full replay, snap deadline, memo, release, executor cache bound, residual kinds against the whole file, oriented box against trimesh's, no trimesh import on a non-prismatic part. |
| `tests/track_a/mesh_fixtures_b.py` | `three_boxes`, `nine_cubes`, `box_with_debris`. |
| `tests/track_a/test_cli.py`, `test_frontend_m2.py` | M2 tests changed for the new defaults (below). |

`voxelize.py`, `stl_io.py`, `test_align.py`, `test_voxelize.py` and `test_frontend_m1.py` are unchanged.

## Contract additions (K9, K14, K17, K18) as written

`summary.json` (single file, `--body whole` or `largest`):

- `bodies: {"n", "converted", "mode", "dropped_small"}` always; with `volumes_mm3` and `triangles`
  per body (first 32), and `selected` for `--body largest`.
- `exact_iou`: the read-back `model.stl` against the whole file as loaded (aligned frame).
- `exact_iou_converted`: against the converted bodies only, present when bodies were left out of
  the search target (`largest` on a multi-body file, more than 8 bodies, or debris dropped).
- `status`: `partial` when bodies other than debris were left out (`largest` on a multi-body file,
  more than 8 bodies); `converged` only at `exact_iou >= 0.97` against the whole file; a run
  stopped by its budget keeps the status its IoU gives.
- `budget: {"seconds", "exhausted", "stage"}`; `stage` is the first stage cut (`loop`, `passes`,
  `snap`, `cleanup`, `cleanliness`, `unexplained`, `residual_kinds`, or `bodies` for `each`), and
  `stages` lists all of them when more than one was cut. `config.time_budget` repeats the seconds.
- `unexplained.regions[]`: the output of `residual_kinds.classify_residual` (K15) against the whole
  file, each with `kind`, when the module is importable and the budget allows.
- `timings` gains `readback_ms`, `finish_ms`, `cleanliness_ms`, `unexplained_ms`,
  `residual_kinds_ms`. `export_ms` is now snap + parameter table + export + exact IoU + read-back,
  once per run (M2: every pass, plus the read-back).

`--body each` (alias `all`): one folder per body as in M2; the top `summary.json` has `bodies` as
the K9 dict, `bodies_list` (M2's per-body list, renamed because `bodies` is now the K9 dict),
`exact_iou` of the union of the bodies' `model.stl` against the whole file, `exact_iou_bodies`,
`budget` and `total_ms`. Each remaining body gets an equal share of what is left of the budget;
bodies the budget no longer reaches are not converted and the top status is `partial`.

`run_mesh2cad(..., body="whole", time_budget=20.0, pass_budget_ms=6000.0)`. M2's keyword
`time_budget_ms` (the pass budget of `--res auto`) is renamed `pass_budget_ms`, because
`time_budget` is now the run's budget in seconds (K18).

## Tests

```
.venv/Scripts/python -m pytest -q tests/track_a/test_align.py tests/track_a/test_voxelize.py tests/track_a/test_cli.py tests/track_a/test_frontend_m1.py tests/track_a/test_frontend_m2.py tests/track_a/test_frontend_m3.py
```

`test_frontend_m3.py` alone: 25 passed in 19.3 s. The other five files with
`-m "slow or not slow"`: 136 passed in 166.6 s (load not recorded; other packages running).
Whole suite, `.venv/Scripts/python -m pytest -q` on the shared tree at the end: 1197 passed,
126 deselected (`slow`), 459 s (other packages running).

### Every changed M2 test

| Test | Change | Why |
|---|---|---|
| `test_cli.py::test_register_adds_convert_alias_and_optional_commands` | expects `body == "whole"`, `time_budget == 20.0`, and `--body all` still parsed | decision 0038 (new default), 0039 (budget), `all` kept as alias |
| `test_cli.py::test_run_mesh2cad_keeps_positional_contract` | expects `body` default `"whole"`, `time_budget` default 20.0 and keyword-only | contracts K17, K18 |
| `test_frontend_m2.py::test_body_largest_and_all` -> `test_body_whole_largest_and_all` | default run now converts both bodies (`converted == 2`, `converged` against the whole file); `largest` is `partial` with `exact_iou_converted > 0.999`; the `all` top summary has `bodies_list` (was `bodies`) and `bodies.mode == "each"` | K9 reuses the key `bodies` for the dict; K14 `partial` |
| `test_frontend_m2.py::test_no_second_pass_beyond_the_time_budget` | keyword `time_budget_ms` -> `pass_budget_ms` | `time_budget` is the K18 budget in seconds |
| `test_frontend_m2.py::test_high_first_pass_falls_back_to_base_resolution` -> `test_high_first_pass_has_no_fallback_pass` | one pass at 160, no pass at 64 | the fallback pass never won in M2's dev run (pass policy, below) |

## 1. Bodies (K17, K14, K9) and honesty on `multi`

```
.venv/Scripts/python bench/bench_mesh.py --benchmark v2 --seeds 8 --variants multi --block-cadquery --score-workers 2 --json cadflash_out/bench/m3_C_multi.json
```

Load 83% at the start. `multi: success 48/48, clean success 47/48, exact 18/48, median operations
6 (vs ideal +0), median time 1273 ms`; `self-report off by > 0.002 on 0/48; 'converged' but not a
success: 0`. M2: 0/48 success, 48 `converged` with a body missing. By family: 8/8 each;
`plate_slot_rounded` and `l_bracket` reach success with fewer operations than the ideal
(-4, -5 median), so their feature recall is low (0.67, 0.30): the whole-file target lets one
operation span both bodies' shared profile.

Regression on single-body parts:

```
.venv/Scripts/python bench/bench_mesh.py --benchmark v2 --seeds 8 --variants clean rotated --block-cadquery --score-workers 2 --json cadflash_out/bench/m3_C_v2_clean.json
```

Load 85% at the start. `clean: success 48/48, clean success 48/48, exact 35/48, median 665 ms`;
`rotated: success 48/48, clean success 48/48, exact 35/48, median 918 ms`; overall 96/96 and
96/96 clean; self-report off by > 0.002 on 0/96.

## 2. Real dev files: budget, finish stages, bodies

```
.venv/Scripts/python bench/bench_real.py --split dev --block-cadquery --tag c_dev1 --json cadflash_out/bench/m3_C_real_dev_try1.json
```

(copied to `cadflash_out/bench/m3_C_real_dev.json`; `--tag` only names the output folder.) Load
48.5% (`cpu_percent_1s` in the JSON), memory 75% used.

| Measure | M2 (plan section 2, `m2-C-frontend.md`) | This run |
|---|---|---|
| success / clean success | 11/23 / 7/23 | 16/23 / 13/23 |
| median exact IoU | 0.9688 | 0.9745 |
| self-report off by > 0.002; `converged` below 0.97 | 0; 0 | 0; 0 |
| `total_ms` median / p90 / max | 4,174 / 6,430 / 10,737 (and up to 89 s in the lead's all-40 run) | 4,559 / 11,388 / 15,363 |
| `export_ms` median / max | about 1,300 / 15,800 | 315 / 906 |
| snap / read-back / clean-up / cleanliness median (max) ms | | 237 (646) / 33 (115) / 249 (953) / 80 (749) |
| budget exhausted | (no budget) | 0/23 |
| worker peak RSS median / max | not measured | 239 / 449 MB |
| rows with `bodies` from summary.json | | 23/23 (all `n: 1, converted: 1, mode: whole`) |

The success count is mostly other packages' work (search, clean-up); the front end's share is
the acceptance against the whole file and finish stages that no longer change a pass's result.

`export_ms` is snap + parameter table + export + exact IoU + read-back, once per run. What cut it
from M2: the finish stages run once (M2 snapped, cleaned, exported and read back every pass);
the snap has its own deadline (`SNAP_MAX_S = 0.25 s` for the voxel-guarded pass, the exact
re-check after it is memoised) and skips candidates equal to the action; the exact IoU of a
program already measured (pass, snap check, clean-up guard) is not measured again.

## 3. Time budget (K18)

`--time-budget SECONDS`, default 20, 0 = none, covering `run_mesh2cad` from loading to
`summary.json` (the one-off imports and STEP excluded). How it acts, in order:

1. The loop's deadline is the budget minus a reserve (`max(0.5 s, 15%)`, at most half, plus 1.5 s
   per 100k target triangles, the reserve at most 60%). The policy gets it (K16) when it accepts
   `deadline`; `_Recorder` also stops the loop at the next decision when the last decision would
   end past it (any policy). Either sets `budget.stage = "loop"`.
2. A further `--res auto` pass is not started when its expected time (last pass scaled by
   `(res/prev)^2`) passes the loop deadline (`passes`).
3. Finish stages, fixed order: the snap is skipped first (needs the reserve of the later stages,
   the clean-up's and one boolean), then the clean-up (`deadline` passed to `cleanup_program`
   when it accepts it). Parameter table, export, read-back acceptance always run.
4. After the acceptance, the cleanliness report, the exact residual boxes and the residual kinds
   are started only when the budget holds 3, 2.5 and 4 times the measured read-back boolean
   (the residual falls back to the voxel estimate).
5. `summary.json`, `model.stl`, `program.json`, `trace.jsonl` are always written; one line is
   printed: `time budget: 20 s used up (cut: loop, ...); the outputs were written; --time-budget 0 removes the limit`.

Test `test_time_budget_exhausted_on_a_dense_part_still_writes_outputs`: a dense generated part
(`make_mesh_sample(102, "plate_holes", "dense")`), budget 2 s; asserts the outputs exist,
`budget.exhausted` with a stage name, and wall time <= 1.25 x budget + 1 s.

**Known overrun (request to package E).** In the memory run of section 5 (two jobs of mine and
the other packages' jobs at once, load about 90%), `thingi_37272` reported `total_ms` 22,535 with
the default budget: the loop stopped at 17.0 s as designed, then `cleanup_program` received a
deadline about 1.4 s ahead and spent 3,701 ms, all in its `merge` stage, with `evals: 0` and
`log["deadline"] = True` (`summary.cleanup.stage_ms`). The clean-up's first stage does not check
the deadline before its first exact boolean. Request: in `simplify.py`, check `hard_deadline`
before starting `merge` (and inside its candidate loop before each kernel call), so that a
clean-up given less than its expected stage cost returns the program unchanged. In the
benchmark run of section 2 (load 48%) no file exceeded 15.4 s.

## 4. Pass policy of `--res auto`

The first resolution comes from the thinnest wall (two voxels across it, ladder 64/96/128/160, as
M2). A further pass one step up runs when the exact IoU is below 0.97 or the voxel IoU exceeds it
by more than 0.01, within 6 s of the first pass and within the budget, at most 3 passes. M2 also
ran a pass at 64 after a first pass at 160; in M2's dev run that pass ran 4 times and was kept
0 times (`m2-C-frontend.md`, section 2), so M3 drops it.

Dev (the run of section 2, from each `summary.json`):

| Measure | Value |
|---|---|
| first resolution 64 / 96 / 128 / 160 | 7 / 4 / 2 / 10 |
| kept resolution 64 / 96 / 128 / 160 | 6 / 3 / 4 / 10 |
| files with 1 / 2 / 3 passes | 21 / 1 / 1 |
| a later pass kept | 2 of 2 (`69264` 0.9700 -> 0.9741; `77335` 0.9460 -> 0.9475 -> 0.9520) |
| a later pass turned a failure into a success | 0 (`69264` was already at 0.970003) |

Generated parts, seeds 0 to 7 of every family (48 per variant), one process, default options:

```
.venv/Scripts/python cadflash_out/c3/pass_stats.py clean noisy dense multi
```

(a loop over `make_mesh_sample(seed, family, variant)` and `run_mesh2cad(..., step=False)`
reading `passes` and `budget` of each result; the script is not committed.) Load 90% at the start.

| Variant | first res 64/96/128/160 | passes 1/2/3 | later pass kept | later pass made a success | budget exhausted |
|---|---|---|---|---|---|
| clean | 48/0/0/0 | 48/0/0 | 0 | 0 | 0 |
| noisy | 38/2/1/7 | 42/5/1 | 5 | 0 | 12 |
| dense | 48/0/0/0 | 47/1/0 | 1 | 0 | 3 |
| multi | 39/9/0/0 | 46/2/0 | 2 | 0 | 0 |

One pass is the usual case (21/23 dev, 183/192 generated). A later pass, when it runs, is kept
in 10 of 11 cases and raises the IoU, but turned no failure into a success here; it stays because
it is bounded by the 6 s pass budget and the run's deadline. The 12 noisy runs that exhausted the
budget ran with the machine at about 90% load; the lead's idle re-measure decides whether noisy
parts need the loop changes of package B.

## 5. Memory

Peak RSS of one `run_mesh2cad(path, out, step=False)` per file, each in a fresh child process
sampled every 20 ms with psutil (`peak_mb`), and Windows' `peak_wset`:

```
.venv/Scripts/python cadflash_out/c3/peak_rss.py cadflash_out/c3/peak_rss.json <the 23 dev files> cadflash_out/c3/dense/*.stl
```

(the child is `sys.path.insert(0, "src"); ...; run_mesh2cad(sys.argv[1], sys.argv[2], step=False)`
with a sampling thread; dense parts are `make_mesh_sample(seed, family, "dense")` for
(100, flange), (101, plate_holes), (102, block_pocket_boss), 222,720 / 124,928 / 180,224
triangles.) Load about 90% (a second job of mine and other packages' jobs), so `total_ms` here is
longer than in section 2.

| File | peak RSS MB | peak working set MB | status | exact IoU | total_ms |
|---|---|---|---|---|---|
| `thingi_107066` | 278 | 284 | approximate | 0.9331 | 5871 |
| `thingi_107068` | 94 | 96 | converged | 0.9900 | 1517 |
| `thingi_129107` | 99 | 106 | converged | 0.9849 | 4728 |
| `thingi_145331` | 188 | 188 | approximate | 0.8206 | 19635 |
| `thingi_153951` | 296 | 297 | converged | 0.9791 | 18606 |
| `thingi_190249` | 53 | 53 | converged | 0.9862 | 3554 |
| `thingi_265592` | 51 | 51 | converged | 0.9872 | 1854 |
| `thingi_37272` | 115 | 118 | approximate | 0.9640 | 22535 |
| `thingi_40631` | 321 | 321 | approximate | 0.9522 | 18933 |
| `thingi_42839` | 175 | 178 | converged | 0.9745 | 11685 |
| `thingi_43780` | 197 | 197 | converged | 0.9923 | 9315 |
| `thingi_46529` | 166 | 166 | converged | 0.9706 | 8927 |
| `thingi_497408` | 202 | 207 | approximate | 0.8992 | 5518 |
| `thingi_57854` | 54 | 54 | converged | 0.9950 | 1242 |
| `thingi_59492` | 147 | 151 | converged | 0.9986 | 2546 |
| `thingi_65002` | 248 | 258 | converged | 0.9716 | 5927 |
| `thingi_65004` | 307 | 308 | converged | 0.9795 | 8217 |
| `thingi_69264` | 131 | 135 | converged | 0.9743 | 5034 |
| `thingi_70921` | 343 | 349 | approximate | 0.9511 | 10580 |
| `thingi_709758` | 128 | 128 | approximate | 0.8018 | 5909 |
| `thingi_77335` | 136 | 140 | approximate | 0.9501 | 5578 |
| `thingi_85826` | 103 | 105 | converged | 0.9935 | 2446 |
| `thingi_91223` | 55 | 55 | converged | 0.9881 | 785 |
| dense (100, flange) | 243 | 250 | converged | 1.0000 | 9656 |
| dense (101, plate_holes) | 148 | 157 | converged | 1.0000 | 5514 |
| dense (102, block_pocket_boss) | 157 | 168 | converged | 1.0000 | 4544 |

All 26 are at or below 349 MB, under the 1.2 GB target and the 600 MB stretch. No exceptions.

The same measurement with the M2 tree (`git archive 9a3988d`, `CADFLASH_SRC` pointing at it) on
the three largest dev files and the largest dense part: `thingi_70921` 676 MB, `thingi_40631`
610 MB, `thingi_65004` 541 MB, dense flange 297 MB (this tree: 343, 321, 307, 243).

What held the memory, and what changed:

- **Prefix grids of the voxel executor.** `VoxelExecutor` keeps 96 prefix grids by default; at
  160^3 one bool grid is 4.1 MB, so up to 393 MB per pass, and M2 kept every pass's env (and its
  executor) alive until the end of the run. Now the cache size follows `EXECUTOR_CACHE_BYTES =
  120e6` (24 to 96 grids), a finished pass is `release()`d before the next starts, and the passes
  that were not kept are dropped before the finish stages.
- **The undo stack** of each env (one grid per step): `release()` keeps only the last state.
- **trimesh objects** in the front end: the oriented box (non-prismatic parts) no longer builds a
  trimesh object (and no longer imports trimesh: 4,453 ms for M2's `align_mesh` on an icosphere in
  a fresh process with the import, 920 ms now, load about 90%).
- The 1.5 to 2.6 GB of plan section 2 were seen in benchmark workers that converted many files in
  one process; one `convert` of M2 measured 297 to 676 MB here. [E] The difference is memory
  kept across files by the worker (allocator high-water mark, module caches), not one run.

## 6. Cold `convert --no-step`

```
.venv/Scripts/python bench/bench_cold.py --block-cadquery --json cadflash_out/bench/m3_C_cold.json
```

Load 63% at the start, 32% at the end: `cold convert: median 2335 ms over 12/12 parts (min
1528.8, max 4915.1)`; slowest family `block_pocket_boss` (4,915 / 4,370 ms). Target (median
<= 1.0 s, slowest family <= 1.5 s) **not met** in this state of the tree and machine. An empty
`python -c pass` took 241 ms and `import numpy` 529 ms during the same period (normally a small
fraction of that), so load explains part of it. Where the rest goes, one cold run each:

| Part | in-process total_ms | of which loop / clean-up / export | one-off imports | wall |
|---|---|---|---|---|
| `plate_holes` seed 0 | 877 | 612 / 31 / 51 | 273 | 2,241 ms |
| `block_pocket_boss` seed 0 | 3,986 | 390 / 3,341 / 75 | 242 | 5,184 ms |

- The slowest family is decided by the clean-up (package E): 3.3 s on a clean 3-operation part,
  under no deadline pressure (20 s budget). Request to E: bound the clean-up of short programs.
- `python -X importtime`: `importlib.metadata` costs 253 ms cumulative, imported by
  `mesh_kernel._module_version` (package D) to read manifold3d's version. Request to D: call
  `importlib.metadata.version` only when the attribute check fails (the version is only needed
  for the error message).
- This package's share: imports of `env` 51 ms, `voxelize` 17 ms, `align` 14 ms cumulative; the
  front-end stages (load, align, voxelize, hints) 75 to 107 ms; export 46 to 75 ms. The preload
  imports nothing the run would not import anyway.

## 7. Requests to other packages

| Package | File | Request |
|---|---|---|
| E | `simplify.py` | Check the caller's deadline before the `merge` stage's first exact boolean and between its kernel calls (3.7 s spent past a 1.4 s deadline on `thingi_37272`); bound the clean-up of short programs (3.3 s on clean `block_pocket_boss` seed 0). |
| D | `mesh_kernel.py` | In `_module_version`, import `importlib.metadata` only when the attribute check fails (253 ms of every cold command). |
| B | `search_policy.py` | none required; the deadline (K16) is passed when accepted and also enforced between decisions by the caller. |

## Done criteria, as checked here

| Criterion | Result |
|---|---|
| The six owned test files pass | yes (25 + 136 passed, commands above) |
| `convert --help` shows `--body {whole,largest,each}` (whole default, `all` alias) and `--time-budget` default 20 | yes (`test_convert_help_body_and_time_budget`) |
| `multi` >= 44/48, no `converged` below 0.97 | 48/48; 0 |
| two-body `largest` test (partial, bodies dict, IoU below 0.97, `exact_iou_converted`) and default `whole` | yes (`test_two_bodies_largest_is_partial_and_whole_is_the_default`) |
| budget exhausted on a dense part, outputs written, wall <= 1.25 x budget + 1 s | yes (`test_time_budget_exhausted_on_a_dense_part_still_writes_outputs`) |
| real dev: bodies per row, no `total_ms` over 20,000, median `export_ms` <= 400, max <= 4,000 | 23/23 rows with bodies; max 15,363; 315; 906 (load 48.5%). Under about 90% load one run reached 22,535 (section 3, clean-up overrun) |
| peak RSS per dev file and a dense part, all <= 1.2 GB | yes, max 349 MB |
| `a_mesh_v2` clean and rotated 96/96 | 96/96 |
| no change outside owned paths; no home-directory path | yes (`grep` of the owned files for user and drive names: none) |

## Lead follow-up: round outlines in the oriented-box fallback (2026-12-10)

Package B traced `a_mesh_v2` noisy `flange` seed 6 (IoU 0.9525, `approximate`) to this package's
oriented box: on a round outline the box's angle about the flange axis is set by the noise (41
degrees here, 16 with trimesh's box in M2), and the search result depends on that angle. Added
`align.round_axis`: when one box axis has a round outline (bounding-rectangle area ratio over a
0-90 degree sweep below 1.02), `align_mesh` takes the smallest rotation that puts that axis on its
nearest axis and keeps the input's angle about it, as the one-direction case already did.
`summary.json`'s align info gains `obb_round_ratio` and `obb_round_axis`. Test:
`test_round_outline_keeps_the_input_angle_about_its_axis` in `test_frontend_m3.py`. Result:
noisy 48/48 on seeds 0-7 (numbers and command in `m3-B-search.md`, "Lead follow-up").
