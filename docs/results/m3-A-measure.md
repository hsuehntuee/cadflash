# M3 package A-measure: residual kinds, benchmark columns, cleanliness time, mesh2cad on 40

Date: 2026-12-10. Machine: 13th Gen Intel Core i9-13900H laptop, Windows 11, Python 3.12.3,
numpy 2.1.3. Five other packages were building and testing on the same machine during every
measurement here, so every time below is provisional; the CPU load is given with each.

## What was built

| File | What |
|---|---|
| `src/cadflash/track_a/residual_kinds.py` | contract K15: `classify_residual(program, target_mesh, hints=None, max_regions=8)` and `kind_volumes`; the rules are in the module docstring |
| `bench/bench_real.py` | per row `peak_mb`, `residual_kinds`, `residual_kind_volumes`, `iou_without_kind`, `bodies`, `budget`, `budget_exhausted`, `stage_ms`; summary: volume per kind, files where a kind is largest, failing files a kind would lift, budget-exhausted count, peak memory; `--check-exports`, `--reference-json`, `--no-residual-kinds`; `--no-run` rescoring rebuilds a pruned `model.stl` from `program.json` the way `convert` writes it |
| `bench/_worker.py` | `RssSampler`: resident memory of the worker sampled every 20 ms (psutil) |
| `bench/check_exports.py` | the second process of `--check-exports`: STEP (CadQuery read-back) and OpenSCAD (render) against the kernel volume |
| `src/cadflash/track_a/cleanliness.py` | bounded report (no trimesh or scipy import, numpy face pairs and hulls), `deadline=` keyword with `truncated`, `bodies_extra` against the target's bodies (decision 0038) |
| `bench/cleanliness_cases.py`, `bench/bench_cleanliness.py` | cases, timing on the real dev results (warm and cold), snapshot write and check |
| `tests/data/cleanliness_snapshot.json` | counts frozen before the change: 48 generated programs (`a_mesh_v2` clean, seeds 0 to 7) and the out-of-family dev programs |
| `bench/baselines/run_mesh2cad.py` | `--real all`, dev cache reused, STEP and script deleted after scoring |
| `bench/select_real.py` | the sampling rule for a larger real set; `--self-test`; no network code |
| `tools/make_results.py` | M3 sections: headline with budget and memory, multi-body row, residual kinds, export checks, cleanliness time, mesh2cad on 40, README numbers block |
| tests | `test_residual_kinds.py` (13), `test_cleanliness.py` (41, snapshot included), `test_bench_real.py` (32) |

## Commands and numbers

### 1. Residual kinds on the dev files

Two runs. (a) The M2 programs of the lead's run of all 40 files, rescored with the M3 columns
(no cadflash run; the dev files only):

    python bench/bench_real.py --split dev --no-run --tag lead_m2_all --reference-json cadflash_out/bench/real_v0_all.json --json cadflash_out/bench/m3_A_rescore_lead_m2_dev.json

The exact IoU of all 23 files is within 0.002 of `cadflash_out/bench/real_v0_all.json` (max
difference 0.0002); success 11/23, clean success 7/23, as in the M2 table.

(b) The tree as it stood at 15:30 (other packages' edits in progress), with the export check:

    python bench/bench_real.py --split dev --block-cadquery --check-exports --reference-json cadflash_out/bench/real_v0_all.json --json cadflash_out/bench/m3_A_real_dev.json

Success 16/23, clean success 12/23, median exact IoU 0.9746, median / p90 / max time
4,448 / 8,394 / 10,660 ms, budget exhausted 0/23 (all 23 runs report a budget), worker peak
memory median 250 MB, max 412 MB. CPU 76% and memory 70% used at the end of the run.

Dev residual-kind table. Volume share = the kind's share of all residual volume of the 23 files;
largest = files where it is the kind with the most volume; lifts = failing files (exact IoU
< 0.97) whose IoU would reach 0.97 if that kind's regions were not there.

| Kind | (a) M2 programs: mm^3 | share | largest | lifts (of 12) | (b) tree: mm^3 | share | largest | lifts (of 7) |
|---|---|---|---|---|---|---|---|---|
| prismatic | 3,096.6 | 11.6% | 2 | 2 | 1,382.9 | 6.8% | 0 | 0 |
| cone | 1,377.7 | 5.1% | 2 | 0 | 656.8 | 3.2% | 1 | 0 |
| curved | 5,635.8 | 21.0% | 3 | 3 | 5,488.9 | 26.9% | 2 | 2 |
| small_features | 13,447.3 | 50.2% | 15 | 7 | 10,734.4 | 52.6% | 18 | 4 |
| thin_wall | 3,236.5 | 12.1% | 1 | 0 | 2,159.0 | 10.6% | 2 | 0 |
| extra_body | 13.4 | 0.05% | 0 | 0 | 0.0 | 0% | 0 | 0 |
| unknown | 0.0 | 0% | 0 | 0 | 0.0 | 0% | 0 | 0 |

Reading: half of the residual volume is `small_features`, i.e. regions thinner than
`min_feature` whose bounding faces are all axis or wall faces: skins along faces the program
placed slightly off, not missing geometry. Removing them alone would lift 7 of the 12 failing M2
dev files (4 of the 7 failing files of the current tree) to 0.97. Geometry the operation set cannot
make (`cone` + `curved`) holds 26% (M2) and 30% (tree) of the volume and is the largest kind in 5
and 3 files; `curved` lifts `thingi_145331`, `thingi_37272` and `thingi_77335` (M2). `unknown` is
0%, so the stretch target (at most 30%) holds on both runs. Per-file tables:
`python tools/make_results.py --out cadflash_out/results/m3_numbers.md`.

### 2. Export checks (`--check-exports`) on the dev results of run (b)

`step_rel_err` and `scad_rel_err` = |volume - kernel volume| / kernel volume, kernel at 256
segments. The run blocks CadQuery, so the STEP is written by `export.export_step` in the check
process (`step_source: export_step`), outside the timed runs.

- STEP: 23/23 within 0.1% with valid solids, max `step_rel_err` 2.1e-4 (`thingi_46529`).
- OpenSCAD 2021.01: 23/23 within 0.5% and closed (no open edge), max `scad_rel_err` 1.3e-3
  (`thingi_46529`). 7 of 23 are not `is_watertight` for trimesh: each has edges of four triangles
  (`scad_shared_edges` 1 to 67), where two pieces of the solid touch along an edge and OpenSCAD
  writes one edge; on the M2 programs (`cadflash_out/bench/m3_A_real_dev_m2head.json`) 8 of 23.
  Not a volume error; a cleanliness question for packages D and E (see requests).

### 3. Cleanliness report time on the dev results

The report on the 23 M2 dev programs (`--runs` default: `real_v0/lead_m2_all`), input in the
output frame, result mesh given, as `bench_real.py` calls it.

| | Command | Median | Worst | CPU load |
|---|---|---|---|---|
| before, warm | `python bench/bench_cleanliness.py --real-dev --json cadflash_out/bench/m3_A_cleanliness_dev_before.json` | 178 ms | 1,041 ms (`thingi_145331`) | 25 to 38% |
| before, cold | `... --real-dev --cold --json cadflash_out/bench/m3_A_cleanliness_dev_cold_before.json` | 2,936 ms | 4,747 ms | 39 to 44% |
| after, warm | `python bench/bench_cleanliness.py --real-dev --json cadflash_out/bench/m3_A_cleanliness_dev_after.json` | 84 ms | 518 ms (`thingi_145331`) | 88 to 95% |
| after, cold | `... --real-dev --cold --json cadflash_out/bench/m3_A_cleanliness_dev_cold_after.json` | 266 ms | 1,236 ms (`thingi_145331`) | 91% |

Cold = first call in a fresh process that imported cadflash but not trimesh or scipy, as inside
`convert`: most of the 14.6 s seen in one run was the import of trimesh and scipy on a loaded
machine; the report imports neither now. Target (<= 300 ms median, <= 2 s worst) met in both
modes, with the after numbers taken at a higher load than the before numbers.

Counts unchanged:

    python bench/bench_cleanliness.py --snapshot-check tests/data/cleanliness_snapshot.json --snapshot-real cadflash_out/bench/m3_A_cleanliness_snapshot_real.json

0 cases differ (48 generated, out-of-family dev, 23 real dev programs). The tests
`test_counts_equal_the_snapshot_on_generated_clean_seeds` and
`test_counts_equal_the_snapshot_on_out_of_family_dev_programs` check the committed part.

### 4. mesh2cad on all 40

    python bench/baselines/run_mesh2cad.py --real all --json cadflash_out/bench/mesh2cad_real_v0_all.json

mesh2cad 0.40.0, one cold command per file, dev results from the cache of `--real dev`:

| Split | STEP written | Success (IoU >= 0.97) | Median IoU | Median wall | Script written |
|---|---|---|---|---|---|
| dev (23) | 23/23 | 22/23 | 0.9971 | 32.9 s | 5/23 |
| test (17) | 16/17 | 16/17 | 0.9988 | 115.8 s | 0/17 |
| all (40) | 39/40 | 38/40 | 0.9987 | 51.5 s | 5/40 |

`thingi_85860` (test): no output. `thingi_98163` (test) failed in the first run when the session
ended and was rerun alone by the same command (52.2 s, IoU 0.9989). The baseline's STEP and
script files are deleted after scoring (the folder holds 40 `result.json`, 169 KB).

### 5. Sampling rule

    python bench/select_real.py --self-test

exit 0; funnel on the synthetic table of 3,003 rows: licence 1,510, bodies 1,013, triangles 490,
aspect 442, not in `real_v0` 441, axis+wall share 148 (+1 pending), selected 40. The script has
no network import (tested).

### 6. Reproducing the M2 dev rows

Scoring reproduces them exactly (section 1a: 23/23 within 0.002). A live run of the M2 head
(`--src cadflash_out/m2_head/src`, `m3_A_real_dev_m2head.json`) gave 19/23 within 0.002: the
M2 `--res auto` pass policy skips passes by elapsed time, and on the loaded machine it skipped
different passes (`thingi_69264`: the 128 pass was skipped, 0.9728 against 0.9807). That is a
property of the M2 search under load, not of the benchmark.

### 7. Tests

    python -m pytest -q tests/track_a/test_residual_kinds.py tests/track_a/test_cleanliness.py tests/track_a/test_featurematch.py tests/track_a/test_meshgen.py tests/track_a/test_bench_ood.py tests/track_a/test_bench_real.py tests/track_a/test_baselines.py

162 passed. `python tools/lint_local.py` on the owned files: 0 findings; the Python 3.10 syntax
check on them: 0 findings. Full suite (`python -m pytest -q`, machine shared with the other
packages): one failure, `tests/track_a/test_frontend_m3.py::test_time_budget_exhausted_on_a_dense_part_still_writes_outputs`
(package C; a 2 s budget took 5.7 s wall under load); no failure in a file of this package.

## Requests to other packages

- C-frontend (`cli.py`): write `unexplained.regions[].kind` from
  `cadflash.track_a.residual_kinds.classify_residual(program, target, hints={"min_feature": mf})`
  (guarded import; the function returns `[]` without manifold3d and never raises).
- C-frontend: pass `deadline=` to `cleanliness_report` when the run's budget is set (the keyword
  exists now; the report then says `truncated: true`).
- D-kernel / E-cleanup: 7 of 23 dev results contain pieces that touch along an edge
  (`scad_shared_edges` > 0 in `cadflash_out/bench/m3_A_real_dev.json`); a `convert` result
  should probably fuse or separate them.

## Not done

- `featurematch.py`, `metrics.py`, `meshgen.py` and their tests were not changed (nothing in this
  package needed it).
- `run_mesh2cad.py` does not retry a file whose runner failed within one run; the rerun is the
  same command (the cache skips the finished files).
- No residual-kind table on the test split: cadflash is not run on the test files by this package.
