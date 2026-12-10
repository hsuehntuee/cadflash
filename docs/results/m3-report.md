# M3 report (lead)

Date: 2026-12-11. Machine: laptop, Intel Core i9-13900H, Windows 11, Python 3.12.3, numpy 2.1.3;
single-threaded CPU search, GPU not used. Every benchmark below was run by the lead, one after
the other, on the M3 working tree (M2 commit `9a3988d` plus the M3 work). Desktop programs held
10 to 25% of the CPU during the runs; each JSON file records the load it saw. All tables, per
file and per variant: `docs/results/m3-numbers.md`, written by `python tools/make_results.py`
from the JSON files under `cadflash_out/bench/`. Decisions drawn from this:
`docs/decisions/0043-m3-review.md`. Package reports: `m3-*.md` in this folder; their timings
were taken with six jobs on the machine and are provisional.

## Commands

    python bench/bench_real.py --split all --i-am-the-lead --block-cadquery --check-exports --json cadflash_out/bench/real_v0_all.json
    python bench/bench_mesh.py --benchmark v2 --seeds 8 --block-cadquery --score-workers 2 --json cadflash_out/bench/a_mesh_v2.json
    python bench/bench_mesh.py --seeds 8 --variants clean rotated --json cadflash_out/bench/a_mesh_v1_check.json
    python bench/bench_ood.py --json cadflash_out/bench/a_ood_dev.json
    python bench/bench_ood.py --set test --i-am-the-lead --json cadflash_out/bench/a_ood_test.json
    python bench/bench_cold.py --json cadflash_out/bench/cold_tree.json
    python -m pytest -q
    python tools/make_results.py --out docs/results/m3-numbers.md

`--block-cadquery` hides CadQuery from the worker, so STEP time is in no figure; the STEP and
OpenSCAD checks of `--check-exports` run in a second process after the timed runs. The mesh2cad
rows come from package A's run (`docs/results/m3-A-measure.md`). The viewer timing was taken by
the verifier, not repeated by the lead (preview round trip under 150 ms in the median).

Order of events that matters for reading the tables: the `real_v0`, `a_mesh_v2`, `a_mesh_v1`
and out-of-family runs were made first. The lead then changed one thing in the clean-up (its
check of the written result no longer imports trimesh, decision 0043 item 2), added two tests,
reran the cold benchmark, the suite and the dev files. The cold figures below are after the
change; the test split was not run again.

## Headline

| Benchmark | Code | Success | Clean success | Median operations | Median exact IoU | Median time, in-process |
|---|---|---|---|---|---|---|
| `real_v0` all 40 | M2 | 20/40 | 12/40 | 8.5 | 0.970 | 5.1 s |
| `real_v0` all 40 | M3 | 24/40 | 21/40 | 7.5 | 0.974 | 2.9 s |
| `real_v0` dev (23) | M2 / M3 | 11/23 / 15/23 | 7/23 / 15/23 | 9 / 7 | 0.969 / 0.980 | 5.5 / 3.0 s |
| `real_v0` test (17), held out | M2 / M3 | 9/17 / 9/17 | 5/17 / 6/17 | 8 / 8 | 0.971 / 0.970 | 3.9 / 2.9 s |
| `a_mesh_v2` clean + rotated (96) | M2 / M3 | 96/96 / 96/96 | 96/96 / 96/96 | 4 / 4 | 1.000 | 0.67 / 0.55 s |
| `a_mesh_v2` noisy (48), against the noise-free part | M2 / M3 | 48/48 / 48/48 | 45/48 / 47/48 | 4 | 0.993 / 0.995 | 4.8 / 5.8 s |
| `a_mesh_v2` dense (48) | M2 / M3 | 48/48 / 48/48 | 48/48 / 48/48 | 4 | 1.000 | 5.9 / 5.1 s |
| `a_mesh_v2` two bodies in one file (48) | M2 / M3 | 0/48 / 48/48 | 0/48 / 47/48 | | 0.500 / 1.000 | 0.7 / 0.8 s |
| out-of-family, inside the operation set (30 dev, 30 test) | M3 | 30/30, 30/30 | 30/30, 28/30 | 3 to 4 | 0.998 to 0.999 (mean) | 0.9 to 1.8 s |
| out-of-family, outside the operation set (14 dev, 14 test) | M2 / M3 | 10/14, 7/14 / 10/14, 7/14 | | 6 | | 1.5 to 3.3 s |

## What the real-file run says

- **All 40:** IoU >= 0.95 on 31 files and >= 0.90 on 36 (M2: 29 and 35). Time median / p90 /
  max 2.9 / 6.0 / 9.2 s (M2: 5.1 / 11.7 / 89 s). The time budget stopped no run. Worker peak
  memory: median 296 MB, max 486 MB.
- **Held out:** 9/17 before and after. Gained: `thingi_44710`, `thingi_65561`,
  `thingi_735907`. Lost: `thingi_42638` (0.980 to 0.9665), `thingi_482738` (0.973 to 0.968),
  `thingi_85860` (0.983 to 0.967). The three successes that are not clean are all held-out
  files. The lead did not look further into the test files (decision 0043 item 5).
- **Dev:** no M2 success lost; gained `thingi_129107`, `thingi_40631`, `thingi_65002`,
  `thingi_91223`. A second run of the same tree gave 16/23 with 14 clean: `thingi_46529`
  moved from 0.9693 to 0.9706, and two files changed between clean and not clean. The largest
  IoU change between the two runs was 0.003.
- **Honesty:** the tool's own IoU differs from the benchmark's by more than 0.002 on 0 of 40
  files; no run says `converged` below 0.97.
- **Exports:** STEP within 0.1% and valid on 40/40 (worst 2.1e-4); OpenSCAD within 0.5% and
  closed on 40/40 (worst 1.3e-3). Ten OpenSCAD results have pieces that touch along an edge.
- **Residual by kind** (share of the summed residual volume of the 40 results):
  `small_features` 50%, `thin_wall` 20%, `curved` 19%, `cone` 7%, `prismatic` 4%, `unknown` 0.
  Largest kind per file: `small_features` 28, `curved` 6, `cone` 3, `thin_wall` 3.
- **Against mesh2cad 0.40.0 on the same 40 files:** mesh2cad reaches 0.97 on 38 (median IoU
  0.9987) in a median of 51.5 s per file and writes a parametric script for 5. cadflash
  reaches 0.97 on 24 in a median of 2.9 s and writes a feature list for all 40.

## Generated parts

All 336 parts of `a_mesh_v2` succeed. Exact (truth program recovered): clean 35/48, rotated
35/48, noisy 3/48, coarse 17/48, dense 33/48, holes 35/48, multi 18/48. Median times: clean 494,
rotated 691, noisy 5,833, coarse 398, dense 5,140, holes 487, multi 818 ms. The three slowest
noisy parts are flanges at 18.5 to 20.9 s; one of them is 0.9 s over the 20 s budget.

## Cold command

`python -m cadflash convert part.stl -o out --no-step`, 12 generated parts, one fresh process
each: median 1,593 ms, 1,134 to 2,499 ms, slowest family `flange` (M2: 1,245 ms; 2.2 s). Before
the lead's change the same benchmark gave a median of 2,691 ms and 6.1 s on `block_pocket_boss`,
measured at a higher load, so the two medians are not a clean pair. The clean pair is one part
in one session: in-process total 4,412 ms before, 778 ms after, of which the clean-up 3,712 ms
before and 69 ms after.

## Suite

Plain `python -m pytest -q`: 1148 passed, 184 deselected in 228 s before the lead's change;
1150 passed in 249 s after it (the machine was busier during that run). The slow tier was run
in full by the verifier (no failure, about 15 minutes); the lead reran the clean-up's files
with the slow tier (70 passed).

## Not confirmed

- CI: nothing has been pushed since the first, red run. The fixes are reasoned from its log.
- Idle timings: the machine was never below about 10% load during the lead's runs.
- The lead's change to the clean-up is covered by an equivalence test and a rerun of the dev
  files, not by a second run of the test split.
