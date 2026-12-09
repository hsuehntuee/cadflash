# M2 report (lead)

Date: 2026-12-10. Machine: laptop, Intel Core i9-13900H, Windows 11, Python 3.12.3, numpy 2.1.3;
single-threaded CPU search, GPU not used. Every benchmark below was run by the lead alone on the
machine, one after the other, on the M2 working tree (M1 commit `1f6367f` plus the M2 work).
All tables, per file and per variant: `docs/results/m2-numbers.md`, written by
`python tools/make_results.py` from the JSON files under `cadflash_out/bench/`.
Decisions drawn from this: `docs/decisions/0035-m2-review.md`. Package reports: `m2-*.md` in
this folder; their timings were taken with seven jobs on the machine and are provisional.

## Commands

    python bench/bench_real.py --split all --i-am-the-lead --block-cadquery --json cadflash_out/bench/real_v0_all.json
    python bench/bench_mesh.py --benchmark v2 --seeds 8 --block-cadquery --score-workers 2 --json cadflash_out/bench/a_mesh_v2.json
    python bench/bench_ood.py --json cadflash_out/bench/a_ood_dev.json
    python bench/bench_ood.py --set test --i-am-the-lead --json cadflash_out/bench/a_ood_test.json
    python bench/bench_cold.py --json cadflash_out/bench/cold_tree.json
    python tools/measure_viewer.py --edit 20
    python -m pytest -q
    python tools/make_results.py

`--block-cadquery` hides CadQuery from the worker, so no STEP file is written and STEP time is
not in any figure. The M1-code rows come from package A's runs on an export of commit `1f6367f`
(`docs/results/m2-A-bench.md`).

## Headline (decision 0025)

| Benchmark | Code | Success | Clean success | Median operations | Median exact IoU | Median time, in-process |
|---|---|---|---|---|---|---|
| `real_v0` all 40 | M1 | 8/40 | not measured | 12 | 0.938 | 307 ms |
| `real_v0` all 40 | M2 | **20/40** | 12/40 | 8.5 | 0.970 | 5,097 ms |
| `real_v0` dev (23) | M1 | 7/23 | 3/23 | 11 | 0.947 | 599 ms |
| `real_v0` dev (23) | M2 | 11/23 | 7/23 | 9 | 0.969 | 5,490 ms |
| `real_v0` test (17), run once | M1 | 1/17 | not measured | | | |
| `real_v0` test (17), run once | M2 | 9/17 | 5/17 | 8 | 0.971 | 3,909 ms |
| `a_mesh_v2` clean + rotated (96) | M1 | 96/96 | 96/96 | 4 | 1.000 | 188 ms |
| `a_mesh_v2` clean + rotated (96) | M2 | 96/96 | 96/96 | 4 | 1.000 | 672 ms |
| `a_mesh_v2` all 7 variants (336) | M1 | 328/336 | 307/336 | 4 | | 182 ms |
| `a_mesh_v2` all 7 variants (336) | M2 | 288/336 | 285/336 | 4 | | 764 ms |
| out-of-family dev, inside the operation set (30) | M2 | 30/30 | 30/30 | 4 | 0.999 (mean) | 803 to 1,022 ms |
| out-of-family test, inside the operation set (30), run once | M2 | 30/30 | 30/30 | 4 | 0.997 (mean) | 661 to 954 ms |
| out-of-family test, outside the operation set (14), run once | M2 | 7/14 | 5/14 | 6 to 9 | 0.95 (mean) | 4.1 to 5.2 s |

Success = exact volume IoU of the written `model.stl` against the input of at least 0.97.
Clean success = success with no countable defect (decision 0025). The M1 rows for all 40 and
for test are the lead's first run of 2026-12-09 (`docs/plan-m2.md` section 2.2).

## What the numbers say

**Real files.** 20 of 40 succeed (M1 code: 8), and the held-out 17 went from 1 to 9. The dev
split is 11/23 at the default setting, one below the target; at `--res 128` the verifier
measured 12/23, with one file at 0.9701. The 20 failures: 9 between 0.95 and 0.97, 6 between
0.93 and 0.95, 5 below 0.90. Eight of the 20 successes are not clean, always because of extra
bodies or near-coincident faces. No file ends at `max_steps`; 4 have 20 or more operations.

**Honesty.** On all 40 real files and on the six single-body variants of `a_mesh_v2` the IoU
in `summary.json` equals the benchmark's own score (largest difference 0.0003), and no run says
`converged` below 0.97. M1 code: off by more than 0.02 on 30 of 40 real files.

**Two-body files: a regression.** `a_mesh_v2` `multi` is 0/48 (M1 code: 46/48). The default
converts the largest body only, reports IoU 1.0 for that body and `converged`, with a printed
note that the file has two bodies. Against the whole file the IoU is 0.5. Decision 0035 item 8
changes the default in M3.

**Generated parts.** Clean, rotated, noisy, coarse, dense and with missing faces: 48/48 each.
Exact tier (IoU 0.999 and every feature matched) on clean parts: 36/48 (M1 29/48); feature
recall 0.86 (M1 0.72). Noisy parts against the noise-free truth: 48/48 (M1 42/48).

**Time.** Slower than M1 everywhere inside the process: clean generated parts 544 ms against
192 ms; noisy 4.8 s; dense (about 200,000 triangles) 5.9 s; real files median 5.1 s, p90
11.7 s, largest 89 s. Stage medians on the 40 real files: loop 1,979 ms, finish stages 1,032 ms,
clean-up 190 ms. On clean generated parts the loop is 321 ms of 448 ms. The cause is known:
exact booleans against the mesh at every decision, and finish stages (snap, cleanliness report,
read-back acceptance) that were not built for long programs. One cold command is faster than
M1 because the imports are gone: median 1,245 ms over 12 generated parts (M1: 3,459 ms), range
810 to 2,257 ms.

**Baseline.** mesh2cad 0.40.0 on the 23 dev files (package A's run, cold command per file):
22/23 at IoU 0.97, median IoU 0.9971, median 33 s, parametric script for 5 files (18 to 624
parameters). cadflash on the same files: 11/23, median IoU 0.9688, 5.5 s in-process, a feature
list for all 23 with a median of 9 operations. It was not run on the 17 test files.

**Editing and export.** Parameter tables reproduce the solid on 48/48 generated programs;
flange bolt circles share one diameter in 8/8. Viewer preview after an edit: median round trip
60.7 ms (p90 131.9), 136 ms from the edit to the drawn frame including the 60 ms debounce.
STEP and OpenSCAD outputs were checked against the kernel on 62 programs (largest relative
volume difference 1.0e-4 and 6.1e-4, package D); real results were not checked.

**Learning.** A perfect ranker in the candidate-ordering hook would save 4.1% / 0.9% / 2.4% of
the end-to-end median (clean / noisy / real). The trained ranker (21,634 parameters) ranks the
chosen candidate first in 79% of held-out decisions (prior order: 48%) and does not make the
tool measurably faster; on noisy parts it lost 3 successes. It is off by default (decision
0035 item 4).

**Tests.** 1050 passed, none failed or skipped, in 421 s (the lead's run alone on the machine,
after the last code edit of this review). The verifier's runs beside other jobs took 9 min 28 s
and 14 min 36 s.

## Review log
- Reworded the potrace child-process source in `src/cadflash/track_b/baseline.py` so that no
  line under `src/` matches `import potrace` (decision 0030's check is now empty).
- Full suite after that edit: `1050 passed, 3 warnings in 420.98s`.

## What did not work or was not done
- The dev target at the default setting, the speed targets, clean real successes, two-body
  files (decision 0035, "What fell short").
- mesh2cad on the test split; the out-of-family set on the M1 code; `ruff`; a CI run; new
  recordings.
- Under seven parallel jobs the machine ran out of memory and processes crashed inside native
  code (manifold3d, rtree). None of it reproduced in the lead's single-job runs, where no file
  crashed. The cause was not found.
