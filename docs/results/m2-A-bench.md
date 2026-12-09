# M2 package A-bench: measuring instruments and phase 0

Date: 2026-12-09. Machine: 13th Gen Intel Core i9-13900H, Windows 11, Python 3.12.3, numpy 2.1.3.
**All timing figures in this file are provisional**: six other packages were running tests,
benchmarks and training on the same machine (at times it ran out of memory, see section 6). The
lead re-measures after the merge. Accuracy and count figures do not depend on load, except where
section 6 says a run was repeated.

"M1 code" is `git archive 1f6367f src` extracted to `cadflash_out/m1_src/src` (checked identical
to the commit). "This tree" is the shared working tree at the time of the run, with the other
packages' unfinished work in it.

## 1. What was built

| Path | What |
|---|---|
| `src/cadflash/track_a/cleanliness.py` | contract K1: `default_min_feature`, `cleanliness_report`, `format_cleanliness` (decision 0025). Effects of every step are computed exactly from 2D cross-sections of the prisms (manifold3d `CrossSection`), not by rebuilding the part once per step |
| `src/cadflash/track_a/featurematch.py` | feature recall and precision (decision 0020): hole, boss, pocket, fillet; kind, axis, box and size within max(0.1 mm, 1%) |
| `src/cadflash/track_a/meshgen.py` | new variants `coarse` (16-segment circles), `dense` (about 200k triangles), `holes` (2% of faces deleted), `multi` (two bodies); `clean`, `rotated`, `noisy` unchanged (tested) |
| `bench/bench_real.py`, `bench/_worker.py`, `bench/real_split.json` (lead's) | benchmark `real_v0`; pipeline in a worker subprocess with `--src`, `--block-cadquery`; `--split test`/`all` refused without `--i-am-the-lead` |
| `bench/bench_mesh.py`, `bench/bench_mesh_v2.py` | `a_mesh_v1` unchanged; `--benchmark v2` runs `a_mesh_v2` |
| `bench/ood_parts_dev.py`, `bench/ood_parts_test.py`, `bench/ood_build.py`, `bench/bench_ood.py` | out-of-family set: 22 dev parts (the 14 M1 probe parts + 8) and 22 held-out parts, built with manifold3d, each with a feature list |
| `bench/baselines/run_mesh2cad.py`, `bench/baselines/run_potrace.py`, `bench/bench_b.py --potrace` | external baselines (decision 0030), each run as a separate process |
| `bench/bench_cold.py` | cold-command time (`convert --no-step`, falls back to `mesh2cad`) |
| `bench/bench_cleanliness.py` | cost of the cleanliness report on a 12-operation program |
| `bench/make_notice.py`, `NOTICE` | attribution of all 40 real files; the two CC0 copies |
| `tests/data/real/thingi_65002.stl`, `thingi_65004.stl` | CC0, re-encoded as binary STL (49,884 and 73,384 bytes) |
| `tools/make_results.py` | writes `cadflash_out/results/README_numbers.md` from the JSON files |
| `tests/track_a/test_{cleanliness,featurematch,meshgen,bench_ood,bench_real,baselines}.py` | tests of this package (3 carry the `real` marker; see section 7) |

## 2. Commands and phase-0 numbers

### 2.1 `real_v0` dev on the M1 code (reproduces plan section 2.2)

    python bench/bench_real.py --split dev --src cadflash_out/m1_src/src --block-cadquery --baseline mesh2cad --json cadflash_out/bench/real_v0_dev_m1.json

- **success 7/23, clean success 3/23, median operations 11**, median in-process time 429 ms
  (STEP excluded; provisional).
- 23/23 files within 0.002 of the lead's exact IoU (largest difference 0.0001).
- Phase-0 cell "real dev: successes that are clean": **3 of 7** (`thingi_190249`, `265592`,
  `59492`). The other four have dirt 6, 2, 4 and 1.
- Defects on the 23 dev results: 57 near-coincident face pairs, 33 extra bodies (on 7 files),
  9 redundant operations, 4 sliver operations, 0 tiny operations.
- Honesty: the run's own IoU differs from the exact score by more than 0.002 on 23/23 files
  (more than 0.02 on 15); 3 runs say `converged` below 0.97.
- exact IoU >= 0.95 / >= 0.90: 11/23 / 15/23; median exact IoU 0.9473; tight (>= 0.995) 0/23.

### 2.2 `a_mesh_v2` on the M1 code

    python bench/bench_mesh.py --benchmark v2 --seeds 8 --src cadflash_out/m1_src/src --score-workers 3 --json cadflash_out/bench/a_mesh_v2_m1.json

Finished in 6 min 53 s (benchmark wall time 412 s). 336 parts (6 families x 8 seeds x 7 variants).

| Variant | Success | Clean success | Exact | IoU >= 0.999 | Feature recall / precision (mean) | Median ops (vs ideal) | Median time ms |
|---|---|---|---|---|---|---|---|
| clean | 48/48 | 48/48 | 29/48 | 36/48 | 0.719 / 0.774 | 4 (+0) | 102 |
| rotated | 48/48 | 48/48 | 29/48 | 36/48 | 0.719 / 0.774 | 4 (+0) | 100 |
| noisy (vs truth) | 42/48 | 25/48 | 0/48 | 0/48 | 0.309 / 0.306 | 4 (+0) | 325 |
| coarse | 48/48 | 47/48 | 17/48 | 24/48 | 0.685 / 0.729 | 4 (+0) | 91 |
| dense | 48/48 | 48/48 | 29/48 | 36/48 | 0.719 / 0.774 | 4 (+0) | 954 |
| holes | 48/48 | 48/48 | 29/48 | 36/48 | 0.719 / 0.774 | 4 (+0) | 103 |
| multi | 46/48 | 43/48 | 19/48 | 24/48 | 0.624 / 0.709 | 6 (+0) | 123 |
| overall | 328/336 | 307/336 | 152/336 | | | 4 (+0) | 119 |

- Phase-0 cell "`a_mesh_v2` clean and rotated: clean success": **96/96**. The M1 code already
  meets the hard target (>= 92/96) on the generated parts; the parts' programs are short and
  their features are well separated. The cleanliness gap is on real meshes (2.1).
- Honesty on `a_mesh_v2` (self-report off by more than 0.002): clean 4/48, rotated 5/48,
  noisy 47/48, coarse 12/48, dense 4/48, holes 4/48, multi 18/48; `converged` but not a
  success: 2 (both `multi`).
- `noisy` against the input: 33/48 (the M1 report's figure); against the truth 42/48 here
  (the M1 report printed 40/48 with `a_mesh_v1`'s scoring; the inputs are the same, the run
  here is in the worker subprocess; not investigated further). Ground truth below 0.97 against
  the input: 1/48.
- The time column is the in-process call in the worker with CadQuery importable and STEP time
  removed; it is lower than the M1 report's 239 ms because the STEP stage is excluded.

### 2.3 `a_mesh_v1` (regression gate)

    python bench/bench_mesh.py --seeds 8 --variants clean rotated --json cadflash_out/bench/a_mesh_v1_check.json
    python bench/bench_mesh.py --seeds 8 --variants clean rotated --src cadflash_out/m1_src/src --json cadflash_out/bench/a_mesh_v1_m1.json

- This tree: **96/96** (clean 48/48, rotated 48/48), median 1,586 / 2,193 ms (provisional).
- M1 code: **96/96**, median 247 / 254 ms.
- The tree's in-process time is six to nine times the M1 code's in the same hour. I did not
  look into which package's work causes it; it is for the lead's merge check.

### 2.4 Cold command

    python bench/bench_cold.py --src cadflash_out/m1_src/src --block-cadquery --json cadflash_out/bench/cold_m1.json
    python bench/bench_cold.py --json cadflash_out/bench/cold_tree.json

- M1 code, `python -m cadflash mesh2cad` (CadQuery hidden): median **3,459 ms** over 12 parts
  (3,206 to 3,679). M1 report: 3.2 to 3.5 s.
- This tree, `python -m cadflash convert --no-step`: median 1,996 ms (1,546 to 3,489).

### 2.5 Cleanliness report cost (contract K1)

    python bench/bench_cleanliness.py --json cadflash_out/bench/cleanliness_speed.json

12-operation program, median of 21 calls: **35.8 ms** without a target, **55.9 ms** with the
target mesh, 45.9 ms with the target and the result mesh. All under 60 ms in this run; under
heavier load earlier the same program took 67 to 98 ms. On the 23 real dev results (programs of
3 to 32 steps, real target meshes) the median was 52 ms and the largest 254 ms. About half of the
cost is manifold3d evaluating the program's solid once (for faces, bodies and sliver triangles);
passing `result_mesh` skips it.

### 2.6 Out-of-family set

`bench/ood_parts_dev.py` has 22 parts (the 14 of `a_ood_v0`, meshes unchanged, plus 8);
`bench/ood_parts_test.py` has 22 held-out parts. All are watertight single solids (test). I did
not run the M1 code on the set: `bench_ood.py` runs in-process and imports the cleanliness module,
which the M1 tree does not have. The plan's M1 figures for the probe (16/16 inside the operation
set, crossing holes 8 operations) stand.

## 3. Baselines (decision 0030)

    python bench/baselines/run_mesh2cad.py --real dev --timeout 600 --script-timeout 300 --json cadflash_out/bench/mesh2cad_real_v0_dev.json
    python bench/baselines/run_mesh2cad.py --generated --seeds 8 --timeout 600 --script-timeout 300 --json cadflash_out/bench/mesh2cad_a_mesh_v2_clean.json
    python bench/bench_b.py --seeds 8 --levels 0 1 2 --potrace --json cadflash_out/bench/b_potrace.json

mesh2cad 0.40.0, default options, one cold command per file (times provisional):

| Benchmark | Tool | Success (IoU >= 0.97) | Median IoU | Output | One solid | Script written | Median script parameters / our operations | Median time |
|---|---|---|---|---|---|---|---|---|
| real_v0 dev | mesh2cad | 22/23 | 0.9971 | 23/23 | 21/23 | 5/23 | 23 parameters | 32.9 s (cold) |
| real_v0 dev | cadflash, M1 code | 7/23 | 0.9473 | 23/23 | 16/23 | 23/23 | 11 operations | 0.43 s (in-process) |
| a_mesh_v2 clean (48) | mesh2cad | 48/48 | 1.0000 | 48/48 | 48/48 | 34/48 | 12 parameters | 11.5 s (cold) |
| a_mesh_v2 clean (48) | cadflash, M1 code | 48/48 | 1.0000 | 48/48 | 48/48 | 48/48 | 4 operations | 0.10 s (in-process) |

mesh2cad wins accuracy on the real dev files by a wide margin. Its STEP is exact face by face on 13 dev files and a faceted hybrid on 10; 4 of its STEP files
are not valid solids for the exact kernel and are scored with voxel IoU (marked in the per-file
table). Its parametric script came out for 5 of 23 real
files ("not supported yet" messages for the rest). Its scripts' parameter counts on real files
range from 18 to 624.

potrace (potracer 0.0.4) on the Track B sketches, 8 seeds x 6 families per level:

| Level | Tool | Entities / truth | Closed-loop rate | Chamfer mm |
|---|---|---|---|---|
| 0 | potrace | 52.2 / 9.2 | 1.000 | 0.593 |
| 0 | cadflash | 9.2 / 9.2 | 1.000 | 0.039 |
| 1 | potrace | 66.9 / 9.2 | 1.000 | 0.592 |
| 1 | cadflash | 9.2 / 9.2 | 1.000 | 0.041 |
| 2 | potrace | 84.0 / 9.2 | 1.000 | 0.557 |
| 2 | cadflash | 9.2 / 9.2 | 0.993 | 0.105 |

potrace outlines the ink, so every stroke comes back as its two edges; its Chamfer distance
includes about half the stroke width.

## 4. The results table

    python tools/make_results.py

writes `cadflash_out/results/README_numbers.md` from 10 of the 14 JSON files it knows (the
missing ones are the lead's: `real_v0` all 40, `a_mesh_v2` on the merged tree, the
out-of-family dev and test runs). It refuses to write a file that contains an absolute path.

## 5. Current tree, for information only

    python bench/bench_real.py --split dev --json cadflash_out/bench/real_v0_dev.json

On the shared tree, late on 2026-12-09: success 11/23, clean success 6/23, median operations 9, median
time 3,777 ms (provisional); self-report within 0.002 on 23/23. This is other packages'
unfinished work and is not a result of this package.

## 6. What did not work, and caveats

- **Memory on the shared machine.** Several runs failed with `MemoryError` because other
  packages' jobs had used up the commit limit (1.5 to 2.6 GB per process): the first
  `a_mesh_v2` run (25 crashes, all `MemoryError`), one `a_mesh_v1` run of each tree, and four
  mesh2cad runs. Each was repeated when memory was free; the numbers above are from the clean
  repeats (no `MemoryError` in the final JSON files). The worker now retries a file twice after an
  out-of-memory error and records `memory_retries`.
- **The grep criterion of decision 0030 fails on frozen code.**
  `grep -rnE "import (potrace|potracer|mesh2cad)|from (potrace|potracer|mesh2cad)" src/` finds
  `src/cadflash/track_b/baseline.py` lines 138 and 148 (`import potrace`, M1 code under
  `track_b/`, which no M2 package may edit). `tests/track_a/test_baselines.py` checks everything
  else and has a strict xfail for that file, which turns into a failure once it is fixed. For the
  lead.
- **Feature match, two fixes found by phase 0.** A ground-truth pocket that overshoots the block
  was compared after clipping to the part's box, which is taller when a boss stands elsewhere: a
  pocket identical in effect was "missed". Cuts are now clipped to the material made before them.
  And an axis-aligned rectangular boss extruded along another axis of the same box was "missed";
  such boxes now match whatever their extrude direction. Both changes have tests. Remaining
  "exact" misses with IoU 1.0 are genuine re-decompositions (for example a stepped block split
  into other boxes), which decision 0020 counts as misses.
- **mesh2cad's script call** (`--cadquery`) timed out on 4 dev files: `thingi_40631` at 600 s
  (before the separate `--script-timeout` existed) and `42839`, `69264`, `70921` at 300 s. They
  count as "no script"; the STEP call finished on all of them.
- **Cleanliness on large real programs** exceeds 60 ms (up to 254 ms); the budget of contract K1 is
  met on the 12-operation program only.
- **Out-of-family set on the M1 code** was not run (2.6).

## 7. Tests

    python -m pytest -q tests/track_a/test_cleanliness.py tests/track_a/test_featurematch.py tests/track_a/test_meshgen.py tests/track_a/test_bench_ood.py tests/track_a/test_bench_real.py tests/track_a/test_baselines.py

The tests marked `real` skip when the real-mesh folder is absent; the two CC0 copies are used by
tests that always run.
