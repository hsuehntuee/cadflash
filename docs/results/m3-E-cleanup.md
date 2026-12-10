# M3 package E-cleanup: extra bodies, near-coincident faces, deadline, shorter tables, kernel safety

Date: 2026-12-10. Machine: the reference laptop. Five other packages ran jobs on it while this
package was built; the final benchmark run below started at 7% and ended at 1% CPU load
(`Win32_Processor.LoadPercentage`, read before and after the run), but other jobs may have run in
between, so every timing is provisional. Counts are not affected by load, except where the
search or the clean-up stops on a time budget (both do).

## What was built

| file | what |
|---|---|
| `src/cadflash/track_a/simplify.py` | `cleanup_program(..., deadline=None)` (contract K18); stages `merge, bodies, unify, drop, small, order, tidy`; local exact evaluation; batched unify; overlap moves; written-result check; kernel-safe booleans |
| `src/cadflash/track_a/params.py` | shorter tables: polygon points by level, faces that coincide follow, rect sides hang from faces, equal dimensions shared (`_share_equal`) |
| `tests/track_a/test_cleanup_m3.py` | 42 tests (deadline, bad solids, bodies, unify, guard budget, local evaluation, parameter tables) |
| `tests/track_a/test_simplify.py`, `test_params.py`, `test_edit_cli.py` | updated; edit on a program with two disjoint bodies |

`annotate.py` and `edit_cli.py` are unchanged; `cadflash edit --list/--set` works on several
disjoint bodies as it is (test `test_edit_two_disjoint_bodies`).

### The clean-up pass, M3 changes

- **Deadline.** `deadline` is an absolute `time.perf_counter()` value. Past it nothing new is
  started, the best program so far is returned and `log["deadline"]` is `True`; a deadline already
  past returns the input unchanged. The pass's own budget is now `auto_time_budget_ms(n_ops, dirt)`
  = 60 ms + 5 ms per operation + 150 ms per defect estimated on the operations (near faces,
  slivers), at most 1,150 ms; the stages get 80% of it and the final checks the rest; drop, order
  and tidy together get at most 30%. When the bodies stage sees an extra body it may take 300 ms
  more (within the 1,150 ms limit and the caller's deadline).
- **Bodies** (now before unify). Uses the M2 candidates (join by moving a face, remove the
  additions that only make the body, shorten, lengthen a cut). Pieces of no volume (zero-thickness
  shells left by the booleans) are not counted as bodies. A stage whose changes add a body is
  undone from its last change back (up to four changes), not as a whole.
- **Unify.** In order: (1) faces closer than 2e-3 mm (rounding of the search's numbers) set to one
  value that a program file stores exactly, in one batch; (2) vertices of nearly identical polygons
  snapped; (3) all near clusters as one change, halved when refused (three levels); (4) a face of an
  addition that lies just inside another addition is moved through it (flush with its far face, or
  1.05 x `min_feature` deep) instead of onto its near face, because two additions whose faces only
  touch are separate bodies in manifold3d; (5) the M2 cluster-by-cluster loop. Polygon edges that
  are parallel to an axis within 4e-5 (the cleanliness report counts them as parallel) are faces.
  Values are stored as the program file writes them (4 decimals), and a rect keeps a moved side
  exact after that rounding (an odd width moves the other side out by 1e-4).
- **Faster guard.** A change of a few faces is evaluated locally: only the operations that meet a
  box around the change are built, clipped to it, and intersected with the target clipped to it;
  the IoU follows from the volumes of the last evaluated program (exact up to floating point; a
  test compares it with the whole boolean on caps, rect sides, polygon vertices, cut caps and
  holes). Boxes larger than 25% of the part's box use the whole boolean. Action keys and
  validation are memoised for the pass (they were a third of the time).
- **Written result.** Once per pass the result is exported as `model.stl` would be (exporter mesh,
  float32 STL, read back with trimesh defaults) and compared with the input: more bodies, or an IoU
  more than the budget below the input's (as built, or as written when the input itself reads back
  lower), falls back to the last stage snapshot that passes, else to the input.
- **Guard budget.** `simplify_budget` (1e-3) and the 0.97 floor for successes are kept, each less a
  reserve of 1e-5 for the difference between the guard's solid and the scored written file.
- **Kernel safety.** Every exact boolean goes through `_checked`: operands validated with
  `mesh_kernel.solid_ok` (package D, K19) and a local check, volumes through
  `mesh_kernel.checked_volume`; a missing, empty or invalid solid raises `_KernelSkip`, the stage is
  skipped with a note and the pass returns a valid program (tests with `None`, empty and invalid
  solids in the bodies, unify and drop stages, and an invalid target that falls back to the voxel
  guard). A fault inside native code cannot be caught; this prevents what can be known beforehand.

## Commands

```
.venv/Scripts/python -m pytest -q tests/track_a/test_simplify.py tests/track_a/test_annotate.py tests/track_a/test_params.py tests/track_a/test_edit_cli.py tests/track_a/test_cleanup_m3.py
.venv/Scripts/python bench/bench_real.py --split dev --block-cadquery --tag e_cleanup --json cadflash_out/bench/m3_E_real_dev.json
```

The per-file table comes from `cadflash_out/bench/m3_E_real_dev.json` and the run folders
(`cadflash_out/bench/real_v0/e_cleanup/<file>/`): `program_raw.json` (the loop's program, before
the clean-up) and `program.json` (after), both scored with the kernel against the aligned input,
and the cleanliness report of each written as `model.stl` would be (the benchmark's own rule). M2
columns are the dev rows of `cadflash_out/bench/real_v0_all.json`. The `--tag` only names the
output folder (other packages wrote to the default one at the same time).

Owned tests: 163 passed, 6 deselected (slow), 30 s. Full suite (`pytest -q`, tree as it stood
with the other packages' work in progress): 1205 passed, 126 deselected, 411 s.

## Results (dev, 23 files; final run, 98.5 s)

| measure | M2 | M3 (this run) | done criterion |
|---|---|---|---|
| successes that are not clean | 4 | **1** (`thingi_153951`, one near pair) | <= 1: met |
| extra bodies, sum over 23 rows | 18 | **3** (`thingi_37272` 2, input returned; `thingi_497408` 1) | |
| near-coincident pairs, sum over 23 rows | 34 | **22** | <= 9: **not met** |
| M2 successes that fail now | | 0 (15 successes, M2 11) | none: met |
| clean-up time median / max (`cleanup_ms`) | about 200 ms / 1.2 s (task brief) | **181 / 1,207 ms** | <= 200 / <= 1,500: met |
| median `n_params` over the 23 rows | 49 | **20** (41%) | <= 60% of M2 (29.4): met |
| largest IoU loss of the pass (kernel, before -> after) | | 9.9e-4 (`thingi_69264`, 0.98180 -> 0.98082) | <= 1e-3: met |
| `deadline` reached | | 0 of 23 | |

Per file. Dirt is `bodies_extra / near pairs`; "raw" is the loop's program before the pass (its
parameters counted with the M3 table); IoU before/after are the kernel's, "scored" is the
benchmark's `exact_iou` of `model.stl`; loss = before - after.

| file | success | clean | dirt M2 | dirt raw | dirt after | params M2 | params raw | params after | ops | IoU before | IoU after | scored | loss | ms | budget ms | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| thingi_107066 | n | y | 0 / 0 | 0 / 6 | 0 / 0 | 72 | 33 | 25 | 14 -> 14 | 0.93308 | 0.93448 | 0.93448 | -1.4e-03 | 805 | 1150 |  |
| thingi_107068 | y | y | 0 / 0 | 0 / 0 | 0 / 0 | 24 | 11 | 11 | 4 -> 4 | 0.99000 | 0.99000 | 0.99000 | +0.0e+00 | 58 | 80 |  |
| thingi_129107 | y | y | 0 / 16 | 0 / 0 | 0 / 0 | 47 | 9 | 9 | 4 -> 4 | 0.98488 | 0.98488 | 0.98488 | +0.0e+00 | 49 | 80 |  |
| thingi_145331 | n | y | 0 / 8 | 0 / 1 | 0 / 0 | 134 | 21 | 19 | 8 -> 8 | 0.81941 | 0.82059 | 0.82059 | -1.2e-03 | 501 | 850 |  |
| thingi_153951 | y | n | 4 / 1 | 0 / 14 | 0 / 1 | 65 | 34 | 27 | 15 -> 14 | 0.97958 | 0.98345 | 0.98345 | -3.9e-03 | 752 | 1150 |  |
| thingi_190249 | y | y | 1 / 0 | 1 / 0 | 0 / 0 | 13 | 11 | 12 | 3 -> 3 | 0.98971 | 0.98971 | 0.98970 | -8.0e-12 | 202 | 225 |  |
| thingi_265592 | y | y | 0 / 0 | 0 / 0 | 0 / 0 | 29 | 17 | 17 | 4 -> 4 | 0.98720 | 0.98720 | 0.98720 | +0.0e+00 | 29 | 80 |  |
| thingi_37272 | n | n | 0 / 0 | 2 / 10 | 2 / 10 | 92 | 33 | 33 | 16 -> 16 | 0.96414 | 0.96414 | 0.96385 | +0.0e+00 | 1207 | 1150 | written check: input returned (see below) |
| thingi_40631 | y | y | 0 / 0 | 0 / 1 | 0 / 0 | 99 | 34 | 34 | 24 -> 24 | 0.97356 | 0.97356 | 0.97356 | -2.7e-07 | 441 | 780 |  |
| thingi_42839 | y | y | 0 / 2 | 0 / 2 | 0 / 0 | 39 | 25 | 24 | 6 -> 6 | 0.97460 | 0.97454 | 0.97454 | +6.4e-05 | 86 | 390 |  |
| thingi_43780 | y | y | 0 / 0 | 0 / 0 | 0 / 0 | 42 | 27 | 27 | 7 -> 7 | 0.99227 | 0.99227 | 0.99226 | +0.0e+00 | 40 | 95 |  |
| thingi_46529 | n | n | 0 / 3 | 0 / 1 | 0 / 1 | 81 | 18 | 18 | 20 -> 20 | 0.96928 | 0.96928 | 0.96928 | +0.0e+00 | 122 | 160 |  |
| thingi_497408 | n | n | 1 / 1 | 1 / 6 | 1 / 1 | 122 | 26 | 22 | 13 -> 13 | 0.89841 | 0.89880 | 0.89880 | -3.9e-04 | 356 | 1150 |  |
| thingi_57854 | y | y | 0 / 0 | 0 / 0 | 0 / 0 | 17 | 7 | 7 | 3 -> 3 | 0.99501 | 0.99501 | 0.99501 | +0.0e+00 | 10 | 75 |  |
| thingi_59492 | y | y | 0 / 0 | 0 / 0 | 0 / 0 | 28 | 20 | 20 | 4 -> 4 | 0.99862 | 0.99862 | 0.99862 | +0.0e+00 | 28 | 80 |  |
| thingi_65002 | y | y | 0 / 0 | 0 / 1 | 0 / 0 | 47 | 21 | 21 | 10 -> 10 | 0.97195 | 0.97176 | 0.97176 | +1.9e-04 | 206 | 260 |  |
| thingi_65004 | y | y | 0 / 0 | 0 / 6 | 0 / 0 | 76 | 48 | 40 | 14 -> 12 | 0.97799 | 0.97937 | 0.97937 | -1.4e-03 | 590 | 1030 |  |
| thingi_69264 | y | y | 3 / 1 | 2 / 0 | 0 / 0 | 49 | 13 | 13 | 7 -> 7 | 0.98180 | 0.98082 | 0.98082 | +9.9e-04 | 181 | 245 |  |
| thingi_70921 | n | n | 8 / 1 | 0 / 17 | 0 / 9 | 96 | 54 | 47 | 19 -> 19 | 0.94851 | 0.94902 | 0.94909 | -5.1e-04 | 1010 | 1150 |  |
| thingi_709758 | n | y | 0 / 1 | 0 / 0 | 0 / 0 | 67 | 40 | 39 | 18 -> 18 | 0.80093 | 0.80093 | 0.80093 | -3.2e-08 | 137 | 150 |  |
| thingi_77335 | n | n | 1 / 0 | 0 / 2 | 0 / 0 | 57 | 15 | 14 | 6 -> 6 | 0.95151 | 0.95114 | 0.95115 | +3.7e-04 | 251 | 390 |  |
| thingi_85826 | y | y | 0 / 0 | 0 / 0 | 0 / 0 | 19 | 9 | 9 | 4 -> 4 | 0.99381 | 0.99381 | 0.99381 | +0.0e+00 | 27 | 80 |  |
| thingi_91223 | y | y | 0 / 0 | 0 / 0 | 0 / 0 | 42 | 8 | 8 | 1 -> 1 | 0.98792 | 0.98792 | 0.98792 | +0.0e+00 | 27 | 65 |  |

Sums over the 23 files, before -> after the pass: extra bodies 6 -> 3, near-coincident pairs
67 -> 22 ("raw" is counted the benchmark's way on `program_raw.json` exported as `model.stl`
would be; "after" is the benchmark's own cleanliness row).

Guard losses: no file lost more than 9.9e-4 (the budget is 1e-3 less 1e-5); every success stayed
at or above 0.97. Six files gained more than 1e-4 of IoU (unify snaps faces onto mesh-hint planes;
the overlap moves; operations found redundant removed).

Parameters: the median over the 23 rows went from 49 (M2) to 20 (this run, cleanliness
`n_params`). `thingi_107066` 72 -> 25 for 14 operations, `thingi_65004` 76 -> 40 for 12. Test
`test_param_table_reproduces_generated_solids_exactly`: on the 48 generated programs of seeds 0-7,
`apply_params(p, build_param_table(p))` and the annotated table give the kernel volume of `p` within
1e-9 relative.

## What did not work, and why the near-pair target is missed

- **Near pairs: 22 against a target of 9.** Two files hold 19 of them.
  `thingi_70921` (a failing enclosure, IoU 0.949): its pairs are faces 0.25 to 0.5 mm apart on large
  walls and plates (a plate bottom 0.26 mm above the side walls' bottom edges, for example). Setting
  either face onto the other costs more IoU than the budget allows; with no time limit at all the
  pass reaches 12 pairs from 19 on the same input, so this is the accuracy budget, not time. The
  search would have to place those faces (package B).
  `thingi_37272`: the pass removed both extra bodies and all 10 pairs (kernel IoU 0.96414 ->
  0.96431), but the result written as float32 STL and read back has one body instead of three and
  IoU 0.96028: faces that now coincide exactly read back as a different solid (volume +474 mm^3).
  The new written-result check catches this and returns the input, so the file keeps its dirt.
  Earlier runs on the same code (with other search results) gave 13 to 16 pairs.
- **Run-to-run variation.** The loop's programs change between runs (other packages' work and
  time budgets), so the raw dirt changes too: over the eight benchmark runs made while this package
  was tuned, the sum of near pairs after the pass ranged from 13 to 24 and the successes that are
  not clean from 1 to 4 (the code changed between runs). The table above is the last run, not the
  best.
- **Slanted near pairs** (parallel slanted edges of two different profiles, 1e-5 to 3e-4 mm
  apart, e.g. `thingi_153951` [1, 3], `thingi_497408` [8, 10]) are not handled: the vertices are
  4-decimal numbers, so two slanted edges can only be made exactly collinear in special cases.
  Only nearly identical polygons (vertices within 2e-3 mm) are snapped.
- **Batch check of bodies before evaluation** (counting the bodies of every batched candidate)
  cost about 60 ms per count on the larger files and was removed; the stage-end check with partial
  undo replaces it.
- **Time under load.** With other jobs on the machine (60% to 100% CPU), the same inputs took
  about 1.5 to 2 times longer [E] (scratch runs of the pass on frozen inputs, not recorded) and the
  dirt left after the pass grew, because unify stops on its budget.

## Requests to other packages

- **D-kernel (export):** a program whose additions have exactly coinciding faces can be exported
  (`_exact_solid_mesh`, float32 STL, trimesh read-back) as a solid with another body count and
  volume (`thingi_37272` after unify: kernel 100,489 mm^3 and 3 bodies as built vs 100,963 mm^3 and
  1 body as read back). The clean-up now refuses such results, which keeps dirt in.
- **B-search:** most dirt left on real files is faces 0.1 to 0.5 mm apart on large walls of failing
  files (`thingi_70921`), which the clean-up cannot move within its accuracy budget.
- **C-frontend:** `cleanup_program` accepts `deadline` (K18); `log["iou_written"]` gives the IoU
  of the written result when the pass changed the program (it can save the read-back).

## Lead follow-up after verification (2026-12-10): the misses are accepted

A fresh dev run on a quiet machine (CPU 5% to 19%) after the lead's `align.py` fix, which changes
no dev file's frame:

```
.venv/Scripts/python bench/bench_real.py --split dev --block-cadquery --tag fix_m3 --json cadflash_out/fix_m3/real_dev.json
```

| measure | this run | done criterion |
|---|---|---|
| near-coincident pairs, sum over 23 rows | **25** (`thingi_70921` 12, `thingi_37272` 10, `thingi_153951` 1, `thingi_497408` 1, `thingi_65002` 1) | <= 9: **not met** |
| successes that are not clean | **2** (`thingi_153951`, `thingi_65002`, one near pair each) | <= 1: **not met** |
| M2 successes that fail now | 0 (16 successes) | none: met |
| `bodies_extra`, sum | 2 | |
| `cleanup_ms` median / max | 192 / 1,267 ms | <= 200 / <= 1,500: met |

The verifier's run gave the same 25 and the same two files. Both criteria are missed and the miss
is accepted for M3 rather than fixed:

- 22 of the 25 pairs are on two failing files (above: faces 0.25 to 0.5 mm apart that the pass
  cannot move within its IoU budget on `thingi_70921`, and the read-back refusal on `thingi_37272`).
  Without them the sum would be 3; that is a statement about where the dirt is, not a result.
- `thingi_153951`: two cut polygons with parallel 45-degree edges 7e-5 mm off one line (op 1's
  vertex `[-36.0781, -21.7102]` against op 3's edge; one 1e-4 mm step would make them collinear).
  This is the slanted case described above; the pass only snaps nearly identical polygons.
- `thingi_65002`: an added rect on XZ ending at z = -17.73 against the main profile's z = -18.0,
  0.27 mm apart (below `min_feature` 0.41 mm). Whether the mesh has that step was not checked.
- The count changes between runs (1 to 4 unclean successes over the builder's runs), because the
  loop's programs change.
