# 0043. M3 review: what was built, what the numbers say, what changes

Status: accepted
Date: 2026-12-11

## Context
The six M3 packages (plan in `docs/plan-m3.md`) were built in one shared tree, verified, and
fixed once. The lead then ran, one at a time on the reference laptop: `real_v0` on all 40 files
with the export checks (the second run ever of the 17 test files, the first on M3 code),
`a_mesh_v2` with all seven variants, `a_mesh_v1`, the out-of-family dev and test sets, the
cold-command benchmark and the plain suite. Commands and discussion:
`docs/results/m3-report.md`. Every table: `docs/results/m3-numbers.md` (written by
`tools/make_results.py` from the JSON files).

The machine was not empty: desktop programs held 10 to 25% of the CPU during the runs, and the
load the benchmark recorded is in each JSON file. Counts do not depend on that. Times do, and
are given as measured.

## What was achieved against the plan

| Area | Metric | M2 | Hard target | M3, measured by the lead | |
|---|---|---|---|---|---|
| Honesty | `a_mesh_v2` `multi`: success; `converged` while a body is missing | 0/48; 48 | >= 44/48; 0 | 48/48; 0 | met |
| Honesty | tool's own IoU within 0.002 of the benchmark | all but `multi` | all | 0 of 40 real and 0 of 336 generated parts differ | met |
| Real | `real_v0` dev success | 11/23 | >= 15/23 | 15/23 (16/23 in two other runs of the same code) | met |
| Real | `real_v0` all 40 success | 20/40 | >= 26/40 | 24/40 | missed |
| Real | median exact IoU, all 40 | 0.970 | >= 0.975 | 0.974 | missed |
| Clean | all 40: successes that are not clean | 8 of 20 | at most 2 | 3 of 24 | missed by one |
| Speed | real, all 40: median / p90 / max | 5.1 / 11.7 / 89 s | <= 2.0 / 6.0 / 20 s | 2.9 / 6.0 / 9.2 s | median missed |
| Speed | `a_mesh_v2` clean / noisy / dense median | 544 / 4,835 / 5,895 ms | <= 260 / 1,500 / 1,500 ms | 494 / 5,833 / 5,140 ms | missed |
| Speed | cold `convert --no-step`: median; slowest family | 1,245 ms; 2.2 s | <= 1.0 s; <= 1.5 s | 1,593 ms; 2.5 s (after the lead's fix below) | missed |
| Speed | a run over its budget stops, says so, writes its outputs | no budget | always | budget exhausted on 0 of 40 real files; one generated noisy part took 20.9 s against 20 s | met but for 0.9 s on one part |
| Memory | peak of one conversion | 1.5 to 2.6 GB seen | <= 1.2 GB | worker peak median 296 MB, max 486 MB on the 40 real files | met |
| Residual | kind per region; volume by kind published | none | table | published; `unknown` is 0% | met |
| Regression | `a_mesh_v1` clean and rotated; `a_mesh_v2` clean and rotated clean success; noisy | 96/96; 96/96; 48/48 | unchanged | 96/96; 96/96; 48/48 | met |
| Regression | out-of-family, inside the operation set | 30/30 | 30/30 | 30/30 dev, 30/30 test | met |
| Export | STEP and OpenSCAD against the kernel on real results | generated only | 0.1% / 0.5% | 40/40 and 40/40; worst 2.1e-4 and 1.3e-3 | met |
| Baseline | mesh2cad on all 40 | 23 dev | all 40 | 38/40 at 0.97, median IoU 0.9987, script for 5/40, median 51.5 s | met |
| Search | a ranker cannot change the result | changed 3 of 48 | identical programs | identical with a reversed and a random ranker (slow test) | met |
| Release | CI green; lint clean | red | green | not known: nothing was pushed yet | open |
| Release | hero GIF with the edit scene; examples regenerated | M1 recordings | done | done | met |
| Suite | plain `pytest -q` | 421 s | <= 300 s | 1150 passed in 228 to 249 s; 184 tests in the slow tier | met |

Other measured facts:

- **Held-out files did not improve.** Test split: 9/17 in M2 and 9/17 in M3. Three files were
  gained and three lost. The three lost ones went from 0.973 to 0.983 down to 0.9665 to 0.9679:
  each now sits within 0.004 of the bar. On the dev split, which the builders could see, no M2
  success was lost and four were gained. All 40: IoU >= 0.95 on 31 (M2: 29), >= 0.90 on 36
  (M2: 35).
- **The result changes between runs of the same code.** Three runs of the final tree on the
  dev files (two by the lead, one by the verifier) gave success 15, 16 and 16 of 23 and clean
  success 15, 14 and 15. Eight files changed their IoU by up to 0.003 between the two lead runs,
  and two changed between clean and not clean. The pass
  policy, the time budget and the clean-up's own budget all read the wall clock.
- **Residual volume by kind, all 40** (share of the summed residual volume):
  `small_features` 50%, `thin_wall` 20%, `curved` 19%, `cone` 7%, `prismatic` 4%, `unknown` 0%.
  Of the 16 failing files, explaining one kind alone would lift to 0.97: `small_features` 10,
  `curved` 5, `cone` 3, `thin_wall` 1, `prismatic` 1.
- Near-coincident face pairs: 21 on dev (M2: 34; package target 9, missed), 44 on all 40.
  Extra bodies on all 40: 3 (M2 dev alone: 18).
- Parameters per real result: median 21 (M2 dev: 49). Operations: median 7.5 (M2: 8.5).
- Stage medians on all 40: loop 2,108 ms (M2: 1,979), clean-up 166 ms, export 199 ms.
- Exact judgements per dev part fell from 127 to 54 (builder B, counted), and the loop got no
  faster: the time is in the voxel scan, refinement and lookahead at resolution 160.
- Out-of-family, outside the operation set (test): 7/14 as in M2.

## What fell short

1. **The gain on real files is on the files we tuned on.** 24/40 instead of 26/40, and the
   held-out count did not move. 40 files, 17 of them unseen, cannot tell a general improvement
   from fitting 23 files.
2. **The result is not reproducible to the file.** A benchmark whose count moves by one or two
   between runs of the same code cannot measure a change worth one or two files.
3. **Speed.** The speed targets of the plan were set before a profile existed. The worst case
   is fixed (89 s to 9 s, p90 halved) and memory is a fifth. The median is not at target on
   real files, and generated noisy and dense parts are as slow as in M2.
4. **Cold start got slower** (1,245 to 1,593 ms median), after a lead fix that removed a much
   larger loss (see decision 2).
5. **Three successes that are not clean**, all on held-out files (limit two).
6. **CI is still unconfirmed.** Everything in package F is reasoned from the log of the first
   run. Only a push shows it.
7. **Process.** Six builders shared one laptop at 76 to 100% CPU. Their timings were not
   usable, one time-dependent test failed under load, and the lead had to redo every timing.

## Decisions

1. **M3 is closed.** The tree is ready to be committed as `0.3.0.dev0`. It is not released.
2. **Lead fix in the clean-up (cold start).** The clean-up's check of the written result
   imported trimesh: 3.6 s of a cold command on a clean three-operation part. It now reads the
   float32 triangles back with numpy (`simplify._stl_readback`). Two tests were added: the
   numpy route gives the same vertex and face counts, volume and bodies as `trimesh.load`, and
   a clean-up in a fresh process does not import trimesh. Measured on one part, in-process
   total 4,412 ms before and 778 ms after. The lead's `real_v0` run of all 40 files was made
   before this fix; the fix is meant to change no result and the dev files were rerun after it
   (16/23, inside the run-to-run spread of item 2 above).
3. **The launch gate (decisions 0034, 0035) is not met.** Held-out success is 9/17 (the gate
   asks 8), but three of the nine are not clean, and CI is not confirmed. No release, no posts.
4. **Reproducibility comes first in M4.** Every choice inside a run (which pass is kept,
   when the search or the clean-up stops trying) is decided by counted work, not by the clock.
   The wall clock stays only as the outer limit of contract K18 and is reported when it acts.
   Target: two runs of the dev files give identical `program.json` on 23 of 23.
5. **The 17 test files stay closed.** Nobody looks at why the three files dropped; that
   would turn them into dev files. The next run of the test split is at the end of M4. The
   real answer is the larger set (owner item 2), now the first thing the project needs.
6. **Success is reported with its margin.** A file at 0.9679 and a file at 0.9711 are the same
   result. Tables give the counts at 0.95 and 0.97 and the median, and a target on the count at
   0.97 is paired with one on the median.
7. **Decision 0037 is revisited with the residual table.** `small_features` and `thin_wall`
   hold 70% of the residual volume and are prismatic geometry at or under the voxel size:
   walls placed a fraction of a millimetre off, and walls thinner than two voxels. That is
   search and placement work, not vocabulary. M4 does two things for it: the classifier
   separates a misplaced face (a skin along an existing program face) from a feature that is
   missing, and the search takes thin walls and final face positions from the mesh's own
   planes and sections instead of from voxels.
8. **M4 adds one operation kind: a revolve of a straight-segment profile about a principal
   axis** (cone, countersink, conical cap, chamfer on a round edge). `cone` and `curved` are
   the largest residual of 9 of the 40 files and would lift 8 of the 16 failures. Free-form
   surfaces stay out. The kind is added only with STEP, OpenSCAD and viewer support and with
   the M2 golden hashes of the existing kinds unchanged.
9. **Speed targets are reset from the profile.** The exact judge is no longer the cost. M4
   works on the voxel side (a coarse first look, refinement on fewer voxels) and is judged on
   counted work per part first and on time second. Targets in `docs/plan-next.md`.
10. **The near-coincident count is dropped as a target.** What the user sees is whether a
    result called `converged` is clean. The target stays "at most 2 successes that are not
    clean on all 40", and it has to hold in two runs in a row.
11. **The time budget becomes a hard limit**: the finish stages reserve their time before the
    loop starts. Target: no run over the budget by more than 0.5 s.
12. **The relaxed STL read-back rule of package D is accepted** for the kernel's own tests
    (faces 2e-9 mm apart are merged by any float32 file). The benchmark is unchanged: it scores
    the file as written, and the tool's own number agreed with it on every part.
13. **No learned model and no 5090 in M4.** Held-out real success is 53%, above the 50% line
    of decision 0024, and the failures are geometry the search cannot place or the vocabulary
    lacks, not a wrong choice among candidates that are present. The ranker stays frozen.
14. **Fewer builders at once.** At most four packages in parallel and one benchmark worker
    each. A builder's done criteria are counts (programs equal, judgements per part, files at
    0.97); times are measured by the lead afterwards on the quiet machine.
15. **Lint leftovers.** The five `per-file-ignores` lines for E702 and E741 are removed in M4
    by the owners of those files. `tests/` is not linted in CI; one unused import there is left.

## Items that need the owner

This table replaces the one in decision 0042. Nothing is downloaded until the owner says so.

| # | Item | Source | Size | Why |
|---|---|---|---|---|
| 1 | Push of the M3 tree, and one follow-up push for what only a runner shows | GitHub Actions on the public repository (orchestrator) | none | CI green cannot be confirmed locally |
| 2 | A second real set: 200 mechanical meshes with clear licences, picked by the written rule of `bench/select_real.py`, with a manifest | Thingi10K | 100 to 300 MB [E] | held-out success did not move in M3; 17 unseen files cannot measure M4 |
| 3 | `ruff` 0.17.6 in the development environment | PyPI | about 15 MB [E] | run the lint job locally |
| 4 | 100 to 200 photos of hand sketches | the owner's phone | under 500 MB [E] | Track B on real photos (unchanged since 0022) |
| 5 | PyPI release, hosted gallery, posts | | | not asked for: the launch gate is not met |
| 6 | Remote RTX 5090 | | | not requested |

Later, not asked for now: manifold3d 4, OpenCV 5 and trimesh 5 in a second environment
(three wheels, about 120 MB together [E]) to port to the new majors.

## Consequences
- `docs/plan-next.md` holds the M4 plan. `docs/plan-m3.md` is closed.
- The README states the M3 numbers, with the held-out result and the run-to-run spread.
- If item 2 is not approved, M4 still runs, and its real-file result will again rest on 17
  unseen files; the plan says what is claimed in that case.
