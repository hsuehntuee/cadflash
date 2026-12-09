# 0035. M2 review: what was built, what the numbers say, what changes

Status: accepted
Date: 2026-12-10

## Context
The seven M2 packages (plan in `docs/plan-m2.md`) were built in one shared tree, verified, and
fixed once. The lead then ran, one at a time on the otherwise idle reference laptop: `real_v0`
on all 40 files (the first run of the 17 test files on M2 code), `a_mesh_v2`, the out-of-family
dev set and its held-out test set (first run), the cold-command benchmark, the viewer preview
timing and the full suite. Commands and tables: `docs/results/m2-report.md` and
`docs/results/m2-numbers.md` (written by `tools/make_results.py` from the JSON files). The
package reports are `docs/results/m2-*.md`; their timings were taken under load and are
replaced by the lead's where both exist.

## What was achieved against the plan

| Target of plan section 3 | M1 code | Hard target | M2, measured by the lead | Met |
|---|---|---|---|---|
| `summary.json` exact IoU equals the benchmark's score, real and generated | off by > 0.02 on 30/40 real | within 0.002 everywhere | 0/40 real and 0/288 generated single-body parts off by more than 0.002; `multi` 48/48 off (see shortfall 1) | yes, except `multi` |
| runs that say `converged` below exact IoU 0.97 | 5 of 40 real | 0 | 0 of 40 real; 48 of 48 `multi` | yes, except `multi` |
| `real_v0` dev success, default settings | 7/23 | >= 12/23 | 11/23 (12/23 at `--res 128`, verifier) | no at the default, by one file |
| `real_v0` all 40 success | 8/40 | >= 16/40 | **20/40** (test 9/17; M1 code 1/17) | yes |
| median exact IoU, all 40 | 0.938 | >= 0.96 | 0.970 | yes |
| real, all 40: median operations; parts at `max_steps` | 12; 3 | <= 9; 0 | 8.5; 0 | yes |
| real dev: successes that are clean | 3 of 7 | all but at most 2 | 7 of 11 | no |
| `a_mesh_v2` clean and rotated: clean success | 96/96 | >= 92/96 | 96/96 | yes |
| `a_mesh_v1` clean and rotated success | 96/96 | 96/96 | 96/96 | yes |
| clean generated parts with IoU >= 0.999 | 36/48 | >= 42/48 | 43/48 | yes |
| noisy parts at 0.97 against the truth | 40/48 (42/48 in v2 scoring) | >= 44/48 | 48/48 | yes |
| clean-up pass: parts that lose more than the guard allows | n/a | 0 | 0 (largest drop 9.6e-5, package E) | yes |
| crossing-holes probe part, operations | 8 | <= 5 | 4 | yes |
| pose: clean versus rotated IoU, probe parts inside the operation set | up to 0.022 | <= 0.005 | at most 0.0006 (dev), 0.0009 (held-out) | yes |
| `a_mesh_v2` clean, in-process median | 192 ms (same harness) | <= 260 ms | 544 ms | **no** |
| real dev, in-process median / p90 | 599 ms / n.a. (wrong answers) | <= 1,500 / <= 6,000 ms | 5,490 / 9,805 ms | **no** |
| one cold `convert --no-step`, generated part | 3,459 ms (12 parts) | <= 1.3 s | 1,245 ms median of 12 parts (810 to 2,257); flange 2.16 s (verifier, 5 runs) | yes on the benchmark's median, no on the slowest family |
| STEP volume against the kernel | never checked | within 0.1%, one solid | 62/62 programs, largest difference 1.0e-4 (48 generated + 14 hand-written; package D) | yes on generated parts; real dev results not checked |
| OpenSCAD render against the kernel | never rendered | within 0.5% | 62/62 watertight, largest difference 6.1e-4 | same |
| parameter table applied unchanged reproduces the solid | n/a | 100% | 48/48 generated programs, error 0.0 (package E) | yes |
| bolt circles share one parameter (flange, 8 seeds) | no | 8/8 | 8/8 | yes |
| live preview round trip, 12-operation part, median | n/a | <= 150 ms | 60.7 ms (136 ms from the edit to the drawn frame, 60 ms debounce included) | yes |
| oracle study and ranker effect, with the gate decision | none | reported | reported; gate not met (decision 4 below) | yes |
| mesh2cad on all 40 real files and the 48 generated | none | table published | 23 dev files and 48 generated; the 17 test files were not run | partly |
| CI workflow; wheel built, installed wheel runs `demo a` | none | done locally | done locally; the workflow has never run | yes |
| full suite | 186 s | passes, <= 420 s | 1050 passed in 421 s on the idle machine (9 to 15 minutes in the verifier's runs under load) | passes; time at the limit |

Also delivered: `convert` with folder input, `edit`, `learn`; `--res auto` with up to three
passes; parameter tables with shared values; the viewer's parameter panel, export zip and result
card; a numpy STL reader; noise-robust hints; `unexplained` regions; `NOTICE` for the 40 files;
potracer and mesh2cad run only as separate processes (the last matching line under `src/` was
reworded by the lead in this review).

Held-out results, first and only run: out-of-family test set 30/30 inside the operation set
(24/30 at IoU 0.999) and 7/14 outside it; `real_v0` test 9/17.

Against the baseline on the 23 dev files: mesh2cad 0.40.0 reaches IoU 0.97 on 22 (median
0.9971) in a median of 33 s per file and writes a parametric script for 5; cadflash reaches it
on 11 (median 0.9688) in 5.5 s and writes a feature list for 23, median 9 operations. On volume
accuracy the baseline is far ahead. What we have that it lacks is a short editable feature list
for every file, and the time.

## What fell short
1. **Two-body files are half converted and called `converged`.** `a_mesh_v2` `multi`: 0/48
   (M1 code 46/48). The default `--body largest` (the lead's own design in the M2 plan) converts
   one body, scores itself against that body and prints a note. The benchmark scores against the
   file. This is the one place where M2 made the tool less honest, and it is the lead's
   contract error, not a package's.
2. **Speed regressed.** Clean generated parts: 544 ms against 192 ms for the M1 code in the
   same harness. Real files: median 5.1 s, p90 11.7 s, one file 89 s (its loop took 39 s, the
   cleanliness report 14.6 s and the snap 8.7 s). The exact judge inside the loop is the largest
   single cost (package G measured a median of 1.5 s per real part), then the finish stages.
   Nothing bounds the time of one run.
3. **Half of the real files still fail**, and the margin on dev is thin: 11/23 at the default,
   12/23 at 128, with `thingi_65002` at 0.9701 in one and 0.9688 in the other. Of the 20
   failures, 9 are between 0.95 and 0.97, 6 between 0.93 and 0.95, and 5 below 0.90 (a cap, two
   mounts, a plate, a holder). No one has yet counted what the unexplained volume consists of.
4. **Successes are often not clean**: 8 of the 20 real successes carry dirt, always extra
   bodies or near-coincident faces, never redundant, tiny or sliver operations. The clean-up
   pass removes no operation on real files (median 8 to 8) and about a quarter of the dirt.
5. **The launch gate of decision 0034 is not met**: test success is 9/17 (needs 8), but only 5
   of the 9 are clean, and STEP was not checked on real results.
6. **The ranker gate of decision 0028 is not met**, and cannot be: a perfect ranker in the K7
   hook saves 4.1% / 0.9% / 2.4% of the end-to-end median (clean / noisy / real). The measured
   ranker saved 8.9% on clean parts (inside the 10.8% run-to-run noise) and cost 3 successes on
   noisy parts, because the chunked early stop of K7 can change the chosen candidate.
7. **Memory.** Processes of 1.5 to 2.6 GB each; with seven jobs on one laptop there were
   `MemoryError`s and native crashes inside manifold3d and rtree. None reproduced on an idle
   machine, and none was explained.
8. **Not done:** mesh2cad on the 17 test files; the out-of-family set on the M1 code; `ruff`
   (not installed); a CI run; the hero GIF and `examples/` were not re-recorded; the optional
   `unlink` in the viewer.
9. **The suite takes 7 minutes alone on the machine** (421 s, the target was 420) and 9 to 15
   minutes beside other jobs, which is how builders run it.

## Decisions
1. **M2 is closed.** `docs/plan-m2.md` is marked done. The numbers of record are the lead's
   runs of 2026-12-10 in `docs/results/m2-numbers.md`.
2. **The dev target is recorded as missed at the default** (11/23). The 12/23 at `--res 128` is
   quoted only with its setting. The README quotes the default run.
3. **The snap guard may know the threshold.** `env.finish` caps the rounding budget at
   `exact - 0.97` for programs at or above 0.97, so that cosmetic rounding never changes a
   run's status. Accepted as a rule about status. It makes the count at 0.97 sensitive to one
   file, which is why counts are always published with the median IoU and the per-file table.
4. **The ranker is off by default and its development stops.** `cadflash learn` keeps writing
   the profile (preferred values), which is harmless. `--ranker` stays as an experiment and its
   help text says so. The K7 early stop must not change results: package B makes the choice
   independent of the verification order in M3 or removes the early stop.
5. **No learned proposer is proposed and the remote RTX 5090 is not requested.** The condition
   of decision 0024 (held-out real success below 50%) is not met at 9/17, narrowly. More to the
   point, the measured failures are not ones a proposer fixes: missing operation kinds, extra
   bodies, near-coincident faces, and time spent in exact booleans. This is looked at again
   after M3, with the residual counts of M3 phase 0 as evidence.
6. **Package D's reading of the byte-identity criterion is accepted.** The criterion was
   wrongly worded: scripts without a parameter table are identical to M1 outside the header and
   the helper block, and the helpers had to change because the M1 helpers raise under CadQuery
   2.8 on 11 of the 48 generated parts.
7. **Cold start is recorded as met on the benchmark and missed on the flange.** The benchmark
   the M1 figure came from (12 parts, 2 per family) gives 1,245 ms. The slowest family takes
   2.2 s because of its search loop, not imports. M3 sets a target per family.
8. **A file with several bodies is never `converged` on one body.** In M3 the default converts
   every body into one program when there are at most 8, the summary's IoU is against the whole
   file, and a run that leaves bodies out has status `partial`. This amends contract K14 and
   decision 0032.
9. **Every run gets a time budget** (M3): a default wall-clock limit after which the loop
   stops with what it has and says so. No file may take 89 s silently.
10. **New operation kinds are chosen by count, not by taste.** M3 phase 0 classifies the
    unexplained volume of the 23 dev results (chamfer, revolved shape, edge rounding, countersink
    or counterbore, small features, thin walls, free-form). A kind enters the vocabulary only if
    it accounts for the residual on at least 3 dev files or it is the difference between failure
    and success on at least 2.
11. **The launch gate of decision 0034 stands unchanged**, with one addition: a green CI run on
    Windows and Linux. No release or post is proposed now.
12. **Real test files.** The 17 test files have now been run twice (M1 code, M2 code), each
    time once by the lead. Their per-file rows are published; nobody tunes on them. Forty files
    remain too few; the larger set of decision 0029 is asked for again (owner item 1).
13. **Timing rule for reports.** A milestone's timings are only those measured by one job on
    an idle machine. Parallel builders report counts; their timings are labelled provisional,
    as in M2.

## Items that need the owner
| # | Item | Source | Size | Why |
|---|---|---|---|---|
| 1 | A second real set: 200 mechanical meshes with clear licences, picked by a written rule | Thingi10K (same source as the 40) | 100 to 300 MB [E] | 40 files cannot carry a percentage, and a rule removes our selection bias; it also gives a test set nobody has seen |
| 2 | `ruff` in the development environment | PyPI | about 15 MB [E] | the CI lint job has never been run locally |
| 3 | The first CI run | GitHub Actions on the public repository, started by the push | none | it will probably fail on Linux first; the fixes need a second push |
| 4 | 100 to 200 photos of hand sketches | the owner's phone | under 500 MB [E] | Track B on real photos (unchanged since decision 0022) |
| 5 | PyPI release, hosted gallery, posts | pypi.org, GitHub Pages, forums | none | **not asked for now**: the launch gate is not met |
| 6 | Remote RTX 5090 | the owner's server | none | **not requested** (decision 5) |

## Consequences
- M3 (`docs/plan-next.md`) is about the same forty files: honest on multi-body input, bounded
  and several times faster, clean when successful, and a vocabulary extended by measured need.
- The README status, numbers and limitations are rewritten from the JSON files as part of this
  review.
- Decision 0028's gate is closed as "not met"; decisions 0024 and 0034 stay in force.
