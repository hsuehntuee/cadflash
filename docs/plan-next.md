# M4 plan: the same answer twice, thin walls from the mesh, one new kind

Date: 2026-12-11. Status: proposed by the lead after the M3 review
(`docs/decisions/0043-m3-review.md`). Base: the M3 tree (`docs/results/m3-report.md`,
`docs/results/m3-numbers.md`). The briefs for the builders are written from this file when the
milestone starts.

## 1. Goal

After M4, this is true and measured:

> Run cadflash twice on the same file and get the same feature list. Walls of one or two
> millimetres and faces a fraction of a millimetre off no longer cost the result its 0.97:
> they are read from the mesh. A cone, a countersink or a conical cap is one operation. The
> numbers are reported on files nobody tuned on.

Not goals of M4: free-form surfaces, a learned model, Track B features, a public launch before
the gate of decision 0034 is met, the port to manifold3d 4 / OpenCV 5 / trimesh 5 (needs a
download that is not asked for yet).

## 2. Where we stand

Measured by the lead on 2026-12-11, one job at a time (`docs/results/m3-numbers.md`):

| Measure | M3 |
|---|---|
| `real_v0` all 40: success / clean success | 24/40 / 21/40 |
| `real_v0` dev (23): success / clean success | 15/23 / 15/23 (16/23 / 14/23 in a second run) |
| `real_v0` test (17), second run ever: success / clean success | 9/17 / 6/17 (M2: 9/17 / 5/17) |
| all 40: median exact IoU; files at >= 0.95 / >= 0.90 | 0.974; 31 / 36 |
| all 40: in-process median / p90 / max, STEP excluded | 2.9 / 6.0 / 9.2 s |
| all 40: loop / clean-up / export medians | 2,108 / 166 / 199 ms |
| all 40: worker peak memory median / max | 296 / 486 MB |
| residual volume by kind, all 40 | `small_features` 50%, `thin_wall` 20%, `curved` 19%, `cone` 7%, `prismatic` 4% |
| failing files (16) lifted to 0.97 without one kind | `small_features` 10, `curved` 5, `cone` 3, `thin_wall` 1, `prismatic` 1 |
| `a_mesh_v2`, 7 variants x 48 | 336/336 success; `multi` 48/48 |
| `a_mesh_v2` clean / noisy / dense: median time | 494 / 5,833 / 5,140 ms |
| out-of-family, inside / outside the operation set (test) | 30/30 / 7/14 |
| cold `convert --no-step`: median; slowest family | 1,593 ms; 2.5 s |
| mesh2cad 0.40.0 on all 40: success / median IoU / scripts / median time | 38/40 / 0.9987 / 5/40 / 51.5 s |
| plain suite | 1150 tests in about 230 s; 184 more in the slow tier |
| CI | not known until the M3 tree is pushed |

What the review found (decision 0043):

1. The dev files improved (11 to 15) and the held-out files did not (9 to 9, three gained,
   three lost by less than 0.02).
2. Two runs of the same code differ on up to eight dev files, because choices inside a run
   read the wall clock.
3. 70% of the residual volume is `small_features` and `thin_wall`: prismatic geometry at or
   under the voxel size. Cone and curved faces are the largest residual on 9 of 40 files.
4. The loop time is in voxel work at resolution 160, not in the exact judge.

## 3. Targets

Judged by the lead on the merged tree, one job at a time on the quiet machine.

| Area | Metric | M3 | Hard target | Stretch |
|---|---|---|---|---|
| Repeat | two runs of the 23 dev files: identical `program.json` | up to 8 files differ | 23/23 identical | identical on every benchmark |
| Repeat | benchmark counts under load (two builders running) against the quiet run | not equal | equal | |
| Real | `real_v0` dev success; median IoU | 15 to 16 of 23; 0.980 | >= 18/23; >= 0.982 | >= 20/23 |
| Real | `real_v0` all 40 success; median IoU (test run once, at the end) | 24/40; 0.974 | >= 28/40; >= 0.978 | >= 31/40 |
| Real | held-out: success; files at >= 0.95 | 9/17; 13/17 | >= 11/17; >= 15/17 | |
| Real, new set | if owner item 2 is approved: success and clean success on the unseen files of `real_v1` | none | reported, run once, with the M3 tree on the same files next to it | M4 above M3 by more than the files within 0.005 of the bar |
| Clean | all 40: successes that are not clean, in two runs in a row | 3 | at most 2 | 0 |
| Residual | share of the residual volume classified as a misplaced face (new kind `offset_skin`) on dev, M3 programs against M4 programs | not measured | measured; halved | |
| Kinds | generated parts with one revolve operation (new variant of `a_mesh_v2`, 48 parts) | none | >= 44/48 success, >= 40/48 with the revolve found as one operation | |
| Kinds | out-of-family, outside the operation set (dev and test, 28 runs) | 17/28 | >= 20/28 | |
| Speed | counted work per dev part: voxel cells visited in scan and refinement | to be counted on the M3 tree first | at most half of M3 | |
| Speed | real, all 40: median / p90 / max | 2.9 / 6.0 / 9.2 s | <= 2.0 / <= 5.0 / <= 12 s | |
| Speed | `a_mesh_v2` noisy / dense median | 5,833 / 5,140 ms | <= 3,000 / <= 3,000 ms | |
| Speed | cold `convert --no-step`: median; slowest family | 1,593 ms; 2.5 s | <= 1,200 ms; <= 2.0 s | |
| Budget | any run against its time budget | one part 0.9 s over | never more than 0.5 s over | |
| Regression | `a_mesh_v1`, `a_mesh_v2` all variants, out-of-family inside the set | 96/96; 336/336; 60/60 | unchanged | |
| Regression | M2 golden hashes; M2 and M3 `model.py` / `model.scad` of programs without the new kind | unchanged | byte-identical | |
| Export | STEP and OpenSCAD of every real result and of every revolve test program against the kernel | 40/40, 40/40 | within 0.1% / 0.5% | |
| Release | CI green on Windows and Linux; the five lint exceptions removed | not known | green, none | badge in the README |

A target on a count at 0.97 is always read with the median next to it (decision 0043 item 6).

## 4. Order of work

**Phase 0 (lead, before the builders): the push and the measuring sticks.**

1. The orchestrator pushes the M3 tree. The lead reads the CI run and writes what only a
   runner showed. One follow-up push.
2. If the owner approves item 2: fetch the 200 files by the rule of `bench/select_real.py`,
   write the manifest, freeze the split of `real_v1` (60 dev, 140 unseen) before any run, run
   the M3 tree on it once, and publish that as the baseline. The 17 old test files then join
   the unseen pool as they are.
3. Count the voxel work per part on the M3 tree (the speed baseline in counts).

**Phase 1: four packages in parallel**, on disjoint files, one benchmark worker each.

| Id | Title | Owns (as in M3 unless listed) |
|---|---|---|
| R-repeat | Deterministic runs: pass policy, search and clean-up stop on counted work; hard budget | `env.py`, `cli.py`, the budget code of `simplify.py` (`cleanup_program` entry and budget only), `bench/**` (a `--repeat` check), `tests/track_a/test_frontend_*`, `test_repeat_m4.py` |
| W-walls | Thin walls and face positions from the mesh | `search_policy.py`, `mesh_hints.py`, `fitting.py`, `residual_kinds.py` (the `offset_skin` kind), their tests, `test_search_m4.py` |
| V-revolve | One new operation kind end to end | `ops.py`, `executor.py`, `profiles.py`, `mesh_kernel.py`, `codegen_*.py`, `export.py`, `generator.py`, `meshgen.py`, new `revolve_proposals.py`, `ui/**` for the new kind, their tests |
| S-speed | Voxel work per decision; cold start | `voxelize.py`, `labels.py`, `align.py`, the scan and refinement helpers that W does not touch (named in the brief), `bench/bench_cold.py`, import structure of `cadflash/__init__.py` and `track_a/__init__.py` |

`simplify.py` beyond its budget code, `params.py`, `annotate.py` and `cleanliness.py` are
changed in phase 1 only for the new kind (by V) and for lint.

**Phase 2 (lead):** merge, suite, every benchmark twice, the test split and `real_v1` unseen
once, report, README, decisions.

### R-repeat
1. `--res auto`: which pass is kept and whether a higher pass runs is decided from the exact
   IoU and from counted work (exact judgements, voxel cells), never from elapsed time.
2. K16 gains a work limit: `GreedyResidualPolicy(..., max_judgements=None)` (W implements the
   policy side; R passes it). The clean-up's own budget becomes a number of guard evaluations
   that follows program length and dirt; `time_budget_ms` stays as an outer stop.
3. K18 becomes hard: export and reports reserve their time before the loop starts, from their
   measured cost per boolean on this machine in this run. Outputs are still always written.
4. `bench_real.py --repeat N` and `bench_mesh.py --repeat N`: run N times, compare
   `program.json` byte for byte, print the files that differ. A test runs three generated
   parts twice with a CPU-burning thread beside them.
5. Unordered iteration (sets, dict order from hashing floats), ties broken by a stated key.

### W-walls
1. `offset_skin` in `classify_residual`: a residual region that lies along one program face,
   has the face's outline and a thickness under `min_feature`. `small_features` keeps the rest.
   Tests on constructed parts. The dev table of M3 programs is recomputed with it first; that
   table decides how items 2 and 3 share the effort.
2. Face positions from the mesh: after the loop, every program face within `min_feature` of a
   mesh plane of matching normal is moved onto it, under the exact guard, all faces of one
   wall together (the two faces of a wall move as a pair). This is the unfinished part of M3's
   "faces land on faces" and the open request of package E.
3. Thin walls: a component thinner than two voxels gets its profile from the mesh's exact
   section (the M3 section proposal, extended from slabs to walls), on XY, XZ and YZ.
   Decision 0026's rule against operations thinner than `min_feature` stays for voxel
   proposals; a wall read from the mesh with both faces on mesh planes is exempt.
4. Every new behaviour has a switch; clean `a_mesh_v2` programs change only where shown to
   improve. No branching on a file, seed or family name.
5. Remove the E741 names in `search_policy.py` and the E702 line in `fitting.py`.

### V-revolve
1. `revolve`: a closed polyline profile in the (radius, height) half-plane, an axis that is a
   principal axis through a point, mode add or cut, full turn only. Voxel executor, exact
   kernel (manifold3d `revolve` of a cross-section), CadQuery and OpenSCAD code, STEP,
   parameters, viewer label and edit. The polyline has at most 8 points.
2. Proposals in a new file: where the mesh hints show cone faces or coaxial circles of changing
   radius, read the profile from the mesh's section through the axis. A countersink on an
   existing hole and a chamfer on a round boss are the same proposal with a small profile.
3. Generator family and a 48-part variant for the benchmark; hash file gains entries, no
   existing entry changes.
4. Clean-up: a revolve whose profile is a rectangle is rewritten as a hole or a round
   extrusion (the shorter program wins).
5. Remove the E741 names in `mesh_kernel.py` and `generator.py`; the manifold3d version check
   without `importlib.metadata` (0.16 s of every cold command) if the version can be read
   another way, else kept.

### S-speed
1. Count first: cells visited per decision in scan, refinement and lookahead, per dev part.
2. A coarse first look: decisions that the coarse grid already separates by a wide margin are
   not re-evaluated at the fine one; the exact judge still confirms every accepted operation.
3. Refinement of long polygons on the cells around the moved vertex only (M3 did this for the
   mask; the gain evaluation still sums the box).
4. Noisy and dense inputs: hints and sections from a decimated copy where the exact answer
   does not depend on it; the exact judge keeps the full mesh.
5. Cold start: no import heavier than numpy before the first decision; an import-time test
   per module group.

## 5. Contracts

M3 contracts K1 to K20 stay, with these changes.

- **K15** gains the kind `offset_skin` (W). Consumers that do not know it show it as
  `small_features`.
- **K16** gains `max_judgements` (work limit, deterministic). `deadline` stays.
- **K18** is hard: `budget.exhausted` is set when either the work limit or the clock stopped
  the run, and `budget.stage` and a new `budget.by` (`"work"` or `"clock"`) say which.
- **K21 Repeat** (R). With the same input, options and package versions, `program.json` is
  identical between runs unless `budget.by == "clock"`. The benchmark counts such runs.
- **K22 Revolve** (V). `Action("revolve", {"axis": "X"|"Y"|"Z", "cx", "cy", "profile": [[r, h], ...], "mode"})`
  in the frame of the other operations; registered in `ops.REGISTRY` with its bounds, label
  and parameter names. Existing kinds and their serialisation do not change.

## 6. Rules for every package

The rules of `docs/plan-m3.md` section 6 hold, with three changes:

- Done criteria are counts. A builder reports times with the load next to them, and no
  criterion fails or passes on a time.
- A builder runs one benchmark worker at a time, and the whole suite once at the end.
- Tune on the dev files only (23 of `real_v0`, and the 60 dev files of `real_v1` if it
  exists) and on generated seeds 100 and above. Nobody but the lead runs or opens a test file.

## 7. Risks

| Risk | What we do |
|---|---|
| The larger set is not approved | M4 runs on the 40 files; the report says that the held-out result rests on 17 files seen twice, and no percentage is claimed |
| Counted budgets make slow machines slower than 20 s | The clock stays as the outer stop and is reported; the work limits are set so the quiet reference laptop stays under half the budget |
| Moving faces onto mesh planes breaks clean generated programs | Under the exact guard only; `a_mesh_v2` programs compared before and after |
| The revolve kind makes the search slower or steals prismatic features | Proposed only where cone faces or stepped coaxial circles exist; the prismatic benchmarks must not change |
| A new kind breaks old scripts and hashes | Existing entries of the hash file and existing scripts are compared byte for byte |
| W and S both need the scan and refinement code | The brief names the functions each owns; S delivers helpers, W calls them |
| CI needs more than one follow-up push | Each push is asked of the owner; the README carries no badge until a run is green |

## 8. Items that need the owner

Details and reasons: decision 0043.

| # | Item | Source | Size | Blocks M4 |
|---|---|---|---|---|
| 1 | Push of the M3 tree and one follow-up push | GitHub (orchestrator) | none | the CI target |
| 2 | 200 mechanical meshes with clear licences, by the rule of `bench/select_real.py` | Thingi10K | 100 to 300 MB [E] | no, but without it the real result stays on 17 unseen files |
| 3 | `ruff` 0.17.6 in the development environment | PyPI | about 15 MB [E] | no |
| 4 | 100 to 200 photos of hand sketches | the owner's phone | under 500 MB [E] | no (Track B) |
| 5 | PyPI release, hosted gallery, posts | | | not asked for |
| 6 | Remote RTX 5090 | | | not requested |
