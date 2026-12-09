# M3 plan: the same forty files, done properly

Date: 2026-12-10. Lead decisions behind this plan: `docs/decisions/0035-m2-review.md`.
Base: the M2 tree (`docs/results/m2-report.md`, `docs/results/m2-numbers.md`).
Status: planned, not started. (The earlier text of this file, a first M2 draft superseded by
`docs/plan-m2.md`, is in the history at commit `1f6367f`.)

## 1. Goal

After M3, this is true and measured:

> Give cadflash an STL from the web, with one body or several. Within a few seconds, and never
> more than a stated limit, it comes back as a short feature list for the whole file. When the
> tool says `converged`, the list is also clean: no extra bodies, no faces that almost coincide.
> Chamfers, countersinks, counterbores and turned shapes come back as such where the forty
> files need them. What is left over is shown with its volume and its kind.

Not goals of M3: a learned model (decision 0035, items 4 and 5), Track B changes, a public
launch before the gate of decision 0034 is met.

## 2. Where we stand (lead's runs, 2026-12-10, idle reference laptop)

| Measure | M1 code | M2 |
|---|---|---|
| `real_v0` all 40: success / clean success | 8/40 / not measured | 20/40 / 12/40 |
| `real_v0` dev, default settings: success / clean success | 7/23 / 3/23 | 11/23 / 7/23 |
| `real_v0` test: success / clean success | 1/17 / not measured | 9/17 / 5/17 |
| real, all 40: median exact IoU; median operations; at `max_steps` | 0.938; 12; 3 | 0.970; 8.5; 0 |
| real failures by exact IoU: 0.95 to 0.97 / 0.90 to 0.95 / below 0.90 | | 9 / 6 / 5 |
| real: tool's own IoU off by more than 0.02 (M2: by more than 0.002); `converged` below 0.97 | 30/40; 5 | 0/40; 0 |
| real, all 40: in-process median / p90 / max, STEP excluded | 307 / 1,029 / 2,023 ms | 5,097 / 11,685 / 89,255 ms |
| real stage medians: loop / finish stages (snap, export, acceptance, report) / clean-up | | 1,979 / 1,032 / 190 ms |
| `a_mesh_v2` success, 336 parts | 328 | 288 (`multi` 0/48, every other variant 48/48) |
| `a_mesh_v2` clean: exact (IoU 0.999 and all features) / feature recall | 29/48 / 0.72 | 36/48 / 0.86 |
| `a_mesh_v2` clean / noisy / dense: median time | 192 / 494 / 986 ms | 544 / 4,835 / 5,895 ms |
| `a_mesh_v2` clean: loop stage median | | 321 ms |
| cold `convert --no-step`, 12 generated parts: median (range) | 3,459 ms | 1,245 ms (810 to 2,257) |
| out-of-family held-out set, inside the operation set: success / IoU 0.999 | not run | 30/30 / 24/30 |
| out-of-family held-out set, outside the operation set: success | not run | 7/14 |
| mesh2cad 0.40.0 on the 23 dev files: success / median IoU / scripts / median time | | 22/23 / 0.9971 / 5/23 / 33 s |
| viewer preview round trip, 12 operations, median | | 60.7 ms |
| full suite | 472 tests, 186 s | 1050 tests, 421 s idle (9 to 15 min under load) |

What this says:
1. The tool now tells the truth about single bodies and is wrong about files with two.
2. It is several times slower than M1, and one file can take a minute and a half.
3. Half the real files fail; nearly half of those miss by less than 0.02.
4. Successes are dirty in two specific ways (extra bodies, near-coincident faces).
5. The competitor copies surfaces almost perfectly and rarely gives a feature list. Our case
   rests on the feature list being short, clean and right, so that is where M3 goes.

## 3. Targets

Hard targets are done-criteria, measured by the lead on the merged tree, one job at a time on
an idle machine. "Phase 0" = measured by package A on the M2 tree before the others start.

| Area | Metric | M2 | Hard target | Stretch |
|---|---|---|---|---|
| Honesty | `a_mesh_v2` `multi`: success; `converged` while bodies are missing | 0/48; 48 | >= 44/48; 0 | 48/48 |
| Honesty | tool's own IoU within 0.002 of the benchmark, every part of every benchmark | all but `multi` | all | |
| Real | `real_v0` dev success, default settings | 11/23 | >= 15/23 | >= 17/23 |
| Real | `real_v0` all 40 success (test run once by the lead) | 20/40 | >= 26/40 | >= 30/40 |
| Real | median exact IoU, all 40 | 0.970 | >= 0.975 | >= 0.98 |
| Clean | real, all 40: successes that are not clean | 8 of 20 | at most 2 | 0 |
| Clean | real dev: extra bodies and near-coincident pairs, summed | phase 0 | at most a quarter of phase 0 | 0 |
| Speed | real, all 40: in-process median / p90 / max, STEP excluded | 5.1 / 11.7 / 89 s | <= 2.0 / <= 6.0 / <= 20 s | <= 1.2 s median |
| Speed | `a_mesh_v2` clean / noisy / dense: median | 544 / 4,835 / 5,895 ms | <= 260 / <= 1,500 / <= 1,500 ms | <= 180 ms clean |
| Speed | cold `convert --no-step`: median of 12 parts; slowest family | 1,245 ms; 2.2 s | <= 1.0 s; <= 1.5 s | |
| Speed | a run over its time budget stops, says so, and still writes its outputs | no budget | always | |
| Memory | peak memory of one `convert` on any of the 40 files and any `dense` part | not measured (1.5 to 2.6 GB seen) | measured; <= 1.2 GB | <= 600 MB |
| Vocabulary | operation kinds added, each by the count rule of decision 0035 item 10 | none | every kind that passes the rule, at most 3 | |
| Vocabulary | held-out out-of-family parts outside the M2 operation set: success with the right kind | 7/14 by approximation | reported per kind; >= 10/14 success | |
| Vocabulary | `unexplained` carries a kind per region; share of dev residual volume left as `unknown` | no kinds | <= 30% | |
| Regression | `a_mesh_v1` clean and rotated; `a_mesh_v2` clean+rotated clean success; noisy against the truth | 96/96; 96/96; 48/48 | unchanged | |
| Regression | out-of-family held-out, inside the operation set | 30/30 | 30/30 | |
| Export | STEP and OpenSCAD against the kernel on every real dev result and every new operation kind | generated parts only | within 0.1% / 0.5%, one valid solid per body | |
| Baseline | mesh2cad on all 40 real files, same table | 23 dev | all 40 | |
| Search | a ranker in the K7 hook cannot change the result | changed 3 of 48 noisy parts | identical programs on `a_mesh_v2` clean and noisy with a reversed ranker | |
| Release | CI green on Windows and Linux; `ruff` clean | never run | green | badge in the README |
| Release | hero GIF with the edit scene and `examples/` regenerated from M3 code | M1 recordings | done | |
| Suite | default `pytest -q` on the idle machine; everything in CI | 421 s | <= 300 s default, everything in CI | |

The launch gate (decision 0034, amended by 0035): held-out real success at least 8/17 with
every success clean, STEP verified on real results, README from JSON, CI green.

## 4. Work packages

Phase 0 is package A alone (one session). Then B to F run in parallel on disjoint files. Nobody
edits `src/cadflash/core/`, `src/cadflash/track_b/`, `src/cadflash/model/`, `tests/core/`,
`tests/track_b/`, `tests/model/`, `README.md`, `SPEC.md`, `LICENSE`, `docs/decisions/` or
`docs/plan-*.md`. Each package writes `docs/results/m3-<id>.md`.

| Id | Title | Owns |
|---|---|---|
| A-measure (phase 0, then continues) | Residual kinds, time and memory profile, STEP column, multi-body scoring, sampling rule for the larger set | `bench/**`, `src/cadflash/track_a/{cleanliness,featurematch,metrics,meshgen}.py`, new `src/cadflash/track_a/residual_kinds.py`, `tools/make_results.py`, their tests, `tests/data/**`, `NOTICE` |
| B-search | Faster exact judging, near misses, no extra bodies, faces on existing faces, proposals for new kinds, K7 made safe | `src/cadflash/track_a/{search_policy,mesh_hints,fitting,labels}.py`, `tests/track_a/{test_search_m1,test_search_m2,test_search_m3,test_mesh_hints,test_labels,test_end_to_end,meshparts}.py` |
| C-frontend | Whole-file conversion, status `partial`, time budget, cheaper finish stages, memory, dense meshes | `src/cadflash/track_a/{align,voxelize,env,cli,stl_io}.py`, `tests/track_a/{test_align,test_voxelize,test_cli,test_frontend_m1,test_frontend_m2,test_frontend_m3,mesh_fixtures_b}.py` |
| D-ops | New operation kinds end to end: executor, kernel, CadQuery, OpenSCAD, STEP, generator families | `src/cadflash/track_a/{ops,executor,profiles,mesh_kernel,codegen_cq,codegen_scad,export,generator}.py`, their tests, new `tests/track_a/test_ops_m3.py` |
| E-cleanup | Extra bodies and near-coincident faces on real results, parameters for new kinds | `src/cadflash/track_a/{simplify,annotate,params,edit_cli}.py`, their tests |
| F-release | CI to green, lint, suite time, viewer: residual kinds, body list, time-budget notice; recordings and examples | `src/cadflash/ui/**`, `src/cadflash/cli.py`, `src/cadflash/__init__.py`, `pyproject.toml`, `.github/**`, `tools/record_hero.py`, `tools/measure_viewer.py`, `docs/media/**`, `examples/**`, `tests/ui/**`, `tests/conftest.py` |

`src/cadflash/model/` is frozen: the profile stays, the ranker stays an experiment
(decision 0035 item 4). Its tests must keep passing; whoever breaks `record.py`'s hooks tells
the lead.

### A-measure
Phase 0, before anyone else starts:
1. `residual_kinds.py`: `classify_residual(program, target_mesh, hints) -> list of {"kind",
   "volume_mm3", "frac", "min", "max"}` with kinds `chamfer`, `countersink`, `counterbore`,
   `revolved`, `edge_round`, `small_features`, `thin_wall`, `extra_body`, `unknown`. Rules are
   geometric and written down (for example: a missing region bounded by a hint plane at 30 to
   60 degrees to two principal planes is a chamfer; a region whose target faces lie on a cone or
   sphere about a principal axis is revolved). Tested on the out-of-family dev parts, whose
   kinds are known by construction.
2. `bench/bench_real.py` gains: residual kinds per file and summed; peak memory of the worker;
   a STEP and an OpenSCAD check of each written result against the kernel (in a second
   process, outside the timed path); per-stage times in the table.
3. Run it on the dev split of the M2 tree and write the phase-0 table: residual volume by kind
   and by file, and for each kind the number of dev files where it is the largest residual and
   where removing it would lift the file above 0.97. The lead applies the rule of decision 0035
   item 10 to this table and tells package D and B which kinds are in.
4. A time profile of the loop and of the finish stages on the five slowest dev files and on
   one part per generated family (where the milliseconds go, by function), for B and C.
After phase 0:
5. `a_mesh_v2` `multi` keeps scoring against the whole file; add a three-body variant row to
   the out-of-family dev set.
6. `bench/select_real.py`: the written sampling rule for the larger real set (licence in an
   allowed list, one body or a few, triangle count range, bounding-box aspect, share of area on
   planes and cylinders above a threshold, no manual choice), runnable on a Thingi10K metadata
   table. It downloads nothing; it is run by the lead if the owner approves the download.
7. New generated families or out-of-family dev parts for each accepted kind, with feature lists.
Done when: the phase-0 table exists with its command; all new columns appear in
`tools/make_results.py` output; `python bench/bench_real.py --split dev` still reproduces the
M2 dev numbers on the M2 tree within 0.002 per file.

### B-search
1. Time. The exact judge is the largest cost (median 1.5 s per real part in package G's study).
   Judge fewer candidates: bound each candidate's exact gain from its voxel gain and skip those
   that cannot win; judge on the residual's bounding region where the solid allows; reuse
   prefix solids; stop judging runners-up once the leader's margin exceeds the bound. Targets of
   section 3; the chosen programs on `a_mesh_v2` clean must not change except where the change
   is an improvement that is shown.
2. A time budget from the caller (`deadline` keyword, seconds): the loop checks it per decision
   and stops with status `stopped` and `info["budget_exhausted"] = True`.
3. Near misses (9 real files between 0.95 and 0.97): for each dev file in that band, say in the
   results file what the last 0.02 is, then fix the general cause. No branching on file names.
4. No extra bodies: an `add` that would create a body not connected to the part is proposed
   only when the target has a body there. Faces on faces: a candidate face within `min_feature`
   of an existing face or hint plane lands on it.
5. Proposals for the accepted kinds (from D's operations): chamfers from hint planes at an
   angle along an edge, countersinks and counterbores from coaxial cylinder and cone hints,
   revolved profiles from faces on cones, spheres and tori about a principal axis.
6. K7: the choice must not depend on verification order. Either verify every candidate whose
   prior bound can beat the leader, or remove the early stop. Test: reversed ranker gives
   identical programs on generated clean and noisy seeds 0 to 7.
7. Noisy and dense inputs: loop and hints within the targets of section 3 (noisy 4.8 s now).
Done when: the Real, Speed and Search rows of section 3 hold on dev with tuning on dev and on
generated seeds 100 and above; regression rows hold.

### C-frontend
1. Whole-file conversion (decision 0035 item 8): `--body all` semantics become the default for
   files with up to 8 bodies: every body is converted (each in its own aligned run, sharing
   one frame), the programs are concatenated into one `program.json` with a `body` tag per
   operation, and exact acceptance is against the whole file. `--body largest` remains; a run
   that leaves bodies out has `status: "partial"`, `bodies: {"n", "converted"}` and an IoU
   against the whole file next to the IoU of the converted body. More than 8 bodies: the
   largest 8, `partial`.
2. Time budget: `--time-budget SECONDS` (default 20; 0 = none) passed to the loop as a
   deadline and respected by passes (no further pass when the remaining budget is under the
   last pass's time) and by the finish stages. `summary.json` gains `budget: {"seconds",
   "exhausted", "stage"}`.
3. Finish stages: measure and cut the snap (8.7 s on one file), the cleanliness report inside
   the run (14.6 s on one file), the read-back acceptance and the repeat of all of them per
   pass. Finish stages run once, on the pass that is kept, unless a later pass needs them to
   be compared.
4. Pass policy of `--res auto`: report how often each pass was kept; drop a pass that the M2
   data shows never helps; choose the first resolution so that one pass is the usual case.
5. Memory: find what holds 1.5 to 2.6 GB (dense grids, caches of prefix solids, trimesh
   objects) and bring a run under the target. Dense meshes: load 1.5 s and hints 0.36 s now.
6. Cold start per family (target in section 3).
Done when: the Honesty and Speed rows hold; `summary.json` changes are listed as contract
additions in the results file; every M2 test of the package still passes or its change is
explained.

### D-ops
1. For each kind the lead accepts after phase 0 (expected candidates: `chamfer` on prism edges,
   holes with `countersink` / `counterbore` attributes, `revolve` of a profile about a
   principal axis): the operation in `ops.py` with validation, the voxel executor, the exact
   kernel, CadQuery and OpenSCAD code generation, parameter-table hooks, and a generator family
   or variant that produces it with ground truth.
2. Every new kind passes the STEP and OpenSCAD checks of decision 0031 on generated parts.
3. Golden hashes of the existing generator seeds and M1 scripts stay unchanged; programs
   without new kinds produce byte-identical scripts to M2.
4. `export.separate_touching` (added in the M2 fix round): a test on every real dev program
   that the written STL read back equals the program's solid within 0.002 IoU.
5. `ExactJudge`: expose the bounded and windowed evaluation B needs, if B asks for it.
Done when: each accepted kind round-trips executor, kernel, three exports and the parameter
table in tests; a kind the lead did not accept is not added.

### E-cleanup
1. Extra bodies: a stage that removes or joins bodies the target does not have, under the
   exact guard. Near-coincident faces: the unify stage with a budget that scales with program
   length (thingi_145331 went from 32 to 9 in 6.5 s without a limit), on a faster guard.
2. Target: at most 2 real successes that are not clean; clean-up median on real dev <= 200 ms
   (338 ms now, under load), never past the run's deadline.
3. Parameter names and sharing for the new kinds (one chamfer size shared by equal chamfers;
   countersink angle as one parameter). `cadflash edit` on multi-body programs.
4. Parameter tables are long on real results (76 parameters for 12 operations on
   `thingi_65004`, mostly polygon points). Report the count per dev file and cut it: points on a
   shared level become one parameter; derived values are refs, not parameters.
5. The pass must not crash the process: the access violation seen inside manifold3d at
   `simplify.py` (`(s ^ target).volume()`) is reproduced or bounded (inputs checked before the
   boolean), with a test.
Done when: the Clean rows of section 3 hold on dev; the guard never loses more than its budget.

### F-release
1. CI: after the first push, read the failures and fix them (Linux paths, missing OpenSCAD and
   CadQuery in the base job, timing tests). Timing tests get the `slow` marker or a load-aware
   bound. `ruff` configuration that the tree passes.
2. Suite time: markers so that plain `pytest -q` runs in 5 minutes on the idle machine and CI
   runs everything.
3. Viewer: residual regions coloured and labelled by kind; body list for multi-body results;
   a notice when the time budget stopped the run; `unlink` for a shared parameter.
4. Recordings: hero GIF with the edit scene, `examples/` regenerated from M3 code, one example
   from a CC0 real file.
5. Preview round trip stays <= 150 ms median (60.7 ms now) with new kinds.
Done when: CI is green on both systems; the README badge may be added by the lead.

## 5. Contracts

M2 contracts K1 to K14 stay, with these changes:

- **K14 (status)** gains `partial`: the exact IoU against the whole file is below 0.97 only
  because bodies were left out, or bodies were left out at all. `converged` requires every body
  of the file (up to the limit) and exact IoU >= 0.97 against the whole file.
- **K9 (run outputs)** adds `bodies: {"n", "converted"}`, `exact_iou_file`, `budget`, and
  `unexplained.regions[].kind` (K15). Operations may carry `"body": int`.
- **K15 Residual kinds** (A provides; C writes; F shows; B may read).
  `cadflash.track_a.residual_kinds.classify_residual(program, target_mesh, hints=None) -> list`
  as in A-measure item 1. Consumers import it guarded.
- **K16 Deadline** (B provides; C passes). `GreedyResidualPolicy(..., deadline=None)`:
  an absolute `time.perf_counter()` value; `make_policy("search", deadline=...)` forwards it.
- **K17 New operations** (D provides; B, E, F consume). Names, fields and validation are fixed
  by the lead in a short note after phase 0, before D and B start.
- **K7** is restricted: a ranker may change time only.

## 6. Rules for every package

Unchanged from M2 (`docs/plan-m2.md` section 6): work only inside the repository; no
downloads, no `pip install`, no commit or push, no remote machine; outputs under
`cadflash_out/`; edit only owned files; tune on dev files and seeds 100 and above, report on
seeds 0 to 7; no branching on a seed, family, part or file name; every number from a quoted
command; estimates marked `[E]`; no local path, user name or host name in any committed file;
only the lead runs test files.

New in M3:
- **Timing.** Counts may be reported from a shared machine. A timing may be reported only with
  the machine's load stated; targets are judged on the lead's idle runs (decision 0035
  item 13). Where possible a package reports work counts next to time (exact booleans per part,
  candidates judged), which do not depend on load.
- **Memory.** A benchmark that starts workers runs at most two at a time.
- **Test files are published per file** in `docs/results/m2-numbers.md`. Reading that table
  is allowed; changing code because of a test file's row is not.

## 7. After the packages (lead)

1. Merge; suite; `a_mesh_v1`, `a_mesh_v2`, out-of-family dev, `real_v0` dev; then out-of-family
   test and `real_v0` test once; mesh2cad on the 17 test files.
2. `docs/results/m3-report.md` and the README from `tools/make_results.py`.
3. Decisions: launch gate; whether the residual that remains justifies a learned proposer
   (decision 0024's question, asked again with the kinds table); the larger real set as the
   benchmark of record if it has arrived.

## 8. Risks

| Risk | What we do |
|---|---|
| Speeding up the judge changes which candidate wins | Programs on `a_mesh_v2` clean are compared before and after; a change must be an improvement that is shown |
| Whole-file conversion multiplies time on assemblies | The limit of 8 bodies and the time budget; small bodies below `min_feature` are listed, not converted |
| New kinds lengthen the search and cause wrong kinds on prismatic parts | A kind is proposed only from its own mesh evidence (a cone, an angled plane); the regression rows guard the old parts |
| The residual classifier is itself wrong | It is tested on parts whose kinds are known by construction; `unknown` is a legitimate answer and its share is a target |
| Tuning on 23 dev files overfits | The test split is run once; the larger set (owner item 1) is the real answer |
| The count at 0.97 moves with one file | Counts are published with the median IoU, the band counts and the per-file table |
| CI cannot install CadQuery or OpenSCAD on a runner | Those tests are in the `cad` job and may be skipped there with the reason printed; the base jobs must be green |

## 9. Items that need the owner

None blocks M3. The same table is in decision 0035.

| # | Item | Source | Size | Why |
|---|---|---|---|---|
| 1 | 200 mechanical meshes with clear licences, picked by a written rule | Thingi10K | 100 to 300 MB [E] | a benchmark large enough for percentages, and an unseen test set |
| 2 | `ruff` | PyPI | about 15 MB [E] | run the lint job locally |
| 3 | First CI run and a follow-up push for its fixes | GitHub Actions | none | the workflow has never run |
| 4 | 100 to 200 photos of hand sketches | the owner's phone | under 500 MB [E] | Track B on real photos |
| 5 | PyPI release, hosted gallery, posts | | none | not asked for: launch gate not met |
| 6 | Remote RTX 5090 | | none | not requested |
