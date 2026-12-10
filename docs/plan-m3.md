# M3 plan: the same forty files, right and finished

Date: 2026-12-10. Status: closed on 2026-12-11 (review: `docs/decisions/0043-m3-review.md`,
report: `docs/results/m3-report.md`; next plan: `docs/plan-next.md`). Replaces `docs/plan-next.md` (the first M3 draft).
Lead decisions behind this plan: `docs/decisions/0035-m2-review.md` and 0036 to 0042.
Base: the M2 tree at commit `9a3988d` (`docs/results/m2-report.md`, `docs/results/m2-numbers.md`).

## 1. Goal

After M3, this is true and measured:

> Give cadflash an STL from the web, with one body or several. Within a few seconds, and never
> more than a stated limit, it comes back as a short feature list for the whole file. When the
> tool says `converged`, the list is also clean: no extra bodies, no faces that almost coincide.
> What is left over is shown with its volume and its kind. The same commit is green on Windows
> and Linux in CI.

Not goals of M3: new operation kinds (decision 0037), a learned model (decision 0035), Track B
features, a public launch before the gate of decision 0034 is met, a larger real set (asked of
the owner, not yet approved).

## 2. Where we stand

Measured by the lead on 2026-12-10, one job at a time on the idle reference laptop
(`docs/results/m2-numbers.md`):

| Measure | M2 |
|---|---|
| `real_v0` all 40: success / clean success | 20/40 / 12/40 |
| `real_v0` dev (23), default settings: success / clean success | 11/23 / 7/23 |
| `real_v0` test (17), run once: success / clean success | 9/17 / 5/17 |
| real, all 40: median exact IoU; failures at 0.95 to 0.97 / 0.90 to 0.95 / below 0.90 | 0.970; 9 / 6 / 5 |
| real, all 40: in-process median / p90 / max, STEP excluded | 5.1 / 11.7 / 89 s |
| real stage medians: loop / finish stages / clean-up | 1,979 / 1,032 / 190 ms |
| `a_mesh_v2` `multi`: success; `converged` while a body is missing | 0/48; 48 |
| `a_mesh_v2` clean / noisy / dense: median time | 544 / 4,835 / 5,895 ms |
| mesh2cad 0.40.0 on the 23 dev files: success / median IoU / scripts / median time | 22/23 / 0.9971 / 5/23 / 33 s |
| full suite | 1050 tests, 421 s idle |
| CI (first run, 48385157117) | `wheel` green; `lint`, `test`, `cad` red |

Two new measurements by the lead for this plan:

**The first CI run** (decision 0036). The `test` jobs fail on the same 266 tests on Windows with
Python 3.10 and on Linux with Python 3.12, and the `cad` job on 129. None is a Python 3.10 or a
Linux problem. The runners installed newer major versions than the tree was built on:
manifold3d 4.0.0 (ours: 3.5.5; `FillRule` is gone, so every exact boolean raises),
opencv-python-headless 5.1 (ours: 4.12; `HoughLinesP` returns another shape and the drawing code
gives other pixels, so 48 golden image hashes differ), trimesh 5.2.3 (ours: 4.10.1), numpy up to
2.6.0rc1 (ours: 2.1.3), scipy 1.18 (ours: 1.15.2). `lint` fails because ruff 0.17.6 with no
rule selection reports 289 findings; 3 of them are pyflakes findings (two unused imports, one
unused variable), the rest are style rules nobody chose. All of `src`, `tests`, `bench` and
`tools` parse under Python 3.10 (checked locally with `ast.parse` on a 3.10 interpreter).

**What the failing dev files are made of** (decision 0037; `python bench/surface_shares.py`,
result in `cadflash_out/bench/m3_surface_shares_dev.json`). Share of surface area, aligned
frame, 4 degree tolerance. `axis` = face of a principal plane, `wall` = side wall of an
extrusion along the axis named (one normal component is zero), `compound` = neither (cone,
sphere, torus, draft, free form). The M2 operation set can make `axis` and `wall` faces.

| Failing dev file | Exact IoU (M2) | axis | wall (X / Y / Z) | compound |
|---|---|---|---|---|
| `thingi_107066` | 0.9316 | 0.743 | 0.000 / 0.223 / 0.034 | 0.000 |
| `thingi_129107` | 0.9525 | 0.795 | 0.075 / 0.126 / 0.000 | 0.004 |
| `thingi_145331` | 0.8496 | 0.516 | 0.102 / 0.034 / 0.054 | 0.293 |
| `thingi_37272` | 0.9511 | 0.355 | 0.002 / 0.347 / 0.250 | 0.047 |
| `thingi_40631` | 0.9594 | 0.949 | 0.002 / 0.025 / 0.023 | 0.000 |
| `thingi_46529` | 0.9453 | 0.682 | 0.000 / 0.000 / 0.318 | 0.000 |
| `thingi_497408` | 0.8799 | 0.255 | 0.000 / 0.000 / 0.745 | 0.000 |
| `thingi_65002` | 0.9688 | 0.887 | 0.000 / 0.074 / 0.039 | 0.000 |
| `thingi_70921` | 0.9372 | 0.916 | 0.021 / 0.043 / 0.016 | 0.003 |
| `thingi_709758` | 0.7824 | 0.553 | 0.036 / 0.001 / 0.388 | 0.022 |
| `thingi_77335` | 0.9303 | 0.773 | 0.005 / 0.007 / 0.155 | 0.061 |
| `thingi_91223` | 0.9504 | 0.656 | 0.017 / 0.000 / 0.326 | 0.000 |

Of the 12 failing dev files, 8 have under 1% of their surface outside the M2 operation set, and
only 2 have 5% or more. Eight have slanted or curved walls along two different axes. All 23
dev files have one body. So:

1. The dev failures are, in the main, prismatic geometry that the search does not find or
   cannot afford, not geometry the vocabulary lacks. M3 adds no operation kind.
2. Walls along two axes (a profile on a second plane, a ramp or a chamfer along a straight edge
   seen from the side) are the first suspect for the files between 0.93 and 0.97.
3. The count is a surface share, not a residual volume. The residual classifier of package A
   measures the volume, and its table decides what M4 adds.

## 3. Targets

Hard targets are judged by the lead on the merged tree, one job at a time on the idle machine.

| Area | Metric | M2 | Hard target | Stretch |
|---|---|---|---|---|
| Honesty | `a_mesh_v2` `multi`: success; `converged` while a body is missing | 0/48; 48 | >= 44/48; 0 | 48/48 |
| Honesty | tool's own IoU within 0.002 of the benchmark, every part of every benchmark | all but `multi` | all | |
| Real | `real_v0` dev success, default settings | 11/23 | >= 15/23 | >= 17/23 |
| Real | `real_v0` all 40 success (test run once by the lead) | 20/40 | >= 26/40 | >= 30/40 |
| Real | median exact IoU, all 40 | 0.970 | >= 0.975 | >= 0.98 |
| Clean | real, all 40: successes that are not clean | 8 of 20 | at most 2 | 0 |
| Speed | real, all 40: in-process median / p90 / max, STEP excluded | 5.1 / 11.7 / 89 s | <= 2.0 / <= 6.0 / <= 20 s | <= 1.2 s median |
| Speed | `a_mesh_v2` clean / noisy / dense: median | 544 / 4,835 / 5,895 ms | <= 260 / <= 1,500 / <= 1,500 ms | <= 180 ms clean |
| Speed | cold `convert --no-step`: median of 12 parts; slowest family | 1,245 ms; 2.2 s | <= 1.0 s; <= 1.5 s | |
| Speed | a run over its time budget stops, says so, and still writes its outputs | no budget | always | |
| Memory | peak memory of one `convert` on any dev file and any `dense` part | not measured (1.5 to 2.6 GB seen) | measured; <= 1.2 GB | <= 600 MB |
| Residual | `unexplained` carries a kind per region; dev residual volume by kind published | no kinds | table published | `unknown` <= 30% of the volume |
| Regression | `a_mesh_v1` clean and rotated; `a_mesh_v2` clean and rotated clean success; noisy against the truth | 96/96; 96/96; 48/48 | unchanged | |
| Regression | out-of-family set, inside the operation set (dev and test) | 30/30 | 30/30 | |
| Export | STEP and OpenSCAD against the kernel on every real dev result | generated parts only | within 0.1% / 0.5%, valid solids | |
| Baseline | mesh2cad on all 40 real files, same table | 23 dev | all 40 | |
| Search | a ranker in the K7 hook cannot change the result | changed 3 of 48 noisy parts | identical programs with a reversed ranker | |
| Release | CI green on Windows and Linux; lint clean | red | green | badge in the README |
| Release | hero GIF with the edit scene and `examples/` regenerated from M3 code | M1 recordings | done | |
| Suite | plain `pytest -q` on the idle machine; everything in CI | 421 s | <= 300 s; CI runs all | |

The launch gate (decision 0034, amended by 0035) is unchanged: held-out real success at least
8/17 with every success clean, STEP verified on real results, README from JSON, CI green.

## 4. Work packages

Six packages run in parallel in one tree, on disjoint files. There is no phase 0: the
question it was to answer (which kinds to add) is answered by section 2.

Nobody edits `src/cadflash/core/`, `tests/core/`, `README.md`, `SPEC.md`, `LICENSE`,
`docs/decisions/` or `docs/plan-*.md`. Each package writes `docs/results/m3-<id>.md`.

| Id | Title | Owns |
|---|---|---|
| A-measure | Residual kinds, memory and stage columns, export checks on real results, mesh2cad on all 40, a faster cleanliness report | `bench/**`, `tools/make_results.py`, `src/cadflash/track_a/{cleanliness,featurematch,metrics,meshgen,residual_kinds}.py`, `tests/track_a/{test_cleanliness,test_featurematch,test_meshgen,test_bench_ood,test_bench_real,test_baselines,test_residual_kinds}.py`, `tests/data/**`, `NOTICE` |
| B-search | Loop time, deadline, prismatic near misses, no extra bodies, faces on faces, K7 made safe | `src/cadflash/track_a/{search_policy,mesh_hints,fitting,labels}.py`, `tests/track_a/{test_search_m1,test_search_m2,test_search_m3,test_mesh_hints,test_labels,test_end_to_end,meshparts}.py` |
| C-frontend | Whole-file conversion, status `partial`, time budget, finish stages, pass policy, memory | `src/cadflash/track_a/{align,voxelize,env,cli,stl_io}.py`, `tests/track_a/{test_align,test_voxelize,test_cli,test_frontend_m1,test_frontend_m2,test_frontend_m3,mesh_fixtures_b}.py` |
| D-kernel | manifold3d compatibility, kernel safety and speed, exports checked on real programs | `src/cadflash/track_a/{ops,executor,profiles,mesh_kernel,codegen_cq,codegen_scad,export,generator}.py`, `tests/track_a/{test_executor,test_export_m1,test_export_m2,test_generator_codegen,test_generator_hashes,test_mesh_kernel,test_profiles,test_scad_render,test_step_cq,test_kernel_m3}.py` |
| E-cleanup | Extra bodies and near-coincident faces on real results, shorter parameter tables, no native crash | `src/cadflash/track_a/{simplify,annotate,params,edit_cli}.py`, `tests/track_a/{test_simplify,test_annotate,test_params,test_edit_cli,test_cleanup_m3}.py` |
| F-release | CI to green, dependency bounds, lint, suite time, viewer additions, recordings | `.github/**`, `pyproject.toml`, `constraints/**`, `requirements-track-b.txt`, `src/cadflash/{cli,__init__}.py`, `src/cadflash/ui/**`, `src/cadflash/model/**` and `src/cadflash/track_b/**` (lint and compatibility only), `tests/conftest.py`, `tests/slow_tests.txt`, `tests/ui/**`, `tests/model/**`, `tests/track_b/**`, `tools/{record_hero,measure_viewer,lint_local}.py`, `docs/media/**`, `examples/**` |

The briefs given to the builders are the text of record for each package; this section lists
the work.

### A-measure
1. `residual_kinds.py` (contract K15) with tests on constructed parts whose kinds are known.
2. `bench/bench_real.py`: residual kinds per file and summed, peak memory of the worker,
   per-stage times, a STEP and an OpenSCAD check of each written result (second process,
   outside the timed path), body counts and the whole-file IoU.
3. `cleanliness.py`: the report inside a run cost 14.6 s on one file; same counts, bounded time.
4. mesh2cad on all 40 files (`--real all`), cached results of the dev files reused.
5. `bench/select_real.py`: the written sampling rule for a larger set; downloads nothing.
6. `tools/make_results.py`: M3 tables, including the residual-kind table and a README block.

### B-search
1. Loop time: fewer exact judgements per decision, without changing which candidate wins.
2. Deadline (contract K16).
3. The prismatic near misses of section 2: say per failing dev file what the missing volume
   is, then fix the general cause (profiles on a second plane, walls along two axes first).
4. No `add` that creates a body the target does not have; faces land on existing faces.
5. K7: the result does not depend on the order of verification.
6. Noisy and dense inputs inside the time targets.

### C-frontend
1. `--body whole` is the default (contract K17, decision 0038): the whole file is the target
   and the IoU is against the whole file.
2. Status `partial` (K14) and `summary.json` additions (K9).
3. Time budget (K18, decision 0039), default 20 s.
4. Finish stages once per run, on the pass that is kept; snap bounded.
5. Pass policy of `--res auto`; memory under 1.2 GB; cold start per family.

### D-kernel
1. `mesh_kernel` works with manifold3d 3.x and fails with one clear message on a version it
   does not know, instead of an `AttributeError` per boolean (the CI failure).
2. A checked boolean: inputs validated before the native call; no access violation reaches
   the user (shared helper for E).
3. `ExactJudge`: lower cost per judged program and lower memory, same answers.
4. STEP, OpenSCAD and STL read-back verified on the programs of the real dev files (tests
   marked `real`, `cad`, `scad`), including programs with several disjoint bodies.
5. Golden hashes and M2 scripts unchanged.

### E-cleanup
1. Extra bodies removed or joined under the exact guard; near-coincident faces unified with a
   budget that follows program length.
2. Target: at most 2 real successes that are not clean; clean-up median on dev <= 200 ms and
   never past the run's deadline.
3. Parameter tables on real results: fewer parameters (76 for 12 operations on one file now).
4. The native crash seen at `(s ^ target).volume()` is bounded, with a test.

### F-release
1. CI green by reasoning from the log of run 48385157117 (decision 0036): tested-version
   constraints, upper bounds, explicit ruff rules, a pinned ruff, and compatibility fixes that
   are certain.
2. Suite: `slow` marker applied from one list, plain `pytest -q` under 300 s, CI runs all.
3. Viewer: residual kinds, body list, time-budget notice, `unlink` of a shared parameter.
4. Recordings: hero GIF with the edit scene; `examples/` regenerated.
5. Version `0.3.0.dev0`.

## 5. Contracts

M2 contracts K1 to K14 stay, with these changes and additions. A consumer imports a new
function guarded (`try: ... except ImportError`) and passes a new keyword only when the callee
accepts it (`cli._accepts`), so the tree works at every moment of the parallel build.

- **K7** is restricted: a ranker may change time only, never the chosen program.
- **K9 (run outputs)** `summary.json` gains
  `bodies: {"n": int, "converted": int, "mode": "whole" | "largest" | "each", "dropped_small": int}`,
  `exact_iou_converted` (IoU against the converted bodies only; present when bodies were left
  out), `budget: {"seconds": float, "exhausted": bool, "stage": str | null}` and
  `unexplained.regions[].kind`. `exact_iou` is always against the whole file as loaded.
- **K14 (status)** gains `partial`: bodies of the file were left out (by `--body largest`, or
  because the file has more than 8 bodies). `converged` requires exact IoU >= 0.97 against the
  whole file. A run stopped by its budget keeps the status its IoU gives and sets
  `budget.exhausted`.
- **K15 Residual kinds** (A provides; C writes into the summary; F shows).
  `cadflash.track_a.residual_kinds.classify_residual(program, target_mesh, hints=None, max_regions=8)`
  returns a list of `{"kind", "sign", "volume_mm3", "frac", "min", "max"}`, largest first.
  `sign` is `"missing"` (target material the program lacks) or `"extra"`. `frac` is the share of
  the target volume. Kinds: `prismatic` (every target face bounding the region is an `axis` or
  `wall` face: the operation set could have made it), `cone` (constant-slope compound faces:
  chamfer, countersink, cone), `curved` (other compound faces), `small_features` (thinner than
  `min_feature`), `thin_wall`, `extra_body` (program material in a component the target does
  not have), `unknown`.
- **K16 Deadline** (B provides; C passes). `GreedyResidualPolicy(..., deadline=None)`: an
  absolute `time.perf_counter()` value, checked at least once per decision and between exact
  judgements. Past it the policy stops and the step info carries `budget_exhausted: True`.
  `make_policy("search", deadline=...)` forwards it.
- **K17 Body modes** (C). `run_mesh2cad(..., body="whole")`; CLI `--body whole|largest|each`.
  `whole`: the file is one target and one program, at most 8 bodies (the 8 largest, then
  `partial`). `largest`: as M2, status `partial` when the file has more bodies. `each`: every
  body into its own folder (the M2 `all`; `all` stays as an alias).
- **K18 Time budget** (C). `run_mesh2cad(..., time_budget=20.0)`; CLI `--time-budget SECONDS`
  (0 = none). It covers the in-process run from load to `summary.json`, STEP excluded.
- **K19 Checked booleans** (D provides; E, A may use).
  `cadflash.track_a.mesh_kernel.solid_ok(solid) -> bool` and
  `checked_volume(fn) -> float | None` (runs a boolean thunk on validated inputs and returns
  `None` instead of raising or crashing where that can be known beforehand).
- **K20 Test tiers** (F). Marker `slow` is applied by `tests/conftest.py` from
  `tests/slow_tests.txt` (one node id or prefix per line) and may also be set in a test file.
  Plain `pytest -q` deselects `slow`; `pytest -q -m "slow or not slow"` runs everything.

## 6. Rules for every package

- Work only inside the repository. No downloads, no `pip install`, no commit, no push, nothing
  on GitHub, no remote machine. Outputs under `cadflash_out/` (ignored by git); delete large
  intermediates; the disk is small.
- Edit only owned files. A change needed in another package's file is written into the
  package's results file as a request, with the exact lines.
- Tune on the 23 dev files and on generated seeds 100 and above; report on seeds 0 to 7. Never
  run cadflash on the 17 real test files (`--split test` and `--split all` are the lead's).
  No branching on a seed, family, part or file name.
- Every number comes from a quoted command. Estimates are marked `[E]`. A timing is reported
  with the machine's load; counts (exact booleans per part, candidates judged) are preferred.
- No local path, user name or host name in any committed file.
- At most two benchmark workers at a time. Run your own test files while building; run the
  whole suite once at the end.
- Code must parse under Python 3.10 and import no unused name (the lint job checks pyflakes
  rules; `python tools/lint_local.py` is the local check once package F has written it).
- potracer and mesh2cad are baselines: never imported from `src/`.

## 7. After the packages (lead)

1. Merge; suite; `a_mesh_v1`, `a_mesh_v2`, out-of-family dev and test, `real_v0` dev; then
   `real_v0` test once; cold benchmark; viewer timing.
2. `docs/results/m3-report.md`, `docs/results/m3-numbers.md` and the README from
   `tools/make_results.py`.
3. The orchestrator pushes; the CI run is read; a second push for what only a runner can show.
4. Decisions: launch gate; which operation kinds M4 adds, from the residual-kind table;
   whether a learned proposer is justified (decision 0024's question).

## 8. Risks

| Risk | What we do |
|---|---|
| CI can only be confirmed after a push | Package F reasons from the log, pins the versions the tree was built on, and lists what it could not check; one follow-up push is expected |
| Pinned versions have no wheel for some Python and system pair | The constraints file is used by the required jobs on Python 3.10 and 3.12; a separate job without constraints reports drift and is allowed to fail |
| Speeding up the judge changes which candidate wins | Programs on `a_mesh_v2` clean are compared before and after; a change must be an improvement that is shown |
| The whole file as one target lets a cut for one body touch another | Candidates are judged against the whole file, so such a cut loses; `multi` is the test; body tags are the fallback (decision 0038) |
| The time budget hides failures | A budget stop is printed, written to the summary and counted in the benchmark table |
| No new kinds leaves real files failing | The residual-kind table says how much volume each kind holds; decision 0037 is revisited with it |
| Tuning on 23 dev files overfits | The test split is run once; the larger set (owner item 1) is the real answer |
| Parallel builders exhaust memory | Two workers at most per package; memory is a target of this milestone |

## 9. Items that need the owner

None blocks M3 except the push that shows CI. Details: decision 0042.

| # | Item | Source | Size | Why |
|---|---|---|---|---|
| 1 | Push of the M3 tree and one follow-up push | GitHub (orchestrator) | none | CI can only be confirmed on a runner |
| 2 | 200 mechanical meshes with clear licences, picked by the rule of `bench/select_real.py` | Thingi10K | 100 to 300 MB [E] | a benchmark large enough for percentages; an unseen test set |
| 3 | `ruff` in the development environment | PyPI | about 15 MB [E] | run the lint job locally |
| 4 | 100 to 200 photos of hand sketches | the owner's phone | under 500 MB [E] | Track B on real photos |
| 5 | PyPI release, hosted gallery, posts | | none | not asked for: launch gate not met |
| 6 | Remote RTX 5090 | | none | not requested |
