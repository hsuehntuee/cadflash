# M2 plan: out of the generator

Date: 2026-12-09. Lead decisions behind this plan: `docs/decisions/0023` to `0034`.
Base: the M1 tree, commit `1f6367f` (`docs/results/m1-report.md`).

**Status: done, closed by decision 0035 (2026-12-10).** Results against the targets of section 3:
`docs/decisions/0035-m2-review.md` and `docs/results/m2-report.md`. Not met: real dev success at
the default (11/23 against 12), the speed targets, clean real successes, the `multi` variant
(0/48), the suite time. The next plan is `docs/plan-next.md` (M3).

When it was written this file replaced an earlier draft in `docs/plan-next.md`; what was kept
from that draft is named in section 4.

## 1. Goal

After M2, this is true and measured:

> Give cadflash an STL from the web. It comes back as a short feature list with the part's own
> dimensions, and the accuracy it reports is the exact one. No operation in the list is
> redundant or a sliver; what could not be expressed is shown, not papered over. The user
> changes a named parameter (a thickness, the diameter shared by four holes) in the viewer,
> sees the exact part update, and exports the edited part as STEP, STL, OpenSCAD or a CadQuery
> script. The STEP and OpenSCAD outputs are checked against the kernel in the tests. The same
> table is published for the closest open competitor on the same files.

Not a goal of M2: new operation kinds, a learned model, Track B changes, a public launch
(decisions 0024, 0028, 0034).

## 2. Where we stand (measured 2026-12-09 on the M1 code)

### 2.1 Generated parts (from `docs/results/m1-report.md`)

| Measure | M1 |
|---|---|
| `a_mesh_v1` clean / rotated: success (exact IoU >= 0.97) | 48/48, 48/48 |
| `a_mesh_v1` clean / rotated: IoU >= 0.999 | 36/48, 36/48 |
| `a_mesh_v1` noisy: success against the input / against the truth | 33/48, 40/48 |
| In-process end-to-end median, clean (no CadQuery installed) | 239 ms |
| One cold command | 3.2 to 3.5 s |
| Out-of-family probe, shapes inside the operation set | 16/16 success, 8/16 at 0.999 |
| Crossing holes (ideal 4 operations) | 8 operations |
| Tests | 472 passed, 1 skipped, 186 s |

### 2.2 Real meshes, first run (lead, M1 code unchanged)

Forty mechanical meshes from Thingi10K, chosen by us (decision 0029). One cold
`python -m cadflash mesh2cad FILE -o DIR` per file, default settings, CadQuery installed. The
written `model.stl` was scored against the input, rotated into the output frame with
`frame.json`, by `cadflash.track_a.metrics.mesh_volume_iou` (exact manifold3d booleans on all
40). The scoring was a throw-away script of the lead; package A replaces it with
`bench/bench_real.py`, and its first job is to reproduce this table.

| Measure | Value |
|---|---|
| success, exact volume IoU >= 0.97 | **8/40** (dev 7/23, test 1/17) |
| exact IoU >= 0.95 / >= 0.90 | 18/40 / 26/40 |
| median exact IoU | 0.938 |
| parts whose own reported (voxel) IoU is >= 0.97 | 28/40 |
| parts whose reported IoU exceeds the exact IoU by more than 0.02 | 30/40 |
| median operations; parts with 20 or more; parts at `max_steps` | 12; 9; 3 |
| in-process time without export: median / p90 / max | 307 / 1,029 / 2,023 ms |
| export with CadQuery installed, median | 4,830 ms |
| STEP files written | 40/40 (the first ever; none has been checked) |

Per file (`Loop ms` is the closed loop only; `Run's own voxel IoU` is what the tool printed):

| File | Category | Split | Triangles | Exact IoU | Run's own voxel IoU | Status | Operations | Loop ms |
|---|---|---|---|---|---|---|---|---|
| `thingi_107066` | enclosure | dev | 2880 | 0.8762 | 1.0000 | converged | 10 | 106 |
| `thingi_107068` | enclosure panel | dev | 1214 | 0.9922 | 0.9955 | stopped | 8 | 176 |
| `thingi_129107` | plate | dev | 382 | 0.9278 | 0.9954 | stopped | 14 | 155 |
| `thingi_136023` | bracket | test | 9970 | 0.9534 | 0.9894 | stopped | 12 | 218 |
| `thingi_145331` | plate | dev | 4244 | 0.6090 | 0.9382 | stopped | 28 | 1752 |
| `thingi_153951` | enclosure | dev | 1630 | 0.3770 | 1.0000 | converged | 7 | 226 |
| `thingi_190249` | block | dev | 782 | 0.9776 | 0.9984 | converged | 3 | 124 |
| `thingi_240292` | frame | test | 1996 | 0.9643 | 0.9719 | stopped | 10 | 529 |
| `thingi_265592` | holder | dev | 182 | 0.9826 | 0.9894 | stopped | 6 | 144 |
| `thingi_363052` | fastener | test | 2850 | 0.9319 | 0.9497 | stopped | 14 | 414 |
| `thingi_37272` | holder | dev | 4450 | 0.9473 | 0.9522 | stopped | 13 | 1626 |
| `thingi_37568` | clamp | test | 280 | 0.9610 | 0.9904 | stopped | 12 | 328 |
| `thingi_40631` | enclosure | dev | 768 | 0.9657 | 0.9924 | max_steps | 32 | 383 |
| `thingi_42638` | mount | test | 502 | 0.9676 | 0.9904 | stopped | 8 | 340 |
| `thingi_42839` | bracket | dev | 428 | 0.9514 | 0.9587 | stopped | 11 | 253 |
| `thingi_42974` | mount | test | 1468 | 0.8752 | 0.9821 | stopped | 23 | 1007 |
| `thingi_43780` | enclosure | dev | 120 | 0.9808 | 0.9962 | stopped | 12 | 238 |
| `thingi_44710` | holder | test | 3172 | 0.9313 | 0.9569 | stopped | 16 | 836 |
| `thingi_46529` | plate | dev | 1058 | 0.8945 | 0.9634 | stopped | 19 | 464 |
| `thingi_482738` | holder | test | 3348 | 0.9570 | 0.9912 | stopped | 22 | 341 |
| `thingi_497408` | holder | dev | 1296 | 0.6181 | 0.8084 | max_steps | 32 | 1458 |
| `thingi_54820` | holder | test | 4016 | 0.9760 | 1.0000 | converged | 11 | 168 |
| `thingi_57854` | bracket | dev | 132 | 0.9825 | 0.9913 | stopped | 9 | 130 |
| `thingi_58069` | mount | test | 904 | 0.8350 | 0.9202 | stopped | 20 | 481 |
| `thingi_59492` | mount | dev | 112 | 0.9831 | 1.0000 | converged | 6 | 90 |
| `thingi_65002` | enclosure | dev | 996 | 0.5976 | 1.0000 | converged | 11 | 139 |
| `thingi_65003` | enclosure panel | test | 1434 | 0.4073 | 1.0000 | converged | 14 | 194 |
| `thingi_65004` | enclosure | dev | 1466 | 0.9655 | 0.9946 | stopped | 12 | 236 |
| `thingi_65561` | plate | test | 548 | 0.9328 | 0.9668 | stopped | 21 | 2002 |
| `thingi_69264` | tray | dev | 694 | 0.9625 | 0.9959 | stopped | 7 | 158 |
| `thingi_70921` | enclosure | dev | 1800 | 0.7326 | 0.9864 | stopped | 15 | 293 |
| `thingi_70923` | block | test | 692 | 0.8953 | 0.9893 | stopped | 6 | 101 |
| `thingi_709758` | cap | dev | 6022 | 0.7794 | 0.8322 | stopped | 19 | 916 |
| `thingi_735907` | cap | test | 1112 | 0.9536 | 0.9908 | stopped | 5 | 257 |
| `thingi_77335` | spacer/adapter | dev | 2136 | 0.9327 | 0.9681 | stopped | 16 | 945 |
| `thingi_84916` | enclosure | test | 3406 | 0.7084 | 0.9696 | max_steps | 32 | 829 |
| `thingi_85826` | spacer/bushing | dev | 360 | 0.9884 | 0.9964 | stopped | 4 | 87 |
| `thingi_85860` | holder | test | 416 | 0.8794 | 0.9851 | stopped | 23 | 546 |
| `thingi_91223` | mount | dev | 2360 | 0.9059 | 0.9938 | stopped | 10 | 190 |
| `thingi_98163` | connector | test | 518 | 0.9424 | 0.9970 | converged | 4 | 311 |

Resolution probe on six files (now `dev`), exact IoU at `--res 64 / 128 / 160`:

| File | 64 | 128 | 160 | Operations at 64 / 128 / 160 |
|---|---|---|---|---|
| `thingi_153951` | 0.377 | 0.900 | 0.933 | 7 / 9 / 13 |
| `thingi_65002` | 0.598 | 0.972 | 0.973 | 11 / 10 / 8 |
| `thingi_107066` | 0.876 | 0.904 | 0.457 | 10 / 10 / 3 |
| `thingi_129107` | 0.928 | 0.835 | 0.976 | 14 / 6 / 4 |
| `thingi_70921` | 0.733 | 0.835 | 0.605 | 15 / 22 / 1 |
| `thingi_145331` | 0.609 | 0.845 | 0.641 | 28 / 15 / 1 |

Loop time at 128 on these six: 354 to 4,610 ms.

Baseline probe (`mesh2cad` 0.40.0, three files, run while another job was using the machine,
so the times are upper bounds): 64 s, 16 s and 42 s per file; it wrote an exact face-by-face
STEP for one file and a parametric CadQuery script for one of three ("not supported yet" for the
other two). It is a serious tool with a different trade: exact surfaces, few features.

### 2.3 What this says

1. The reported accuracy is wrong on real parts (64^3 voxels cannot see thin walls). Fix first.
2. Resolution alone is not the fix: the search misbehaves away from 64^3.
3. Programs are too long, and nothing marks the operations that do not matter.
4. STEP export costs seconds and is inside the default path.
5. The generated benchmark hid all four.

## 3. Targets

Hard targets are done-criteria for the milestone and are measured by the lead on the merged
tree. "Phase 0" = measured by package A on the M1 code (an export of commit `1f6367f`) with the
new scoring, before the number can be compared.

| Area | Metric | M1 code | Hard target | Stretch |
|---|---|---|---|---|
| Honesty | `summary.json` exact IoU versus the benchmark's own score, every part of `a_mesh_v2` and `real_v0` | off by more than 0.02 on 30/40 real parts | within 0.002 on every part | |
| Honesty | runs that say `converged` with exact IoU below 0.97 | 5 of 40 real | 0 | |
| Real | `real_v0` dev success | 7/23 | >= 12/23 | >= 16/23 |
| Real | `real_v0` all 40 success (test run once by the lead) | 8/40 | >= 16/40 | >= 24/40 |
| Real | median exact IoU, all 40 | 0.938 | >= 0.96 | >= 0.975 |
| Clean | `a_mesh_v2` clean and rotated: clean success | phase 0 | >= 92/96 | 96/96 |
| Clean | real dev: successes that are clean | phase 0 | all but at most 2 | all |
| Clean | real, all 40: median operations; parts at `max_steps` | 12; 3 | <= 9; 0 | <= 7 |
| Clean | clean-up pass: parts that lose more exact IoU than the guard allows | n/a | 0 | |
| Clean | crossing-holes probe part, operations | 8 | <= 5 | 4 |
| Regression | `a_mesh_v1` clean and rotated success | 96/96 | 96/96 | |
| Exactness | `a_mesh_v1` clean parts with IoU >= 0.999 | 36/48 | >= 42/48 | 48/48 |
| Noise | `noisy` parts with IoU >= 0.97 against the truth | 40/48 | >= 44/48 | 48/48 |
| Pose | probe parts inside the operation set: clean versus rotated IoU difference | up to 0.022 | <= 0.005 | <= 0.002 |
| Speed | `a_mesh_v2` clean, in-process median, STEP excluded, clean-up included | 239 ms | <= 260 ms | <= 180 ms |
| Speed | real dev, in-process median / p90, STEP excluded | 307 / 1,029 ms (at 64^3, wrong answers) | <= 1,500 / <= 6,000 ms | <= 800 ms median |
| Speed | one cold `cadflash convert --no-step` on a generated part | 3.2 to 3.5 s | <= 1.3 s | <= 0.8 s |
| Export | STEP volume versus kernel, every `a_mesh_v2` clean part and every real dev result | never checked | within 0.1%, one valid solid | |
| Export | OpenSCAD render volume versus kernel, same parts | never rendered | within 0.5% | |
| Editing | parameter table applied unchanged reproduces the solid, every benchmark part | n/a | 100% | |
| Editing | every parameter moved by +5% and -5%: valid single solid or a reported warning, never an exception | n/a | 100% | |
| Editing | live preview round trip in the viewer, 12-operation part, median | n/a (voxel preview) | <= 150 ms | <= 60 ms |
| Editing | bolt circles and equal holes share one parameter (flange family, 8 seeds) | no | 8/8 | |
| Learn | oracle study and the ranker's measured effect | none | reported, with the gate decision | |
| Learn | `cadflash learn` on a folder of 20 generated parts writes a profile; `convert --profile` never lowers exact IoU | n/a | holds on `a_mesh_v2` clean | |
| Baseline | mesh2cad on all 40 real files and the 48 clean generated parts, same scoring | none | table published | |
| CI | workflow file; wheel built and installed wheel runs `cadflash demo a` | none | done locally | first green run |
| Suite | full test suite | 186 s | passes, <= 420 s | |

## 4. Work packages

Seven packages run in parallel on disjoint files. Nobody edits `src/cadflash/core/`,
`src/cadflash/track_b/`, `tests/core/`, `tests/track_b/`, `README.md`, `SPEC.md`, `LICENSE`,
`.gitignore`, `docs/decisions/` or `docs/plan-*.md`. Each package writes
`docs/results/m2-<id>.md`.

| Id | Title | Owns |
|---|---|---|
| A-bench | Cleanliness report, real-mesh benchmark, benchmark v2, baselines, results table | `bench/**`, `src/cadflash/track_a/{cleanliness,featurematch,metrics,meshgen}.py`, `tests/track_a/{test_cleanliness,test_featurematch,test_meshgen,test_bench_ood,test_bench_real,test_baselines}.py`, `tests/data/**`, `NOTICE`, `tools/make_results.py` |
| B-search | Search that works at any resolution, thin walls and pockets, loop guards, noise, fillets, `unexplained`, ranker hook | `src/cadflash/track_a/{search_policy,mesh_hints,fitting}.py`, `tests/track_a/{test_search_m1,test_search_m2,test_mesh_hints,test_end_to_end,meshparts}.py` |
| C-frontend | Exact acceptance, resolution from the part, `convert` command, batch, cold start, pose, summary | `src/cadflash/track_a/{align,voxelize,env,cli,stl_io}.py`, `tests/track_a/{test_align,test_voxelize,test_cli,test_frontend_m1,test_frontend_m2,mesh_fixtures_b}.py` |
| D-kernel | Exact judge, parametric scripts, verified STEP and OpenSCAD, polygon limit, export speed | `src/cadflash/track_a/{ops,executor,profiles,mesh_kernel,codegen_cq,codegen_scad,export,generator}.py`, `tests/track_a/{test_executor,test_profiles,test_mesh_kernel,test_export_m1,test_export_m2,test_generator_codegen,test_generator_hashes,test_step_cq,test_scad_render}.py` |
| E-cleanup | Clean-up pass, annotations, parameter table, `cadflash edit` | `src/cadflash/track_a/{simplify,annotate,params,edit_cli}.py`, `tests/track_a/{test_simplify,test_annotate,test_params,test_edit_cli}.py` |
| F-viewer | Parameter panel with live exact preview, export of the edited part, cleanliness card, CI, packaging | `src/cadflash/ui/**`, `src/cadflash/cli.py`, `src/cadflash/__init__.py`, `pyproject.toml`, `.github/**`, `tools/record_hero.py`, `tools/measure_viewer.py`, `docs/media/**`, `examples/**`, `tests/ui/**` |
| G-learn | `cadflash learn`: profile, candidate ranker, oracle study | `src/cadflash/model/**`, `tests/model/**` |

Kept from `docs/plan-next.md`: benchmark v2 scoring and the out-of-family test set (A);
noise-robust hints, fillet recovery, one hole per cylinder, `unexplained`, the oracle study
(B, G); cold start, canonical pose, multi-body, batch, relative paths in traces (C); polygon
limit 64, `corner_r` as opening, export speed (D); clean-up and annotations (E); CI file (F).
Dropped from M2: `revolve`, `chamfer`, counterbore, countersink, all Track B items, the gallery
command, exact meshes for every viewer step (decision 0024).

Package briefs are given to the coders by the orchestrator; the contracts below are the part
of them that is shared.

## 5. Contracts between packages

A consumer imports a provider's new module inside `try/except ImportError` and keeps working
(with the M1 behaviour or a clear message) when it is missing, because the packages are
written at the same time. Provider tests do not depend on consumers.

**K1. Cleanliness** (A provides; C, F, G consume).
`cadflash.track_a.cleanliness`:
- `default_min_feature(bounds) -> float`: `max(0.4, 0.004 * diagonal)`; `bounds` is `[[x0,y0,z0],[x1,y1,z1]]`.
- `cleanliness_report(program, target_mesh=None, *, min_feature=None, input_bodies=None) -> dict`
  with the keys of decision 0025: `redundant_ops`, `tiny_ops`, `sliver_ops`, `near_coincident`
  (each a list of step indices or index pairs), `bodies`, `bodies_extra`, `sliver_faces`,
  `n_ops`, `n_params`, `n_shared`, `untidy_values`, `min_feature_mm`, `min_feature_used`,
  `dirt` (int), `clean` (bool), `ms`. `program` is a list of `Action` or of dicts. Without
  `target_mesh`, `redundant_ops` is judged against the program's own solid (an operation whose
  removal leaves the solid unchanged).
- `format_cleanliness(report) -> str`: the one line of decision 0025.

**K2. Exact judge** (D provides; B, C, E, A consume). In `cadflash.track_a.mesh_kernel`:
- `class ExactJudge(target_mesh)`: `.ok` (False when the target is not a valid manifold; then
  every method raises `JudgeUnavailable`), `.target_volume`, `.iou(program) -> float`,
  `.volumes(program) -> {"inter", "union", "result", "target"}`,
  `.residual_boxes(program, max_boxes=8) -> {"missing_frac", "extra_frac", "boxes": [...]}`.
  It caches the solids of program prefixes, so judging a program that differs in its last
  operation costs one boolean.
- Existing functions keep their signatures (`program_to_manifold`, `program_to_trimesh`,
  `mesh_to_manifold`, `volume_iou`).

**K3. Export** (D provides; C, E, F consume). In `cadflash.track_a.export`:
- `export_program(program, grid, origin, pitch, out_dir, log=None, *, step=True, params=None) -> dict`:
  with `step=False` CadQuery is not imported. `grid` may be `None` when manifold3d is installed.
  With `params` (a table of K5) the scripts start with the named parameters and
  `params.json` is written (`outputs["params"]`).
- `export_step(program, out_dir, *, params=None, log=None) -> Path | None`.
- `program_to_cadquery(program, version="", params=None)` and
  `program_to_openscad(program, version="", fn=96, params=None)`.

**K4. Clean-up** (E provides; C calls). `cadflash.track_a.simplify.cleanup_program(program,
target_mesh, *, min_feature=None, simplify_budget=1e-3, hints=None, preferred=None,
voxel_ctx=None) -> (program, log)`. `voxel_ctx` is `(target_grid, origin, pitch)` for the
fallback guard. `log = {"changes": [{"stage", "ops", "iou_before", "iou_after", "note"}],
"removed_small": [{"op", "label", "volume_mm3", "bbox"}], "iou_before", "iou_after",
"ops_before", "ops_after", "program_before", "guard": "exact"|"voxel", "ms"}`.

**K5. Annotations and parameters** (E provides; C, D, F, G consume).
- `cadflash.track_a.annotate.annotate(program) -> {"groups": [{"kind": "equal_radius" |
  "equal_depth" | "bolt_circle" | "row" | "mirror", "members": [step indices], "values": {...}}]}`.
- `cadflash.track_a.params.build_param_table(program, annotations=None) -> table` (format of
  decision 0027: `version`, `params`, `refs`, `groups`),
  `apply_params(program, table, values: dict | None = None) -> program` (pure; raises
  `ParamError` naming the parameter), `table_values(table) -> dict`,
  `evaluate_ref(ref, values) -> float` with `value = const + sum(coef * values[name] * f(angle))`
  for terms `[name, coef]` or `[name, coef, "cos" | "sin", angle_deg]`.

**K6. Unexplained** (B provides; C writes; F shows). The policy's final decision carries
`info["unexplained"] = {"missing_frac", "extra_frac", "boxes": [{"kind": "missing" | "extra",
"min": [x, y, z], "max": [x, y, z], "volume_mm3"}]}` (voxel estimate). C replaces it with the
exact `ExactJudge.residual_boxes` when the judge is available.

**K7. Ranker hook** (B provides; G uses; C passes through). `GreedyResidualPolicy(...,
ranker=None, verify_chunk=4, min_feature=None)`. `ranker(obs, candidates) -> sequence of
float`, called once per decision with the unverified candidates (each has `meta["prior"]`);
the policy verifies them in descending score, `verify_chunk` at a time, and stops after the
first chunk that contains a candidate with gain above its acceptance threshold; if none is
found it verifies the rest. Without a ranker the M1 order is unchanged. `make_policy("search",
ranker=..., min_feature=...)` passes them on.

**K8. Profile** (G provides the file; C and E consume). `profile.json`:
`{"version": 1, "n_parts": int, "preferred": {"diameter": [values, most used first], "depth":
[...], "fillet_r": [...], "length": [...]}, "counts": {...}, "ranker": "file.npz" | null}`.
`cadflash.model.profile.load_profile(path) -> dict`;
`cadflash.model.ranker.load_ranker(path) -> callable` usable as K7's `ranker` (numpy only).

**K9. Run outputs** (C writes; A, E, F, G read). `summary.json` keeps its M1 keys and adds:
`exact_iou`, `voxel_iou`, `iou_method` (`exact` or `voxel128`), `res_used`, `passes`,
`bodies`, `cleanliness` (K1), `cleanup` (K4 log), `unexplained` (K6), `removed_small`,
`params` (`"params.json"`), `timings.cleanup_ms`, `timings.step_ms`, `config.min_feature`.
`metrics.iou` stays the voxel IoU. Paths in `summary.json` and in the trace are relative to
the output folder or bare file names. `params.json` (K5 table) and `program_raw.json` (the
program before clean-up) are written next to `program.json`.

**K10. Server API** (F provides).
- `POST /api/execute`: M1 body unchanged. New optional keys `params` (table), `values`
  (`{name: number}`), `preview` (`"voxels"` default or `"mesh"`). With `preview: "mesh"` the
  answer is `{"mesh": <mesh payload>, "volume_mm3", "cleanliness", "warnings": [...], "ms",
  "program"}`.
- `POST /api/export`: body `{program, params?, values?, formats?: [...]}`; answers a zip.
- The viewer server and `cadflash share` copy `params`, `cleanliness`, `cleanup`,
  `unexplained` and `exact_iou` from `summary.json` and `params.json` (next to the trace) into
  `run.end.data` of the trace they serve, as they already do for `final_mesh`.

**K11. Commands** (C and F). `cadflash.track_a.cli.register` adds `convert`, the hidden alias
`mesh2cad`, and (guarded) `cadflash.track_a.edit_cli.register(subparsers)` and
`cadflash.model.learn_cli.register(subparsers)`. `cli.py` itself does not name them.

**K13. Thinnest wall** (B provides; C consumes). `cadflash.track_a.mesh_hints.thinnest_wall(hints,
bounds=None) -> float | None`: the smallest distance in millimetres between two parallel,
opposite-facing hint planes whose faces overlap (a wall or a gap), or `None`. C chooses the
resolution of `--res auto` from it and falls back to 64 with escalation when it is missing.

**K14. Status** (C). `run.end.data.status` in the trace is the loop's own word and is not
changed (the core is frozen). `summary.json` carries `status` as decided after exact
acceptance: `converged` only when the exact IoU is at least 0.97, otherwise `approximate`
(or `failed`), plus `loop_status`. The viewer shows the status of `summary.json` when it has one.

**K12. Kept from M1**: contracts C1 to C9 of `docs/plan-m1.md`. `run_mesh2cad` keeps its
signature and gains keyword arguments with defaults.

## 6. Rules for every package

From M1, unchanged: work only inside the repository with `.venv/Scripts/python`; no downloads,
no `pip install`, no git commit or push, no remote machine; outputs under `cadflash_out/`; edit
only owned files; tune on seeds 100 and above, report on seeds 0 to 7; no branching on a seed,
family, part or file name; every number comes from a quoted command; estimates are marked
`[E]`; things that did not work are listed in the results file.

New in M2:
- **Public repository.** No absolute path of the development machine, user name or host name in
  any committed file, trace, example or results file. Write commands with relative paths.
- **Real meshes** are read in place from `CADFLASH_REAL_STL` (default: the sibling folder
  `../cadflash-data/real_stl`). Only `dev` files of `bench/real_split.json` may be opened, run
  or looked at. Nobody but the lead runs a `test` file. Real meshes and images of them are not
  copied into the repository (exception: package A's two CC0 test files, decision 0029).
- **Baselines.** `potracer` and `mesh2cad` are never imported under `src/`.
- **Timing.** One benchmark at a time on an otherwise idle machine, or say that the figure was
  taken under load. Several packages run at once, so timing figures in package reports are
  provisional; the lead re-measures after the merge.
- **A shared tree.** The full suite may fail because of another package's unfinished file.
  Report such failures; do not edit files you do not own. Your own test files must pass.
- A criterion that turns out to be wrongly worded is reported to the lead, not restated.

## 7. After the packages (lead)

1. Merge; full suite; `a_mesh_v1`, `a_mesh_v2`, the out-of-family dev set, `real_v0` dev, then
   the out-of-family test set and `real_v0` test once.
2. `docs/results/m2-report.md`: the headline of decision 0025 for each benchmark, the baseline
   table, the honesty checks, the oracle study and ranker gate, what failed.
3. README rebuilt from `tools/make_results.py` output; status paragraph rewritten; hero GIF
   re-recorded with the edit scene.
4. Decisions: launch gate (0034), ranker default (0028), whether a learned proposer is
   proposed (0024), M3 vocabulary from the measured `unexplained` regions.

## 8. Risks

| Risk | What we do |
|---|---|
| Exact acceptance makes every number worse | It makes them true. The M1-code numbers under the new scoring are published next to the M2 numbers. |
| The search cannot be made to work at 128 to 160 in one milestone | The hard target is modest (12/23 dev). If it is missed, the report shows the per-part exact IoU, and decision 0024's condition for a learned proposer applies. |
| Higher resolution makes the loop slow | Time on real parts is reported separately and honestly; the second pass runs only when the exact check fails. |
| The clean-up pass removes something the user wanted | Every removal is listed with its volume and place, the raw program is kept as `program_raw.json`, `--no-cleanup` and `--min-feature 0` exist. |
| Seven packages meet only at merge | Plain-dict contracts and guarded imports as in M1; the lead owns the merge and the final numbers. |
| The parameter table names features wrongly ("plate" on a part that is not a plate) | Names are generic by default (`body`, `boss_1`, `pocket_1`, `hole_1`); specific names only from unambiguous geometry. |
| mesh2cad beats us on IoU everywhere | Likely on exactness, since it copies surfaces. The table shows it; our claim is the feature list, the trace and the editing, each counted. |
| CI fails on Linux for reasons we cannot see locally | Expected in the first runs; the lead fixes after the push. No badge before a green run. |
| 40 real parts is a small sample | Counts, not percentages; a larger set is requested (section 9). |

## 9. Items that need the owner

None of these blocks M2.

| # | Item | Source | Size | Why |
|---|---|---|---|---|
| 1 | A second, larger real set: 200 mechanical meshes with clear licences, picked by a written rule (not by eye) | Thingi10K (same source as the 40) | 100 to 300 MB [E] | 40 parts is too few to quote a percentage; a rule-based sample removes our selection bias |
| 2 | 100 to 200 photos of hand sketches | the owner's phone | under 500 MB [E] | Track B numbers on real photos (unchanged from decision 0022) |
| 3 | PyPI release `0.2.0` | pypi.org (needs the owner's account) | none | `pip install cadflash`; only after the launch gate of decision 0034 is met |
| 4 | Hosted replay gallery | GitHub Pages of the repository | none | a link people can open without installing; after the launch gate |
| 5 | Launch posts | Hacker News, Reddit (3D printing, CAD), a short video | none | after items 3 and 4 |
| 6 | Remote RTX 5090 | owner's server | none | **not requested now.** The lead will ask with a written training plan only if held-out real success stays below 50% after M2 (decision 0024) |
