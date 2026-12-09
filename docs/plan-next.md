# M2 plan: beyond the generator

Date: 2026-12-09. Lead decisions behind this plan: `docs/decisions/0018` to `0022`.
Base: the M1 tree (`docs/results/m1-report.md`). Status: planned, not started.

## 1. Goal

After M2, this is true and measured:

> Give cadflash a mechanical mesh of a shape it was not developed on (coarse or dense
> tessellation, noisy, with missing faces, in any pose) and it returns the program a person
> would write: exact dimensions, fillets, chamfers, counterbores, countersinks and turned
> features as such, crossing holes as single holes, equal holes sharing one parameter. Where it
> cannot express something it says so and shows where. One cold command finishes in about a
> second.

The learned policy is not part of M2 and the remote GPU is not used (decision 0019). M2 produces
the evidence that decides whether a model is worth training.

## 2. Where M1 stands (measured 2026-12-09, merged tree, reference laptop)

From `docs/results/m1-report.md`; JSON files under `cadflash_out/bench/`.

| Measure | M1 |
|---|---|
| `a_mesh_v1` clean / rotated: success (IoU >= 0.97) | 48/48, 48/48 |
| `a_mesh_v1` clean / rotated: IoU >= 0.999 | 36/48, 36/48 |
| `a_mesh_v1` noisy: success against the input / against the noise-free truth | 33/48, 40/48 |
| In-process end-to-end median: clean / rotated / noisy (p90) | 239 / 233 / 585 ms (noisy p90 1,854 ms) |
| Stage medians, clean: load / align / voxelise / hints / loop / export | 16.8 / 3.6 / 17.0 / 9.6 / 112.4 / 59.0 ms |
| Stage medians, noisy (18,880 triangles): align / hints / loop | 66.3 / 104.1 / 256.5 ms |
| One cold `mesh2cad` command, wall | 3.2 to 3.5 s (pipeline 0.17 s; trimesh import 1.49 s, networkx 0.73 s of it) |
| Out-of-family probe, shapes inside the DSL: success, IoU >= 0.999 (clean / rotated) | 16/16; 5/8, 3/8 |
| Out-of-family probe, shapes outside the DSL: success | 8/12 |
| Probe: crossing holes (ideal 4 operations) | 8 operations |
| Probe: enclosure, clean versus rotated IoU | 1.0000 versus 0.9777 |
| Filleted plate with rounded slot (`plate_slot_rounded` seed 1) | polygon and square slot, IoU 0.9906, no fillet recovered |
| Track B F1 at levels 0 / 1 / 2 / 3 (verifier's run) | 1.000 / 1.000 / 0.967 / 0.940 |
| Track B arcs within 3% of the true radius at level 3 (builder) | 76% |
| Track B level-1 median total (verifier's run) | 125.8 ms |
| Tests | 472 passed, 1 skipped, 186 s |

Never run: `model.py` under CadQuery, a STEP file, `model.scad` in OpenSCAD, a wheel build, a
real downloaded STL, a real photo, an external baseline (decision 0022).

## 3. Targets

Hard targets are done-criteria. "Phase 0" means the baseline does not exist yet and is measured
on the M1 code by package E before the other packages start; the target is then fixed as written.

| Area | Metric | M1 | Hard target | Stretch |
|---|---|---|---|---|
| Regression | `a_mesh_v1` clean and rotated success | 96/96 | 96/96 | |
| Exactness | `a_mesh_v1` clean parts with IoU >= 0.999 | 36/48 | >= 45/48 | 48/48 |
| Exactness | `a_mesh_v2` exact rate (IoU >= 0.999 and all features matched), clean and rotated | phase 0 | >= 0.85 | >= 0.95 |
| Exactness | fillet recall on `plate_slot_rounded` and `l_bracket`, clean | phase 0 (expected near 0) | >= 0.9 | |
| Noise | `noisy` parts with IoU >= 0.97 against the truth | 40/48 | >= 46/48 | 48/48 |
| Noise | `noisy` in-process median (p90) | 585 ms (1,854) | <= 350 ms (<= 900) | <= 250 ms |
| Tessellation | success on `coarse`, `dense`, `holes`, `multi` variants | phase 0 | >= 0.9 each | |
| Speed | clean in-process median | 239 ms | <= 180 ms | <= 150 ms |
| Speed | one cold `mesh2cad` command, median wall | 3.2 to 3.5 s | <= 1.0 s | <= 0.7 s |
| Pose | probe parts inside the DSL: clean versus rotated IoU difference, every part | up to 0.022 | <= 0.002 | 0 |
| Programs | crossing-holes probe part, operations | 8 | <= 5 | 4 |
| Programs | mean operations / ground-truth operations on `a_mesh_v2` clean | phase 0 | <= 1.05 | |
| Programs | bolt circles and equal holes share one parameter in `model.py` (flange family) | no | 8/8 seeds | |
| Coverage | probe parts `countersunk_plate`, `chamfered_block`, `tapered_knob`, `gear_blank`: IoU >= 0.999 with the right operation kinds | 0/4 | >= 3/4, clean and rotated | 4/4 |
| Honesty | probe parts `rounded_block_3d`, `angled_hole_block`: `unexplained` volume reported and not counted exact | not reported | reported | |
| Held-out | out-of-family `test` parts (at least 20, unseen by packages A to D, F): success and exact rate | does not exist | reported, no target | success >= 0.8 |
| Track B | F1 at levels 2 / 3 | 0.967 / 0.940 | >= 0.98 / >= 0.96 | |
| Track B | arcs within 3% of the true radius at level 3 | 76% | >= 90% | |
| Track B | level-1 median total | 125.8 ms | <= 90 ms | <= 70 ms |
| Viewer | every step shown as a smooth exact mesh | final frame only | all steps | |
| Viewer | frame rate on the laptop's GPU at 64^3 | unknown (5 to 7 fps in software) | measured and reported | >= 50 fps |
| Suite | full test suite | 186 s | passes, <= 300 s | |

## 4. Work packages

Phase 0 is package E alone. Then A, B, C, D, F and G run in parallel on disjoint files. Nobody
edits `src/cadflash/core/`, `src/cadflash/model/`, `tests/core/`, `tests/model/`, `README.md`,
`SPEC.md`, `LICENSE`, `.gitignore` or `docs/decisions/`. Each package writes
`docs/results/m2-<id>.md`.

| Id | Title | Owns |
|---|---|---|
| E-bench (phase 0) | Benchmark v2, held-out out-of-family set, tessellation variants, results table generator | `bench/bench_mesh.py`, `bench/bench_ood.py`, new `bench/ood_parts_dev.py`, `bench/ood_parts_test.py`, `bench/bench_cold.py`, `track_a/meshgen.py`, `track_a/metrics.py`, new `track_a/featurematch.py`, `tests/track_a/test_meshgen.py`, `test_bench_ood.py`, new `test_featurematch.py`, new `tools/make_results.py` |
| A-search | Noise-robust hints, fillet recovery, exact polygon corners, single holes through crossings, `unexplained`, oracle study | `track_a/search_policy.py`, `track_a/mesh_hints.py`, `track_a/fitting.py`, `bench/bench_a.py`, new `tools/oracle_study.py`, `tests/track_a/test_search_m1.py`, `test_mesh_hints.py`, `test_end_to_end.py`, `meshparts.py`, new `test_search_m2.py` |
| B-frontend | Cold start, own STL reader, canonical pose, dense and multi-body meshes, batch mode, two-level resolution | `track_a/align.py`, `track_a/voxelize.py`, `track_a/env.py`, `track_a/cli.py`, new `track_a/stl_io.py`, `tests/track_a/test_align.py`, `test_voxelize.py`, `test_cli.py`, `test_frontend_m1.py`, `mesh_fixtures_b.py`, new `test_frontend_m2.py` |
| C-ops | New operations end to end (executor, kernel, three exports, candidate generators), polygon limit 64, `corner_r` as opening, new generator families | `track_a/ops.py`, `track_a/executor.py`, `track_a/profiles.py`, `track_a/mesh_kernel.py`, `track_a/codegen_cq.py`, `track_a/codegen_scad.py`, `track_a/export.py`, `track_a/generator.py`, new `track_a/proposers_m2.py`, `tests/track_a/test_executor.py`, `test_profiles.py`, `test_mesh_kernel.py`, `test_export_m1.py`, `test_generator_codegen.py`, new `test_ops_m2.py`, `test_generator_hashes.py` |
| F-cleanup | Program clean-up and design-intent annotations | new `track_a/simplify.py`, `track_a/annotate.py`, new `tests/track_a/test_simplify.py`, `test_annotate.py` |
| D-viewer | Exact-mesh steps, unexplained regions, Track A poster, gallery, CI file, GPU frame rate | `src/cadflash/ui/**`, `src/cadflash/cli.py`, `pyproject.toml`, `tests/ui/**`, `tools/record_hero.py`, `tools/measure_viewer.py`, `docs/media/**`, `examples/**`, new `.github/workflows/ci.yml` (written, never run) |
| G-trackb | Arc accuracy, levels 2 and 3, speed, SVG export | `src/cadflash/track_b/**`, `tests/track_b/**`, `requirements-track-b.txt`, `bench/bench_b.py` |

### E-bench (phase 0, before everything else)
1. `a_mesh_v2` as decided in 0020: success and exact tiers, feature match (`featurematch.py`),
   `noisy` scored against the truth, surface distance in the tables, variants `coarse`, `dense`,
   `holes`, `multi`, cold-command timing on a sample (`bench_cold.py`).
2. Out-of-family set: move the 14 probe parts to `ood_parts_dev.py`, add at least 6 dev parts
   and at least 20 `test` parts in `ood_parts_test.py`, each with its ground-truth feature list
   written by hand next to the builder. Test parts cover: brackets, housings, plates with slots,
   turned parts, parts with counterbores and countersinks, chamfered parts, and at least 4 parts
   the M2 DSL still cannot express. A test checks every part is watertight.
3. Run v1 and v2 on the M1 code and write `docs/results/m2-E-bench.md` with the phase-0
   baselines. Only then do the other packages start.
4. `tools/make_results.py` writes the README's numbers table from the JSON files, so no number
   in the README is typed by hand.
Done when: both benchmarks run on the M1 code inside 20 minutes each; every phase-0 cell of
section 3 has a number; the test parts' results exist in a JSON the other packages do not read.

### A-search
1. Hints on noisy meshes: estimate the normal noise once (as `align.py` does) and widen plane
   and cylinder tolerances with it; fit planes and cylinders by area-weighted least squares on
   the grouped faces. Hints cost at most 40 ms on 18,880 triangles (104 ms now).
2. Fillet recovery: a convex partial cylinder whose axis is the extrude direction and which is
   tangent to two hint planes proposes a `fillet` (and a fully rounded slot) directly.
3. Planes parallel to one principal axis but not axis-aligned become line hints in that
   sketch plane; polygon vertices snap to intersections of line hints (the hexagon goes from
   0.9894 to exact).
4. One hole per cylinder hint: when a cylinder hint spans a crossing, propose the hole over the
   hint's full extent before any piecewise candidate.
5. Call the proposers of package C through contract C2.
6. `unexplained`: after the loop, report the residual volume (missing, extra, as fractions and
   as up to 8 boxes in mm) in `info` so the environment can write it to `summary.json`.
7. Oracle study (`tools/oracle_study.py`): from benchmark traces, the share of loop time spent
   verifying candidates that were not chosen, and the end-to-end time if the chosen candidate
   had been ranked first. Writes `cadflash_out/bench/oracle_m2.json` and a paragraph in the
   results file. This is the evidence for decision 0019's gate.
Done when: the noise, exactness and fillet targets of section 3 hold on seeds 0 to 7 with
tuning on seeds 100 and above; synthetic `bench_a` stays within its M1 targets.

### B-frontend
1. Cold start: `stl_io.py` reads binary and ASCII STL with numpy only; trimesh, scipy
   submodules and everything else heavy are imported where first used. `python -X importtime`
   output before and after goes into the results file. Other formats still load through trimesh.
2. Canonical pose after alignment: order the axes by extent and fix the signs by a rule that
   depends only on the geometry, so a rotated input gives the same program as the aligned one.
   `frame.json` keeps the full rotation.
3. Dense meshes (about 200,000 triangles): the whole front end within 400 ms; hints may work on
   a decimated or face-merged copy if the plane and cylinder values stay within 0.01 mm.
4. Multi-body files: split into bodies; `--body largest|all` (default largest, with a line
   saying how many bodies were found); `all` writes one program per body.
5. Batch mode: `cadflash mesh2cad DIR -o OUT` runs every mesh in a folder in one process and
   writes one summary table.
6. Two-level resolution: when two parallel hint planes are closer than 2 voxels, run at
   `res 128` for that part (`--res auto`, the new default); report how often it triggers.
7. Write `unexplained` (contract C4) and call the clean-up pass (contract C3) in `finish`.
8. `trace.jsonl` and `summary.json` store input and output paths relative to the output
   directory (today an absolute input path is written into the trace; `cadflash share` already
   strips it, a posted `trace.jsonl` would not).
Done when: cold-command, pose and tessellation targets hold; all M1 front-end tests pass.

### C-ops
1. `hole`: optional `cbore_d`, `cbore_depth`, `csink_d`, `csink_angle` (counterbore and
   countersink on the entry side).
2. `chamfer {step, d}`: cuts the profile corners of an earlier extrude by `d` (2D, like `fillet`).
3. `revolve {axis: X|Y|Z, cu, cv, points: [[r, n], ...], mode}`: closed profile of 3 to 32
   points in (radius, position along the axis), full turn only.
4. Polygon limit 64 points (same validation otherwise). `corner_r` as the true opening
   (decision 0021), with the cross-implementation area test.
5. Each of these in the voxel executor, the manifold3d kernel, the CadQuery and OpenSCAD
   generators, with the M1 agreement test (kernel versus executor IoU >= 0.99 in two frames).
6. `proposers_m2.py`: candidates for the new operations from hints and residual (contract C2):
   cone hints for countersinks and tapers, coaxial cylinder pairs for counterbores, 45-degree
   line hints at profile corners for chamfers, a stack of coaxial cylinders and cones for
   revolve.
7. Three new generator families (`countersunk_plate`, `turned_shaft`, `chamfered_block`) added
   without changing the output of the six existing ones (hash test on seeds 0 to 31).
8. Export: `model.stl` and the kernel within 25 ms median on the clean benchmark (59 ms now).
Done when: the coverage targets hold; `a_mesh_v1` numbers are unchanged or better.

### F-cleanup
1. `simplify.cleanup_program(program, env_like) -> (program, log)`: merge coaxial holes and
   split extrudes, drop operations whose removal does not change the exact kernel solid, order
   additions before cuts where that is equivalent. A change is kept only if the exact volume IoU
   against the target mesh does not drop by more than 1e-4.
2. `annotate.annotate(program) -> dict`: groups of equal radii, bolt circles (centre, radius,
   count, start angle), linear rows, mirror-symmetric pairs, each with its members and the
   shared values (contract C5).
3. Rounding: values within 0.02 mm of a multiple of 0.5 mm (or of a hint) are rounded, under
   the same IoU guard.
Done when: the program targets of section 3 hold; the clean-up pass costs at most 30 ms median
per part; no benchmark part loses IoU through it.

### D-viewer
1. Smooth exact mesh for every step: the server and `cadflash share` build the kernel mesh of
   each program prefix and inject it (`step_meshes`), skipped above a size limit; voxels remain
   the fallback.
2. Show `unexplained` boxes in the rebuild pane and list them in the result card.
3. Annotations in the program panel (shared parameters, patterns); editing a shared value
   re-runs the exact kernel through `/api/execute`.
4. Poster frame and the first half of the hero GIF are Track A on a mesh input.
5. `cadflash gallery DIR -o site/`: a static index page over replay files, ready for a static
   host; nothing is published.
6. `.github/workflows/ci.yml` for Windows and Linux (pytest, the offline grep). It is committed
   and stays unused until the owner approves a repository.
7. Frame rate measured in headed Chrome on the laptop's GPU and reported.
Done when: UI tests pass unskipped; replay files open from `file://`; a 12-step replay with
step meshes is at most 1.5 MB.

### G-trackb
1. Arc radius accuracy at level 3: fit arcs on the de-wobbled centreline with a robust
   (geometric, not algebraic) fit; enforce tangency where a line meets an arc within 3 degrees.
2. Levels 2 and 3 F1; closed-loop rate 1.00 at every level.
3. Speed: observe is 31 of 50 ms in the demo loop; target level-1 median total 90 ms.
4. `sketch2dxf --svg` writes an SVG of the same entities; a test parses it back and compares.
Done when: the Track B targets hold on seeds 0 to 7 with tuning on seeds 100 and above.

## 5. Contracts between packages

**C1. Benchmark fields** (E provides). Every row of `a_mesh_v2` has `success`, `exact`,
`feature_recall`, `feature_precision`, `volume_iou`, `volume_iou_vs_clean`, `surface_dist_mm`,
`wall_ms`, `program_ops`, `gt_ops`, `unexplained_frac`. Ground-truth features come from the
program (generator families) or from the hand-written list (out-of-family parts).

**C2. Proposers** (C provides, A calls). `proposers_m2.propose(hints, residual, state) ->
list[Action]`, at most 16 candidates, each valid under `ops.py`. A imports it inside
`try/except ImportError` and verifies the candidates with the voxel executor like its own.
C tests the proposers alone on kernel meshes. Cone hints are added to the hints dict by C
under the key `cones` (`{axis, cu, cv, r0, r1, n0, n1, concave}`), computed by
`proposers_m2.extract_cones(mesh)`; B calls it next to `extract_hints`, guarded the same way.

**C3. Clean-up** (F provides, B calls). `simplify.cleanup_program(program, target_mesh,
origin, pitch, shape) -> (program, log)`; called in `finish` before export, guarded by
`try/except ImportError`; `--no-cleanup` skips it. `log` goes into the trace as a `log` event.

**C4. Unexplained** (A provides, B writes, D shows). `info["unexplained"] = {"missing_frac",
"extra_frac", "boxes": [{"kind", "min": [x, y, z], "max": [x, y, z], "volume_mm3"}]}` on the
final step; B copies it into `summary.json` and `run.end.data.unexplained`.

**C5. Annotations** (F provides, C and D consume). `annotate(program) -> {"groups": [{"kind":
"equal_radius"|"bolt_circle"|"row"|"mirror", "members": [step indices], "values": {...}}]}`.
`export_program(..., annotations=None)` gains this optional keyword; generators emit one named
parameter per group and fall back to M1 output when it is None. B passes it from `finish`.

**C6. Kept from M1**: contracts C1 to C9 of `docs/plan-m1.md` (hints dict, `make_policy`,
frame, export keys, mesh payload, entry points, kernel API). New hint keys are additions.

**C7. DSL.** New operation names and parameters exactly as in package C's brief above; `ops.py`
validation is the single definition. Programs without the new operations are unchanged.

## 6. Rules for every package

Unchanged from M1: work only inside the repository with `.venv/Scripts/python`; no downloads,
no `pip install`, no git commit or push, no remote machines; outputs under `cadflash_out/`;
edit only owned files; the full suite passes; tune on seeds 100 and above, report on seeds
0 to 7; no branching on a seed, family or part name; every number comes from a quoted command;
estimates are marked `[E]`; things that did not work are listed.

New in M2:
- Packages A to D and F do not run, read or look at `bench/ood_parts_test.py` or its results.
  The lead runs the test set once, after the merge.
- Time one benchmark at a time on an otherwise idle machine, or say that the figure is under
  load. A timing target that passes only on a cool machine is reported as such.
- A criterion that turns out to be wrongly worded is raised with the lead, not restated by the
  package.

## 7. After the packages (lead)

1. Merge; full suite; `a_mesh_v1`, `a_mesh_v2`, the out-of-family dev set, then the test set once.
2. `docs/results/m2-report.md` with the triple (success, exact, time), the held-out numbers and
   the oracle study.
3. Decide the learned policy from the oracle study and the remaining failures (decision 0019).
4. README numbers regenerated with `tools/make_results.py`; hero GIF re-recorded.

## 8. If the owner approves items of decision 0022

Each is a small task that can be added to M2 at any time, in this order:
1. CadQuery: un-skip the execution test, run `model.py` for every benchmark part, compare the
   STEP solid's volume with the kernel's (target: within 0.1%), fix what breaks.
2. Real STLs: run them unmodified, record success by eye and by IoU, add failures to the dev
   set and write `docs/results/real-stl-v0.md`. This is the first number that may be quoted
   about real parts.
3. hatchling: build the wheel, install it into a clean venv, run `cadflash demo a` and the UI
   tests from the installed package.
4. OpenSCAD: render `model.scad` for every benchmark part and compare volumes.
5. Name check, repository and CI, baselines, photos, release: as listed in decision 0022.

## 9. Risks

| Risk | What we do |
|---|---|
| New operations make the search slower or less reliable on the parts that work today | `a_mesh_v1` is a regression gate (96/96, time not worse than 10%); new proposers only add candidates and the voxel IoU still judges. |
| Revolve overlaps with extrude (a cylinder is both) | Clean-up prefers the M1 operations; revolve is proposed only when coaxial cylinders or cones with different radii stack along one axis. |
| The held-out set is still drawn by us | Said wherever the number appears; real STLs (decision 0022, row 2) are the fix. |
| Feature matching is itself wrong | It is tested on programs against themselves and against hand-edited copies; mismatches found by eye during M2 are fixed in E's code, never per case. |
| Seven packages meet only at merge | Contracts are plain dicts and guarded imports, as in M1; phase 0 fixes the benchmark first. |
| Cold start cannot reach 1 s because numpy and scipy alone are too slow to import | Then the measured floor is reported with the import profile, and batch mode and the server are the documented fast paths. |
