# M2 package C (frontend): exact acceptance, resolution from the part, `convert`, batch, cold start, pose

Date: 2026-12-09. Plan: `docs/plan-m2.md` (sections 2, 3, 5, 6); decisions 0024, 0025, 0026, 0031, 0032, 0034.

**Timing caveat.** Every time below was taken on a laptop (i9-13900H, Windows 11) while the other six
M2 packages were running their own jobs on it (CPU load 4% at the first cold-start measurement,
82% at the last). All timings are provisional; the lead re-measures after the merge. Accuracy
numbers do not depend on load, but they do depend on the other packages' files as they stood
during the run (search, clean-up and export were all being edited at the same time).

## What was built

| File | What |
|---|---|
| `src/cadflash/track_a/stl_io.py` | Binary and ASCII STL reader and writer in numpy; a small `Mesh` class with the properties the pipeline uses; other formats through trimesh, imported only then. |
| `src/cadflash/track_a/env.py` | `load_mesh` cleaning on plain arrays (trimesh only for winding repair and leftover holes); `prepare_mesh` (scale, body choice, alignment, canonical pose, hints, shared by all passes); `split_bodies`; `MeshToCadEnv.from_prepared`; `finish()` = snap (with profile values) -> `program_raw.json` -> clean-up (K4) -> annotations and parameter table (K5) -> export without STEP (K3) -> exact IoU of the program (K14) -> `frame.json`; `exact_iou`, `residual_regions` (K6 through `ExactJudge.residual_boxes`, voxel fallback), `preferred_pins`. |
| `src/cadflash/track_a/cli.py` | `convert` (alias `mesh2cad`, hidden), folder batch, `--res auto`, passes, acceptance by the written `model.stl`, STEP after the timed part, cleanliness report and line, `summary.json` (K9), `--profile`, `--body`, `--scale`, unit note; registers `edit` and `learn` when their modules exist. |
| `src/cadflash/track_a/align.py` | `canonical_pose`: signed axis permutation from geometry only (axes by extent, signs by centroid offset, then third moment, then position). |
| `src/cadflash/track_a/voxelize.py` | `RES_LADDER`, `resolution_for_wall`, `thinnest_wall_estimate` (fallback for K13), `cap_holes` on arrays. |
| `tests/track_a/test_frontend_m2.py` | 37 tests: STL reader, bodies, wall estimate, resolution choice, passes, acceptance, status, summary keys and paths, scale, canonical pose, the 8 probe parts rotated, profile snapping, `convert` and alias, batch, no CadQuery and no trimesh under `--no-step`, STEP outside `total_ms`. |
| `tests/track_a/{test_align,test_voxelize,test_cli,test_frontend_m1}.py`, `mesh_fixtures_b.py` | M1 tests kept, extended for the new keywords and fixtures (thin box, two bodies). |

## Commands

```
cadflash convert PATH -o OUT [--res auto|N] [--no-step] [--no-cleanup] [--min-feature MM]
                             [--simplify-budget F] [--body largest|all] [--profile FILE] [--scale F]
                             [--max-steps N] [--policy NAME] [--iou-done F] [--no-align] [--beam N] [--depth N]
cadflash mesh2cad ...        (same handler, not listed in the help)
```

`PATH` may be a folder: every `.stl/.obj/.ply/.off/.3mf/.glb/.gltf` in it is converted in one process
into `OUT/<stem>/`, and `OUT/summary.json` plus `OUT/summary.md` (one row per file) are written.

## 1. Exact acceptance

After the loop, snap and clean-up, `finish()` measures the program against the aligned input with
manifold3d (`mesh_kernel.volume_iou`; 128^3 voxels when the input is not a closed manifold,
`iou_method: "voxel128"`). The CLI then reads the written `model.stl` back (float32, vertices
merged, as any reader sees it) and measures it the way `metrics.mesh_volume_iou` does. **The file's
IoU is the result** (`summary.exact_iou`); the program's own value is kept as
`program_exact_iou` when the two differ by more than 0.001, with a note. `status` is `converged`
only at `exact_iou >= 0.97`, else `approximate` (`failed` as before); the loop's word is
`loop_status`, and the trace's `run.end.data.status` is unchanged (K14).

Why the file and not the program: on `thingi_40631` the program's solid scores 0.96 but its
`model.stl` scores 0.73. The program has two pieces that touch along an edge; manifold3d keeps
them apart, an STL cannot, and once the vertices are merged the file is a non-manifold surface
(two edges with four faces). A user who opens that file gets the 0.73 part, and every benchmark
scores the file. On `thingi_190249` the gap is smaller (0.9862 program, 0.9812 file): faces closer
than float32 resolution merge on reading. Accepting the program would have printed `converged`
on a file that is not.

Check on the real dev files (23 files, `bench/real_split.json`; one process, `--no-step`, all other
options default), each `summary.json` against an independent `metrics.mesh_volume_iou` of
`model.stl` and the input rotated by `frame.json`:

| Measure | M1 code (lead, plan section 2.2, dev part) | This package |
|---|---|---|
| summary IoU minus independent exact IoU, largest absolute difference | up to 0.623 (`thingi_153951`: 1.0000 printed, 0.377 exact) | 0.000000 on 23/23 |
| `converged` with exact IoU below 0.97 | 3 of 23 dev (`107066`, `153951`, `65002`) | 0 of 23 |
| success (exact IoU >= 0.97) | 7/23 | 11/23 |
| median exact IoU | (all 40: 0.938) | 0.9688 |
| median operations | (all 40: 12) | 9 |

Single file, the done-criterion command:

```
python -m cadflash convert tests/data/real/thingi_65002.stl -o cadflash_out/c_check/65002 --no-step
```

printed `result: approximate, IoU 0.9688 (exact kernel); the loop's voxel IoU at 160^3 was 0.9745; 9 operations, 2 passes (160, 64; kept 160)`;
the independent check gave 0.968770, the summary 0.96877 (M1: 1.0000 printed, 0.5976 exact).
`grep -c "[U]sers"` on its `trace.jsonl` and `summary.json`: 0 and 0.

## 2. Resolution from the part (`--res auto`)

1. Thinnest wall: `mesh_hints.thinnest_wall(hints, bounds)` (package B, K13) when it exists, else
   `voxelize.thinnest_wall_estimate` (closest pair of opposite-facing, overlapping axis-aligned
   faces). First pass at 64 unless that wall is under 2 voxels at 64, then the smallest of
   96/128/160 that gives 2 voxels (160 when none does).
2. After a pass: if `voxel - exact > 0.01` or `exact < 0.97`, one more pass one step up the ladder
   (or, from the top of the ladder, once at 64), at most 3 passes, and a pass is only started when
   its expected end (previous pass time scaled by `(res/prev)^2`) is within 6 s of the first pass's
   start. The kept pass has the highest exact IoU (ties within 1e-4: fewer operations); its files
   are moved into `OUT`, the others deleted. `summary.passes` lists every pass
   (`res, exact_iou, voxel_iou, iou_method, ops, loop_status, ms, kept`); `res_auto` gives the wall,
   its source and any skipped resolution with the reason.

Pass statistics on the 23 dev files (same run as section 1):

| Measure | Value |
|---|---|
| first resolution 64 / 96 / 128 / 160 | 7 / 4 / 2 / 10 |
| kept resolution 64 / 96 / 128 / 160 | 4 / 3 / 5 / 11 |
| files with 1 / 2 / 3 passes | 14 / 6 / 3 |
| files where a later pass was kept | 6 of 9 (`129107` 0.948 -> 0.982, `91223` 0.921 -> 0.958, `77335` 0.930 -> 0.946, `69264` 0.973 -> 0.981, `190249` 0.981 -> 0.983, `46529` 0.9436 -> 0.9439); `107066`, `153951`, `65002` kept their first pass (160) |
| files that became a success through a later pass | 1 (`129107`) |
| `total_ms` (all passes, STEP excluded) median / p90 / max | 4,174 / 6,430 / 10,737 ms (provisional: shared machine) |

Per file:

| File | Status | Exact IoU | Voxel IoU | Passes (res: exact / voxel / ops / ms) | Ops | Clean |
|---|---|---|---|---|---|---|
| `thingi_107066` | approximate | 0.9235 | 0.9832 | 160: 0.9235 / 0.9832 / 15 / 5106; 64: 0.8737 / 0.9956 / 9 / 1243 | 15 | no |
| `thingi_107068` | converged | 0.9900 | 0.9973 | 128: 0.9900 / 0.9973 / 4 / 1356 | 4 | yes |
| `thingi_129107` | converged | 0.9824 | 0.9893 | 96: 0.9476 / 0.9950 / 14 / 1715; 128: 0.9651 / 0.9780 / 6 / 1365; 160: 0.9824 / 0.9893 / 8 / 2509 | 8 | no |
| `thingi_145331` | approximate | 0.8496 | 0.8431 | 160: 0.8496 / 0.8431 / 18 / 10670 | 18 | no |
| `thingi_153951` | approximate | 0.9509 | 0.9713 | 160: 0.9509 / 0.9713 / 11 / 4422; 64: 0.8330 / 0.9981 / 7 / 1425 | 11 | no |
| `thingi_190249` | converged | 0.9828 | 0.9873 | 64: 0.9812 / 0.9984 / 3 / 465; 96: 0.9828 / 0.9873 / 3 / 607 | 3 | no |
| `thingi_265592` | converged | 0.9835 | 0.9877 | 64: 0.9835 / 0.9877 / 5 / 363 | 5 | yes |
| `thingi_37272` | approximate | 0.9498 | 0.9512 | 64: 0.9498 / 0.9512 / 10 / 2809 | 10 | yes |
| `thingi_40631` | approximate | 0.7274 | 0.9639 | 160: 0.7274 / 0.9639 / 21 / 5321 | 21 | yes |
| `thingi_42839` | converged | 0.9746 | 0.9746 | 160: 0.9746 / 0.9746 / 6 / 2353 | 6 | no |
| `thingi_43780` | converged | 0.9909 | 0.9928 | 160: 0.9909 / 0.9928 / 7 / 2367 | 7 | yes |
| `thingi_46529` | approximate | 0.9439 | 0.9467 | 96: 0.9436 / 0.9605 / 11 / 1872; 128: 0.9439 / 0.9467 / 11 / 2664; 64: 0.9250 / 0.9132 / 11 / 1358 | 11 | no |
| `thingi_497408` | approximate | 0.8760 | 0.9183 | 128: 0.8760 / 0.9183 / 23 / 5729 | 23 | no |
| `thingi_57854` | converged | 0.9902 | 0.9948 | 64: 0.9902 / 0.9948 / 3 / 611 | 3 | yes |
| `thingi_59492` | converged | 0.9986 | 0.9980 | 160: 0.9986 / 0.9980 / 5 / 1094 | 5 | yes |
| `thingi_65002` | approximate | 0.9688 | 0.9745 | 160: 0.9688 / 0.9745 / 9 / 4458; 64: 0.9538 / 0.9795 / 12 / 1943 | 9 | no |
| `thingi_65004` | converged | 0.9761 | 0.9831 | 160: 0.9761 / 0.9831 / 12 / 6283 | 12 | no |
| `thingi_69264` | converged | 0.9808 | 0.9830 | 96: 0.9728 / 0.9941 / 5 / 986; 128: 0.9808 / 0.9830 / 6 / 2084 | 6 | no |
| `thingi_70921` | approximate | 0.8860 | 0.9562 | 160: 0.8860 / 0.9562 / 18 / 8041 | 18 | no |
| `thingi_709758` | approximate | 0.7775 | 0.8232 | 64: 0.7775 / 0.8232 / 14 / 3854 | 14 | yes |
| `thingi_77335` | approximate | 0.9459 | 0.9636 | 64: 0.9300 / 0.9554 / 8 / 1554; 96: 0.9459 / 0.9636 / 11 / 2570 | 11 | no |
| `thingi_85826` | converged | 0.9928 | 0.9932 | 96: 0.9928 / 0.9932 / 4 / 1091 | 4 | yes |
| `thingi_91223` | approximate | 0.9584 | 0.9774 | 64: 0.9206 / 0.9488 / 7 / 1183; 96: 0.9478 / 0.9670 / 7 / 1277; 128: 0.9584 / 0.9774 / 8 / 1919 | 8 | yes |

`Clean` is package A's `cleanliness_report` as it stood during the run. Six files still have a
voxel IoU more than 0.02 above the exact one in the kept pass: for four of them (`40631`,
`497408`, `70921`, `709758`) the next pass was skipped by the 6 s budget (`summary.res_auto.skipped`
gives the reason), the other two (`107066`, `153951`) had their second pass and it was worse.

How these were produced (one process; the real meshes are read in place, only `dev` names):

```
python - <<'EOF'
import json, os, sys; from pathlib import Path
sys.path.insert(0, "src"); from cadflash.track_a.cli import run_mesh2cad
src = Path(os.environ.get("CADFLASH_REAL_STL", "../cadflash-data/real_stl"))
for n in json.load(open("bench/real_split.json"))["dev"]:
    run_mesh2cad(src / f"{n}.stl", Path("cadflash_out/c_check/real_dev2") / n, step=False)
EOF
```

followed by `metrics.mesh_volume_iou(model.stl, input @ R.T)` per folder with `R` from `frame.json`.

## 3. `finish()` and the summary

Order: snap (mesh-hint pins, then profile values, under the M1 IoU budget) -> `program_raw.json`
-> `simplify.cleanup_program(program, mesh, min_feature, simplify_budget, hints, preferred,
voxel_ctx)` (skipped with `--no-cleanup`) -> `annotate.annotate` + `params.build_param_table` ->
`export.export_program(..., step=False, params=table)` -> exact IoU -> `frame.json`. Each stage of
another package is a guarded import, and a stage that raises is logged and skipped. After
`total_ms` is taken: STEP (`export.export_step(program, out, params=table, log=...)`, M1 fallback
through the generated script), the cleanliness report (fed the written `model.stl` as
`result_mesh`) and the unexplained regions (`ExactJudge.residual_boxes`, else the policy's K6
info, else a voxel estimate).

`summary.json` keys: the M1 keys plus `exact_iou`, `program_exact_iou`, `voxel_iou`, `iou_method`,
`res_used`, `passes`, `res_auto`, `status`, `loop_status`, `bodies`, `cleanliness`, `cleanup`,
`removed_small`, `unexplained`, `params`, `notes`, `config.min_feature`, `config.simplify_budget`,
and `timings` with `cleanup_ms`, `snap_ms`, `params_ms`, `exact_ms`, `passes_ms`, `import_ms` and
`step_ms` (absent under `--no-step`, never part of `total_ms`). Every path is a bare file name.

Batch, the done-criterion check (three generated parts, STEP on, CadQuery installed):

```
python -m cadflash convert cadflash_out/c_check/batch_in -o cadflash_out/c_check/batch
```

3/3 converged; three subfolders, one `summary.json` and `summary.md`; `step_ms` 3,789 ms for the
first part (CadQuery import) and 84 and 119 ms for the next two (imported once).

## 4. Cold start

`python -X importtime`, one cold command on a generated 3-hole plate (`part0_plate_holes.stl`,
788 triangles), both measured during the same loaded period:

| Top-level import (cumulative ms) | M1 code (`git archive 1f6367f`), `mesh2cad` | This package, `convert --no-step` |
|---|---|---|
| `cadquery` | 7,027 (imported by the export, STEP inside the timed path) | not imported |
| `trimesh` (with networkx, scipy.optimize, shapely) | 1,799 | not imported |
| `cadflash.track_a.search_policy` (`from scipy import ndimage` at its top) | 898 | 886 |
| `numpy` | 158 | 132 |
| `scipy.spatial` (voxel Chamfer in `finish`) | (inside trimesh) | 66, since removed |
| sum of top-level imports | 10,550 | 1,433 |

What changed on this side: STL is read with numpy (`stl_io`), mesh cleaning works on arrays,
CadQuery is imported only by STEP export after `total_ms`, the cleanliness report gets the written
`model.stl` as a light mesh (it used to build a trimesh object: about 1.7 s of imports), and the
unused voxel Chamfer metric left `finish()` (70 to 190 ms per pass with its scipy.spatial import).

Wall time of `python -m cadflash convert part0_plate_holes.stl -o DIR --no-step`, 5 runs each:

| When | Runs (ms) | Median |
|---|---|---|
| before the two fixes above, load about 4% | 3,660 / 4,065 / 4,135 (3 runs) | 4,065 |
| after the cleanliness fix, load about 4% | 1,973 / 2,002 / 2,016 / 2,138 / 2,139 | 2,016 |
| final code, load 82% | 2,560 / 2,602 / 2,626 / 2,749 / 2,763 | 2,626 |

**The 1.3 s target is not met.** What is left, measured alone on the same machine: Python with
numpy 320 to 350 ms; `import scipy.ndimage` or `import scipy.sparse.csgraph` about 1,150 ms
(about 800 ms above numpy). Both are imported at the top of package B's files
(`search_policy.py`: `from scipy import ndimage`; `mesh_hints.py`: `scipy.sparse`,
`scipy.sparse.csgraph`). Our own run is about 300 ms (`total_ms`) plus about 150 ms after it
(cleanliness, unexplained, STL check). Without scipy at import the command would be near 1.0 s
[E]; that needs package B to import scipy lazily or replace `ndimage.label` and
`connected_components` with numpy.

## 5. Units, bodies, pose, paths

- **Units** (decision 0034): a part whose largest box side is under 5 or over 2,000 gets
  `note: the part is ... units across; cadflash reads STL units as millimetres ...`; `--scale F`
  multiplies the input, and `frame.json` records it (`p_aligned = rotation @ (scale * p_input)`).
- **Bodies**: `split_bodies` (numpy connected components; a closed inner shell with negative
  volume stays with its body as a cavity). `--body largest` (default) converts the largest and
  prints how many there were; `--body all` writes `OUT/body_<k>/` per body and a top summary.
  `summary.bodies` = `{n, mode, selected, volumes_mm3, triangles}`.
- **Canonical pose** after alignment: axes ordered by extent (ties: centroid asymmetry, then
  second moment), signs from the volume-centroid offset, then the third surface moment, then the
  part's position; `det = +1`. `frame.json` keeps the full rotation. Test: the 8 in-DSL parts of
  the M1 probe (`bench/ood_parts_dev.py`, first 8 `in_dsl`), each also under a random rotation:
  exact IoU within 0.005 for all 8 and the same operation list (kinds, parameters within 0.02 mm)
  for at least 4 (`test_probe_shapes_same_program_when_rotated`, passes).
- **Paths**: `summary.json` and the trace carry bare file names (`input.path`, `outputs`).

## 6. Regression

```
python bench/bench_mesh.py --seeds 8 --variants clean rotated
```

`clean: 48/48, rotated: 48/48, overall 96/96`. A first run of the same command, during a period of
concurrent edits by other packages, reported 15 parts as crashed and ended with a segmentation
fault before writing its JSON; four of those parts rerun alone all converged, and the full rerun
above had no crash. The cause was not found; native code (manifold3d, OCP) or a module read while
being rewritten are the candidates. Reported, not explained.

Owned tests:

```
python -m pytest -q tests/track_a/test_align.py tests/track_a/test_voxelize.py tests/track_a/test_cli.py tests/track_a/test_frontend_m1.py tests/track_a/test_frontend_m2.py
```

pass (126 tests, 90 s, at the last run). The full suite (`python -m pytest -q`, shared tree with every
package's files as they stood, machine loaded): 1041 passed, 1 xfailed (package A's frozen-M1
baseline check), 614 s.

## 7. What did not work, and what other packages should know

1. **Cold command 1.3 s: not met** (section 4). Blocker outside this package: scipy imported at
   the top of `search_policy.py` and `mesh_hints.py` (package B), about 800 ms.
2. **Programs whose STL is not the program** (package D export, packages B/E programs): on
   `thingi_40631` the kept program scores 0.96 as a solid and 0.73 as `model.stl`, because two of
   its pieces touch along an edge. This package now reports the file's number; the fix belongs
   where touching geometry is produced (search or clean-up) or in the export.
3. The 6 s budget for passes stopped the escalation on 4 of 23 dev files: a 160^3 pass alone took
   4 to 11 s on some files on the loaded machine. The budget is a constant (`AUTO_BUDGET_MS`), not
   tuned.
4. Higher resolution does not always help the search (plan section 2.2): `thingi_107066` and
   `thingi_153951` were worse at 64 than at 160 in their second pass; the kept pass is chosen by
   the exact IoU, so this never makes the result worse, it only costs time.
5. The cleanliness report and the unexplained regions run after `total_ms` but inside the
   command; the first cleanliness call of a process cost 2.1 to 3.3 s while it built a trimesh
   object. Fixed here by passing `result_mesh`; a later version of the cleanliness module that
   ignores `result_mesh` would bring it back (a test checks that trimesh is not imported).
6. Test adjusted to package A's new probe set: `bench/bench_ood.py` now loads 15 in-DSL parts
   (dev set); the pose test takes the first 8, which are the unchanged parts of the M1 probe.

## Follow-up after verification: cold start

scipy is no longer imported at module level: `search_policy.py` and `mesh_hints.py` use
`track_a/labels.py` (numpy union-find, the same labels as `ndimage.label` and
`csgraph.connected_components`; scipy is still used on grids above 64^3 or once it is loaded).
`python -X importtime` on a convert of the generated flange (seed 0, 2,704 triangles) shows no
scipy module. The wall time of `python -m cadflash convert gen.stl -o DIR --no-step` was
2,209 / 2,248 / 2,249 / 2,313 / 2,375 ms (median 2.25 s) at a CPU load of about 8% when the runs
started. The verifier had measured 2.63 s. **The 1.3 s target is still not met.**
`summary.json` gives a loop time of about 1.1 s on this part, which is the search itself (mostly
exact booleans in `search_policy._Judge.detail`). A further 0.3 to 0.4 s is Python with numpy
and the package's own imports.
