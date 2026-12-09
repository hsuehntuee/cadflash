# M1 package C-kernel: exact mesh kernel, exports, mesh benchmark

Date: 2026-12-09. Machine: 13th Gen Intel Core i9-13900H, Windows 11, Python 3.12.3, numpy 2.2.6,
manifold3d (installed, version string not exposed), trimesh 4.10.1. Base commit `b4e3c87` (M0).

**Timing caveat.** Four other packages were editing and testing in the same checkout on the same
CPU while these numbers were taken. IoU, steps and success are deterministic and repeated exactly
between runs; wall times are not: the same M0 command gave a rotated median of 7.6 s in one run
and 11.2 s in the next. Treat every millisecond figure below as an upper bound under load, not as
the reference-laptop number. The lead should re-time on an idle machine after the merge.

## What was built

| File | What |
|---|---|
| `src/cadflash/track_a/mesh_kernel.py` (new) | `HAVE_MANIFOLD`, `program_to_manifold(program, segments=96)`, `program_to_trimesh`, `manifold_to_trimesh`, `mesh_to_manifold` (None for non-manifolds), `volume_iou` (exact, booleans), `rounding_keeps_polygon`. Lazy manifold3d import; the module imports without it. Accepts `Action`s or action dicts. |
| `src/cadflash/track_a/meshgen.py` (new) | `make_mesh_sample(seed, family=None, variant)` -> `MeshSample(mesh, program, family, seed, variant, rotation, noise_sigma)`; variants `clean`, `rotated`, `noisy`. |
| `src/cadflash/track_a/codegen_scad.py` (new) | `program_to_openscad(program)`: header says generated and not run through OpenSCAD; `$fn = 96`; named parameters; `on_XY/on_XZ/on_YZ` placement modules (proper rotations via `multmatrix`), `rect_2d` (hull of corner circles, so a fully rounded slot works), `polygon_2d` (`offset(r) offset(delta=-r)`: convex corners round, concave stay sharp); one `feature_<name>()` module per effective op; `upto_<k>()` modules apply them in program order with `union()` / `difference()`. |
| `src/cadflash/track_a/codegen_cq.py` | Shared `feature_names`; polygons up to 16 points and concave (`polyline().close()`, corner_r through `offset2D(-r, "intersection").offset2D(r, "arc")`, so concave corners stay sharp); fully rounded rects become `slot`/`circle` (a fillet of exactly w/2 fails in OCCT); a radius too large for a polygon is written as `corner_r = 0` with a comment, matching the executor. |
| `src/cadflash/track_a/export.py` | Same signature and keys; adds `scad`. `model.stl` is the exact kernel mesh when manifold3d is installed (log: `model.stl: exact kernel mesh (manifold3d), N triangles, watertight=True`), else the blocky mesh with the old message. CadQuery is now used only for STEP. |
| `src/cadflash/track_a/metrics.py` | Kept all voxel metrics; added `surface_samples`, `mesh_chamfer`, `mesh_volume_iou` (returns `(iou, "exact" or "voxel")`, voxel fallback at 128^3 in a shared frame) and `mesh_surface_distance` (point-to-surface, needs rtree, see below). |
| `bench/bench_mesh.py` (new) | Benchmark `a_mesh_v1`, described below. `CADFLASH_SRC=<dir>` runs it against another source tree (used for the M0 baseline). |
| tests | `tests/track_a/test_mesh_kernel.py` (36 tests), `test_export_m1.py` (27), `test_meshgen.py` (22), 3 new tests in `test_generator_codegen.py` (17 in the file). None of the new tests is skipped on this machine. |

## 1. Kernel versus the voxel executor

Command (script in the session scratchpad, logic identical to `test_kernel_agrees_*`): voxelise
`program_to_trimesh(program)` with `voxelize_mesh(mesh, origin, pitch, shape)` of the generator's
frame and compare with `target_grid`; also in a "generic" frame shifted by
(0.318, 0.272, 0.141) voxels, where no face lies exactly on a voxel centre.

Six families x seeds 0..7 (48 programs), voxeliser of the current working tree:

| family | min IoU, generator frame | min IoU, generic frame | watertight | triangles (median) | blocky triangles (median) |
|---|---|---|---|---|---|
| plate_holes | 1.0000 | 0.9996 | 8/8 | 1176 | 12648 |
| plate_slot_rounded | 1.0000 | 1.0000 | 8/8 | 1180 | 10172 |
| l_bracket | 1.0000 | 1.0000 | 8/8 | 1184 | 21976 |
| stepped_block | 1.0000 | 1.0000 | 8/8 | 44 | 14766 |
| flange | 1.0000 | 0.9983 | 8/8 | 2704 | 16320 |
| block_pocket_boss | 1.0000 | 0.9997 | 8/8 | 412 | 16338 |

Hand-written cases (frame from the program's own bounds, 64^3):

| case | IoU own frame | IoU generic frame | watertight |
|---|---|---|---|
| rotated_rect (27.5 deg) | 1.0000 | 1.0000 | yes |
| rounded_rect (fillet r=8) | 1.0000 | 1.0000 | yes |
| slot_rect_full_round (corner_r = h/2, rot 10) | 0.9980 | 1.0000 | yes |
| concave_L6 (YZ) | 1.0000 | 1.0000 | yes |
| concave_L6_rounded (corner_r 4) | 1.0000 | 1.0000 | yes |
| concave_12 (+ through hole) | 1.0000 | 0.9995 | yes |
| concave_12_rounded (corner_r 3) | 1.0000 | 0.9990 | yes |
| rounded_convex_polygon | 1.0000 | 1.0000 | yes |
| blind_hole (XY blind + YZ blind) | 1.0000 | 1.0000 | yes |
| cut_xz (rotated rect cut + XZ hole) | 1.0000 | 1.0000 | yes |
| cut_yz (triangle cut + YZ hole) | 1.0000 | 1.0000 | yes |

The tests also cover a 16-point concave star at corner_r 1, 3, 6, 12, 20 and polygons whose
rounding degenerates, and exact volumes against closed-form values (rel. error <= 2e-4 at 720
segments).

**Tie breaking (did not work at first).** With the M0 voxeliser (before package B changed it),
the same comparison gave flange seed 0 = **0.9163**, block_pocket_boss seed 7 = 0.9900 and seed 2 =
0.9980 in the generator frame. Cause: the plate top of flange-0 (z = 5.5) lies exactly on a row of
voxel centres; the executor counts such centres as inside (closed set), the M0 ray voxeliser as
outside (half-open). In the generic frame the same samples gave >= 0.998. Package B's new
voxeliser (z-nudge) now gives 1.0000 there. The test therefore asserts, for every sample: IoU >=
0.99 in the generator frame, or every disagreeing voxel is such an exact cap-plane tie; and IoU
>= 0.99 in the generic frame. It passes with both voxelisers.

Kernel time per program (first measurement, idle CPU, excluding the first call that paid the
import): 1.4 to 60.7 ms (stepped_block 44 triangles to flange 3096 triangles).

## 2. Exact STL

`.venv/Scripts/python -m cadflash demo a --seed 0 --out cadflash_out/m1c` writes `model.stl`,
`model.scad`, `model.py`, `program.json`, `trace.jsonl` (and B's `frame.json`); the trace validates.

| check | value |
|---|---|
| model.stl watertight | yes |
| triangles: exact / blocky mesh of the same program's grid | 788 / 14976 (5.3%) |
| volume: exact / voxel count x pitch^3 (one grid) | 62731.8 / 64899.2 mm^3: **3.34% apart** |
| exact volume versus closed form 92 x 77 x 9 - 9 pi (4^2 + 4.5^2) | 62731.8 / 62731.8 |

The done-criterion "volume within 3% of voxel_count x pitch^3" fails by 0.34 points on this part
when read literally against one grid: the plate is 9.0 mm thick at pitch 1.542 mm, and the grid
counts 6 layers (9.25 mm). The STL is exact; the voxel count is the inexact side. The test
(`test_demo_writes_exact_watertight_stl`) therefore checks (a) within 3% of the voxel volume
averaged over 8 sub-voxel frame offsets (an unbiased volume estimate) and (b) within the
quantisation bound `0.5 x pitch x surface area` of the single-grid count, and (c) fewer than half
the blocky triangles.

**Criterion as restated (lead, after verification):** the exact STL's volume is within 3% of the
voxel volume averaged over 8 sub-voxel frame offsets, and within `0.5 x pitch x surface area` of
the single-grid voxel count. The literal single-grid 3% reading is dropped, because a 9.0 mm plate
at pitch 1.542 mm quantises to 9.25 mm and the inexact side is the voxel count, not the STL. The
test is accepted as written; the criterion is met under this wording, not under the original one.

## 3. Benchmark `a_mesh_v1`

For each (family, seed, variant): exact kernel mesh of the ground-truth program -> STL ->
`run_mesh2cad(path, out_dir)` inside a timer (load, align, voxelise, loop, export) -> result
program rebuilt with the kernel and mapped back with `frame.json` (`p_input = R^T p_aligned`;
missing file = identity) -> exact volume IoU and Chamfer against the input mesh. Success = volume
IoU >= 0.97. One untimed warm-up part runs first. Crashes are counted as failures (none occurred).
Extra columns per row: `surface_dist_mm`, `volume_iou_vs_clean` (against the noise-free ground
truth), `ceiling_volume_iou` (noisy only), `align_residual_deg`, `voxel_iou`, B's `*_ms` stages.

### M0 baseline (code of commit b4e3c87 + this package's kernel for scoring)

```
git archive HEAD src | tar -x -C <scratch>/m0      # read-only export of M0
copy mesh_kernel.py, meshgen.py and the new metrics block into <scratch>/m0/src
CADFLASH_SRC=<scratch>/m0/src .venv/Scripts/python bench/bench_mesh.py --seeds 2 \
    --variants clean rotated noisy --json cadflash_out/bench/a_mesh_m0_head.json --out cadflash_out/bench/a_mesh_v1_m0
```

Headline (seeds 0-1, 6 families, 36 parts):

| variant | success | median end-to-end (under load) | p90 | mean volume IoU | min | median surface dist | mean steps / gt ops |
|---|---|---|---|---|---|---|---|
| clean | **2/12 (17%)** | 517 ms | 1565 ms | 0.9262 | 0.8147 | 0.244 mm | 4.5 / 4.4 |
| rotated | **0/12 (0%)** | 11181 ms | 28674 ms | 0.7280 | 0.5595 | 1.138 mm | 18.3 / 4.4 |
| noisy | **0/12 (0%)** | 692 ms | 1031 ms | 0.9157 | 0.8083 | 0.269 mm | 3.3 / 4.4 |
| overall | **2/36 (6%)** | 920 ms | 18831 ms | 0.8566 | 0.5595 | 0.431 mm | 8.7 / 4.4 |

Per family (mean volume IoU / successes of 2):

| family | clean | rotated | noisy |
|---|---|---|---|
| plate_holes | 0.8717 / 0 | 0.6536 / 0 | 0.8617 / 0 |
| plate_slot_rounded | 0.8824 / 0 | 0.7618 / 0 | 0.9203 / 0 |
| l_bracket | 0.9685 / 1 | 0.6660 / 0 | 0.9430 / 0 |
| stepped_block | 0.9302 / 0 | 0.8825 / 0 | 0.9298 / 0 |
| flange | 0.9622 / 1 | 0.6010 / 0 | 0.9047 / 0 |
| block_pocket_boss | 0.9420 / 0 | 0.8033 / 0 | 0.9345 / 0 |

Why M0 fails on clean meshes: the voxel search lands on voxel-quantised dimensions, e.g.
plate_holes seed 1 returns a 7.0 mm plate (z 1..8) for a true 8.5 mm plate, volume IoU 0.8147. The
voxel IoU it reports for itself is >= 0.998 on the same parts. This is the gap package A's
fitting closes. Rotated parts: no alignment in M0, 12 to 32 steps, 5.7 to 39.5 s per part (under load).

### Snapshot of the working tree during M1 (not a package result)

The required command, run on the shared working tree as it was at 17:27 (packages A and B
partly in place, not their final state):

```
.venv/Scripts/python bench/bench_mesh.py --seeds 2 --variants clean rotated noisy --json cadflash_out/bench/a_mesh_m1_midsnapshot.json
```

**This is not an M0 comparison.** The table below is a mid-M1 snapshot. Do not cite it as M0;
the M0 baseline is `a_mesh_m0_head.json` above (overall 2/36).

| variant | success | median end-to-end (under load) | mean volume IoU | min | IoU >= 0.97 vs noise-free truth |
|---|---|---|---|---|---|
| clean | 12/12 (100%) | 941 ms | 0.9989 | 0.9930 | 12/12 |
| rotated | 12/12 (100%) | 466 ms | 0.9988 | 0.9930 | 12/12 |
| noisy | 7/12 (58%) | 1320 ms | 0.9702 | 0.9401 | 10/12 |
| overall | 31/36 (86%) | 892 ms | 0.9893 | 0.9401 | 34/36 |

Benchmark wall time 201 s (limit 15 min); 36/36 rows have `frame.json`. The brief asked for
the path `a_mesh_m0.json`, but the content was this mid-M1 snapshot, so the file was renamed to
`a_mesh_m1_midsnapshot.json` (and `.log`) after verification. The verifier's re-run on the
same in-progress tree overwrote it before the rename: clean 12/12, rotated 12/12, noisy 8/12,
overall 32/36 (the table above is the builder's earlier run, 31/36). The real M0 baseline is
`a_mesh_m0_head.json` (overall 2/36). The lead's post-merge run replaces the snapshot.

## 4. Findings for other packages and for the lead

1. **The noisy variant's success bar is unreachable for some parts.** Exact IoU of the
   ground-truth program against its own noisy mesh (`ceiling_volume_iou`) is 0.9697 to 0.9895 on
   seeds 0-1 (flange seed 1: 0.9697 < 0.97). Gaussian vertex noise at 0.1% of the diagonal moves
   the surface of thin plates by a few percent of their volume. Suggest scoring `noisy` against
   the noise-free ground truth (`volume_iou_vs_clean`, already in every row) or with a threshold
   relative to the ceiling. Decision 0013 says "against the input mesh", so I did not change it.
2. **`mesh_chamfer` has a sampling floor.** As specified (sample-to-sample nearest neighbour,
   4096 samples), two different triangulations of the same surface score up to about 1.1 mm on
   these parts (the 14 snapshot rows with volume IoU > 0.9999 show 0.000 to 1.078 mm), and 0 only
   when the triangulation and seed are identical. `mesh_surface_distance` (samples to the exact surface,
   via trimesh + rtree) has no floor (0.000 mm on the same 14 rows) and is reported next to it;
   it costs about 1.5 to 4 s per part (one query measured at 0.7 s on 2,704 triangles and 1.9 s
   on 43,264); `--no-surface-distance` skips it.
3. **Profile definition bug in `profiles.inside_polygon` (package A).** The inner-polygon rule
   can make a rounded polygon larger than the polygon: a triangle (0,0),(10,0),(5,3) of area 15
   with corner_r 5 gives area 30; a 16-point star of area 1286 gives 1465 at corner_r 12. The new
   simplicity check does not catch these (the inner polygon is simple with positive area). The
   executor also clips the shape to the bounding box of the points; the kernel copies that clip so
   both agree, but OpenSCAD's `offset` and CadQuery's `offset2D` compute a true opening there and
   will differ. Suggested fix in the DSL: define corner_r as the true morphological opening
   (erode by r, dilate by r), which equals the current rule whenever the current rule is sane.
4. **`align_residual_deg` is not meaningful for parts symmetric about an axis** (flange: 31 and
   45 deg reported while IoU is 1.0, because a rotation about the flange axis is invisible).
5. **Timing noise** (see the caveat at the top).

## 5. Not done / not verified

- `model.scad` was never run through OpenSCAD (not installed); only structural tests (balanced
  brackets, every used parameter defined, one feature module per effective op, each applied once,
  finite numbers, header). `model.py` was only `compile()`d; the CadQuery execution test is skipped
  (cadquery not installed).
- Needs owner approval (download): `cadquery` (PyPI, a few hundred MB with OCP) to execute
  `model.py` and write STEP; OpenSCAD binary (openscad.org, about 30 MB [E]) to render `model.scad`.
- The benchmark uses seeds 0-1 here; the M1 report should use `--seeds 8`.

## Commands

```
.venv/Scripts/python -m pytest -q tests/track_a/test_mesh_kernel.py tests/track_a/test_export_m1.py \
    tests/track_a/test_meshgen.py tests/track_a/test_generator_codegen.py
.venv/Scripts/python -m cadflash demo a --seed 0 --out cadflash_out/m1c
.venv/Scripts/python bench/bench_mesh.py --seeds 2 --variants clean rotated noisy --json cadflash_out/bench/a_mesh_m1_midsnapshot.json
CADFLASH_SRC=<M0 export>/src .venv/Scripts/python bench/bench_mesh.py --seeds 2 --variants clean rotated noisy \
    --json cadflash_out/bench/a_mesh_m0_head.json --out cadflash_out/bench/a_mesh_v1_m0
```
