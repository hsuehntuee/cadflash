# M1 report: measured on the merged tree

Date: 2026-12-09. Written by the lead after the five packages were merged and verified.
Machine: 13th Gen Intel Core i9-13900H, RTX 4050 Laptop 6 GB (unused), Windows 11, Python 3.12.3,
numpy 2.2.6. One benchmark ran at a time; nothing else was running on purpose. Base commit
`b4e3c87` (M0); the M1 tree is uncommitted at the time of measurement.

Every number here was produced by the command quoted next to it, on this date. Package details
are in `m1-A-search.md` to `m1-E-trackb.md`. Decisions drawn from this report are in
`docs/decisions/0018-m1-review.md`.

## 1. Headline (decision 0004): mesh benchmark `a_mesh_v1`

Six generator families x seeds 0 to 7 x three variants = 144 parts. Input: exact kernel mesh of
the ground-truth program, written as STL. Success: exact volume IoU of the rebuilt program
against the input mesh >= 0.97. Time: end-to-end wall time inside one Python process (load,
align, voxelise, hints, loop, export), after one untimed warm-up part.

```
.venv/Scripts/python bench/bench_mesh.py --seeds 8 --variants clean rotated noisy \
    --json cadflash_out/bench/a_mesh_m1.json
CADFLASH_SRC=<export of b4e3c87 + kernel files>/src .venv/Scripts/python bench/bench_mesh.py --seeds 8 \
    --variants clean rotated noisy --no-surface-distance --json cadflash_out/bench/a_mesh_m0_head_seeds8.json
```

| Variant | M0 success | M0 median (p90) | M1 success | M1 median (p90, max) | M1 mean / min IoU | M1 steps / ground-truth ops |
|---|---|---|---|---|---|---|
| clean | 9/48 (19%) | 356 ms (541) | **48/48 (100%)** | **239 ms** (343, 396) | 0.9989 / 0.9906 | 4.19 / 4.46 |
| rotated | 0/48 (0%) | 7,806 ms (13,057) | **48/48 (100%)** | **233 ms** (343, 418) | 0.9988 / 0.9906 | 4.19 / 4.46 |
| noisy | 5/48 (10%) | 588 ms (1,229) | 33/48 (69%) | 585 ms (1,854, 2,751) | 0.9720 / 0.9086 | 4.58 / 4.46 |
| overall | 14/144 (10%) | 588 ms | **129/144 (90%)** | **278 ms** | | |

The plan's stretch target (success >= 0.9 on clean and rotated) is met. The M0 column uses the
M0 search, voxeliser, environment and CLI, scored with the M1 kernel.

Where the 239 ms of a clean part goes (medians of the stage timers, same run): load 16.8,
align 3.6, voxelise 17.0, hints 9.6, loop 112.4, export 59.0. Noisy parts (median 18,880
triangles): load 73.1, align 66.3, voxelise 38.2, hints 104.1, loop 256.5, export 66.9.

### What the headline does not say

1. **Exactness.** 36 of 48 clean parts (and 36 of 48 rotated) reach volume IoU >= 0.999; the
   other 12 are between 0.9906 and 0.999. `plate_slot_rounded` is the weakest family (mean
   0.9950): 3.4 steps against 5.1 ground-truth operations. Checked on seed 1 (IoU 0.9906): the
   ground truth is a rectangle with r = 8 corner fillets and a fully rounded slot (4 operations);
   the result is a polygon outline and a square-ended slot 3.5 mm shorter (2 operations). The
   fillets are not recovered on mesh input, and the part still counts as a success.
2. **Noise.** 15 noisy parts fail against the input mesh. Scored against the noise-free ground
   truth, 40 of 48 reach 0.97 and 18 of 48 reach 0.99. The eight that fail either way are five
   flanges, two rounded slots and one L-bracket. So most of the noisy gap is the search, not the
   scoring: the ground truth itself scores 0.9697 to about 0.99 against its own noisy mesh
   (one part below the 0.97 bar), but only 35 of 48 results come within 0.01 of that ceiling.
3. **The command line is much slower than the pipeline.** `python -m cadflash mesh2cad
   cadflash_out/m1b/rotated27.stl -o ...` takes 3.2 to 3.5 s of wall time (three runs), of which
   the pipeline is 169 ms. Python itself starts in 0.18 s; the rest is imports
   (`python -X importtime`: trimesh 1.49 s cumulative, of which networkx 0.73 s; scipy and
   `search_policy` most of the remainder). "Well under a second" is true inside a running
   process (the viewer server, the benchmark, a batch) and false for one cold command.
4. **Same families as development.** The search was developed on these six families (seeds 100
   and above). Section 2 is the first look outside them.

## 2. Out-of-family probe `a_ood_v0` (new, written after the code was frozen)

`bench/bench_ood.py` builds 14 parts directly with manifold3d, not through the cadflash DSL or
generator: eight shapes the DSL can express (group `in_dsl`) and six it cannot (`out_dsl`:
chamfers, countersinks, a tapered knob with a spherical top, 3D-rounded edges, a hole at
30 degrees, a 48-corner gear outline). Each runs clean and under one fixed rotation. Nothing was
tuned on it. It is a probe with hand-picked parts, not a benchmark.

```
.venv/Scripts/python bench/bench_ood.py --json cadflash_out/bench/a_ood_m1.json
```

| Group | Variant | Success (IoU >= 0.97) | IoU >= 0.999 | Mean / min IoU | Median / max time |
|---|---|---|---|---|---|
| in_dsl | clean | 8/8 | 5/8 | 0.9974 / 0.9894 | 293 / 711 ms |
| in_dsl | rotated | 8/8 | 3/8 | 0.9940 / 0.9777 | 326 / 947 ms |
| out_dsl | clean | 4/6 | 0/6 | 0.9740 / 0.9344 | 578 / 1,306 ms |
| out_dsl | rotated | 4/6 | 0/6 | 0.9746 / 0.9377 | 637 / 1,851 ms |

Per part, clean (IoU, steps, hand-counted ideal operations where the DSL can express the part):

| Part | IoU | Steps (ideal) | Note |
|---|---|---|---|
| u_channel | 1.0000 | 3 (3) | one concave polygon and two cross holes |
| t_slot_plate | 1.0000 | 6 (6) | |
| hex_standoff | 0.9894 | 2 (2) | hexagon corners come from voxels: hints only know axis-aligned planes |
| enclosure | 1.0000 | 14 (11) | rotated: 0.9777 in 13 steps, so the result depends on the input pose |
| pillow_block | 0.9928 | 4 (6) | |
| gusset_bracket | 0.9998 | 7 (6) | |
| cross_drilled_block | 0.9972 | 8 (4) | three crossing holes come out as eight operations |
| ribbed_heatsink | 1.0000 | 8 (8) | |
| chamfered_block | 0.9950 | 6 | passes without any chamfer in the program |
| countersunk_plate | 0.9926 | 9 | passes; the countersinks are approximated or missing |
| tapered_knob | 0.9344 | 8 | fails: needs a revolve |
| rounded_block_3d | 0.9762 | 6 | passes at the limit; no 3D edge rounding in the DSL |
| angled_hole_block | 0.9919 | 2 | passes with a parallelogram cut in place of the angled hole |
| gear_blank | 0.9541 | 16 | fails: 48 corners against a 16-point limit |

Reading: on prismatic shapes the DSL covers, the loop generalises beyond its families (16/16,
under one second). Three weaknesses are visible that `a_mesh_v1` hides: (a) volume IoU >= 0.97
accepts answers with a wrong or missing feature (the angled hole, the chamfers, the
countersinks); (b) the program can be longer than a person's (crossing holes) and can change
with the input pose (enclosure); (c) outside the DSL the loop does not fail loudly, it returns
an approximation with status `stopped` and no statement of what it could not express.

## 3. Synthetic regression checks on the merged tree

`.venv/Scripts/python bench/bench_a.py --seeds 8` (voxel targets from the generator):

| Metric | M0 (plan) | M1 merged | Hard target |
|---|---|---|---|
| mean / min IoU | 0.9988 / 0.9944 (4 seeds) | 0.9988 / 0.9944 | >= 0.998 / >= 0.990 |
| observe per step, median | 16.6 ms | 4.9 ms | <= 8 ms |
| decide per step, median (p90) | 9.8 ms (58.5) | 5.7 ms (16.9) | |
| loop total per part, median (max) | 164.2 ms (520.2) | 77.8 ms (242.2) | <= 100 ms |
| voxelise 12 / 20,480 / 81,920 triangles | 5.1 / 21.6 / 42.8 ms | 4.9 / 16.1 / 40.0 ms | |

The 100 ms limit is met with 22% headroom on an idle machine. The builder measured 99.4 and
120.4 ms on a hot machine, so the figure depends on the thermal state of the laptop.

Track B was re-measured by the verifier on the merged tree (`bench/bench_b.py --seeds 8
--levels 0 1 2 3`; I did not re-run it): F1 1.000 / 1.000 / 0.967 / 0.940 at levels 0 to 3
(M0: 0.997 / 0.993 / 0.881 / 0.726), closed-loop rate 1.00 / 1.00 / 0.993 / 0.983, level-1
median total 125.8 ms (M0 279.2), verify per step 2.69 ms. Hough baseline F1 0.65 / 0.55 /
0.47 / 0.47.

Tests: `.venv/Scripts/python -m pytest -q`: 469 passed, 1 skipped (CadQuery not installed),
180.9 s; after the lead added `bench/bench_ood.py` and its three tests: 472 passed, 1 skipped,
185.7 s. Demos run by the lead: `demo a --seed 0`, `demo b --seed 0`, `validate`, `share`
(131 KB single file), `mesh2cad` on the rotated bracket (IoU 1.0000, 7 steps, 169 ms).

## 4. Hard targets of the plan

| Target | Result | Met |
|---|---|---|
| A: synthetic loop total <= 100 ms, observe <= 8 ms | 77.8 ms, 4.9 ms | yes (thin when hot) |
| A: synthetic mean / min IoU >= 0.998 / 0.990 | 0.9988 / 0.9944 | yes |
| A: bracket with hints IoU >= 0.99 in <= 8 steps; dimensions within 0.05 mm | 1.0000, 7 steps; plate and holes exact | yes |
| B: rotated versus aligned bracket IoU difference <= 0.01 | 0 (both 1.0000) | yes |
| B: alignment error <= 0.5 degrees | 2.7e-6 degrees exact meshes, 0.371 degrees noisy (builder) | yes |
| C: kernel versus voxel executor IoU >= 0.99 every sample | min 1.0000 own frame, 0.998 shifted frame (builder) | yes |
| Headline reported for M0 and merged M1 | section 1 | yes |
| D: 0 external requests; browser tests pass, not skipped | 53 UI tests pass in headless Chrome | yes |
| E: F1 >= 0.99 / 0.99 / 0.92 / 0.87; level 1 <= 150 ms | 1.000 / 1.000 / 0.967 / 0.940; 125.8 ms | yes |
| C: exact STL volume within 3% of the voxel count | 3.34% on one grid; restated criterion met | only as restated |

## 5. Not verified

- `model.py` has never been executed (CadQuery not installed), so no STEP file has ever been
  written by this project. `model.scad` has never been rendered (OpenSCAD not installed). Both
  generators are covered by structural tests only.
- The wheel has never been built (hatchling not installed).
- No real downloaded STL and no real photo has been run. Every mesh so far was built by us.
- Viewer frame rate is only known under software rendering (5.4 to 7.4 fps at 64^3, builder).
- No external baseline (mesh2cad, Potrace) has been run.
