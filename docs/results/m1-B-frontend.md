# M1 package B-frontend: mesh loading, repair, pose alignment, robust voxelisation, env and CLI

Date: 2026-12-09. Machine: i9-13900H laptop, Windows 11, Python 3.12, numpy 2.2.6, trimesh 4.10.1,
manifold3d installed. Base commit `b4e3c87` (M0). Decisions: 0008, 0009, 0011.

**Timing caveat.** Four other packages were editing and running tests on the same CPU while these
numbers were taken. IoU, steps, alignment errors and voxel counts are deterministic; milliseconds are
not (the M0 bracket run below took 4.0 s and 21.7 s today against 1.32 s and 15.2 s in the plan).
A/B timings were therefore taken interleaved in one process. Re-time on an idle machine after the merge.

**Search policy.** The `run_mesh2cad` rows use the search policy as it stood in the working tree
(package A-search, in progress, with mesh hints). The front-end criteria compare a rotated input
with the aligned input under the same policy, so they do not depend on that package.

## What was built

| File | What |
|---|---|
| `src/cadflash/track_a/align.py` (new) | `align_mesh(mesh) -> (R, info)`, `p_aligned = R @ p_input`. Area-weighted normal clustering (antipodes merged), dominant direction, dominant perpendicular direction, mean-shift refinement, then a two-stage area-weighted Kabsch fit on grouped normals. The refinement window is 1 degree on exact meshes and widens with the measured normal noise (weighted median angle). Closest of the 24 proper relabelings to identity; exact `np.eye(3)` below 0.5 degrees. A second direction must be concentrated (turned surfaces fail this); without one, the smallest rotation that puts the dominant axis on an axis (`normals-1axis`). OBB fallback with a warning below 30 % planar area. `info`: `method, planar_area_frac, angle_deg, noise_deg, ms` (+ `warning`). Also `apply_rotation`, `face_normals_areas`, `PROPER_RELABELINGS`. |
| `src/cadflash/track_a/voxelize.py` | Same `voxelize_mesh` / `grid_to_blocky_mesh` signatures; new `mode="auto"|"fast"|"robust"`, `info=`. One sampling offset for all three ray axes, so X, Y and Z rays agree on voxel centres lying exactly on a face. Robust mode: `cap_holes` (below), parity along X, Y and Z, columns with an odd crossing count abstain, voxels without two agreeing votes go to the generalised winding number (within a work budget). `auto` runs the fast Z pass and switches only when a Z column has an odd crossing count, so watertight meshes cost nothing extra. `cap_holes` / `boundary_loops`: loops are split at pinch vertices and triangulated by dynamic programming with cost = area x (1 - alignment of the cap normal with the faces around the hole), and chords that already exist as mesh edges are forbidden. Missing pieces of flat faces come back exactly, also across a corner. `winding_numbers`, `mesh_payload`, `decode_mesh_payload` (decision 0011). Supports res 32..160 (tested 32, 64, 100, 160). |
| `src/cadflash/track_a/env.py` | `load_mesh`: any trimesh format, scenes concatenated, NaN faces dropped, vertex merge (1e-8 mm, hashed and verified), degenerate and duplicate faces dropped, unused vertices dropped, winding fixed when inconsistent, holes closed by `cap_holes` then `trimesh.repair.fill_holes` for anything left, outward orientation; all on plain arrays, because trimesh re-hashes its arrays on every cached-property access. `MeshToCadEnv.from_mesh(path_or_trimesh, res=64, align=True, hints=True, **kw)`: stages load / repair / align / voxelise / hints timed separately into `input_info["timings"]`; `input_info` also has `repair`, `align`, `voxelize`. `env.mesh` is the aligned mesh. Attributes `mesh_hints`, `rotation`, `aligned`, `frame()`. `observe().extra_info == {"mesh_hints": ...}`. `start_payload()` adds `input.align` and `target_mesh` (at most 50,000 triangles). `finish()` writes `frame.json` and returns it as `outputs["frame"]`, calling `export_program(program, grid, origin, pitch, out_dir, log=...)` unchanged. `snap_program(..., hints=None)` pins values within 0.02 mm of a hint (`hint_pins`). |
| `src/cadflash/track_a/cli.py` | `make_policy(name, **kw)` (drops contract defaults `beam=1, depth=2, hints=None`; other names are looked up in `cadflash.model.neural_policy`). `run_mesh2cad(path, out_dir, res, max_steps, policy, iou_done, align, beam, depth)` returns the run.end data plus `load_ms, align_ms, voxelize_ms, hints_ms, loop_ms, export_ms, total_ms`, `repair_ms`, `import_ms`, `frame`, `input`, and writes `summary.json`. `mesh2cad` flags `--no-align --beam --depth --res` (32..160); `--policy` is a free string; it prints the alignment and one `timings:` line. A policy that raises `NotImplementedError` for `--beam` exits 2 with a message. |
| `tests/track_a/mesh_fixtures_b.py` (new) | Bracket (from the brief), L-bracket, flange with bolt circle, box; seeded and fixed rotations; `drop_faces`; `report()` prints every table in this file. |
| tests | `test_align.py` (24 tests), `test_frontend_m1.py` (22), 10 new test functions (19 cases) in `test_voxelize.py`, 2 new in `test_cli.py`. None skipped on this machine. |

## Pinned snapping (decision 0008)

`hint_pins(action, hints)` matches: `z0`/`z1` against plane offsets of the plane's normal axis;
circle and hole `cx, cy, r` against cylinders of that axis (`cu, cv, r`); rect edges `cx -+ w/2`,
`cy -+ h/2` (unrotated) and polygon coordinates against plane offsets of the in-plane axes;
`corner_r` and fillet `r` against cylinder radii. A matched value becomes the hint value rounded to
0.01 mm (halves up: 3.175 -> 3.18; a hint at -7e-7 becomes 0.0, never -0.0) and is never moved to the
1.0/0.5/0.1 grid; if no grid passes the IoU budget, the pins alone are still applied when they pass.
Tested with a hand-written hints dict: 12.7 stays 12.7 even with a budget that lets the grid take
13.0; 12.68 with no hint near it gives the same result as without hints (on the 0.1 grid); a hint
at 12.73 gives 12.73 where the unhinted snap gives 13.0 (at 1 mm pitch both voxelise the same).
On the rotated bracket the exported program has exactly 80 x 50 x 6, rib 37..43 x 6..36, holes r=3 at
(10, 10)... and r=8 at (25, 22) (`cadflash_out/m1b/rot/program.json`).

## 1. Alignment

Command: `.venv/Scripts/python tests/track_a/mesh_fixtures_b.py align`. Error = angle between each
originally axis-aligned face normal, after `R`, and its nearest axis. Noisy = subdivided twice,
vertex noise sigma 0.08 mm, random rotation; error = angle of `R @ Q` from the nearest signed
permutation (flange: only the disc axis, the rotation about it is free).

| fixture | triangles | max planar-face error (deg) | min area within 0.5 deg | identity when aligned | method | align ms (median) | noisy: max frame error (deg), seeds 0..7 | noisy method |
|---|---|---|---|---|---|---|---|---|
| bracket | 1072 | 2.7e-06 | 1.0000 | True | normals | 1.6 | 0.227 | normals |
| l_bracket | 614 | 2.7e-06 | 1.0000 | True | normals | 3.8 | 0.259 | normals |
| flange | 1878 | 1.7e-06 | 1.0000 | True | normals-1axis | 2.6 | 0.124 | obb |
| box | 12 | 2.3e-06 | 1.0000 | True | normals | 3.2 | 0.371 | normals |

Rotations: seeds 0..19 of `Rotation.random` plus 27 degrees about (0.3, 0.5, 0.8), 21 per fixture.
det(R) - 1 < 1e-9 in every case (asserted in `test_align.py`). Every exact error is far below the
0.1 degree stretch target; the 1e-6 residual is float rounding. Sphere, rod and torus fall back to
`obb` with a warning (tested). After alignment, the voxel target of a rotated input equals,
voxel for voxel, that of the aligned original after the same axis relabeling (bracket, L-bracket and
box, float32-rounded like STL; `test_random_rotations_give_relabeled_identical_targets`).

## 2. Voxelisation

Command: `.venv/Scripts/python tests/track_a/mesh_fixtures_b.py voxel` (the M0 voxeliser is loaded
from `git show HEAD:src/cadflash/track_a/voxelize.py` into the same process; A/B runs interleaved).

Watertight fast path, icosphere 81,920 triangles, res 64, 31 interleaved runs:
**M0 median 46.7 ms, M1 median 39.1 ms (ratio 0.84)**. An earlier interleaved run gave 79.5 / 62.0 ms
(0.78) under heavier load. The plan's M0 figure was 42.8 ms. The speed-up comes from slicing the
per-axis coordinates once per vertex instead of per triangle corner and from dropping triangles that
cover no column before the expansion (an explanation, not profiled separately).

Faces deleted at random (seeded), IoU against the grid of the intact mesh, seeds 0..7:

| fixture | faces deleted | pose | IoU M1 auto: min / mean | M0 voxeliser: min / mean | M1 ms (median) |
|---|---|---|---|---|---|
| bracket | 2% | aligned | 1.0000 / 1.0000 | 0.4669 / 0.7210 | 72 |
| bracket | 2% | rotated | 1.0000 / 1.0000 | 0.6228 / 0.8255 | 82 |
| bracket | 5% | aligned | 1.0000 / 1.0000 | 0.2566 / 0.5997 | 64 |
| bracket | 5% | rotated | 1.0000 / 1.0000 | 0.4288 / 0.6037 | 81 |
| l_bracket | 2% | aligned | 1.0000 / 1.0000 | 0.9173 / 0.9468 | 61 |
| l_bracket | 2% | rotated | 1.0000 / 1.0000 | 0.7337 / 0.9225 | 55 |
| l_bracket | 5% | aligned | 1.0000 / 1.0000 | 0.3743 / 0.7077 | 65 |
| l_bracket | 5% | rotated | 1.0000 / 1.0000 | 0.4373 / 0.7401 | 59 |
| flange | 2% | aligned | 1.0000 / 1.0000 | 0.7650 / 0.8579 | 43 |
| flange | 2% | rotated | 1.0000 / 1.0000 | 0.8240 / 0.8919 | 94 |
| flange | 5% | aligned | 1.0000 / 1.0000 | 0.6171 / 0.7327 | 48 |
| flange | 5% | rotated | 1.0000 / 1.0000 | 0.6581 / 0.7571 | 89 |
| box | 2% | aligned | 1.0000 / 1.0000 | 0.3051 / 0.7288 | 19 |
| box | 2% | rotated | 1.0000 / 1.0000 | 0.3393 / 0.6243 | 34 |
| box | 5% | aligned | 1.0000 / 1.0000 | 0.3051 / 0.7288 | 18 |
| box | 5% | rotated | 1.0000 / 1.0000 | 0.3393 / 0.6243 | 33 |

With 10 % of the faces deleted, `cap_holes` still restores the volume to within 1e-4 relative on
the bracket and L-bracket and within 1e-2 on the flange, seeds 0..3 (`test_cap_holes_rebuilds_flat_faces_exactly`).
The loader closes the same holes before voxelisation; on seeds 100..105 at 2/5/10 % every
repaired mesh was watertight with voxel IoU 1.0 against the intact part (tuning run, not a report).

## 3. Front-end stage timings

Command: `.venv/Scripts/python tests/track_a/mesh_fixtures_b.py stages`: bracket subdivided 0/2/3
times (1,072 / 17,152 / 68,608 triangles; the subdivided meshes stay watertight, a partial
subdivision to exactly 20k/80k would not), written as STL, `MeshToCadEnv.from_mesh` 5 times after a
warm-up, median per stage, ms. `hints` is package A-search's `extract_hints`.

| triangles | pose | load | repair | align | voxelise | hints | sum |
|---|---|---|---|---|---|---|---|
| 1072 | aligned | 4.4 | 2.6 | 4.9 | 21.8 | 7.0 | 40.7 |
| 1072 | rotated 27 | 3.6 | 2.8 | 4.2 | 19.0 | 6.8 | 36.4 |
| 17152 | aligned | 34.9 | 38.6 | 14.4 | 33.2 | 33.6 | 154.7 |
| 17152 | rotated 27 | 33.3 | 35.3 | 14.6 | 33.0 | 31.7 | 147.9 |
| 68608 | aligned | 128.7 | 174.6 | 54.1 | 65.3 | 118.3 | 541.0 |
| 68608 | rotated 27 | 124.8 | 165.0 | 52.7 | 63.6 | 121.3 | 527.3 |

Before the array-based cleaning and grouped-normal Kabsch, the 68,608-triangle row was repair
380 ms and align 236 ms in the same setting (same command, earlier code).

## 4. Rotated versus aligned input, end to end

Command: `.venv/Scripts/python tests/track_a/mesh_fixtures_b.py runs` (`run_mesh2cad`, res 64,
max 32 steps, default `iou_done` 0.998). `total` excludes the one-off Python imports (about 1.5 s,
returned as `import_ms`); `loop` includes trace writing; `export` includes snapping, `frame.json`
and package C's exporter.

| fixture | input | status | steps | voxel IoU | load | align | voxelise | hints | loop | export | total ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bracket | aligned | converged | 7 | 1.0000 | 18.7 | 4.1 | 22.8 | 7.0 | 237 | 94 | 387 |
| bracket | rotated 27 | converged | 7 | 1.0000 | 23.4 | 4.2 | 19.1 | 6.6 | 226 | 82 | 365 |
| bracket | random seed 0 | converged | 7 | 1.0000 | 25.7 | 3.8 | 6.1 | 6.1 | 234 | 82 | 361 |
| bracket | random seed 1 | converged | 7 | 1.0000 | 27.3 | 4.0 | 7.4 | 6.2 | 224 | 90 | 362 |
| bracket | random seed 2 | converged | 7 | 1.0000 | 19.5 | 3.8 | 22.1 | 6.3 | 241 | 86 | 382 |
| bracket | random seed 3 | converged | 7 | 1.0000 | 16.9 | 4.7 | 7.4 | 7.1 | 241 | 87 | 366 |
| bracket | random seed 4 | converged | 7 | 1.0000 | 16.4 | 3.9 | 22.2 | 7.0 | 224 | 83 | 360 |
| bracket | random seed 5 | converged | 7 | 1.0000 | 16.3 | 3.8 | 22.3 | 7.5 | 232 | 83 | 368 |
| bracket | random seed 6 | converged | 7 | 1.0000 | 17.3 | 4.3 | 7.8 | 6.7 | 229 | 85 | 354 |
| bracket | random seed 7 | converged | 7 | 1.0000 | 15.8 | 4.7 | 24.1 | 6.8 | 233 | 84 | 371 |
| l_bracket | aligned | converged | 4 | 1.0000 | 94.7 | 3.7 | 22.3 | 5.2 | 173 | 73 | 376 |
| l_bracket | rotated 27 | converged | 4 | 1.0000 | 18.3 | 5.0 | 25.9 | 6.4 | 206 | 79 | 344 |
| flange | aligned | converged | 9 | 1.0000 | 21.1 | 2.7 | 10.2 | 13.8 | 339 | 122 | 512 |
| flange | rotated 27 | converged | 9 | 1.0000 | 20.9 | 2.8 | 26.0 | 10.5 | 359 | 154 | 577 |
| box | aligned | converged | 1 | 1.0000 | 6.6 | 4.0 | 8.3 | 0.9 | 41 | 50 | 115 |
| box | rotated 27 | converged | 1 | 1.0000 | 6.4 | 4.4 | 8.5 | 0.8 | 43 | 52 | 119 |

M0 code on the same two STL files, today (`git archive HEAD src` into `cadflash_out/m0src`, run with
`PYTHONPATH=cadflash_out/m0src/src`; wall includes some imports): aligned **stopped, 11 steps,
IoU 0.9679, 4.0 s**; rotated 27 **max_steps, 32 steps, IoU 0.8421, 21.7 s**. Rotated minus aligned:
M0 -0.126 IoU and +21 steps; M1 0.000 IoU and +0 steps on every rotation measured.

For the random rotations the relabeling closest to identity is usually not the original pose, so
the part comes out with its axes renamed (same program up to that renaming); 27 degrees maps back to
the original pose. Voxelise varies between 6 and 26 ms across rows; not investigated.

## 5. Done criteria

| Criterion | Result |
|---|---|
| full suite passes, new tests not skipped | 404 passed, 1 skipped (CadQuery), 1 failed: `test_end_to_end.py::test_beam_not_implemented`, owned by A-search, whose in-progress policy now implements `beam > 1` while that M0 test still expects `NotImplementedError`. All B tests pass, none skipped. |
| alignment: >= 99 % planar area within 0.5 deg, det 1 +- 1e-9, identity when aligned, 4 fixtures x (20 + 1) rotations | pass: min area fraction 1.0000, max error 2.7e-6 deg (`test_rotated_fixtures_planar_faces_on_axes`, `test_aligned_fixture_gives_exact_identity`) |
| bracket rotated 27 vs aligned: IoU within 0.01, <= 2 more steps, total <= 1.5x | pass: equal IoU 1.0000, equal steps 7, 365 vs 387 ms (`test_rotated_bracket_matches_aligned_run`, which keeps the best of two runs each against machine noise) |
| `mesh2cad <rotated27.stl> -o cadflash_out/m1b/rot`: files, validate, frame.json, summary keys, timings printed | pass (`test_mesh2cad_cli_outputs`; also run by hand: `timings: load 4.0 ms, align 2.0 ms, voxelize 17.2 ms, hints 3.5 ms, loop 122.8 ms, export 91.9 ms, total 244.2 ms (one-off imports 1598 ms not included)`) |
| run.start `target_mesh` decodes to the aligned mesh; `input.align.rotation`; none above 50k triangles | pass (`test_mesh2cad_cli_outputs`, `test_start_payload_target_mesh_and_align`, `test_no_target_mesh_above_50k_triangles`) |
| 2 % faces deleted -> IoU >= 0.98; fast path not > 10 % slower than M0 on the 81,920 icosphere | pass: IoU 1.0000 on all 4 fixtures x seeds 0..7; fast path 0.84x M0 (39.1 vs 46.7 ms) |
| `observe().extra_info["mesh_hints"]`, None without the module or for grid envs; pinned-snap test | pass (`test_mesh_hints_in_observation`, `test_snap_pins_hinted_values`, `test_snap_unhinted_value_snaps_as_before`) |

## Commands

```
.venv/Scripts/python -m pytest -q tests/track_a/test_align.py tests/track_a/test_frontend_m1.py tests/track_a/test_voxelize.py tests/track_a/test_cli.py
.venv/Scripts/python tests/track_a/mesh_fixtures_b.py            # all tables (or: align voxel stages runs)
.venv/Scripts/python -m cadflash mesh2cad cadflash_out/m1b/rotated27.stl -o cadflash_out/m1b/rot
.venv/Scripts/python -m cadflash validate cadflash_out/m1b/rot/trace.jsonl
```

`cadflash_out/m1b/rotated27.stl` and `aligned.stl` are the bracket written by
`mesh_fixtures_b.make("bracket")` (rotated with `fixed_rotation()`), as in `test_frontend_m1.py`.

## What did not work, and limits

- **Per-axis parity votes alone** (the brief's robust mode) were not enough: on rotated parts with
  2 % of the faces deleted the minimum IoU was 0.9765 (bracket) and 0.9105 (box), because one missing
  face on a tilted plane spoils rays along all three axes. Before the common sampling offset the
  robust mode also disagreed with the fast mode on up to 3,584 voxels of an intact mesh (centres
  lying exactly on faces). Closing the holes first fixed both.
- **Centroid fans** for hole closing cut a chamfer where a hole spans a corner (min IoU 0.9457 at
  10 % deleted, bracket); the plane-aware triangulation replaced it. Its first version left meshes
  non-watertight (edges used 4 times) until pinched loops were split and existing chords forbidden.
- **Winding numbers for every uncertain voxel** cost 0.04 to 8.9 s per mesh on this machine (about
  300 ns per voxel-triangle pair in numpy). They are now a capped fallback (2e6 pairs) that the
  measured cases never reach.
- **Fixed 1 degree refinement window** gave up to 0.47 degrees error on the noisy variants and
  28.6 degrees on a noisy flange (it fell to OBB, and OBB of a disc is arbitrary about its axis).
  The noise-adaptive window brought the noisy errors to <= 0.37 degrees. A wide window let a torus
  pass as planar, so the planar-fraction test keeps its own window cap (6 degrees).
- The noisy flange (30,048 triangles, normal noise about 8 degrees) still goes to `obb`: its flat
  faces are not distinguishable from curvature by normals alone. The disc axis error is 0.124
  degrees, but the rotation about the axis is whatever the box gives.
- `identity_tol_deg = 0.5` (decision 0009) means a part tilted by 0.4 degrees is left tilted.
  Below 0.5 degrees the parity voxels barely change; hints see a slightly tilted plane. A smaller
  value is one keyword away if the benchmark shows it matters.
- Non-prismatic parts (OBB) are aligned by bounding box only; there is no fallback beyond that.
- `load` is dominated by trimesh's STL reader (about 125 ms at 68,608 triangles); not touched.
- The time between the stage sum and `total` (about 50 to 90 ms on the bracket) is policy creation,
  the run.start payload (voxels + mesh base64) and the summary; not broken down further.

Nothing in this package needs a download.
