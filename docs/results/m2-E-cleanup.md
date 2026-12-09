# M2 package E-cleanup: clean-up pass, annotations, parameter table, `cadflash edit`

Date: 2026-12-09. Machine: the reference laptop, **shared** with other packages' jobs while every
number below was measured, so all timings are provisional.

## What was built

| file | what |
|---|---|
| `src/cadflash/track_a/simplify.py` | `cleanup_program(program, target_mesh, ...)` (contract K4, decision 0026): merge, drop, unify, small, order, tidy under an exact IoU guard; `python -m cadflash.track_a.simplify {gen,ood,real} OUT.json` reproduces the measurements below |
| `src/cadflash/track_a/annotate.py` | `annotate(program)` (K5): bolt circles, rows, mirror pairs, equal radii, equal depths |
| `src/cadflash/track_a/params.py` | `build_param_table`, `apply_params`, `table_values`, `evaluate_ref`, `unlink`, `ParamError` (decision 0027); `python -m cadflash.track_a.params` prints sharing statistics |
| `src/cadflash/track_a/edit_cli.py` | `register(subparsers)`: `cadflash edit OUT [--list] [--set name=value ...] [-o OUT2] [--no-step]` (decision 0032) |
| `tests/track_a/test_{simplify,annotate,params,edit_cli}.py` | 126 tests |

## Commands

```
.venv/Scripts/python -m pytest -q tests/track_a/test_simplify.py tests/track_a/test_annotate.py tests/track_a/test_params.py tests/track_a/test_edit_cli.py
.venv/Scripts/python -m cadflash.track_a.simplify gen  cadflash_out/e_cleanup/final_gen.json
.venv/Scripts/python -m cadflash.track_a.simplify ood  cadflash_out/e_cleanup/final_ood.json
.venv/Scripts/python -m cadflash.track_a.simplify real cadflash_out/e_cleanup/final_real.json
.venv/Scripts/python -m cadflash.track_a.params
```

The `simplify` bench runs `run_mesh2cad(..., step=False, cleanup=False)` once per part (the raw
loop output, cached in `cadflash_out/e_cleanup/m/<part>/prog.json`), then runs the pass three times
with the voxel grid and mesh hints the pipeline would pass and reports the median time. IoU is
the guard's definition: `mesh_kernel.volume_iou(program_to_manifold(p), mesh_to_manifold(target))`
in the program's frame. `dirt` is `cleanliness.cleanliness_report(p, target)["dirt"]` (package A).
Raw programs come from the pipeline as it stood in the tree on 2026-12-09 evening (packages B and
C at work), not from frozen M1 code.

## Results

| set | parts | median ms | p90 ms | max ms | ops before -> after (sum) | median ops before -> after | parts >= 20 ops | max IoU drop | dirt before -> after | parts with more dirt |
|---|---|---|---|---|---|---|---|---|---|---|
| generated, seeds 0-7, clean | 48 | **23.7** | **35.7** | 74.6 | 199 -> 199 | 4 -> 4 | 0 -> 0 | 0.0 | 0 -> 0 | 0 |
| probe parts (`ood_parts_dev`) | 22 | 26.9 | 646 | 1085 | 131 -> 131 | 5 -> 5 | 1 -> 1 | 0.0 | 7 -> 7 | 0 |
| real dev files (`real_split.json`) | 23 | 338 | 1402 | 1517 | 243 -> 243 | **8 -> 8** | 2 -> 2 | 9.6e-5 | 106 -> 81 | 0 |

Budget (decision 0026: 40 ms median, 150 ms p90 on the clean generated parts): met, 23.7 ms and
35.7 ms (provisional, shared machine). Mean exact IoU on the real dev files went from 0.93817 to
0.93894 (unify and tidy snap faces onto mesh-hint planes); clean programs 12 -> 13 of 23.

### Generated (per family)

| family | parts | ops before | ops after | min exact IoU before | min exact IoU after | dirt before | dirt after | median ms |
|---|---|---|---|---|---|---|---|---|
| plate_holes | 8 | 33 | 33 | 1.00000 | 1.00000 | 0 | 0 | 28.1 |
| plate_slot_rounded | 8 | 25 | 25 | 0.99837 | 0.99837 | 0 | 0 | 20.8 |
| l_bracket | 8 | 32 | 32 | 0.99650 | 0.99650 | 0 | 0 | 26.3 |
| stepped_block | 8 | 30 | 30 | 1.00000 | 1.00000 | 0 | 0 | 23.7 |
| flange | 8 | 55 | 55 | 1.00000 | 1.00000 | 0 | 0 | 29.6 |
| block_pocket_boss | 8 | 24 | 24 | 1.00000 | 1.00000 | 0 | 0 | 8.8 |

The current loop already returns clean programs on every generated part, so the pass has nothing
to remove; its cost there is the check that proves it.

### Probe parts and real dev files (per part)

#### probe parts
| part | ops before | ops after | exact IoU before | exact IoU after | dirt before | dirt after | ms |
|---|---|---|---|---|---|---|---|
| ood-u_channel | 3 | 3 | 1.00000 | 1.00000 | 0 | 0 | 7 |
| ood-t_slot_plate | 6 | 6 | 1.00000 | 1.00000 | 0 | 0 | 30 |
| ood-hex_standoff | 2 | 2 | 0.99974 | 0.99974 | 0 | 0 | 12 |
| ood-enclosure | 11 | 11 | 1.00000 | 1.00000 | 0 | 0 | 672 |
| ood-pillow_block | 4 | 4 | 0.99282 | 0.99282 | 0 | 0 | 20 |
| ood-gusset_bracket | 8 | 8 | 0.99983 | 0.99983 | 0 | 0 | 63 |
| ood-cross_drilled_block | 4 | 4 | 1.00000 | 1.00000 | 0 | 0 | 24 |
| ood-ribbed_heatsink | 8 | 8 | 1.00000 | 1.00000 | 0 | 0 | 30 |
| ood-chamfered_block | 6 | 6 | 0.99276 | 0.99276 | 2 | 2 | 48 |
| ood-countersunk_plate | 5 | 5 | 0.98375 | 0.98375 | 0 | 0 | 36 |
| ood-tapered_knob | 7 | 7 | 0.94101 | 0.94101 | 0 | 0 | 413 |
| ood-rounded_block_3d | 6 | 6 | 0.97870 | 0.97870 | 0 | 0 | 35 |
| ood-angled_hole_block | 2 | 2 | 0.99200 | 0.99200 | 0 | 0 | 11 |
| ood-gear_blank | 26 | 26 | 0.98765 | 0.98766 | 5 | 5 | 1085 |
| ood-flanged_bushing | 3 | 3 | 1.00000 | 1.00000 | 0 | 0 | 15 |
| ood-counterbored_plate | 5 | 5 | 1.00000 | 1.00000 | 0 | 0 | 24 |
| ood-keyed_hub | 2 | 2 | 0.99481 | 0.99481 | 0 | 0 | 19 |
| ood-slotted_plate | 3 | 3 | 1.00000 | 1.00000 | 0 | 0 | 13 |
| ood-rounded_pocket_tray | 2 | 2 | 1.00000 | 1.00000 | 0 | 0 | 11 |
| ood-l_bracket_ribbed | 6 | 6 | 0.99985 | 0.99985 | 0 | 0 | 141 |
| ood-domed_cap | 9 | 9 | 0.94041 | 0.94085 | 0 | 0 | 905 |
| ood-drilled_hex_bar | 3 | 3 | 0.99794 | 0.99794 | 0 | 0 | 15 |
#### real dev files
| part | ops before | ops after | exact IoU before | exact IoU after | dirt before | dirt after | ms |
|---|---|---|---|---|---|---|---|
| thingi_107066 | 15 | 15 | 0.91926 | 0.92622 | 7 | 5 | 1444 |
| thingi_107068 | 5 | 5 | 0.99000 | 0.99000 | 0 | 0 | 89 |
| thingi_129107 | 14 | 14 | 0.94765 | 0.94764 | 16 | 16 | 968 |
| thingi_145331 | 18 | 18 | 0.84027 | 0.84027 | 32 | 31 | 1517 |
| thingi_153951 | 11 | 11 | 0.94806 | 0.94907 | 4 | 4 | 545 |
| thingi_190249 | 3 | 3 | 0.98622 | 0.98625 | 1 | 1 | 151 |
| thingi_265592 | 5 | 5 | 0.98355 | 0.98346 | 0 | 0 | 93 |
| thingi_37272 | 9 | 9 | 0.95280 | 0.95390 | 5 | 0 | 623 |
| thingi_40631 | 27 | 27 | 0.95981 | 0.95981 | 0 | 0 | 757 |
| thingi_42839 | 6 | 6 | 0.97460 | 0.97460 | 2 | 2 | 187 |
| thingi_43780 | 7 | 7 | 0.99086 | 0.99086 | 0 | 0 | 130 |
| thingi_46529 | 11 | 11 | 0.94360 | 0.94358 | 2 | 2 | 407 |
| thingi_497408 | 29 | 29 | 0.71806 | 0.72462 | 17 | 10 | 1399 |
| thingi_57854 | 3 | 3 | 0.99020 | 0.99020 | 0 | 0 | 11 |
| thingi_59492 | 5 | 5 | 0.99862 | 0.99862 | 0 | 0 | 106 |
| thingi_65002 | 8 | 8 | 0.96336 | 0.96336 | 0 | 0 | 256 |
| thingi_65004 | 14 | 14 | 0.97461 | 0.97451 | 0 | 0 | 986 |
| thingi_69264 | 5 | 5 | 0.97247 | 0.97284 | 0 | 0 | 79 |
| thingi_70921 | 18 | 18 | 0.91381 | 0.91485 | 17 | 9 | 1402 |
| thingi_709758 | 14 | 14 | 0.77760 | 0.77754 | 0 | 0 | 1030 |
| thingi_77335 | 8 | 8 | 0.92909 | 0.93000 | 3 | 1 | 338 |
| thingi_85826 | 4 | 4 | 0.99279 | 0.99279 | 0 | 0 | 24 |
| thingi_91223 | 4 | 4 | 0.91069 | 0.91069 | 0 | 0 | 40 |

Crossing-holes probe (`cross_drilled_block`): the loop now returns 4 operations at exact IoU
1.0; after the pass 4 operations, IoU 1.0 (test `test_cross_drilled_block_probe`, at most 5 and
>= 0.995). The 8 operations measured on M1 code are no longer produced by the loop, so this test
now checks that the pass keeps a good program good, not that it repairs a bad one.

The dirty-plate unit test (`test_dirty_plate_reduced_to_ideal`) is where the merge and small
stages are exercised: a hole split into two coaxial pieces, a duplicated hole, an addition undone
by a cut, two slabs 0.05 mm apart and a 0.1 mm sliver go from 9 operations to the ideal 3, exact
IoU against the ideal part 1.0, the sliver listed in `removed_small` (2.5 mm^3).

## Parameter table: sharing statistics

`python -m cadflash.track_a.params` on the generator programs (6 families x seeds 0-7):

| programs | operations | parameters | shared | programs with a shared parameter | refs | groups | max reproduction error | median ms |
|---|---|---|---|---|---|---|---|---|
| 48 | 214 | 517 | 72 | 26 | 762 | equal_radius 26, mirror 19, bolt_circle 8, row 2 | 0.0 | 0.34 |

Flange seeds 0-7: the bolt-circle holes share one diameter and one bolt-circle diameter, 8/8
(test). Every family, seeds 0-7: `apply_params(p, build_param_table(p, annotate(p)))` reproduces
every number (error 0.0), and every parameter moved by +5% and -5% inside its limits gives a
valid program with a non-empty kernel solid or a `ParamError` naming it (test).

## Fixed during this package

- The guard rebuilt solids with its own copy of the booleans, which drifted from the kernel when
  package D changed through-holes to span the extent of the additions; it now uses the kernel's
  own step (`mesh_kernel._apply_action`), and a test compares the two on through-holes.
- Unify set polygon vertex coordinates of slanted edges as if they were faces, and could move a
  face next to another one (4 real dev files had more `dirt` after the pass in a first
  measurement). Faces are now only axis-parallel edges, and unify and tidy reject a change that
  adds a sliver or a near-coincident face pair (an operation-level estimate of decision 0025's
  counts). After the fix no part on any set has more dirt after the pass.
- Drop and small screening replayed the whole voxel program per candidate; they now replay only
  the window the removed operation covers (identical result, tested), and each stage gets a share
  of the time budget so unify is not starved by drop on long programs.

## What did not work / open

- **The pass removes no operation on the current real dev programs** (median 8 -> 8, 243 -> 243).
  Their dirt is near-coincident faces and extra bodies, not redundant or tiny operations; unify
  removes about a quarter of it (106 -> 81). Run without a time budget, thingi_145331 drops from
  32 to 9 dirt in about 6.5 s, so the 1.5 s default budget leaves dirt on the longest programs.
- On real meshes one exact evaluation costs roughly 50-150 ms (the program's booleans and the
  intersection with the target), so the pass makes 0-17 evaluations within its budget. Real-file
  times are 338 ms median, 1.4 s p90; the budget is only set for the generated parts.
- `mesh_kernel.ExactJudge` was slower than the pass's own prefix-cached evaluation for these
  short searches (about 1-2 s for its first evaluation of an 18-29 operation program), so the pass
  uses it only when the caller passes one (`judge=`); `env.py` does not pass one today.
- Package D: `mesh_to_manifold(program_to_trimesh(p))` does not keep the volume when bodies of a
  program touch along an edge (thingi_40631: solid 24260 mm^3, round trip 22088 mm^3), because
  coincident vertices are merged. `metrics.mesh_volume_iou` on a program mesh therefore can
  disagree with the exact IoU; the numbers here use the solid directly.
- In the full suite run (other packages' jobs on the same machine) two of the generated-family
  guard tests failed with `MemoryError` in `voxelize.py`; run alone they pass (6/6).
