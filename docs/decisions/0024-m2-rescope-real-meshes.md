# 0024. M2 re-scoped: real meshes, an honest exact score, clean and editable results

Status: accepted (amends decision 0019; `docs/plan-m2.md` replaces `docs/plan-next.md`)
Date: 2026-12-09

## Context
Decision 0019 planned M2 as "beyond the generator": new operations (counterbore, countersink,
chamfer, revolve), noise robustness, a clean-up pass, cold start, a harder generated benchmark,
Track B accuracy. It was written before any real mesh had been run. The owner has since
approved the real meshes, CadQuery, OpenSCAD and the baselines (decision 0023), and asked for
three things: editing by the user, fine-tuning on the user's parts, and clean output.

The lead then ran the unchanged M1 code on the 40 real meshes (one cold
`python -m cadflash mesh2cad` per file, default settings) and scored the written `model.stl`
against the input with exact volume IoU (manifold3d), in the frame of `frame.json`:

| Measure (M1 code, 40 real meshes, 2026-12-09) | Value |
|---|---|
| success, exact volume IoU >= 0.97 | **8/40 (20%)** |
| exact IoU >= 0.95 / >= 0.90 | 18/40 / 26/40 |
| median exact IoU | 0.938 |
| parts where the run's own (64^3 voxel) IoU is >= 0.97 | 28/40 |
| parts where the voxel IoU exceeds the exact IoU by more than 0.02 | 30/40 |
| worst case | `thingi_153951` (enclosure): reported 1.0000, status `converged`, exact 0.377 |
| median operations per part; parts with 20 or more | 12; 9/40 (3 hit `max_steps` = 32) |
| in-process time without export: median / p90 / max | 307 / 1,029 / 2,023 ms |
| export with CadQuery installed, median | 4,830 ms (about 60 ms before CadQuery was installed) |

A second probe on six of these files at `--res 128` and `--res 160`: two thin-walled enclosures
improve (0.377 to 0.900 and 0.933; 0.598 to 0.972 and 0.973), but others get worse (0.876 to
0.904 then 0.457; 0.733 to 0.835 then 0.605) and the loop stops after one to three steps on
three of six parts at 160. The search is tuned to 64^3.

Reading:
1. **The number we print is not the truth on real parts.** The loop judges on a 64^3 grid; walls
   thinner than a voxel (enclosures, plates 4 to 6 mm thick inside a 100 mm box) are invisible
   to it. It reports `converged, IoU 1.0` on a part that is 38% right. This is the most
   serious defect found so far and it is a correctness defect, not a coverage gap.
2. **Real parts are not mainly failing for lack of operation kinds.** They fail on resolution,
   on thin walls, and on long programs of small corrections. New operation kinds would not
   move 8/40 much.
3. **Programs are long.** A median of 12 operations and nine parts with 20 or more is what the
   owner feared (decision 0025).
4. The M1 benchmark (96/96 on generated meshes) said nothing about any of this.

## Options
1. Keep the plan of 0019 and add the owner's three items on top.
2. Re-scope M2 around the real meshes: an exact judge, resolution that follows the part,
   cleanliness, editing; postpone new operation kinds and Track B work.
3. Stop and train a model on the failures.

## Decision
Option 2. **M2 = "out of the generator".**

In M2:
- **Exact acceptance.** The IoU that is reported, that decides `converged` and that the
  benchmark counts is the exact kernel IoU against the input mesh. The voxel IoU remains the
  loop's internal signal and is reported as such. A gap above 0.01 between them triggers a
  second pass at a resolution chosen from the part (thinnest wall from the mesh planes).
- **The search works at 64 to 160** with thresholds in millimetres and volume fractions, not in
  voxels, and proposes pockets and thin walls from mesh planes.
- **Cleanliness** as a headline (0025), the clean-up pass (0026), loop guards against small features.
- **Editing** (0027) and **personal profiles and a candidate ranker** (0028).
- **Real-mesh benchmark `real_v0`** with a development and a held-out part (0029), and the
  **mesh2cad baseline** on the same files (0030).
- **Verified STEP and OpenSCAD**, STEP outside the timed path (0031); **CI** (0033).
- From 0019, kept: noise-robust hints, fillet recovery, one hole per cylinder, `unexplained`,
  cold start, canonical pose, multi-body and batch input, shared parameters, benchmark v2
  scoring (0020), the oracle study.

Moved out of M2 (to M3, "vocabulary"), with the reason:
- `revolve`, `chamfer`, counterbore and countersink. They are chosen in M3 from the
  `unexplained` regions that M2 measures on the real meshes, instead of from the 14 probe parts.
  The polygon limit still rises to 64 points and decision 0021 (`corner_r` is the opening) is
  still implemented in M2, because both are needed by the clean-up pass and the exports.
- Track B work (arc accuracy, SVG export, speed). Track B is frozen in M2 except for the
  potracer baseline in its benchmark (0030). Decision 0012 stands: it remains the second command.
- Exact-mesh steps for every frame of the viewer and the gallery command: only if the viewer
  package finishes the editing work first.

Targets are in `docs/plan-m2.md` section 3. The real-mesh targets are deliberately modest
(from 8/40 to at least 16/40, stretch 24/40) and every part is reported, including the ones
that are outside what a prismatic operation set can ever express.

## Consequences
- The README's status paragraph must change with the next push: it currently says real
  meshes are untested. The M1-code numbers above are published as the baseline.
- The summary "well under a second" is restated: measured on generated parts at 64^3. On real
  parts M2 will report what it measures, which is likely to be around a second.
- If, after M2, the search stays below 50% on the held-out real meshes, the entry gate of
  decisions 0005 and 0019 is met for a learned proposer, and the lead writes the training plan
  (and the 5090 request) as a new record with those failures as the target.
