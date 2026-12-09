# 0026. Clean-up and simplification pass

Status: accepted (replaces the clean-up paragraph of decision 0019)
Date: 2026-12-09

## Context
The greedy loop adds one verified operation at a time. It never looks back: an early
approximate operation that later ones correct stays in the program, a hole through a crossing
comes out in pieces, and the last steps chase the last 0.1% of volume with small features.
Decision 0025 makes the resulting dirt visible; this decision removes it.

## Options
1. Penalise program length inside the search (beam with a length term). Measured in M1: the
   beam did not beat greedy, and it cannot remove an operation that was useful when chosen.
2. A pass after the loop that edits the finished program under an accuracy guard.
3. Both: a pass after the loop, plus guards in the loop so that obvious dirt is never proposed.

## Decision
Option 3.

### In the loop (search package)
- No candidate with a dimension below `min_feature` is proposed (decision 0025's definition).
- The loop stops when the best verified gain is below `max(eps, the volume of a min_feature
  cube / part volume)`, instead of running to `max_steps` on real meshes.
- What is left over is reported as `unexplained` (volume fractions and up to 8 boxes), not
  filled with small operations.

### After the loop (`cadflash.track_a.simplify.cleanup_program`)
Stages, in this order; each change is kept only if the guard holds.

1. **Merge.** Coaxial holes of equal radius whose ranges touch or overlap become one hole.
   Extrudes with the same plane and profile whose slabs touch become one. A cut that is exactly
   undone by a later add (or the reverse) is removed together with its partner.
2. **Drop.** Ablation: remove one operation at a time, smallest effect first; keep the removal
   if the guard holds. Then again for pairs that only matter together (bounded: at most 40
   kernel evaluations per part).
3. **Unify.** Plane offsets along one axis that differ by less than `min_feature` are set to one
   value (the one backed by a mesh hint, else the one used by the larger operation). Equal radii
   and equal depths within 0.02 mm become one value.
4. **Small features.** An operation that is a `tiny_ops` or `sliver_ops` defect and survived
   stage 2 is removed if the total IoU loss of this stage stays within `--simplify-budget`
   (default 0.001). Each removal is listed in the result (`removed_small`) with its volume and
   position, and its region goes into `unexplained`, so nothing disappears silently.
   `--min-feature 0` turns this stage off.
5. **Order and names.** Additions before cuts where the solid is unchanged; fillets and chamfers
   stay attached to their extrude; operations are renamed in order (`plate`, `rib_1`, `hole_1`).
6. **Tidy numbers.** Values within 0.02 mm of a multiple of 0.5 mm (or of a profile value,
   decision 0028) are set to it.

**Guard.** Exact volume IoU of the kernel solid against the target mesh. Stages 1, 2, 3, 5 and 6
may lower it by at most 1e-4 in total; stage 4 by at most the simplify budget. When the target is
not a valid manifold the 128^3 voxel IoU is used and the log says so. A stage that raises an
exception is skipped and logged; the pass never loses the program.

**Result.** `(program, log)`; `log` lists every change with stage, operations touched and IoU
before and after, and the program as it was before the pass. It is written to `summary.json`
(`cleanup`) and as one `log` line in the trace; the viewer reads it from `summary.json` and shows
the program before and after. The trace schema does not change.

**Budget.** At most 40 ms median and 150 ms p90 per part on `a_mesh_v2` clean. `--no-cleanup`
skips the pass.

## Consequences
- The pass can only lower `dirt`; a test asserts that on every benchmark part and that no part
  loses more IoU than the guard allows.
- "Removal does not reduce accuracy" is the default. Removing small features at a bounded,
  reported cost (stage 4) is on by default because slivers are the owner's main worry; the
  cost is in every table (`simplify_loss` column).
