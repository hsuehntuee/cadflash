# 0020. Benchmark scoring, version 2

Status: accepted (amends decisions 0004 and 0013; their other points stand)
Date: 2026-12-09

## Context
Measured in the M1 review (`docs/results/m1-report.md`):
- Volume IoU >= 0.97 accepted a block whose angled hole was replaced by a parallelogram cut
  (0.9919), a chamfered block with no chamfer (0.9950) and a filleted plate returned as a
  polygon (0.9906).
- The noisy variant is scored against the noisy input. The ground truth itself scores 0.9697
  to about 0.99 there, one part below the bar, so the variant has a ceiling that depends on the
  part, not on the answer.
- The sample-to-sample Chamfer distance has a floor of about 1 mm between two triangulations
  of the same surface; `mesh_surface_distance` has none.
- The benchmark's parts come from the six families the search was developed on.
- Time is measured inside a warm process; one cold command takes 3.2 to 3.5 s.

## Decision
1. **Two tiers, both always reported.** `success`: volume IoU >= 0.97 (unchanged, so M0, M1 and
   later numbers stay comparable). `exact`: volume IoU >= 0.999 **and** every ground-truth
   feature matched. The headline pair of decision 0004 becomes a triple: success rate, exact
   rate, median end-to-end time.
2. **Feature match.** The benchmark knows the ground-truth program. A ground-truth hole, boss,
   fillet, chamfer or revolve is matched when the result contains an operation of a compatible
   kind with axis, position and size within 0.1 mm (or 1% of the size, whichever is larger).
   Reported as feature recall and precision per part. Compatible kinds are listed in the
   benchmark code, not decided per case.
3. **Noisy variant.** The primary score of `noisy` is against the noise-free ground truth
   (`volume_iou_vs_clean`): the user wants the designed part, not the noise. The score against
   the input and the ceiling stay in every row as secondary columns.
4. **Surface distance replaces Chamfer** in tables. `chamfer_mm` stays in the JSON.
5. **Out-of-family set.** `bench/bench_ood.py` grows to at least 40 parts built with manifold3d
   outside the DSL code. The 14 parts of `a_ood_v0` and any part used for tuning are `dev`; at
   least 20 new parts are `test`, written by the benchmark package before the other packages
   start and not run by them until their final report. The limitation is stated wherever the
   number appears: these are parts we drew, not parts from the world.
6. **Tessellation variants** next to clean / rotated / noisy: `coarse` (circles with 16
   segments), `dense` (remeshed to about 200,000 triangles), `holes` (2% of the faces deleted),
   `multi` (two bodies in one file).
7. **Two times.** Every benchmark JSON carries the in-process median and a cold-command median
   (a fresh `python -m cadflash mesh2cad` per part, on a sample of at least 12 parts).
8. `a_mesh_v1` is frozen as is. The new scoring ships as `a_mesh_v2`; both run on the M1 code
   first, so M2 is compared with a baseline under the same rules.

## Consequences
- M1's 129/144 becomes a lower number under v2. That number is measured on the M1 code before
  M2 changes anything, and both are published.
- A result can be `success` and not `exact`; the README table shows both columns.
