# 0018. M1 review: what was built, what the numbers say, what changes

Status: accepted
Date: 2026-12-09

## Context
The five M1 packages (plan in `docs/plan-m1.md`) were built, merged and verified. The lead then
ran the suite, the demos, the headline benchmark on M0 and on the merged tree, and a new
out-of-family probe. All numbers are in `docs/results/m1-report.md` with their commands; this
record keeps only what the decisions rest on.

## What was achieved against the plan
The M1 goal sentence is true for meshes we build ourselves, with the limits listed below.

| Area | M0 | M1 (merged tree, measured by the lead) |
|---|---|---|
| `a_mesh_v1` clean: success, median end-to-end | 9/48, 356 ms | 48/48, 239 ms |
| `a_mesh_v1` rotated | 0/48, 7,806 ms | 48/48, 233 ms |
| `a_mesh_v1` noisy | 5/48, 588 ms | 33/48, 585 ms |
| `a_mesh_v1` overall | 14/144 (10%) | 129/144 (90%), 278 ms |
| Synthetic loop total / observe per step | 164.2 / 16.6 ms | 77.8 / 4.9 ms |
| Track B F1, levels 0 to 3 (verifier's run) | 0.997 / 0.993 / 0.881 / 0.726 | 1.000 / 1.000 / 0.967 / 0.940 |
| Track B level-1 median total (verifier's run) | 279.2 ms | 125.8 ms |
| Tests | 104 passed, 1 skipped | 469 passed, 1 skipped |

Also delivered: pose alignment (exact on exact meshes), hole-tolerant voxelisation, exact
manifold3d kernel and smooth STL, OpenSCAD and CadQuery text export, a WebGL2 viewer with no
network dependency, single-file replays, running a mesh or image from the browser, the hero
GIF, perspective rectification and a Hough baseline for Track B. Every hard target of the plan
is met; one criterion (STL volume within 3% of the voxel count) is met only as restated.

## What fell short
1. **Noisy meshes: 33/48** against the input, 40/48 against the noise-free truth. Flanges
   (1/8), rounded slots and L-brackets fail. Hints were never tuned for noise; noisy parts also
   take 585 ms (hints 104 ms, alignment 66 ms).
2. **Fillets are not recovered from meshes.** A filleted plate comes back as a polygon and a
   rounded slot as a shorter square one. Only 36/48 clean parts reach IoU 0.999.
3. **The success bar is too kind.** In the new out-of-family probe a part with a hole at 30
   degrees "succeeds" with a parallelogram cut, and chamfered and countersunk parts succeed
   without those features. Volume IoU >= 0.97 cannot be the only criterion.
4. **One cold command takes 3.2 to 3.5 s**, of which the pipeline is 0.17 s. The rest is
   imports (trimesh with networkx, scipy).
5. **Programs are not always what a person would write**: three crossing holes become eight
   operations; a symmetric enclosure gives 1.0000 clean and 0.9777 rotated.
6. **Outside the DSL** (revolved shapes, chamfers, countersinks, 3D edge rounding, outlines with
   more than 16 corners) the loop returns an approximation and does not say what it could not
   express. 4 of 12 such probe runs fail outright.
7. **Nothing external is verified**: `model.py` was never executed, no STEP file was ever
   written, `model.scad` was never rendered, the wheel was never built, no real STL or photo was
   run, no external baseline was measured. All of these wait for the owner (decision 0022).
8. The README still described M0. The lead rewrote its status, numbers and limitations from
   the JSON files as part of this review.

## Decisions
1. **M1 is closed.** `docs/plan-m1.md` is marked done; the report is `docs/results/m1-report.md`.
2. **`SPEC.md` v0.2 and `requirements-track-b.txt`** were flagged by the verifier as changed
   outside package-owned paths. The SPEC edit is the lead's own update from the planning step.
   The requirements file belongs to E-trackb (plan section 4) and only its comments changed.
   Both are intended and go into the commit.
3. **The executor's sampling offset is tied to the voxeliser's** (`executor.SAMPLE_OFFSET` equals
   `voxelize._NUDGE3`, guarded by a test). Accepted: it is what makes kernel, voxeliser and
   executor agree voxel for voxel. Whoever changes one changes both.
4. **Greedy stays the default policy.** Lookahead (beam 3, depth 2) saved one step in 36 at 4 to
   6 times the time. It stays available as `--beam`.
5. **The out-of-family probe becomes part of the benchmark suite** (`bench/bench_ood.py`,
   written by the lead in this review). Its 14 parts have now been looked at, so they are
   development parts from here on; held-out parts are added in M2 (decision 0020).
6. **Scoring changes** are in decision 0020; **the next milestone's scope and the status of the
   learned policy** in decision 0019; **the meaning of `corner_r`** in decision 0021; **what
   needs the owner** in decision 0022, which replaces 0015.
7. **Timing claims.** The README quotes the in-process end-to-end time and, next to it, the cold
   command time. "Under a second" is not written without saying which one.
8. **Mislabelled files.** `cadflash_out/bench/a_mesh_m1_midsnapshot.json` is not cited anywhere.
   The cited files are `a_mesh_m0_head_seeds8.json`, `a_mesh_m1.json` and `a_ood_m1.json`.

## Consequences
- The next milestone is about parts and conditions outside the generator, exact features, and
  the cold start, not about a learned model (decision 0019).
- The hero GIF and `examples/` were re-recorded by the verifier on the merged tree and are
  committed together. The poster frame (`hero.png`) shows Track B; M2 changes it to Track A,
  the lead audience (decision 0003).
