# M1 package E-trackb: Track B speed, robustness, rectification, baselines

Date: 2026-12-09. Machine: the reference laptop (Intel Core i9-13900H, Windows 11, Python
3.12.3, numpy 2.2, OpenCV 4.12). Other packages were running their own tests and benchmarks
on the same machine at the same time, so every timing below was taken on a loaded machine.
The laptop also slows down after about 30 s of sustained load (power limit): short runs are
up to 1.6x faster than the same code inside a long benchmark. All timings quoted here come
from full benchmark runs (sustained state).

Seeds: everything was developed and tuned on seeds 100 to 160. The tables use seeds 0 to 7
(decision 0013). No code branches on a seed or a family name. The generator's output for
existing arguments is unchanged: `tests/track_b/test_generator_hashes.py` holds SHA-256 hashes
of 96 images (seeds 0 to 3, all families, levels 0 to 3) recorded before any change.

## Result: M0 versus M1 on seeds 0 to 7 (6 families x 8 seeds per level)

Baseline: `python -m cadflash.track_b bench --seeds 8 --levels 0 1 2 3 --json cadflash_out/bench/b_synth_m0.json`
run on the unmodified M0 code before any change. Final: `python bench/bench_b.py --seeds 8 --levels 0 1 2 3 --json cadflash_out/bench/b_synth_m1.json`.

| Level | F1 M0 | F1 M1 | P / R M1 | closed loops M0 | closed loops M1 | entities / GT M0 | entities / GT M1 | polyline F1 | Hough F1 (new) |
|---|---|---|---|---|---|---|---|---|---|
| 0 clean | 0.997 | **1.000** | 1.000 / 1.000 | 1.00 | **1.00** | 9.2 / 9.2 | 9.2 / 9.2 | 0.194 | 0.653 |
| 1 blur, noise, rotation | 0.993 | **1.000** | 1.000 / 1.000 | 1.00 | **1.00** | 9.2 / 9.2 | 9.2 / 9.2 | 0.200 | 0.552 |
| 2 wobble, gaps, overshoot | 0.881 | **0.967** | 0.966 / 0.968 | 0.915 | **0.993** | 9.9 / 9.2 | 9.2 / 9.2 | 0.164 | 0.467 |
| 3 + lighting, texture, perspective | 0.726 | **0.940** | 0.940 / 0.941 | 0.912 | **0.983** | 10.7 / 9.2 | 9.2 / 9.2 | 0.187 | 0.468 |

Targets (plan-m1 section 3): F1 >= 0.99 / 0.99 / 0.92 / 0.87 and closed-loop rate 1.00 at levels
0 and 1, >= 0.97 at level 2: all met. Stretch (0.95 at level 2): met (0.967). The polyline
baseline column is the same code on both sides (0.194 / 0.200 / 0.164 / 0.187 in M1; M0 had
0.194 / 0.202 / 0.165 / 0.176, the small differences come from the M1 preprocessing). The
Potrace baseline is not run: `potracer` is not installed (the bench prints "not installed:
Potrace baseline skipped"; installing it needs owner approval, decision 0015).

Per family (F1 M1, seeds 0 to 7): level 2: rounded rect 0.951, stadium 0.917, L-bracket 0.957,
flange 1.000, polygon 1.000, plate with window 0.976. Level 3: 0.876, 0.917, 0.848, 1.000,
1.000, 1.000. The full table is in `cadflash_out/bench/b_synth_m1.txt`.

### Time per part (ms, same JSON files)

`total_ms` = rectification + preprocessing + every loop step (scan/detect, decide, execute,
verify and the trace events they emit). Medians over 48 parts per level; phase columns are
medians of the per-part sums.

| Level | total median M0 | total median M1 | p90 M0 | p90 M1 | rectify | preprocess M0 / M1 | scan+detect M0 / M1 | decide M0 / M1 | exec M0 / M1 | verify M0 / M1 | verify per step M1, median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 255.3 | **120.6** | 411.6 | 192.4 | 0.6 | 20.9 / 17.3 | 77.2 / 49.8 | 6.7 / 2.7 | 4.2 / 4.2 | 137.7 / 37.8 | **2.71** |
| 1 | 279.2 | **131.7** | 422.2 | 204.6 | 0.7 | 21.1 / 17.5 | 83.4 / 52.0 | 6.3 / 2.8 | 4.6 / 4.3 | 144.4 / 38.9 | **2.69** |
| 2 | 309.4 | 147.1 | 494.5 | 243.5 | 0.7 | 22.8 / 28.8 | 87.7 / 65.1 | 10.1 / 2.6 | 6.0 / 4.5 | 170.4 / 42.5 | 2.76 |
| 3 | 336.4 | 156.3 | 511.8 | 226.7 | 0.7 | 21.1 / 28.2 | 94.5 / 64.3 | 11.6 / 2.7 | 6.4 / 5.2 | 185.2 / 41.7 | 2.76 |

Targets: median total per part at level 1 <= 150 ms (measured 131.7) and median verify per
step <= 10 ms (2.69): met. M0 has no per-step verify list; the median of its per-part mean
verify time was 12.2 ms at level 1 (M1: 3.0 ms on the same statistic). Level 2/3 preprocessing
is slower than M0 because it now bridges stroke gaps (skeleton of the open components). Single
short runs are faster than the benchmark medians (for example `demo --seed 0`, level 1, flange:
69.6 to 85.0 ms total in three runs), so the benchmark medians are the conservative figure.

### Rectification (new, development seeds 100 to 103, all families, 24 photos per row)

Photos from the new generator option `generate(..., sheet="a4")`: the level-0 or level-1
drawing pasted at true scale on an A4 sheet, seen by a pinhole camera tilted 18 to 30 degrees
about both sheet axes over a dark desk (corner displacement from a frontal placement of the
same area: min 0.080, median 0.10 of the image size).

| Input | `--rectify auto --paper a4`: F1 | scale error (similarity fit to GT) median / max | `--rectify auto`, no paper: F1 after similarity alignment | `--rectify off`: F1 (best of direct and aligned) |
|---|---|---|---|---|
| level 0 on sheet | 1.000 (min 1.000) | 0.07% / 0.14% | 1.000 | 0.000 |
| level 1 on sheet | 1.000 (min 1.000) | 0.05% / 0.14% | 1.000 | 0.000 |

Without a paper size the aspect ratio comes from the camera model (Zhang and He, square
pixels, principal point at the image centre) and snaps to A-series or Letter within 4%; on
these photos it is within 0.3% of 1/sqrt(2). With `--rectify off` the desk itself becomes ink
and nothing of the part is recovered. Command (inline script, numbers above):
`sketch2dxf(generate(sd, fam, lv, sheet="a4").image, out, rectify=..., paper=...)`, then
`metrics.evaluate` and `metrics.align_similarity`.

## What was built

| File | What |
|---|---|
| `track_b/payload.py` (new) | Track B's own image payload, same dict as `core.events.image_payload`, encoded by `cv2.imencode` (compression 1, PNG filter "none", so `core.events.decode_image` still decodes it). |
| `track_b/metrics.py` | `LoopScorer`: incremental loop metrics. Per entity (cached by geometry) the exact distance from every centreline pixel and the covered pixel indices; a step only processes new or changed entities. Error map built directly at 256 px. `open_end_fraction` and the closure term of the score (below). `align_similarity` (trimmed ICP, Umeyama) to score outputs in an unknown frame. |
| `track_b/preprocess.py` | Distance fields on the ink bounding box only; one stroke-width estimate; stroke-gap bridges found once per image (`Target.bridge`, `Target.loop_ink`, `Target.dist_to_ink_b`). |
| `track_b/contours.py` | `stroke_ends` and `bridge_gaps`: facing stroke ends joined by a straight stroke before loop extraction (morphological closing stays as the fallback). |
| `track_b/fitting.py` | Low noise floor plus a wobble merge pass (collinear lines, co-circular arcs, near-flat arcs are lines), short-leftover absorption, chamfer-or-corner decision, split of badly fitted runs, tangent-constrained fillet refit, harmonic-aware circle test (ellipses from perspective are circles, polygons are not), support-aware circle test (a hole drawn with a gap), vectorised RANSAC, memoised costs. |
| `track_b/snap.py` | New snap kind `close` (last resort, closes joints that weld and tangent leave open); weld never moves a joint farther than its range; fillets between nearly parallel lines use the bisector; equal-radius clustering at 5%. |
| `track_b/search_policy.py` | Segmentation's own primitive ranks first; flat arcs are never offered; cached action keys; `scan` passes the bridge-aware ink and the per-point ink support. |
| `track_b/env.py` | Rectification before preprocessing (`rectify="auto"|"off"`, `paper=`), recorded in `run.start` input info and as a `log` event; incremental scorer; lazy pending snaps. Score = coverage - spurious - 0.1 x open-joint gap fraction. |
| `track_b/rectify.py` (new) | `find_sheet(image) -> 4 corners or None`, `rectify(image, corners=None, paper=None) -> (image, info)`, `sheet_aspect`. |
| `track_b/generator.py` | New keyword `sheet=None` (and `sheet_tilt`) and `place_on_sheet`, `corner_displacement`; existing outputs unchanged (hash test). |
| `track_b/baseline.py` | Hough baseline: `cv2.HoughLinesP` on the ink skeleton (collinear pieces merged) and `cv2.HoughCircles` (gradient-alt) on the flattened image, scored with the same `evaluate`. |
| `track_b/dxf_io.py` | `audit_dxf(path) -> dict` (entity counts per type, layers, closed loops after a 1e-6 mm weld, open chains, bbox) and `bulge_to_arc`. |
| `track_b/cli.py` | `--rectify auto|off`, `--paper a4|a5|letter` on `sketch2dxf`; `--sheet` on `demo`; `summary.json` (also for `sketch2dxf`) with the DXF audit; bench rows with Hough, precision/recall, per-step verify times; `bench_summary`; `--seed0`. `register`, `run_demo(seed, out_dir, policy, ...)` and `sketch2dxf(image, out, ..., verbose=True)` keep their signatures (new keywords at the end). |
| `bench/bench_b.py` (new) | The benchmark script (thin wrapper over `cli.bench`). |
| tests | `test_generator_hashes.py` (96 hashes), `test_fast_verify.py`, `test_rectify.py`, `test_baseline_audit.py` (Hough, audit, bulge round trip), stricter floors in `test_end_to_end.py` (now all four levels). |

## Profile (cProfile, one level-1 part per family, seed 100, loop only, self time)

Command: an inline cProfile around `cli._run` for the six parts after one warm-up pass, M0 code
(copy of the original package) versus M1, same session.

| | M0 | M1 |
|---|---|---|
| total profiled time (6 parts) | 3.415 s | 1.848 s |
| top 1 | `zlib.compress` in the shared PNG encoder: 0.865 s (98 calls, 8.8 ms each) | `cv2.imencode`: 0.291 s (104 calls: 92 error maps, 6 overlays, 6 start images) |
| top 2 | error map downscale (`metrics.error_image` with its resize helper): 0.356 s cumulative | segmentation cost evaluation (`fitting._Moments.costs`): 0.069 s |
| top 3 | numpy reductions inside the full re-render metrics: 0.16 s | numpy `astype` / reductions: 0.05 s each |
| top 4 | `distanceTransform` of the full rendering every step: 0.143 s (140 calls) | point-to-entity distances for new entities only: 0.038 s |
| top 5 | segmentation costs: 0.120 s | trace JSON encoding: 0.036 s |

So the M0 verify step was dominated by PNG encoding (about 9 ms per step) and by re-rendering
and re-distance-transforming every entity at every step; both are gone.

## Failure taxonomy, levels 2 and 3 (development seeds 100 to 115, 96 parts per level)

Unmatched ground-truth entities (and extra predicted ones) grouped by cause by
`taxonomy.py` (scratch script, not in the repository: for each unmatched GT entity, the nearest unmatched prediction
of the same type decides the class). Counts are entities, not parts.

| Cause | L2 M0 | L2 M1 | L3 M0 | L3 M1 | What fixed it |
|---|---|---|---|---|---|
| line split into collinear pieces by hand wobble | 58 | 2 | 68 | 3 | wobble merge pass (adjacent lines within 8 degrees whose union fits within max(2.5 px, 0.6 stroke widths)), near-flat arcs counted as lines, flat arcs never offered |
| line ends off (a neighbour wrong) | 31 | 5 | 35 | 12 | follows from the other fixes (correct neighbours, closure) |
| arc missing: small fillet absorbed into the lines or drawn as a chamfer | 25 | 2 | 15 | 1 | low noise floor (0.4 px or 0.15 stroke widths instead of 0.12% of the diagonal), trim at most 1/8 of a run, chamfer-or-corner test (a short piece is a sharp corner only if the two lines meet within 0.6 stroke widths of it, else it becomes a fillet) |
| arc radius or end points off (fit accuracy; L3 M1 also 2 circles) | 20 | 21 | 63 | 54 | tangent-constrained fillet refit (one parameter), equal-radius at 5%, bisector fillet for nearly parallel lines; **largely remains** |
| arc split into pieces | 6 | 0 | 13 | 0 | arc-arc merge (same circle within 3% of r) |
| circle broken into arcs (+ a chord over a gap, or an ellipse in perspective) | 1 | 0 | 16 | 0 | gap bridging plus a circle test on ink-backed points only; circle test that allows radial harmonics 1 to 3 (ellipse) but not a polygon's |
| circle or line missing (loop lost at a stroke gap) | 8 | 0 | 12 | 0 | stroke-end bridging before loop extraction |
| extra tiny piece at a corner or joint | 5 | 1 | 11 | 4 | short-leftover absorption |
| extra near-flat arc | 1 | 0 | 4 | 0 | flat-arc rule (sagitta below 0.6 px, or radius above 2 image diagonals and sagitta below the wobble tolerance) |
| parts with an open loop | 9 | 0 | 23 | 0 | closure term in the score, `close` snap, weld guard, bridging |
| mean F1 (same 96 parts) | 0.815 | 0.971 | 0.707 | 0.921 | |

On 300 development parts per level (seeds 100 to 149) the closed-loop rate is now 1.000 at
level 2 and 0.992 at level 3.

### What remains: arc accuracy, and where the ceiling is

The one cause that did not shrink is radius / end-point accuracy of arcs. Nearest predicted
arc versus ground-truth arc (all arcs of the four arc families, development seeds 100 to 115, scratch script
193 arcs per level, `arcerr.py`):

| Level | radius error median | p90 | within the 3% match tolerance | within 5% | centre error median (fraction of diagonal) |
|---|---|---|---|---|---|
| 1 | 0.25% | 0.73% | 99.5% | 100% | 0.0003 |
| 2 | 0.73% | 3.3% | 89.1% | 94.8% | 0.0012 |
| 3 | 1.57% | 5.0% | 76.2% | 90.7% | 0.0024 |

At level 3 the ground truth itself is approximate: the generator maps arcs through the
perspective by moving the centre and scaling the radius locally, while the drawn stroke is an
ellipse arc; a 1 to 2% radius difference is within that approximation. At level 2 the
residual is the hand wobble on short arcs (fillets of 10 to 20 px radius with up to 1.8 px of
wobble). Reaching the 3% tolerance on every arc would need either a tolerance that matches the
ground-truth approximation or a stronger prior on design intent (for example, snapping radii to
round numbers in mm); a learned model is not needed for the current targets and was not used.
The weakest families at level 3 are the L-bracket (0.848) and the rounded rectangle (0.876),
both for this reason.

## Commands

```
# baseline, before any change (M0 code)
.venv/Scripts/python -m cadflash.track_b bench --seeds 8 --levels 0 1 2 3 --json cadflash_out/bench/b_synth_m0.json
# final
.venv/Scripts/python bench/bench_b.py --seeds 8 --levels 0 1 2 3 --json cadflash_out/bench/b_synth_m1.json
# development (tuning) runs used seeds >= 100, e.g.
.venv/Scripts/python bench/bench_b.py --seeds 16 --seed0 100 --levels 2 3
# demos and checks
.venv/Scripts/python -m cadflash demo b --seed 0 --out cadflash_out/m1e
.venv/Scripts/python -m cadflash sketch2dxf cadflash_out/m1e/b-0/input.png -o cadflash_out/m1e/s2d --polyline
CADFLASH_TRACK_B_STANDALONE=1 .venv/Scripts/python -m cadflash.track_b demo --seed 0 --out cadflash_out/m1e/standalone
.venv/Scripts/python -m cadflash validate cadflash_out/m1e/b-0/trace.jsonl
.venv/Scripts/python -m cadflash.track_b demo --seed 3 --level 0 --sheet a4 --out cadflash_out/m1e/sheet
```

## What did not work (or was not kept)

- **Fixed noise floor tied to the image diagonal (M0's 0.0012 x diagonal).** It hides small
  fillets (they became chamfers or vanished) and the adaptive per-loop scale that M0 had
  switched off made it worse when re-enabled with a lower floor (it picked the loose scale for
  clean loops). Replaced by a low floor plus the merge pass.
- **Fewer DP breakpoint candidates (100 instead of 160)** saved 3 ms per part but lowered
  level-1 F1 on the development seeds from 1.000 to 0.991 (L-bracket fillets); reverted.
- **Equal-radius clustering at 8%** fixed more level-3 fillets but merged the L-bracket's inner
  and outer fillet radii when they were within 8% (level-0 F1 dropped); 5% kept.
- **A flat penalty per open joint** in the score made the loop revert legitimate entity
  additions (the first line of a polygon, a fillet between two lines) because each new entity
  opens joints until the weld; the penalty is now proportional to the gap and ignores dangling
  ends.
- **A `close` snap that bends the arc through the line ends** (keeping lines exact) lowered the
  closed-loop rate on the development seeds (level 2 1.000 -> 0.998, level 3 0.992 -> 0.986)
  against moving the line end onto the arc end; the latter is kept, it tilts a line by at most
  the joint gap and only when the tangent snap was reverted.
- **Weld at the tangent touch point with a mid-gap fallback** (to handle arcs seen in
  perspective) cut level-2 F1 on the stadium family from 1.00 to 0.85 on the development seeds;
  reverted to the touch-point weld plus the `close` snap.
- **Sub-pixel contours from a 1x OpenCV contour plus centreline refinement** (to drop
  scikit-image's marching squares): not pursued; marching squares is about 3 ms per loop and
  is not the bottleneck any more.
- **Writing the trace only at the end instead of flushing every event**: no measurable change
  in time per part (the variation came from the machine's load and power limit), so the shared
  trace writer is used unchanged.
- **Speed of scan/detect** is still the largest phase (50 to 65 ms per part in the benchmark,
  about 30 ms in a short unloaded run): contour extraction (two distance transforms and marching
  squares per stroke ring) and the segmentation DP. Without a compiled extension (numba is not
  installed) the remaining gains are small.

## Limits and honest notes

- All numbers are on the synthetic generator. Real photos and hand sketches have not been
  measured (they need a hand-labelled set, plan item for M2).
- Timings were measured on a shared, power-limited laptop with other benchmarks running; the
  verifier's 15% allowance may be needed on a loaded machine.
- The level-3 ground truth is approximate for arcs (see above).
- Real photos need the sheet to be visibly brighter than the desk, cover at least 25% of the
  image and show all four corners; `find_sheet` returns None otherwise and the image is used
  as is (a scan, or a photo where the paper fills the frame).
