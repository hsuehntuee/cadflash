# Demo package C: the sketch stage (Track B) and the demo sketch

Date: 2026-12-11. Plan: `docs/plan-demo.md` sections 3.3, 5.3, 6.1, 6.2. Decisions 0046, 0048, 0049, 0052.

## What was built

| File | What |
|---|---|
| `src/cadflash/ui/static/showcase_sketch.js` | The sketch stage. One ES module, ASCII text, no URL, one import (`decodeImage` from `./trace.js`, single-line form accepted by `cadflash.ui.share.bundle_modules`). Registers `globalThis.__showcaseStages.sketch = createSketchStage` and exports nothing. |
| `tests/ui/sketch_harness.html` | A test page that loads the stage over http without package B's shell: `window.__start(reel)`, `__seek(t)`, `__hud(t)`, `__pixels()` (FNV hash of the canvas pixels and a count of lit pixels). `?hud=1` draws a plain text overlay of `hud(t)` for stills; it is not the shell's layout. |
| `tests/ui/test_showcase_sketch.py` | 18 tests (static checks, timeline rule, and browser tests in the installed Chrome). |

### The stage

`createSketchStage(host, reel, opts)` takes the plan's sketch reel (`{reel: 1, kind: "sketch", events, outputs, source, ...}`)
and returns `duration`, `segments`, `render(t)`, `hud(t)`, `resize()`, `dispose()`, `setParam()` (no-op), `ready`, and
`info()` (step counts, beat, loop time, slow-down; for tests and provenance). It appends one canvas that fills the host
and is sized by `devicePixelRatio`. `render(t)` returns a promise; the first one waits until the target PNG and every
error map have been decoded, later ones draw synchronously.

Timeline (as specified): `intro` 0.6 s, `scan` 1.0 s, `fit` one beat per step up to the last fitted entity (0.35 s;
when the sum exceeds 3.5 s every beat shrinks to 3.5 / n s, not under 0.15 s), `constraints` 0.8 s shared by the snap
steps after the last fit (absent when there are none), `export` 0.9 s. A `stop` decision is not a step. No step is
dropped, merged or reordered; a reverted step is played and its program line is struck.

What each effect shows (decision 0048):

| Effect | Data |
|---|---|
| sketch fades in, light graphite on a dark sheet | `run.start.target` (png-b64), inverted pixel by pixel; placed on the work image extent `work_px * mm_per_px`, the same mapping as the analysis viewer |
| cyan scan line, centre lines lighting up behind it, `loops` counting | `regions[].points` of the first `observe.scan` (mm); a loop is counted when the line passes its left edge |
| dashed white ghosts, lowest score first, the chosen one last | up to 3 geometric candidates of `decision.candidates` (the chosen one always included) |
| chosen entity flashes amber, is drawn along its length, settles to white with end-point nodes | the new entity of `exec.applied.state` (falls back to the chosen action) |
| residual heat cooling step by step | missing ink of each `verify.metrics` error map, in the residual ramp at `0.36 + 0.36 * (1 - coverage)`; spurious ink in the cut colour |
| related entities flash, glyphs pop in and stay: `=` equal radius, target mark concentric, slanted double bars axis, squares weld/close, rings tangent | `snap` action `kind` and `ids` (indices into the entity list) |
| raster and heat fade, blueprint grid, three dimension labels | final `run.end.data.program`: overall width and height of its exact extent, radius of the largest circle (largest arc if none) |

`hud(t)` fills every field of plan 6.2: headline `Sketch in. Clean DXF out.` in the intro (fading over the first 0.4 s
of the scan); phase; step `{index, count, label, mode, confidence, confidenceShown, score, ms, candidatesShown,
candidatesTotal}`; metric `coverage` with a fading delta and the history; ops = entities so far; counters (`input`
and `scale` in the intro, then `loops`, `entities`); clock; program (`+` for fitted entities, `~` for snaps, `struck`
for reverted steps, `typing` progress); one chip at the current entity (`conf 0.997  fit 0.09 px`, where px is
`meta.fit_rms / mm_per_px`); badges from `reel.outputs` (part.dxf first, with size and entity count) or, when that is
empty, the file names of `run.end.data.outputs`; status; end card `cadflash sketch2dxf photo.png` in the last 0.3 s
with `dim`; credit from `reel.source.credit`; note `''`.

Clock: the loop starts at the first `observe.scan`'s `t_ms` minus its `ms`. The scan segment runs the clock to the
end of step 0's observe; each beat runs it to its step's last event; the last beat ends at `timing.total_ms.sum`
(which absorbs a trailing stop decision). `slowdown = (scan + fit + constraints seconds) * 1000 / total_ms`, and the
text is built from it: `real time 65 ms of 112 ms, shown 47 x slower`, at the export `real time 112 ms, shown 47 x
slower`.

Dimension labels are drawn on the canvas because they are part of the drawing; all other text is in `hud(t)` for the
shell to draw.

## The demo sketch

Command (`cadflash demo` gained `--family` and `--level` after this package, so the plan's form now selects it):

    cadflash demo b --seed 1 --family rounded_rect_plate_holes --level 3 --out cadflash_out/demo_b

The stills below were made with the equivalent Track B module command,
`python -m cadflash.track_b demo --seed 1 --family rounded_rect_plate_holes --level 3 --out cadflash_out/demo_b`.

`rounded_rect_plate_holes`, seed 1, level 3 (the generator's hardest level: perspective, lighting gradient, paper
texture, hand wobble, gaps, noise). A plate with four rounded corners, a centre bore and four holes: 4 lines, 4 arcs,
5 circles. 24 loop steps: 13 fitted entities and 11 snap steps (axis, weld, tangent x2, equal radius x3, concentric
x4), one of which (a concentric snap) the loop reverted. Status `converged`, coverage 1.000, ground truth F1 1.000
(13 of 13 entities), chamfer 0.119 mm. Stage duration 6.8 s (fit beat 0.269 s).

Measured on this laptop (Intel64 Family 6 Model 186, Windows 11), three runs of the command, busy machine, not a
benchmark:

| Run | loop (`timing.total_ms`) | rectify + preprocess + loop | wall time incl. generation, baselines, files |
|---|---|---|---|
| 1 (the stills) | 111.8 ms | 136.4 ms | 2,289 ms |
| 2 | 106.8 ms | 130.8 ms | 2,243 ms |
| 3 | 117.1 ms | 141.2 ms | 2,427 ms |

With run 1 the clip shows `real time 112 ms, shown 47 x slower` (5.3 s of loop segments over 111.8 ms).
Decision 0052 expected about 90 ms and 60 x for the old example; this sketch is larger, so the figures differ.

### Compared seeds

All 54 combinations of 6 families x levels 1, 2, 3 x seeds 0, 1, 2 were run once (`run_demo`, no baselines). At
level 3 the flange family stopped short on all three seeds (coverage 0.88 to 0.95), and three other level-3 runs
stopped (rounded_rect_plate_holes seed 2, stadium_slot seed 1, l_bracket_filleted seed 2 with F1 0.640).
Seven level-3 runs that converged were rendered with the harness (fit segment, three instants each) and looked at:

| Family, level 3 | Seed | Steps (fit + snap) | Entities | GT F1 | Loop ms (one run) | Look |
|---|---|---|---|---|---|---|
| l_bracket_filleted | 0 | 17 (12 + 5) | lines, arcs, circles | 0.917 | 93 | good shape; one entity off against ground truth |
| l_bracket_filleted | 1 | 16 (12 + 4) | lines, arcs, circles | 0.917 | 113 | same, clean strokes |
| rounded_rect_plate_holes | 0 | 22 (13 + 9) | lines, arcs, circles | 0.923 | 133 | good; one entity off |
| **rounded_rect_plate_holes** | **1** | **24 (13 + 11)** | **lines, arcs, circles** | **1.000** | 119 (111.8 in the chosen run) | **chosen** |
| stadium_slot | 0 | 12 (6 + 6) | 2 lines, 2 arcs, 2 circles | 1.000 | 55 | readable but only six entities |
| plate_rect_window | 0 | 16 (12 + 4) | lines, arcs | 1.000 | 105 | no circles |
| plate_rect_window | 2 | 13 (10 + 3) | lines, circles | 1.000 | 79 | window strokes have gaps; looks less clean |

Why this one: every primitive kind, a part every CAD user recognises, a perfect match against the generator's ground
truth at the hardest level, a long constraint pass with five of the glyph kinds, and one reverted step, which shows the
loop undoing a step instead of hiding it.

## Stills reviewed

Under `cadflash_out/demoC/stills/` (gitignored), from run 1, each at 1280 x 720 and scaled to 960 x 540: `intro`,
`scan`, `fit_ghost`, `fit_a`, `fit_b`, `fit_c`, `constraints`, `export`, `end`, rendered with `?hud=1`.

Changes made after looking:

1. The residual heat at coverage 0 used the yellow end of the ramp and read as amber next to the chosen entity. The
   ramp position is now `0.36 + 0.36 * (1 - coverage)` (violet to pink), so heat and the chosen amber never meet.
2. Ghost candidates were invisible: they are fits of other strokes, so a thin 35% white line vanished on the pencil.
   They are now dashed, 2.2 px, with a soft halo, flashing at full white and resting at 50%; the raster dims to about
   half once the scan is done.
3. Cyan centre lines stayed bright into the first beats, and with the heat this gave a cyan and red fringe; they now
   drop to 20% within 0.3 s after the scan.
4. The view margin went from 16% to 13% of the part so the drawing is larger while the height label still fits.
5. The end card overlapped the radius label; `dim` is now 0.6 at the end card.
6. The clock printed `0.0 ms` in the intro; zero is printed as `0`.

Checked in the stills: fitted lines, arcs and circles lie on the pencil strokes; amber, white and cyan are distinct
on the dark sheet; the three labels (`110.4 mm`, `92.4 mm`, `R 15.8 mm`) are readable at 960 px and do not overlap
each other or the geometry; nothing is clipped.

## Tests and checks

- `.venv/Scripts/python -m pytest -q tests/ui/test_showcase_sketch.py`: 18 passed, browser tests run in Chrome.
  They cover registration, segments and duration against the rule, a non-blank canvas in every segment, identical
  pixels for the same `t` and a, b, a, program lines growing to the step count, struck lines equal to reverted steps,
  slow-down equal to shown / real within 2%, coverage reaching the trace's final value, the end card, badges and their
  fallback, a trace without snaps (no constraints segment) and with no `run.end`, empty and start-only reels, resize
  and dispose, and package A's `build_reel` of the same run.
- `grep -nE "https?://|setTimeout|setInterval|Math.random|Date.now|performance.now"` on the module prints nothing.
- `bundle_modules(STATIC, 'showcase_sketch.js')` returns 56,046 characters.
- `tests/ui/test_packaging.py` and `tests/ui/test_server.py`: 57 passed with the module in the static folder.

## Known weaknesses

- `cadflash demo b` cannot pick a family or level, so the reproducible command is the Track B module's. A `--family`
  and `--level` on the top-level command (package A's `cli.py`) would let the README say `cadflash demo b ...`.
- Eleven snaps share 0.8 s (73 ms each). Their glyphs pop in and stay rather than blink, and the program column lists
  each, but a single snap cannot be read in the clip.
- Ghosts lie on their own strokes, because the candidates of a step are the best fits of the remaining segments, so
  they show as dashed highlights over the pencil rather than as alternatives beside it. At 960 px they are visible but
  quiet.
- The residual heat comes from the 256 px error map and is a soft halo around the ink, not a crisp stroke.
- The intro does not show a tilt and straightening when the run rectified a photo; the synthetic runs never rectify.
- Width and height are taken from the sampled final program (arcs at 1.5 degree steps), so they can be short of the
  exact extent by up to r(1 - cos 0.75 deg), which is under 0.01 mm for this part.
- The harness overlay is a stand-in for the shell; badge and dimension placement must still be checked in package B's
  page (the width label sits in the bottom 8% of the sheet).
