# Demo package B: showcase shell, heads-up display, mesh stage and effects

Date: 2026-12-11. Scope: plan-demo.md sections 3, 4, 6 and decisions 0046, 0048, 0049.
Every figure below was measured on this laptop (RTX 4050 Laptop GPU, Windows 11) while other
packages were building and testing at the same time, so timings are from a loaded machine.

## What was built

| File | What it is |
|---|---|
| `src/cadflash/ui/static/showcase.html` | the page: exactly the stylesheet tag, the sketch-stage tag (a 404 is harmless) and the shell tag |
| `src/cadflash/ui/static/showcase.css` | the 1280 x 720 design; every size is `N * --u` (`--u` = scale x 1 px), so text scales with the stage; a 640 px wide design under 900 px of window width, with the program column below the views; no transition, no keyframes |
| `src/cadflash/ui/static/showcase.js` | the shell: loads embedded reels (`gzip-b64` or `json`, in order), else `GET /api/reel`, else a drop target; reads `#showcase-about`; letterboxed layout; the clock (`requestAnimationFrame` only advances `t`); draws every text from `stage.hud(t)` each frame; places chips and pushes them apart; transport, scrubbable timeline with segment and step ticks, orbit by drag, part picker, About drawer; `window.__showcase` and the URL parameters of plan 6.4; live mode with `POST /api/execute` |
| `src/cadflash/ui/static/showcase_stage3d.js` | the mesh stage: timeline rule (6.3), `render(t)`, `hud(t)` (6.2), `resize`, `orbit`, `setParam`, `dispose`; registers `globalThis.__showcaseStages.mesh` and exports `createMeshStage` (the shell imports it so that the share bundler includes the stage) |
| `src/cadflash/ui/static/showcase_fx.js` | WebGL2 shaders and buffers: key + rim light, feature edge lines, ground grid with radial fade, soft contact shadow, residual heat ramp per vertex blended between two arrays, sweep band, clip plane with coloured caps, ordered-dither cross-fade |
| `tests/ui/showcase_fixture.py` | a SYNTHETIC reel (source.generated = true, credit `synthetic test fixture`): a plate, a boss, a hole, a fillet and a cut in empty space that the clean-up removes; solids, ghosts and 16 edit stops built by the exact kernel (`cadflash.ui.editing.mesh_preview`), stop times measured while building; loop figures invented, never for media. `write_test_page` inlines the static files and the reels without package A |
| `tests/ui/test_showcase_page.py` | 24 tests, listed below |

`window.__showcase` has every key of plan 6.4 plus `frames` (frames drawn while playing) and
`hudAt(t)` (the stage's pure `hud(t)` without drawing, for tests).

Additions to the `hud(t)` contract, used by the shell when present: `file` (file chip text),
`strip` (alpha of the metric strip), `blackout` (fade of the whole frame at the start and the
end, so the loop restarts from black), `clockAlpha`, `step.locked`, `edit.valueText`,
`edit.minText`, `edit.maxText`, `edit.alpha`, `edit.pointer.label`, `code.title`. `edit.pointer`
is in slider coordinates: `x` is the knob position 0..1, `y` the lift above the knob (0 on it,
1 = 40 design px above), `down` whether it holds the knob.

## How the effects bind to data (decision 0048)

| Effect | Implementation |
|---|---|
| scan sweeps | X, Y, Z sweeps over the target bounds in `scan`; one short sweep along `chosen.axis` per step; translucent cyan plane plus a band on the surface where the plane cuts it (faces lying in the plane are not flooded) |
| region boxes | `steps[].regions`, popping as the plane passes their lower bound, fading by the end of the candidate beat; clamped to the target bounds grown by 4% of the diagonal |
| heat | per-vertex bytes, before and after arrays on two attributes; in the apply beat the part of the target the moving plane has passed switches to the after array, the rest follows in the last 14% of the step; Z sweep of `scan` reveals `heat0` from the bottom up |
| ghosts | `candidates[]` lowest score first, the best last, score chips; others fade in 40% of the lock beat; the chosen one turns amber with a glow and a 2 px outline |
| add / cut | add: the new solid below a plane moving from `span[0]` to `span[1]`, the old one above, green caps and a green band at the growing face; cut: the cutter ghost slides in along the axis, the new solid behind its leading face, the old one in front, orange caps |
| no ghost (fillet) | edges of the old solid that the new one lacks glow amber in the candidate and lock beats; dither cross-fade in the apply beat with the new edges glowing |
| clean-up | dither cross-fade to `final.mesh`, a white highlight runs along the edges; struck lines, then `final.lines`, `IoU (loop)` becomes `exact IoU`, status chip |
| edit | slider path value0 -> last stop -> 60% of the range; recorded: nearest stop mesh and its recorded time; live: `opts.live.execute`, cached per 1/200 of the range, measured round trip |
| export / end | badges from `final.outputs` 120 ms apart, code card from `final.script_head`, heat fades; end card with `cadflash convert part.stl`, `no LLM, no cloud, laptop CPU` and the reel's own operations, exact IoU and total time |

The honesty line during the build is computed as `build seconds * 1000 / loop_ms` and printed
with one decimal under 10 (`shown 6.0 x slower` for the fixture, `shown 1.6 x slower` for the
real run below); other segments print their measured totals.

## Tests and checks (commands run)

- `.venv/Scripts/python -m pytest -q tests/ui/test_showcase_page.py`: 24 passed in 29.2 s, none
  skipped (installed Chrome, SwiftShader). Slowest test 3.3 s (determinism, 16 screenshots).
- `.venv/Scripts/python -m pytest -q tests/ui`: 241 passed, 6 deselected (slow), including
  `test_packaging.py::test_static_files_load_nothing_from_outside` and
  `test_server.py::test_static_modules_only_import_local_files`.
- `.venv/Scripts/python -m pytest -q` (whole repository, other packages' files included as they
  were at that moment): 1237 passed, 185 deselected, in 258.5 s. After the last camera change
  only `test_showcase_page.py`, `test_packaging.py` and `test_server.py` were run again: 81 passed.
- `bundle_modules(STATIC, 'showcase.js')` returns a script of 121,784 characters.
- `grep -rnE "https?://" src/cadflash/ui/static/showcase*` prints nothing; the forbidden-word
  grep over the CSS, stage and effects files prints nothing.

What the browser tests check: ready from `file://` with no console error and every hook key;
segments and duration against an independent Python computation of rule 6.3, including the 9 s
cap and the 0.3 s floor (16 and 40 steps); `seek(t)` twice gives identical pixels for one `t` in
each of the seven segments, and `seek(a), seek(b), seek(a)` returns to the identical image; during
the build the honesty line parses, its factor equals the rule within rounding and the slow-down
field equals it exactly, the real-time clock and the program line count only grow, the count
equals the steps at the end of the build and `final.ops` after the clean-up, the removed step is
struck, the metric switches from `IoU (loop)` to `exact IoU` with the exact figure; no visible
text under 15 px at 1280 x 720 with `capture=1`, all text inside the stage, no two visible
`data-hud` boxes overlapping at one instant of each segment; both views not blank (luminance
standard deviation over 4); heat share in the left view drops by more than 3x from step 1 to the
end of the build; the recorded edit changes the rebuild view; missing sweeps, a step with no
candidates and null ghosts load and seek without errors; reel version 2 gives an error; the drop
target accepts a file; two reels with the picker, `?reel=NAME&t=`, `load(i)` and the About drawer;
space, timeline click and canvas drag; the narrow layout puts the program below; `setParam`
outside the script and its reset by `seek`; live edit through the local server (route injected in
the test) answers `source: "live"` with a measured round trip; live edit through package A's own
`/api/reel` on the Track A demo run; the page written by package A's `write_showcase_html`.

## Frames per second (interactive play)

One 6 s window of play after 1 s of warm-up, headless Chrome (installed, Playwright), the real
reel below at 1280 x 720, device scale factor 1, measured with `__showcase.frames`:

| WebGL renderer | frames per second |
|---|---|
| ANGLE D3D11 on the RTX 4050 Laptop GPU | 124.6 and 125.8 (two runs) |
| SwiftShader (software, what the tests use) | 12.8 and 13.7 (two runs) |

Headless Chrome is not tied to a display refresh, so the GPU figure is not a frame rate a screen
would show; a headed check by hand is still the lead's (plan section 10).

## The real part

`cadflash convert tests/data/real/thingi_65004.stl -o cadflash_out/demoB/run --no-step` (this run:
14 loop steps, 12 operations after the clean-up, exact IoU 0.9794, loop 5,118.9 ms, total
6,566.7 ms), then package A's `cadflash reel` (2,317,143 bytes plain, 832,852 embedded, 2
sweeps: `hole_1_d`, `body_thickness`). The page with this reel became ready from `file://` in
1.5 to 2.0 s (first page load of each of six browser runs, SwiftShader); one seek plus
screenshot took 0.12 to 0.41 s.

## Instants reviewed

Seventeen instants, each at 1280 x 720 and 960 x 540, for the fixture and for the real reel, in
`cadflash_out/demoB/` (`fixture_*` and `real_*`): intro, scan X, scan Y, scan Z, candidates of
step 1, lock of step 1, mid-apply of the first add, mid-apply of the first cut, end of step 3, a
step without a ghost, end of the build, clean-up twice, edit of both sweeps, export, end card. All
were opened and judged against plan section 7:

| Check | Result |
|---|---|
| every text readable at 960 px | passed: smallest text 11.25 px at 960 (15 px design) |
| no text over another text | passed by eye and by the overlap test |
| no chip outside the frame | passed: chips are clamped to their view and pushed past other text |
| part fills at least half of its view's height | passed: share of the view height between the first and last row with more than 8 pixels of luminance over 45 (rows of the heads-up display excluded), at the twelve build-to-export instants: real part 0.52 to 0.69, fixture 0.54 to 0.67 |
| add and cut distinguishable | passed: green band and caps and a growing face against an orange cutter sliding in with orange caps; `+` and `-` in the program |
| heat visibly shrinks between steps 1, 3 and the end | passed for both reels (real: hot floor and walls, then lugs and rim, then a few purple edges) |
| credit on screen whenever the part is | passed (top left under the brand; the real reel was built without `--credit`, so it shows the file name) |
| speed statement on screen for the whole build | passed |

Changes made after looking:

1. The part was small (about 40% of the view width). The camera now looks down at 42 degrees and
   its distance follows the azimuth: at each 0.05 s the distance at which the bounding-box corners
   fit is computed, a maximum over the second before and after is taken and smoothed over one
   second, so the zoom is slow and the part never leaves the view; the bottom 16% and top 7% of a
   view are kept for the heads-up display. A first attempt with a 12% larger fill cut the part at
   the view edges and was reverted.
2. A plane lying in the scan or apply plane lit up whole (the plate top turned salmon in the
   middle of the hole cut): the band is now weighted by how far the surface normal is from the
   plane normal, so it marks the intersection only.
3. The metric strip moved sideways as numbers changed width: fixed widths for the label, the
   value, `ops` and `real`.
4. Program labels were cut off: the `[a..b]` range is dropped from lines longer than 23
   characters and the column's padding is smaller.
5. The end card dimmed only the views: it now dims the whole stage under the card.
6. The lock chip and the step card showed different confidences mid-fill: both show the same
   rolling value.
7. Tiny candidate scores read `score 0.00`: scores under 1 now have three decimals.
8. The slider range of the real reel printed `0.35000000000000003`: range labels are formatted.
9. Region boxes of the real reel reached far outside the part: clamped (see below).
10. The parameter card's label ran into the `recorded` tag: the label now shrinks with an ellipsis.

## Known weaknesses and findings for other packages

1. **The rebuild of thingi_65004 looks like a closed box.** `final.mesh` (that is, the run's
   `model.stl`) has 9,736 mm² of faces at z = 24.7239, against 54 mm² of the target above
   z = 24.6: the cavity cut ends exactly at the top face and leaves a zero-thickness sheet over the
   opening. Volume and exact IoU are unaffected, so it is invisible in the numbers but obvious in
   every still of the rebuild view after step 2 (and in the written STL). The stage draws the
   solid as it is; whether the program or the kernel should extend such cuts past the stock is for
   the lead. Until then the hero's rebuild view will show a lid.
2. Region boxes of the real reel are not inside the part (step 0, first box: z from -37.3 to 28.4
   for a part from 0 to 24.7), which suggests a frame conversion issue in the reel builder
   (package A); the stage clamps them to the bounds grown by 4% of the diagonal.
3. On the real reel the last step ends at 3,004.7 ms of a 5,118.9 ms loop, so the build clock
   stops at about 3,005 ms; the remaining loop time is in no step (the final stop decision is
   154.9 ms of it). The stage follows rule 6.3 (`t0_ms` to `t1_ms` within a step); the lead may
   want the last beat to run to `loop_ms`.
4. The real reel's chosen confidences are 0.04 to 0.20, so the confidence bars stay short.
5. Edit stops are discrete in recorded mode: with 16 stops the solid changes in visible jumps
   while the slider moves smoothly (the value shown is the stop's value).
6. The views are taller than wide by layout, so a flat, wide part is limited by the width; in the
   first two steps of the real reel candidate ghosts larger than the part and the cutter sliding
   in reach the right view's edge.
7. The edge glow of a fillet step compares feature edges of the two solids; on parts where the
   rounding changes many small edges the glow can include unrelated tessellation edges.
8. Headed play on a real display and the 1.5 device-scale recording of package D were not
   checked here.
