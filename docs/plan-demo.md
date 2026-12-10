# Demo milestone plan: the loop, visibly at work

Date: 2026-12-11. Status: built and reviewed, closed by decision 0054 (what was met, what fell short and
what was amended is there; sections 5.2 and 7 are amended by it). Accepted by the lead (decisions 0044 to 0053). Base: the M3 tree
(`docs/results/m3-report.md`). This milestone runs before M4 (`docs/plan-next.md`), changes no
search, kernel or benchmark code, and downloads nothing.

## 1. Goal

After this milestone the first thing a visitor sees is a 16-second clip of a real STL being
rebuilt feature by feature: the part is scanned, candidate solids flash in, one locks in with
its confidence and its milliseconds, the residual on the target cools, the feature list grows,
a parameter is dragged and the exact solid follows, and the STEP, STL, OpenSCAD and CadQuery
files appear. Every frame is computed from one real run. The real time is on screen.

Deliverables:

| # | Deliverable | Path |
|---|---|---|
| 1 | Hero clip, Track A: GIF, MP4, WebM, poster | `docs/media/hero.gif`, `hero.mp4`, `hero.webm`, `hero.png` |
| 2 | Track B clip: GIF, MP4 | `docs/media/sketch.gif`, `sketch.mp4` |
| 3 | Provenance and every number on screen | `docs/media/hero.json` |
| 4 | One-file replay gallery | `docs/gallery/index.html` (+ `gallery.json`, `README.md`) |
| 5 | The showcase page and its commands | `cadflash reel`, `cadflash showcase`, `/showcase` on the local server |
| 6 | README with a new top section | `README.md` |
| 7 | One-command recording and a frame check | `tools/record_demo.py`, `tools/check_frames.py`, `tools/build_gallery.py` |

Budgets and formats: decision 0050. Honesty rules: decision 0049.

## 2. The part

`thingi_65004`, "Arduino Cases" by variador, CC0, 1,466 triangles, already in
`tests/data/real/` (decision 0045). A planning run on 2026-12-11 (one run, busy laptop, not a
benchmark): 14 loop steps, 12 operations after the clean-up, exact IoU 0.9794, 40 named
parameters, loop 4.0 s, total 5.6 s without STEP. The recorded run will have its own figures;
these are here only to size the storyboard.

Its 14 steps, as that run printed them (the recording may differ by a step, results vary
between runs until M4):

    add rect 81.9x60.0 on XY [0.0..24.7]      body block
    cut polygon 10pts on XZ [-28.4..28.4]     the cavity
    cut polygon 8pts on XZ [-30.0..30.0]      the rim step
    add polygon 16pts on XZ (two of them)     the screw lugs
    cut rect 10.0x16.0 on YZ                  the cable notch
    hole r=1.8 on XZ thru                     the lug hole
    cut rect 4.2x2.4 at 45 deg (three)        corner reliefs
    hole r=2.1 on XY thru
    add rect, add polygon                     small ribs
    fillet step 0 r=5.0                       the rounded corners

Steps 1 and 2 remove most of the residual at once (IoU 0.11 to 0.75 to 0.84), which is the
strongest picture of the clip; they get the long beats.

## 3. Storyboard, hero (Track A)

Design size 1280 x 720. Times are for the 14-step run above; the stage computes them from the
reel (rule in section 6.3). Left view: target with residual heat. Right view: rebuild. Both
share one camera that orbits slowly the whole time (about 50 degrees from start to end of the
build). Text is drawn by the shell from `hud(t)`.

| Time | Segment | Stage (canvas) | Heads-up display |
|---|---|---|---|
| 0.0 to 0.4 | intro | Black. The target fades in on the left, grey, edges lit; the ground grid draws outward from under it. | Brand at top left. Chip: `thingi_65004.stl  1,466 triangles`. Credit line under it: `"Arduino Cases" by variador, CC0`. |
| 0.4 to 1.2 | intro | The target finishes a 20-degree turn. The right view shows only the grid and a faint bounding box of the target. | Headline, large, centre bottom: `STL in. Editable CAD out.` It fades at 1.1. |
| 1.2 to 1.6 | scan | A cyan plane sweeps the target along X; where it cuts the mesh a bright band follows the surface. | Phase pill `observe`. Metric strip appears: `IoU (loop) 0.000`, `ops 0`, `real 0 ms`. |
| 1.6 to 2.0 | scan | Second sweep along Y. Region boxes (cyan wire boxes, largest 16) pop in one after another as the plane passes them. | Small counter: `regions 12`, `features 14` (the numbers of step 0). |
| 2.0 to 2.5 | scan | Third sweep along Z. The whole target turns to the hot end of the ramp from the bottom up, following the plane: everything is residual. | Legend at bottom left: `residual` with the ramp; `solids drawn with the exact kernel`. Bottom line: `real time 0 ms of 4,017 ms`. |
| 2.5 to 3.4 | build, step 1 | Short sweep along the chosen plane's normal (0.16 s). Up to six ghost solids flash into the right view one after another, 60 ms apart, white, translucent, wire edges (0.29 s). All but one vanish; the remaining one flashes amber and gets a solid outline (0.14 s). The block grows upward from its base plane, green edge at the growing face (0.31 s); on the left the heat inside the block's volume cools as the face passes. | Each ghost carries a chip with its score. On lock-in: chip `add rect 81.9 x 60.0`, confidence bar, `decide 516 ms`. Program column: line 1 types in with a green `+`. IoU rolls 0.000 to 0.106, `ops 1`, clock runs to the step's real end time. |
| 3.4 to 4.3 | build, step 2 | Same four beats. The chosen ghost is the cavity profile; it turns orange-red, sinks through the block, and the material inside it disappears behind the moving plane. Left: a large part of the heat cools. | Program line 2 with an orange `-`. IoU rolls 0.106 to 0.747 with a `+0.641` delta that fades. Curve under the IoU number jumps. |
| 4.3 to 5.2 | build, step 3 | Same; the rim step is cut. | IoU 0.837. |
| 5.2 to 10.7 | build, steps 4 to 14 | The same four beats at 0.5 s per step. The lugs grow, the notch and holes are cut, the reliefs, the ribs; the fillet step rounds the corners (the edge being rounded glows amber, then the corner morphs by cross-fade between the two exact solids). The camera has orbited about 50 degrees and now shows the lug side. Heat on the left is almost gone; what stays is on the thin features. | Lines 4 to 14 type in, the column scrolls so that the newest line is always visible. IoU ends at 0.986. Clock reaches `4,017 ms`. Bottom line throughout: `real time 2,876 ms of 4,017 ms, shown 2.0 x slower`. |
| 10.7 to 11.9 | clean-up | Right view: the solid is replaced by the written `model.stl` (cross-fade 0.3 s); a white outline runs once around its silhouette. | Phase pill `clean-up`. In the program column two lines are struck through and the list closes up: `14 to 12 operations`. The metric label changes to `exact IoU` and the number settles at `0.979`; status chip `converged`. `clean-up 579 ms`. |
| 11.9 to 13.7 | edit, first parameter | The camera eases to a three-quarter view of the feature being edited and stops orbiting. The solid changes with the slider, frame by frame. | The program column slides out and a parameter card slides in (position is a function of `t`): `hole_1_d  3.5 mm` with a slider. A drawn pointer (labelled `scripted` once) grabs the knob and drags it to 6.5 and back to 5.0. Readout next to the slider: `exact rebuild 41 ms`, `live`. |
| 13.7 to 14.9 | edit, second parameter | Same for a second parameter (wall or corner radius, chosen in section 3.2). | Second slider. Readout updates. |
| 14.9 to 15.7 | export | The solid turns once by 30 degrees; the heat view on the left fades to the plain target. | Four badges pop in a row, 120 ms apart: `model.step`, `model.stl`, `model.scad`, `model.py`, each with its size. A code card shows the first lines of `model.py` (the named parameters). |
| 15.7 to 16.5 | end card | Everything dims to 35%. | Centre: `cadflash convert part.stl`. Under it: `no LLM, no cloud, laptop CPU`. Under that the run's own line: `this part: 12 operations, exact IoU 0.979, 5.6 s end to end`. Fades to black over the last 0.2 s so that the loop restarts cleanly. |

### 3.1 The four beats of a step

For a step of length `d` (0.9 s for the first three steps, then 0.5 s; never under 0.3 s):

| Share of `d` | Beat | Phase pill | What moves |
|---|---|---|---|
| 0.00 to 0.18 | sweep | `observe` | scan plane along the normal of the plane the chosen action lies on; new region boxes |
| 0.18 to 0.50 | candidates | `decide` | ghosts appear in score order, lowest first, the best last; each with a score chip |
| 0.50 to 0.65 | lock | `decide` | other ghosts fade out in 40% of the beat; the chosen one flashes amber; confidence bar fills to its value |
| 0.65 to 1.00 | apply and verify | `execute`, then `verify` in the last fifth | add: clip plane moves from the profile plane to the far face. cut: the cutter moves in and the material disappears behind it. Heat blends from before to after. IoU rolls. |

A step whose action has no tool solid (fillet, chamfer) skips the ghosts: the edges it changes
glow amber during the candidate and lock beats and the two solids cross-fade in the apply beat.

### 3.2 Edit parameters

Package D chooses the two parameters by looking at frames, from the reel's valid sweeps
(a sweep is valid only when every stop is one watertight body, decision 0047). Candidates for
this part: `hole_1_d` 3.5 to 6.5 (the lug hole, clearly visible on the side the camera ends
on), `pocket_1_z1` 1 to 4 (floor thickness), `body_corner_r` 5 to 10 (a planning check found
that 14 does not give a watertight solid, so the range must be tested), `pocket_2_size_y`
(notch width). The first must be a hole diameter if one is valid, because "drag the hole
diameter" is the edit every CAD user understands.

### 3.3 Storyboard, Track B clip (6.5 s)

One view, full width, the sketch on a dark desk-like plane (plain dark background, no texture).

| Time | Segment | Stage | Heads-up display |
|---|---|---|---|
| 0.0 to 0.6 | intro | The scanned sketch fades in, slightly tilted, and straightens (the rectification, only when the run applied one). | Chip: file name, size in pixels, `mm per pixel`. Headline: `Sketch in. Clean DXF out.` |
| 0.6 to 1.6 | scan | A cyan line sweeps left to right; behind it the stroke centre lines light up cyan over the pencil strokes. | Phase pill `observe`; `loops 7`. Coverage `0.00`. |
| 1.6 to 4.8 | fit | One entity per beat (0.35 s, faster when there are more than nine): two or three ghost fits flash (white), the chosen line, arc or circle snaps on in amber and settles to white; its end points get small nodes. The error image of the trace fades step by step. | Program column: `circle r=61.75`, `line`, `arc`, one line per entity. Chip at the entity: confidence and fit error in px. Coverage rolls up. Clock: real ms. |
| 4.8 to 5.6 | constraints | The pairs the snap pass made equal, concentric or parallel flash together with a small glyph (=, a target mark, parallel bars). | `snap: equal radius`, `snap: concentric` lines. |
| 5.6 to 6.5 | export | The raster fades out; the clean drawing stays on a blueprint-style grid with a few dimension labels (radius of the largest circle, overall width), values from the program. | Badge `part.dxf` with size and entity count. Bottom line: `real time 86 ms, shown 60 x slower` (computed). End line: `cadflash sketch2dxf photo.png`. |

## 4. Layout and style

Colours, effects and type rules: decision 0048. Geometry of the 1280 x 720 design:

    +--------------------------------------------------------------------------------+
    | brand   file chip   credit            IoU 0.747 +0.641   ops 2   real 1,579 ms  |  56 px metric strip
    +-------------------------------+--------------------------------------+---------+
    |                               |                                      | program |
    |   TARGET, residual heat       |   REBUILD                            | column  |
    |   (x 16..500)                 |   (x 516..1000)                      | x 1016  |
    |                               |                                      | ..1264  |
    |                               |   [phase pill]  [step chip]          |         |
    +-------------------------------+--------------------------------------+---------+
    | legend            timeline with step ticks            real time ... shown N x  |  44 px bottom line
    +--------------------------------------------------------------------------------+

- The two views are one canvas with two viewports, so one WebGL context and one camera.
- Below 900 px of width the program column drops under the views (the gallery must work on a
  phone held sideways; the recording never uses this layout).
- Minimum text size in the 1280 design: 15 px. Metric numbers 28 px, monospace, tabular.
- Chips anchored to 3D points are placed by the shell from normalised stage coordinates and
  are moved apart when two would overlap (simple vertical push, deterministic order).
- With `?capture=1` the transport controls, the part picker and the cursor are hidden; the
  bottom line and the legend stay.
- Interactive use (not capture): space plays and pauses, the timeline scrubs, dragging on the
  canvas adds to the orbit, the picker switches reels, a drawer `About` shows the text of
  `showcase-about`.

## 5. Reel schema, version 1 (contract between packages A, B, C, D, E)

JSON object. Numbers are finite. Lengths in `units`. Meshes use the existing payload of
`cadflash.ui.meshcodec.mesh_payload` (`{"kind": "mesh", "n_vertices", "n_faces", "encoding":
"f32-u32-b64", "vertices", "faces"}`), decoded on the page by `decodeMesh`-style code as in
`static/trace.js`. Byte arrays are base64 of unsigned bytes.

### 5.1 Common fields

| Field | Type | Meaning |
|---|---|---|
| `reel` | 1 | schema version |
| `kind` | `"mesh"` or `"sketch"` | which stage plays it |
| `name` | string | short id, `[a-z0-9_]+`, unique in a gallery |
| `title` | string | shown in the picker, for example `Arduino case` |
| `source` | object | `file` (file name only), `triangles` (mesh) or `width`, `height` (sketch), `credit` (the full credit line shown on screen, or `generated by cadflash (family, seed N)`), `license`, `url` or null, `generated` bool, `split` (`"dev"` or null) |
| `made` | object | `cadflash` (version), `commit` (short hash or null), `date` (ISO day), `command` (as a user would type it, file names only), `policy`, `cpu`, `os` |
| `units` | `"mm"` | |

### 5.2 `kind: "mesh"`

| Field | Type | Meaning |
|---|---|---|
| `bounds` | `[[x0,y0,z0],[x1,y1,z1]]` | of the target, aligned frame |
| `target.mesh` | mesh | display mesh of the target: the trace's `target_mesh`, subdivided until no edge is longer than 1/100 of the bounding-box diagonal, at most 40,000 vertices (the builder coarsens the limit to stay under it) |
| `target.heat0` | bytes, one per target vertex | residual before step 0 (all missing: 255 on the surface) |
| `timing` | object | `pre_ms` (load, repair, align, voxelise, hints), `loop_ms`, `observe_ms`, `decide_ms`, `exec_ms`, `verify_ms`, `cleanup_ms`, `export_ms`, `total_ms`, `step_ms` or null (STEP export, outside the timed path) |
| `steps[]` | list | one per executed action, in order (a `stop` decision is not a step) |
| `steps[].i` | int | 0-based |
| `steps[].t0_ms`, `t1_ms` | number | amended by decision 0054: loop time, counted from `run.start`, at which the step was done (its `verify.metrics` event); a step starts where the one before it ended, step 0 at 0 |
| `steps[].ms` | object | `observe`, `decide`, `exec`, `verify` |
| `steps[].regions` | list of `[x0,y0,z0,x1,y1,z1]` | boxes of `observe.scan`, the 16 largest by volume |
| `steps[].counts` | object | `regions`, `features`, `candidates` (totals in the trace) |
| `steps[].candidates[]` | list, at most 6, score descending, the chosen one always present | `label`, `score`, `confidence`, `mode` (`"add"`, `"cut"`, `"other"`), `chosen` bool, `ghost` (mesh or null) |
| `steps[].chosen` | object | `label`, `op`, `mode`, `plane` (`"XY"`, `"XZ"`, `"YZ"` or null), `axis` (0, 1, 2: index of the plane's normal, or null), `span` (`[a, b]` along that axis: where the tool solid starts and ends inside the part's bounds, or null), `confidence`, `score`, `candidate` (index into `candidates`) |
| `steps[].iou`, `d_iou` | number | loop voxel IoU after the step and its change |
| `steps[].state` | mesh | exact solid of actions 0..i |
| `steps[].heat` | bytes | residual after the step: for each target vertex, `min(255, round(255 * f / 0.5))` where `f` is the share of error voxels (`missing` or `extra` of that step's `verify.metrics`) in the 7 x 7 x 7 voxel neighbourhood of the vertex |
| `stop` | object or null | `ms`, `confidence` of the final stop decision |
| `final.status` | string | from `summary.json` |
| `final.exact_iou`, `final.loop_iou` | number | |
| `final.ops_raw`, `final.ops` | int | operations before and after the clean-up |
| `final.removed` | list of int | indices into `steps` of actions that have no counterpart in the cleaned program (best effort by equal action; may be empty even when the count dropped) |
| `final.lines` | list of `{text, mode}` | the cleaned program, one label per operation |
| `final.program` | list of actions | `program.json` |
| `final.params` | object or null | the table of `params.json` |
| `final.mesh` | mesh | `model.stl` |
| `final.script_head` | list of strings | the first 24 lines of `model.py` that are not blank or comments |
| `final.outputs` | list of `{name, bytes}` | files of the run folder among `model.step`, `model.stl`, `model.scad`, `model.py`, `program.json`, `params.json`, in this order, only those that exist |
| `final.counts` | object | `params`, `shared` |
| `edit.sweeps[]` | list, 0 to 2 | `param`, `label`, `unit`, `value0`, `min`, `max`, `values` (16 ascending stops), `meshes` (one per stop), `ms` (exact-kernel time per stop when built), `volume_mm3` |

### 5.3 `kind: "sketch"`

| Field | Type | Meaning |
|---|---|---|
| `events` | list | the events of the Track B trace (schema v1, unchanged) with every path reduced to its file name |
| `outputs` | list of `{name, bytes}` | `part.dxf`, `program.json`, `overlay.png` when they exist |

### 5.4 Where reels live on a page

- Embedded: one or more `<script type="application/octet-stream" class="showcase-reel"
  data-encoding="gzip-b64" data-name="NAME">` elements, in gallery order (`data-encoding="json"`
  with `<` escaped as `<` is also accepted).
- Optional `<script type="application/json" id="showcase-about">`:
  `{"heading": str, "lines": [str], "links": [{"text": str, "href": str}]}`.
- Served: `GET /api/reel` answers one reel as JSON (the run folder of the trace the server
  was started with); status 404 with `{"error": ...}` when there is none.

## 6. Page contracts (between packages B, C, D)

### 6.1 Stage interface

A stage module registers a factory and exports nothing the shell imports:

    globalThis.__showcaseStages = globalThis.__showcaseStages || {};
    globalThis.__showcaseStages.mesh = createMeshStage;      // showcase_stage3d.js (package B)
    globalThis.__showcaseStages.sketch = createSketchStage;  // showcase_sketch.js (package C)

    factory(host, reel, opts) -> stage
      host   an empty positioned element; the stage appends exactly one canvas that fills it
      opts   { capture: bool,
               live: null | { execute(values) -> Promise<{mesh, ms, volume_mm3}> } }   // mesh only

    stage.duration        seconds
    stage.segments        [{id, label, t0, t1}]; ids for mesh: intro, scan, build, cleanup, edit,
                          export, end; for sketch: intro, scan, fit, constraints, export
    stage.render(t)       draws the frame for t; may return a Promise that resolves when the
                          frame is on the canvas (the live edit waits for the server)
    stage.hud(t)          the state for the shell, see 6.2; pure, cheap, no drawing
    stage.resize()        after the host changed size
    stage.orbit(dAz, dEl) optional: user offset in degrees added to the scripted camera
    stage.dispose()       frees GL resources and removes the canvas

Rules: `render(t)` and `hud(t)` depend only on the reel, `t` and (in the live edit) the
server's answers; no wall-clock time, no unseeded randomness, no CSS animation (decision 0046).

### 6.2 `hud(t)`

    { segment: id,
      phase: "observe" | "decide" | "execute" | "verify" | "clean-up" | "edit" | "export" | null,
      headline: null | {text, alpha},
      step: null | {index, count, label, mode, confidence, confidenceShown, score,
                    ms: {observe, decide, exec, verify}, candidatesShown, candidatesTotal},
      metric: {name, value, delta: null | {value, alpha}, history: [numbers]},
      ops: int,
      counters: [{label, value}],
      clock: {realMs, totalMs, slowdown: number | null, text},
      program: [{text, sign: "+" | "-" | "~" | "", state: "typing" | "done" | "struck",
                 progress}],           // progress 0..1 of the typing or the strike
      programShift: 0..1,              // 0 program column fully in, 1 fully out (edit segment)
      chips: [{x, y, text, kind: "candidate" | "chosen" | "region" | "entity", alpha}],
                                       // x, y in 0..1 of the host box
      edit: null | {param, label, unit, value, min, max, pos, ms, source: "live" | "recorded",
                    pointer: null | {x, y, down}},
      badges: [{text, sub, alpha, scale}],
      code: null | {lines: [str], alpha},
      status: null | string,
      endcard: null | {command, lines: [str], alpha},
      dim: 0..1,                        // how far the shell dims the canvas (end card)
      credit: string, note: string }

`clock.text` is the full honesty line, built by the stage from the reel: during the build
`real time 1,579 ms of 4,017 ms, shown 2.0 x slower`; in the edit `live edit, exact rebuild
41 ms` or `recorded edit, rebuilt in 41 ms when recorded`; a stage that cannot compute a factor
gives `slowdown: null` and omits the clause.

### 6.3 Timeline rule (mesh stage)

`intro` 1.2 s, `scan` 1.3 s, `build` = sum of step lengths (0.9 s for steps 0 to 2, 0.5 s for
the rest; when the sum would exceed 9.0 s the later steps shrink equally, not under 0.3 s),
`cleanup` 1.2 s, `edit` 1.8 s for the first sweep plus 1.2 s for a second (the segment is
absent when the reel has no sweep), `export` 0.8 s, `end` 0.8 s. The build's slow-down factor is
`build seconds * 1000 / loop_ms` and is reported as slower when above 1 and faster when below.
Within a step the clock runs linearly from `t0_ms` to `t1_ms`.

### 6.4 Shell hook and URL

    window.__showcase = {
      ready: bool, error: null | string, capture: bool, live: bool,
      reels: [{name, title, kind}], index,
      load(i) -> Promise,                 // switch reel
      duration, segments, time, playing,
      seek(t) -> Promise,                 // resolves after the frame for t is fully drawn (canvas and DOM)
      play(), pause(),
      hud() -> the last hud state,        // for tests and for hero.json
      setParam(name, value) -> Promise<{ms, source}>,   // interactive edit outside the script
    }

URL: `?reel=NAME_OR_INDEX`, `&t=SECONDS`, `&autoplay=1`, `&capture=1`, `&loop=0`.
Without embedded reels and without `/api/reel` the page shows a drop target for a
`.reel.json` file.

### 6.5 Python and command line (package A)

    cadflash.ui.reel:      REEL_VERSION = 1
                           build_reel(run_dir, *, name=None, title=None, credit=None, license=None,
                                      url=None, generated=None, split=None, sweeps="auto",
                                      sweep_stops=16, max_candidates=6, max_regions=16,
                                      max_target_vertices=40000) -> dict
                           validate_reel(reel) -> None          # ValueError with the field path
                           write_reel(reel, path) -> int        # bytes written (plain JSON)
                           read_reel(path) -> dict
                           embedded_size(reel) -> int           # bytes as gzip + base64
    cadflash.ui.showcase:  build_showcase_html(reels, *, title="cadflash", about=None) -> str
                           write_showcase_html(reels, out, *, title="cadflash", about=None) -> int

    cadflash reel RUN_DIR -o part.reel.json [--name N] [--title T] [--credit C] [--license L]
                  [--url U] [--sweep NAME[=LO:HI]]... [--no-sweep] [--allow-large]
    cadflash showcase INPUT... -o showcase.html [--title T]      # INPUT: run folder or .reel.json

`sweeps="auto"` picks the first valid hole diameter and the first valid thickness or depth.
`build_showcase_html` inlines `showcase.css`, bundles `showcase_sketch.js` (when the file
exists) and `showcase.js` with `cadflash.ui.share.bundle_modules`, each bundle in its own
`<script type="module">`, sketch stage first, and embeds the reels as in 5.4.
The server gains `GET /showcase` (the page) and `GET /api/reel`.

## 7. Recording and checks

    python tools/record_demo.py hero   [--input tests/data/real/thingi_65004.stl] [--keep-frames]
    python tools/record_demo.py sketch [--seed N --family F]
    python tools/record_demo.py all
    python tools/check_frames.py cadflash_out/demo/hero/frames --plan cadflash_out/demo/hero/plan.json
    python tools/build_gallery.py

`record_demo.py hero`: runs `cadflash convert` on the input into `cadflash_out/demo/hero/run`
(with STEP), builds the reel, starts the local server on a free port, opens
`/showcase?capture=1` in headless Chrome at 1280 x 720 with device scale factor 1.5, seeks
frame by frame at 25 frames per second, writes PNG frames, encodes (decision 0050), runs the
frame check, writes `docs/media/hero.*` and `hero.json`, and prints the six stills it wants a
person to look at.

The frame check (numbers are starting values; package D tunes them and records the final
ones in its report):

| Check | Rule |
|---|---|
| not blank | no frame with a luminance standard deviation under 4 (of 255) |
| motion | in `scan`, `build`, `edit`: no two consecutive frames identical; mean absolute difference between consecutive frames at least 0.15 |
| no flash | no frame whose mean luminance differs from both neighbours by more than 25 |
| loop | last frame and first frame both darker than a mean of 30 (fade out, fade in) |
| text | the regions of the metric strip and the bottom line are not empty in any frame after `intro` |
| budget | file sizes, dimensions, duration and frame rate as in decision 0050 |

The visual review cannot be automated: the six stills (one per segment, full size, plus the
960 px GIF frames of the same instants) and the contact sheet are opened and judged against
this list: every text readable at 960 px; no text over another text; no chip outside the
frame; the part fills at least half of its view's height; add and cut are distinguishable;
the heat visibly shrinks between the stills of steps 1, 3 and the end; the credit is on screen
whenever the part is; the speed statement is on screen for the whole build.

## 8. Work packages

Two waves. Wave 1 packages are built at the same time against sections 5 and 6; wave 2 starts
when wave 1 is verified. No file belongs to two packages.

| Package | Wave | Owns | Delivers |
|---|---|---|---|
| A reel | 1 | `src/cadflash/ui/reel.py`, `src/cadflash/ui/showcase.py`, `src/cadflash/ui/server.py`, `src/cadflash/cli.py`, `tests/ui/test_reel.py`, `tests/ui/test_showcase_build.py`, `docs/results/demo-A-reel.md` | builder, validator, HTML writer, commands, server routes |
| B player | 1 | `src/cadflash/ui/static/showcase.html`, `showcase.css`, `showcase.js`, `showcase_stage3d.js`, `showcase_fx.js`, `tests/ui/showcase_fixture.py`, `tests/ui/test_showcase_page.py`, `docs/results/demo-B-player.md` | shell, heads-up display, mesh stage and effects |
| C sketch | 1 | `src/cadflash/ui/static/showcase_sketch.js`, `tests/ui/sketch_harness.html`, `tests/ui/test_showcase_sketch.py`, `docs/results/demo-C-sketch.md` | sketch stage, choice of the sketch |
| D media | 2 | `tools/record_demo.py`, `tools/check_frames.py`, `docs/media/`, `README.md`, `tests/ui/test_demo_media.py`, `docs/results/demo-D-media.md` | the clips, `hero.json`, the README |
| E gallery | 2 | `tools/build_gallery.py`, `docs/gallery/`, `NOTICE`, `bench/make_notice.py`, `tests/ui/test_gallery.py`, `docs/results/demo-E-gallery.md` | the gallery and the credits |

Files nobody edits in this milestone: everything under `src/cadflash/core`, `track_a`,
`track_b`, `model`; the analysis viewer (`index.html`, `app.js`, `style.css` and the other
existing files of `static/`); `src/cadflash/ui/share.py`, `editing.py`, `meshcodec.py`;
`pyproject.toml` (the existing `artifacts = ["src/cadflash/ui/static/*"]` already packages the
new files); existing tests; `tools/record_hero.py`; `examples/`. If a wave 2 package finds a
defect in a wave 1 file it reports it and works around it in its own files; the lead fixes
wave 1 files after the wave.

## 9. Verification

By the verifier and then the lead, on the merged tree:

1. `python -m pytest -q` passes, with the new test files; the count of previously passing
   tests does not drop.
2. `cadflash convert tests/data/real/thingi_65004.stl -o cadflash_out/v/run --no-step`, then
   `cadflash reel cadflash_out/v/run -o cadflash_out/v/a.reel.json` and
   `cadflash showcase cadflash_out/v/a.reel.json -o cadflash_out/v/showcase.html`; the HTML is
   under 1.5 MB, contains no `http://` or `https://` except the SVG namespace, and opens from
   `file://` in headless Chrome with `__showcase.ready` true and no console error.
3. `python tools/record_demo.py all` runs to the end; the frame check passes; the files of
   decision 0050 exist within budget.
4. Stills are opened and judged by the list in section 7. A failed judgement is a failed
   milestone item, not a note.
5. `docs/gallery/index.html` opens from `file://`; every reel loads and plays to its end; the
   credits on screen match NOTICE.
6. Every number in the README's top section is found in `docs/media/hero.json` or
   `docs/results/m3-numbers.md`.
7. `git status` shows no change outside the owned paths of section 8, and nothing committed
   contains an absolute local path.

## 10. Risks

| Risk | Answer |
|---|---|
| The GIF is over 8 MB: two 3D views with a moving camera change most pixels every frame | flat dark background, no gradients behind the part, the order of reductions in decision 0050 item 4; the MP4 is the full-quality version |
| Software WebGL in headless Chrome is slow | recording seeks frame by frame; speed does not matter. The page must also play smoothly on a real GPU, which the lead checks by hand in a headed browser |
| The recorded run differs from the planning run (results vary until M4) | the storyboard is computed from the reel; attempts are recorded; fallback part in decision 0045 |
| A sweep gives a broken solid | the builder drops sweeps with a stop that is not one watertight body; D checks the stills |
| Exact solids of intermediate steps disagree visibly with what the loop saw | the legend says how solids are drawn; the IoU shown is the loop's; the exact figure is shown at the end |
| B and C are written against a contract while A is not finished | B has a synthetic fixture reel for tests; C has a harness page; wave 2 integrates, and section 8 says who fixes what |
| The showcase page breaks viewer tests that scan `static/` | flat text files only, no external URL, imports only `./name.js` of existing files (the tests' rules, repeated in the briefs) |
| The demo promises more than the benchmark | decision 0049 items 6 and 9; the README's status section stays |

## 11. Items that need the owner

Decision 0053: push, GitHub Pages from `/docs`, the MP4 uploaded through the web editor, the
social preview image, repository topics, any post, sketch photos. Nothing in this milestone
needs a download, the remote GPU or money.
