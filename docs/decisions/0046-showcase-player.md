# 0046. A second page, the showcase player, next to the analysis viewer

Status: accepted (extends decision 0010)
Date: 2026-12-11

## Context
The analysis viewer (`index.html`, `app.js`) answers "what did the run do and why": every
candidate, every residual region, an editable parameter table. A demo answers "what is this
tool" in ten seconds. The two pull the page in opposite directions, and the viewer's behaviour
is pinned by browser tests.

## Options
1. A "cinema mode" inside `app.js`. One code base, but every effect risks the tested viewer and
   two packages would have to edit the same 1,300-line file.
2. A separate page in the same static folder that shares the small modules (`gl.js`,
   `geometry.js`, `trace.js`, `theme.js`) read-only and has its own renderer, effects and
   heads-up display.
3. Render the clip offline in Python. No live page, no gallery, and nothing a visitor can scrub.

## Decision
Option 2.
1. Files (flat, text only, no external URL, same rules as decision 0010):
   `src/cadflash/ui/static/showcase.html`, `showcase.css`, `showcase.js` (shell: layout, heads-up
   display, timeline, part picker, hook), `showcase_stage3d.js`, `showcase_fx.js` (mesh stage),
   `showcase_sketch.js` (sketch stage). No build step, no third-party JavaScript.
2. **One rule makes it recordable: every pixel is a function of the reel and the time `t`.**
   No CSS transition or animation driven by the wall clock, no `setTimeout` choreography, no
   random numbers without a fixed seed. Playing is `t` advancing with `requestAnimationFrame`;
   recording is `seek(t)` for `t = k / fps` and a screenshot. The same code path serves both.
3. Stages are plug-ins. A stage registers itself in `globalThis.__showcaseStages[kind]` and
   implements one interface (plan section 6): `duration`, `segments`, `render(t)`, `hud(t)`,
   `resize()`, `setParam()`, `dispose()`. The shell draws all text; a stage draws only its canvas.
4. Data comes from a reel (decision 0047), embedded in the page or fetched from the local
   server at `/api/reel`. With the server the edit segment is live (`POST /api/execute`, the
   route the viewer uses); from `file://` it uses the stops recorded in the reel and says
   "recorded".
5. Commands: `cadflash showcase RUN_DIR -o showcase.html` writes one self-contained file;
   `cadflash ui RUN_DIR/trace.jsonl` also serves the page at `/showcase`.
6. The analysis viewer is not changed in this milestone.

## Consequences
- Two pages to keep working. The showcase has its own browser tests; the shared modules are not
  edited, so the viewer's tests cannot be broken by it.
- `window.__showcase` is a test and recording hook like `window.__cadflash`; it is documented in
  the plan and is not a public API.
- The showcase needs WebGL2 (as the viewer does) and `DecompressionStream` for embedded reels.
