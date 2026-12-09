# 0010. Viewer: no three.js, own WebGL2 renderer, single-file replays, run-then-replay

Status: accepted
Date: 2026-12-09

## Context
The viewer imports three.js from a CDN, so it does not work offline, was never opened in a
browser, and vendoring three.js is a download. The SPEC also planned a live WebSocket stream.
A whole run takes 0.1 to 0.3 s, so "live" shows nothing a replay does not; playback is slowed
about 30 times anyway. Headless Chrome and Edge are installed and Playwright can drive them
with `channel="chrome"` without downloading a browser (checked: WebGL2 context is available).

## Options
1. Vendor three.js (about 1.3 MB minified plus addons; needs a download and approval).
2. Write a small WebGL2 renderer for exactly what we draw: voxel surfaces, triangle meshes,
   boxes for scan regions, an orbit camera. A few hundred lines, zero dependencies.
3. Canvas 2D isometric drawing. Simplest, but looks like a toy.

## Decision
Option 2. The viewer is plain ES modules with no imports from outside the package and makes no
network request other than to its own server. Consequences of that choice that we use on purpose:

- `cadflash share trace.jsonl -o replay.html` writes **one self-contained HTML file** (CSS, JS
  and the trace inlined) that opens from `file://`. This is the unit of the future gallery and
  of every bug report.
- Live mode is "run, then replay": drop an STL or an image on the page, the local server runs
  the pipeline (`POST /api/run`), the page replays the trace. No WebSocket in M1.
- The UI is tested in a real browser (Playwright with the installed Chrome/Edge; tests skip when
  neither is present), and the hero GIF is recorded from that same UI by `tools/record_hero.py`.

## Consequences
- No CDN, no vendored third-party JS, nothing to license.
- We own the renderer; fancy effects cost our time. Shading stays simple (lambert + edge lines).
- SPEC section 8 and the M1 row of section 10 are updated; the WebSocket endpoint is dropped
  from the plan until something needs it.
