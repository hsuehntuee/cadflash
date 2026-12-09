# M1 package D-viewer: zero-dependency WebGL2 viewer, single-file replays, run from the browser, hero GIF

Date: 2026-12-09. Machine: the reference laptop (i9-13900H, Windows 11, Python 3.12), Chrome 158 headless
with SwiftShader (software WebGL2). Decisions: 0010, 0011.

![hero](../media/hero.gif)

## What was built

| Path | What |
|---|---|
| `src/cadflash/ui/static/gl.js` | WebGL2 helpers: shader compile, VAOs, perspective/look-at matrices |
| `src/cadflash/ui/static/viewport3d.js` | `OrbitCamera` (Z up; drag rotates, wheel zooms, right/shift-drag pans, double-click refits; one camera shared by both panes) and `Viewport`: gradient background, ground grid with radial fade, flat or smooth lambert surfaces with hemisphere + key + fill light, per-voxel edge darkening that fades out when a voxel is smaller than ~7 px (otherwise it aliases into moire), feature-edge lines, translucent `missing` (red) / `extra` (blue) overlays, x-ray wireframes (scan regions, candidate and chosen sketch outlines) drawn solid in front and faint behind, thick lines as several 1 px passes, an XYZ triad |
| `src/cadflash/ui/static/geometry.js` | exposed voxel faces with crease lines along every planar region outline; triangle meshes with crease-aware smooth normals and dihedral + boundary feature edges; boxes; grid; sketch outlines of `extrude`/`hole` actions; region `bbox` conversion (Track A writes it in sketch-plane `u, v, n` order when a region names a `plane`) |
| `src/cadflash/ui/static/sketch2d.js` | Track B on Canvas 2D: same background and mm grid as the 3D panes, the target image, the error map recoloured to the viewer's roles (missing red, extra blue, explained ink faint green), vector entities with endpoints, new entities in the accent colour, candidates dashed |
| `src/cadflash/ui/static/trace.js` | schema v1 parsing (unknown types and keys ignored), decoders for `voxels`, `voxels_pair`, `image` (via `createImageBitmap`, no URL, so no request), `entities2d`, `mesh` (`f32-u32-b64`, index-checked); frames (start, one per step, end); real-time figures from `t_ms` and `run.end.timing` |
| `src/cadflash/ui/static/theme.js`, `style.css`, `index.html` | light and dark themes from `prefers-color-scheme` (`?theme=` or `data-theme` override); layout of SPEC 1.4 |
| `src/cadflash/ui/static/app.js` | panes, step cards, metric curve, timing bar, run header, final summary, final program, playback with phases, editing, drop/upload, `window.__cadflash` |
| `src/cadflash/ui/server.py` | FastAPI on 127.0.0.1: `GET /`, `/api/health`, `/api/trace`, `POST /api/run`, `POST /api/execute`, `GET /api/file`, `/favicon.ico` |
| `src/cadflash/ui/meshcodec.py` | `mesh_payload`, `load_final_mesh` (model.stl next to the trace, skipped above 200,000 triangles or when unreadable), `inject_final_mesh`; the file on disk is never changed |
| `src/cadflash/ui/share.py` | `build_share_html(trace_path)`: CSS, all modules and the gzip+base64 trace inlined; `--no-compress` embeds plain text with `<` escaped. A 60-line bundler joins the ES modules (each in its own scope) and refuses any import/export form it does not understand |
| `src/cadflash/cli.py` | `share TRACE -o replay.html [--no-compress]`; `demo --policy` is a free string (an unknown name prints the track's error, exit 2); `ui --out DIR` |
| `pyproject.toml` | version `0.1.0.dev0`, extras `mesh`, `browser-test`, `all` includes `mesh`; static files listed as wheel artifacts |
| `tests/ui/` | `conftest.py`, `test_server.py` (38 tests), `test_share.py` (8), `test_browser.py` (7) |
| `tools/record_hero.py`, `tools/measure_viewer.py` | hero GIF recorder; the measurements below |
| `docs/media/hero.gif`, `hero.png`, `examples/` | outputs of `record_hero.py` |

### The page

- Header: input name, size (`1,184 triangles`, `512 x 512 px` or the voxel grid), policy, status.
- Target pane: `target_mesh` (smooth, with feature edges) when the trace has one, otherwise the voxel target.
- Rebuild pane: the voxel state, `missing`/`extra` overlays, a faint outline of the target, a badge that
  says what the current phase does, a legend. The last frame shows `final_mesh` (the exact `model.stl`).
- Right column: metric value and delta, metric curve (reverted steps marked red), four-colour timing bar
  (observe, decide, exec, verify, sums from `run.end.timing`), one card per step (icon, label, key
  parameters, confidence bar, `decide X ms  exec Y ms`, metric delta, `reverted` and `fallback` tags; during
  the candidates phase the top four candidates with score bars), final summary, final program.
- Playback: play/pause, step slider, speed 0.5x to 16x, keys space, left, right, Home, End. Each step plays
  as scan, candidates, chosen, applied, verified. The footer always shows
  `real time 158 ms of 158 ms, shown 24x slower`, computed from the trace and the current speed.
- Server mode: drop or open a `.jsonl` (replay), `.stl .obj .ply .3mf` or `.png .jpg` (runs the pipeline
  through `/api/run`, then replays; outputs become download links). In the final frame of a Track A run
  every number of the program is an input; an edit calls `/api/execute` and shows the new voxel part with
  its IoU against the target. These controls are hidden in a shared file and without a server.
- Test hook: `window.__cadflash = {ready, error, frames, frame, phase, track, server, embedded, duration,
  goto(i), play(), pause(), seek(t), setSpeed(x), orbit(az, el), load(text), setTheme(name),
  measureFps(ms), info()}`; `goto`, `seek`, `orbit` resolve after the next draw.

## Commands and measured numbers

```
.venv/Scripts/python -m cadflash demo all --seed 0 --out cadflash_out/m1d
.venv/Scripts/python -m cadflash share cadflash_out/m1d/a-0/trace.jsonl -o cadflash_out/m1d/replay-a.html
    wrote cadflash_out/m1d/replay-a.html (266 KB)
.venv/Scripts/python -m cadflash share cadflash_out/m1d/b-0/trace.jsonl -o cadflash_out/m1d/replay-b.html
    wrote cadflash_out/m1d/replay-b.html (418 KB)
grep -c "<script src\|<link href" cadflash_out/m1d/replay-*.html          -> 0 and 0
grep -rniE "jsdelivr|unpkg|cdnjs|importmap|three\.module|from \"three" src/cadflash/ui   -> nothing
.venv/Scripts/python -m pytest tests/ui -q -rs                             -> 53 passed (none skipped), 38 s
.venv/Scripts/python tools/record_hero.py --out docs/media/hero.gif
.venv/Scripts/python tools/measure_viewer.py cadflash_out/m1d/a-0/trace.jsonl cadflash_out/m1d/b-0/trace.jsonl cadflash_out/hero/a/run/trace.jsonl
```

| Quantity | Measured |
|---|---|
| static bundle (9 files under `ui/static`) | 114,812 bytes, 36,908 bytes gzipped per file; bundled JS 93,376 bytes |
| shared replay, Track A demo seed 0 (trace 556,269 bytes, 64^3, with `final_mesh` from a 15k-triangle model.stl) | 275,152 bytes (the CLI run above wrote 266 KB) |
| shared replay, Track B demo seed 0 (trace 344,271 bytes) | 430,464 bytes; the PNG payloads do not compress further |
| shared replay, hero l_bracket mesh run | 161,676 bytes |
| time to `ready`, served / shared from file:// | Track A demo 1.4 to 1.9 s / 0.75 to 1.3 s; Track B 1.06 s / 0.94 s (three runs; includes browser start of the page and, when served, the first trimesh import) |
| frame rate, 64^3 Track A trace, two 528 x 704 panes redrawn every animation frame for 2 s while orbiting | 5.4, 5.7 and 7.4 fps in three runs; 8.3 fps on the l_bracket mesh run. This is **software rendering** (SwiftShader on the CPU, 4x MSAA) in headless Chrome; it says nothing about a GPU. Rendering is on demand, so a static view costs nothing. |
| hero GIF | 960 x 540, 101 GIF frames (123 captured; identical consecutive frames are merged by Pillow), 11.5 s, 12 fps, 3.25 MB, one 256-colour adaptive palette; recording took 63 s |
| examples | `track_a_trace.jsonl` 869,797 bytes, `track_b_trace.jsonl` 395,318 bytes; both pass `cadflash validate` |

On-screen figures in the hero (from the traces of that recording, printed by the recorder): Track A
`real time 158 ms of 158 ms, shown 24x slower`, summary `IoU 1.0000 · 5 steps · real time 157 ms`
(whole run with loading and export 264 ms); the edit `r 2.5 -> 4.5` gave `IoU 0.9925 vs target, round trip
24 ms`; Track B `real time 110 ms of 110 ms, shown 7.7x slower`. These numbers change from run to run with
machine load (an earlier recording during a parallel test run showed 270 ms for the same part).

## Hero storyboard as recorded

1. 0 to 1 s: `l_bracket.stl` (from `track_a.meshgen`, seed 0) in the target pane, red "missing" ghost in
   the rebuild pane; the shared camera turns a quarter turn.
2. 1 to 6 s: all five steps at 2x (scan boxes, candidates, chosen outline, applied, verified), cards and
   curve grow, the footer shows the real time.
3. 6 to 7.3 s: final frame, exact `model.stl`, summary line; the camera turns 25 degrees.
4. 7.3 to 9.5 s: a hole radius in the program is typed from 2.5 to 4.5; the server re-executes the
   program and the rebuild pane shows the voxel result and its IoU.
5. 9.5 to 11.5 s: Track B demo replayed at 16x, ending on the DXF entities over the recoloured error map.

Not in the GIF because the UI does not do it: the CadQuery script scrolling in, a STEP icon, nestcut, an
end card with `pip install`.

![final frame](../media/hero.png)

## Done criteria

| Criterion | State |
|---|---|
| full suite passes | **not on the shared tree at the time of writing**: 394 passed, 1 skipped, 3 failed. The failures are in other packages' files under concurrent edit (`tests/track_a/test_end_to_end.py::test_beam_not_implemented`, `tests/track_a/test_voxelize.py::test_cap_holes_rebuilds_flat_faces_exactly`, `tests/track_b/test_snap.py::test_tangent_rebuilds_exact_fillet`); none touch `ui/` or `cli.py`. `tests/ui`: 53 passed, browser tests ran (not skipped) |
| no CDN strings; every request local | grep empty; `test_served_trace_replays_offline[a/b]` asserts every request URL starts with the server origin |
| `share` exits 0, one file, opens from file:// | yes, `test_shared_replay_opens_from_file_url` (both tracks, zero requests besides the file) |
| ready within 20 s, no errors, > 50 colours, first != last | yes, both tracks |
| server tests (`/api/run` box STL, `/api/execute` 300 voxels and 400s, traversal and oversize) | yes |
| `target_mesh` + model.stl -> served `final_mesh`, page ready | `test_trace_gets_final_mesh_from_model_stl_without_touching_the_file`, `test_target_mesh_and_final_mesh` |
| hero GIF width >= 800, >= 60 frames, <= 8 MB, hero.png, examples < 1 MB and valid | 960 px, 101 frames, 3.25 MB; yes |
| `--help` lists `share`, `demo a --policy search --seed 1` works, version, `mesh` extra | yes |

## What did not work or is left

- Frame rate under SwiftShader is 5 to 8 fps for two panes; dropping `preserveDrawingBuffer` made no
  measurable difference (noise between runs is larger than the change). Not measured on a GPU.
- Thick lines are drawn as several 1 px passes (WebGL clamps `lineWidth` to 1); translucent thick lines
  would double-blend, so only opaque outlines are thick.
- `src/cadflash/__init__.py` still says `__version__ = "0.0.1"` (not an owned file); `cadflash --version`
  will disagree with `pyproject.toml` until the lead bumps it.
- The wheel was not built (hatchling is not installed and nothing may be downloaded); the static files lie
  inside `src/cadflash`, which hatch ships whole, and are also listed as `artifacts`.
- Region boxes rely on Track A writing `bbox` as `(u, v, n)` when a region has a `plane` (true for the M1
  search policy). A region with `frame: "xyz"` is taken as world coordinates.
- An edited program is shown as voxels (the executor), not as an exact mesh: `/api/execute` returns the
  voxel payload the brief specifies.
- Uploaded runs are serialised by a lock (one pipeline at a time); there is no progress stream, only a
  spinner, because the pipeline finishes in well under a few seconds on the meshes tried.

## After verification (post-merge action)

The timing labels in `hero.gif` (ms per step, wall time) come from the run that was recorded and
change with machine load, so the committed GIF is not a timing claim. Re-record it on the merged
tree with `tools/record_hero.py`. That command also rewrites `examples/*.jsonl`; the rewritten
files validate, but they will differ from the committed copies, so commit them together with the
new GIF.
