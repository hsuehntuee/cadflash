# M2 package F-viewer: parameter panel, exact live preview, export of the edited part, CI, packaging

Date: 2026-12-09. All commands are run from the repository root with the project's virtual
environment (`.venv/Scripts/python` on Windows). Timing figures were taken while several other M2
packages were running their test suites and benchmarks on the same laptop, so they are
**provisional and taken under load** (plan section 6); the lead re-measures after the merge.

## What was built

| Piece | Files |
|---|---|
| Server, contract K10: `POST /api/execute` with `params`, `values`, `preview: "mesh"` (and `fast`), `POST /api/export` (one zip) | `src/cadflash/ui/server.py`, `src/cadflash/ui/editing.py` |
| Parameter tables: validation, limits, reference arithmetic of decision 0027 used when `cadflash.track_a.params` is missing, exact preview through `mesh_kernel.program_to_manifold`, warnings (empty solid, several bodies, an operation that no longer changes the solid, a value outside its limits) | `src/cadflash/ui/editing.py` |
| Injection of `params` (from `params.json`), `cleanliness`, `cleanup`, `unexplained`, `exact_iou` and `status` (as `summary_status`) into `run.end.data`, by the server and by `cadflash share`; missing or broken side files change nothing | `src/cadflash/ui/meshcodec.py`, `src/cadflash/ui/share.py` |
| Viewer: Parameters panel (label, number field, slider within min..max, unit, "drives N features", hover highlights the driven operations in the program list and in the 3D view), debounced exact preview, ghost-target toggle, status line (volume, cleanliness line, warnings, round trip), Reset, Export edited, raw grid under "all numbers", table built by the server when the trace has none, read-only table with the `cadflash ui trace.jsonl` hint in a shared `replay.html` | `src/cadflash/ui/static/app.js`, `params.js`, `index.html`, `style.css` |
| Result card: exact IoU (labelled exact, the voxel IoU labelled as the loop's), status from `summary.json` (and the loop's own word when it differs), cleanliness line with the defects named, operations before/after clean-up with the removed small features, `unexplained` regions drawn as boxes in the rebuild pane and listed | `src/cadflash/ui/static/app.js` |
| Version `0.2.0.dev0`, five pytest markers, wheel ships `ui/static`, help text names the track commands generically and hides aliases | `pyproject.toml`, `src/cadflash/__init__.py`, `src/cadflash/cli.py` |
| CI (decision 0033): jobs `test`, `cad`, `wheel`, `lint` and the home-path grep step | `.github/workflows/ci.yml` |
| Preview timing tool (`--edit N`, server in its own process by default) | `tools/measure_viewer.py` |
| Hero recorder edit scene (change a hole diameter in the Parameters panel) | `tools/record_hero.py` (not run, see below) |
| Tests | `tests/ui/test_editing.py`, `tests/ui/test_browser_edit.py`, `tests/ui/test_packaging.py`, `tests/ui/paramparts.py` (a generated 12-operation flange with a hand-written table; no real mesh) and the M1 UI tests |

The modules of other M2 packages (`cadflash.track_a.params`, `annotate`, `cleanliness`, the K3
keywords of `export_program`) are imported inside `try/except ImportError` or detected from the
signature; with them missing the server falls back to its own reference arithmetic, `cleanliness:
null`, and an export that writes the scripts itself.

## Tests

```
.venv/Scripts/python -m pytest -q tests/ui
109 passed in 77.08s
```

No test was skipped (Chrome is installed, CadQuery and manifold3d are installed). Browser tests
use the installed Chrome through Playwright and assert zero requests outside the page's own origin
(`file://` for the shared replay).

What the new tests check, among others:
- `/api/execute` with the flange table, `mount_hole_d = 7` (drives four holes) and `preview: "mesh"`:
  200, a decodable mesh, `volume_mm3` equal to `program_to_manifold(edited).volume()` within 1e-6
  relative, the edited `program` returned (four radii 3.5, the bore unchanged); the M1 body still
  returns the voxel payload with no new keys.
- A bolt circle outside its limits: the preview is answered with a limit warning and four
  "operation N (hole) no longer changes the solid" warnings, not an error.
- `/api/export`: a zip with `program.json`, `params.json`, `model.py`, `model.scad`, `model.stl`;
  with CadQuery and `"step"` also `model.step` (test marked `cad`); an out-of-limit value, an
  unknown parameter, an unknown format and an oversize program are 400 with a message naming them.
- With `summary.json` and `params.json` next to a trace, the served and the shared trace carry
  `params`, `cleanliness`, `cleanup`, `unexplained`, `exact_iou`, `summary_status`; without them
  the served text equals what the M1 `final_mesh` injection produces; broken side files change nothing.
- In the browser: edit a shared hole diameter, wait for the preview, the status line shows the
  kernel volume and the rebuild pane holds the exact mesh; ghost toggle; Reset; 'Export edited'
  downloads `cadflash-edited.zip` with the edited value in `params.json`; the shared
  `replay.html` shows the 9-row table read-only with the hint and makes no request but its own
  `file://` URL; a trace without a table gets one from the server or keeps the raw grid.

## Preview round trip (12-operation part)

```
.venv/Scripts/python tools/measure_viewer.py --edit 20
```

Part: the generated flange of `tests/ui/paramparts.py` (12 operations, 3,656 triangles in the
preview mesh); parameter `mount_hole_d` (shared by four holes); 20 edits typed into the number
field of the Parameters panel, headless Chrome 158 (SwiftShader WebGL2), local server in its own
process (`python -m cadflash ui`). "Round trip" is the page's own figure: request sent -> answer
decoded -> exact mesh drawn. The 60 ms debounce before the request is not included.

| Run (all under load from other packages) | median round trip | p90 | server-reported ms in that run (median) | same requests without a browser, server only (median) |
|---|---|---|---|---|
| server in a thread of the measuring process | 167.6 ms | 235.4 ms | 143.2 | 66.1 |
| server in its own process | 148.8 ms | 168.4 ms | 125.3 | 61.9 |
| server in its own process, interval polling | 149.8 ms | 257.7 ms | 122.0 | 68.0 |
| server in its own process, after the full suite (machine still busy: server-only median 104.4 ms) | 159.3 ms | 187.1 ms | 135.9 | 104.4 |

Target: at most 150 ms. **The measured median is 148.8 to 159.3 ms with the server in its own
process (at the target in two runs, above it in one) and 167.6 ms with the server in a thread of
the measuring process; none of these was taken on an idle machine**, so the number is not settled: the lead
should repeat the command on an idle laptop.

Where the time goes (first run): browser-side mesh decoding 4.7 ms and drawing 2.6 ms (medians);
the rest is the server. In-process, one fast preview of this part costs 32 to 45 ms (median of
10 to 12 requests: apply the table about 1 ms, exact booleans and meshing about 33 ms, payload
under 1 ms). When the same server answers the same kind of request while a headless Chrome is
open, its own `ms` doubles (measured: 32 ms median without a browser, 56 to 74 ms with Chrome open
and idle, same server process). The cause was not isolated (Chrome's idle CPU on the page was
measured at 0.0 CPU-seconds per second with SwiftShader); it is listed under "did not work".

The cleanliness report and the "no longer changes the solid" checks cost one boolean per
operation (follow-up request: 222 to 491 ms on this part), so the page asks for them only once the
edits have settled (350 ms after the last preview) and the fast preview skips them.

## Export of the edited part

`/api/export` with the flange table and `mount_hole_d = 7`, measured in-process
(`cadflash.ui.editing.export_zip`, under load):

| formats | time | zip bytes | contents (bytes) |
|---|---|---|---|
| all (default) | 5,277 ms | 86,356 | `program.json` 1,875, `params.json` 5,660, `model.py` 9,986, `model.scad` 8,358, `model.stl` 182,884, `model.step` 198,582 |
| without `step` | 303 ms | 42,471 | the same without `model.step` |

The page asks for all formats; `model.step` is in the zip only when CadQuery is installed. Files
are written into a temporary folder under `<out>/ui-exports/` and removed after zipping.

## Wheel check

```
.venv/Scripts/python -m pip wheel . --no-deps --no-build-isolation -w cadflash_out/wheel
.venv/Scripts/python -m zipfile -l cadflash_out/wheel/cadflash-0.2.0.dev0-py3-none-any.whl
python -m venv --system-site-packages cadflash_out/wheel-check/venv      # Python 3.12, no network
cadflash_out/wheel-check/venv/Scripts/python -m pip install --no-deps --no-index cadflash_out/wheel/cadflash-0.2.0.dev0-py3-none-any.whl
cd cadflash_out/wheel-check/run && ../venv/Scripts/cadflash demo a --seed 0 --out demo-out
```

- Wheel `cadflash-0.2.0.dev0-py3-none-any.whl`, 401,805 bytes, built with the installed hatchling;
  it lists `cadflash/ui/static/index.html` and the other nine static files.
- `cadflash --version` from the venv prints `cadflash 0.2.0.dev0`; `cadflash.__file__` resolves to
  the venv's `site-packages` and no path of the source tree is on `sys.path` (`PYTHONPATH` unset).
- `cadflash demo a --seed 0` ran from the installed wheel: `status=converged steps=3 iou=0.9986`,
  1.8 s wall for the command, and wrote `program.json`, `params.json`, `model.py`, `model.scad`,
  `model.stl`, `frame.json`, `program_raw.json`, `trace.jsonl`. `cadflash.ui.server.STATIC /
  "index.html"` exists in the installed package.

## Other checks

```
.venv/Scripts/python -c "import yaml; d = yaml.safe_load(open('.github/workflows/ci.yml')); print(list(d['jobs']), d['permissions'])"
# ['test', 'cad', 'wheel', 'lint'] {'contents': 'read'}
PYTHONPATH=src .venv/Scripts/python -c "import cadflash; print(cadflash.__version__)"     # 0.2.0.dev0
grep -rnE "https?://" src/cadflash/ui/static                                             # no match
grep -rn "[U]sers" src/cadflash/ui examples .github docs/results/m2-F-viewer.md          # no local path
```

The workflow uses only `actions/checkout@v4`, `actions/setup-python@v5` and
`actions/upload-artifact@v4`. The home-path step greps tracked text files for Windows, Linux and
macOS home directories and excludes the workflow file itself (the pattern is written so that it
does not match its own text).

## Full suite

```
.venv/Scripts/python -m pytest -q -p no:cacheprovider
35 failed, 985 passed, 1 xfailed, 8 errors in 1105.27s (0:18:25)
```

Taken while the other packages were still editing their files. None of the failures or errors is in
`tests/ui`; they are in files owned by other packages: `tests/track_a/test_step_cq.py` (25, D),
`test_search_m2.py` (3 failed, 4 errors, B), `test_simplify.py` (3, E), `test_mesh_kernel.py` (2, D),
`test_mesh_hints.py` (1, B), `test_meshgen.py` (1, A); the remaining errors were cut from the
saved summary. They are reported here, not fixed.

## What did not work or was not done

- **Round trip under 150 ms is not shown on an idle machine.** Medians of 148.8 to 167.6 ms were
  measured under load; the server's own time doubles while Chrome is open and the cause was not
  found. A prefix cache of the kernel solid (re-using the solid of the operations before the first
  edited one) was tried in a scratch script: 34 -> 29 ms for an edit of the bolt-circle holes, 16 ms
  when the edit starts at operation 8; not added, because the gain is small next to the unexplained
  in-browser overhead.
- The measuring script hung twice (more than 5 minutes, the page or Chrome launch never
  answered) out of six runs while the machine was loaded; it was killed and run again. Run it under
  a `timeout`.
- **`ruff` is not installed locally**, so the `lint` job was not run; a local check for unused
  imports found none in the package's files. Files of other packages under `src/` are linted by the
  same job.
- **CI has not run** (no push from this package); the first run on Linux may fail for reasons not
  visible here (decision 0033).
- **Hero GIF and examples not regenerated.** `tools/record_hero.py` has the edit scene (change a
  hole diameter in the Parameters panel; without a table it edits one raw number), but packages C
  and E had not reported when this package finished, so the committed `docs/media/hero.gif` and
  `examples/*.jsonl` are left unchanged. The example Track A trace has no parameter table next to
  it; served by `cadflash ui`, the page asks the server to build one (`/api/execute` without
  `params`) when `cadflash.track_a.params` is installed, else it shows the raw grid.
- "unlink" of a shared parameter in the viewer (optional) was not built.
