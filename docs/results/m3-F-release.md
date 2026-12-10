# M3 package F-release: CI to green, dependency bounds, lint, test tiers, viewer additions, recordings

Status: built and checked locally; everything that only a GitHub runner can show is listed in
section 3. Nothing was committed, pushed, downloaded or installed.

## 1. The first CI run (48385157117), read again

Read-only, from the job logs (`gh api repos/hsuehntuee/cadflash/actions/jobs/<id>/logs`), all
seven jobs. The lead's reading (decision 0036) holds; the additions are marked **new**.

| Job | Result | Python | Installed (from `Downloading ...whl`) |
|---|---|---|---|
| test windows 3.10 | 253 failed, 627 passed, 48 skipped, 13 errors in 89.5 s | 3.10 | manifold3d 4.0.0, opencv-python-headless 5.1.0.95, trimesh 5.2.3, numpy 2.2.6, scipy 1.15.3, ezdxf 1.4.5 |
| test ubuntu 3.10 | 253 failed, 627 passed, 48 skipped, 13 errors in 66.8 s | 3.10 | same as above, Linux wheels |
| test windows 3.12 | 253 failed, 629 passed, 46 skipped, 13 errors in 88.1 s | 3.12 | manifold3d 4.0.0, OpenCV 5.1.0.95, trimesh 5.2.3, numpy 2.5.5 (2.6.0rc1 also downloaded), scipy 1.18.1, ezdxf 1.4.5 |
| test ubuntu 3.12 | 253 failed, 629 passed, 46 skipped, 13 errors in 43.0 s | 3.12 | as windows 3.12 |
| cad ubuntu | 129 failed, 1 passed, 2 skipped | 3.12 | as above plus cadquery 2.8.0, cadquery-ocp 7.9.3.1.1, OpenSCAD 2021.01-11 (apt) |
| cad windows | 101 failed, 31 skipped (no OpenSCAD) | 3.12 | as above |
| wheel | green | 3.12 | manifold3d 4.0.0 (the demo did not reach the failing call) |
| lint | 289 findings | 3.12 | ruff 0.17.6 |

Failure classes (the 266 = 253 failed + 13 errors are the same set on all four test jobs):

| Class | Count (ubuntu 3.12) | Cause | Fix in this package |
|---|---|---|---|
| `AttributeError: module 'manifold3d' has no attribute 'FillRule'` | 166 of 266 test, 128 of 129 cad | manifold3d 4.0.0 | `manifold3d>=3.0,<4` in `pyproject.toml`; CI installs 3.5.5 from `constraints/tested.txt`. The defensive look-up in `mesh_kernel` is package D's (decision 0036 item 4). |
| Downstream of the above (`assert 0.0 >= 0.99`, `FileNotFoundError` of an output a failed run never wrote, `KeyError: 'cleanliness'`, ...) | about 40 | exact booleans raised earlier in the run | same |
| `IndexError: too many indices` at `raw[:, 0, :]` after `cv2.HoughLinesP` | 8 (3 failures, 5 setup errors of `tests/ui` that build a Track B demo) | OpenCV 5 returns `(N, 4)` | `track_b/baseline.py`: new `hough_segments(raw)` reshapes to `(-1, 4)`; `None`, `(N, 1, 4)` and `(N, 4)` all give `(N, 4)` (tests/track_b/test_hough_shapes.py, incl. the baseline giving identical entities when HoughLinesP is patched to return `(N, 4)`) |
| 48 Track B golden image hashes differ (`test_generator_image_unchanged[key2, key3, key6, key7, ...]`) | 48 | OpenCV 5 drawing | `opencv-python-headless>=4.9,<5`; pinned 4.12.0.88. **new:** the failing set is identical on Windows and Linux (diffed the two logs), and the other 48 hashes passed on both, so those 48 are platform-independent under OpenCV 5.1 |
| `test_export_zip_of_an_edited_part` (cad ubuntu, the one non-FillRule cad failure) | 1 | no `model.stl` written (manifold3d) | same as row 1 |
| lint: 289 findings | 289 | ruff 0.17.6 with no rule selection checks a large set (RUF046 61, BLE001 53, RUF022 42, RUF059 25, B023 25, UP037 14, ...) | explicit `select = ["E4", "E7", "E9", "F"]`, `ruff==0.17.6` pinned in the job; the three pyflakes findings fixed (`model/record.py` unused `numpy`, `track_b/snap.py` unused `arc_point`, `track_b/generator.py` unused `D`) |
| **new:** E7 findings that the explicit selection brings in | 12 today | the 0.17.6 default reported no E7 code at all, so the explicit E7 selection is new to this tree: `;` between statements (E702, 4 in `track_a/fitting.py`) and the names `l` / `I` (E741, 8 in `track_a/generator.py`, `mesh_kernel.py`, `search_policy.py`, `simplify.py`) | temporary `[tool.ruff.lint.per-file-ignores]` for exactly those files and codes (so `ruff check src` is green whatever the owners do); requests in section 6 |
| **new:** home-directory-path grep of the lint job | 1 file | never reached in the first run (ruff failed first); run locally, `git grep` matched the sample strings in `tests/ui/test_packaging.py` (the test of the grep pattern itself) | the sample strings are split into adjacent literals; the grep now prints nothing on the working tree |

Nothing in the logs is specific to Python 3.10, to Linux or to Windows.

## 2. What was built

| Item | Files |
|---|---|
| Bounds (decision 0036): `numpy>=1.26,<3`, `trimesh>=4.4,<5`, `manifold3d>=3.0,<4`, `opencv-python-headless>=4.9,<5`, `ezdxf>=1.3,<2`, `cadquery>=2.5,<3`; Python 3.10 to 3.12 classifiers; `httpx` in `dev`; version `0.3.0.dev0` | `pyproject.toml`, `src/cadflash/__init__.py`, `requirements-track-b.txt` |
| fastapi / uvicorn: no bound. The logs show fastapi 0.162 to 0.166 with starlette 1.7 / 1.10 and uvicorn 0.54 / 0.56 on the runners, and every `tests/ui/test_server.py` / `test_editing.py` failure there came from manifold3d or the Hough shape, none from the web stack | `pyproject.toml` |
| Tested set: 63 exact pins, the closure of `.[dev,mesh,sketch,cad]` + `httpx` + `pytest` in the development environment, every version equal to `pip freeze`; starlette left out (see below) | `constraints/tested.txt` |
| Workflow: `test`, `cad`, `wheel` install with `-c constraints/tested.txt`; `test` and the new `latest` run `-m "slow or not slow"`, `cad` runs `-m "cad or scad"`; `latest` (ubuntu, 3.12, no constraints, all extras) has `continue-on-error: true`; each install is followed by `pip freeze` in the log; `openscad --version` is printed; lint runs on Python 3.10: `ruff==0.17.6` + `ruff check src`, `tools/lint_local.py --syntax-only src tests bench tools`, `tools/lint_local.py src`, then the home-path grep (unchanged); only `actions/checkout@v4`, `actions/setup-python@v5`, `actions/upload-artifact@v4`; no secrets; test timeout 25 -> 40 min because the slow tests now run there | `.github/workflows/ci.yml` |
| Local lint stand-in, standard library only: E999 (parse; on 3.12 also `feature_version=(3, 10)`), F401, F841, F541, F632, E401, E402, E701-E703, E711-E714, E721, E722, E731, E741-E743; honours `# noqa`, `__all__`, `import x as x`, string annotations, ruff's dummy-variable pattern, and reads `select` and `per-file-ignores` from `pyproject.toml` (tomllib, or a small reader on 3.10); `--no-per-file-ignores` lists what the ignores hide | `tools/lint_local.py` |
| Test tiers (K20): `slow` applied from a list (node id, test with all parameters, file, class or folder), before `-m` deselects; stale entries are named in the terminal summary; `addopts` deselects slow; `time_bound` fixture scales a wall-clock bound by the CPU load (psutil, else load average; x2 on CI; `CADFLASH_TIME_SCALE` overrides) | `tests/conftest.py`, `tests/slow_tests.txt`, `pyproject.toml` |
| Timing-sensitive test in an owned folder made load-aware: `test_verify_step_is_fast` (25 ms median x load factor) | `tests/track_b/test_fast_verify.py` |
| Viewer: residual kinds (`unexplained.regions[].kind`; colour and label per kind in the result card, a per-kind share line, and the region boxes drawn in the 3D view in the kind's colour; unknown kinds shown as `unknown`), body list from `summary.bodies` (line, notes "N bodies left out", "N small pieces dropped", per-body volume and triangles, left-out bodies dimmed), `exact_iou_converted`, status `partial` (chip and card), a notice when `budget.exhausted` is true, `unlink` button on shared parameters (new `POST /api/unlink` -> `cadflash.track_a.params.unlink`, values and edits kept, feature names from the page filtered). All keys optional: an M2 summary renders as before | `src/cadflash/ui/static/runinfo.js` (new, pure functions), `app.js`, `params.js`, `theme.js`, `style.css`, `src/cadflash/ui/editing.py`, `server.py`, `meshcodec.py` (copies `bodies`, `budget`, `exact_iou_converted` from `summary.json`) |
| Recording: GIF limit 5 MB; examples carry their run's summary fields in `run.end` | `tools/record_hero.py`, `examples/`, `docs/media/` |

Why starlette is not pinned: the development environment has starlette 0.37.2 under fastapi
0.115.4, a pair fastapi's own metadata rejects (`starlette<0.42.0,>=0.40.0`); pinning both
would make pip fail with ResolutionImpossible on every runner. fastapi is pinned; pip then picks
a starlette in 0.40 to 0.41, which is not the version tested here. A test
(`tests/ui/test_release.py::test_pins_agree_with_each_other`) checks every pinned package's
requirements against the other pins for Python 3.10 and 3.12 on Linux and Windows; starlette was
the only conflict.

New tests: `tests/track_b/test_hough_shapes.py` (4), `tests/ui/test_runinfo.py` (15: served and
shared traces with and without the M3 keys, `/api/unlink` incl. same part after unlinking and one
hole edited alone, bad requests, feature-name filtering, `runinfo.js` under node, colours),
`tests/ui/test_browser_m3.py` (3, browser: M3 card, M2 card, unlink in the page),
`tests/ui/test_release.py` (bounds, pins equal to installed versions, pins agree, pins inside the
bounds, workflow structure, lint stand-in on crafted code and on the tree, tier matching, a tiny
project proving plain deselects and `-m "slow or not slow"` keeps). Updated:
`tests/ui/test_packaging.py`, `test_share.py`, `test_editing.py` (version, extras, `latest` job,
`unlink` feature).

## 3. Only a runner can confirm

1. **Wheels for every pin.** The local environment is Windows / CPython 3.12 (installed wheel tags
   read from each `*.dist-info/WHEEL`). For the other three combinations nothing was downloaded,
   so availability is not confirmed except where the first run's log shows the runner fetching
   the very same version:

   | Pin | used by | Win 3.12 | Linux 3.12 | Win 3.10 | Linux 3.10 |
   |---|---|---|---|---|---|
   | numpy 2.1.3 | test, cad, wheel | local | [E] | [E] | [E] |
   | scipy 1.15.2 | all | local | [E] | [E] | [E] |
   | manifold3d 3.5.5 | all | local | [E] | [E] | [E] |
   | opencv-python-headless 4.12.0.88 (abi3) | test, cad | local | [E] | [E] | [E] |
   | ezdxf 1.3.5 | test, cad | local | [E] | [E] (pure wheel likely) | [E] |
   | pydantic_core 2.23.4 | all | local | [E] | [E] | [E] |
   | fonttools 4.56.0, msgpack, yarl, multidict, frozenlist, aiohttp 3.9.5, pillow 12.3.0, matplotlib 3.10.1, kiwisolver, contourpy, numba 0.61.0, llvmlite 0.44.0 | cad (3.12 only) | local | [E] | - | - |
   | cadquery-ocp 7.9.3.1.1, casadi 3.8.2 (abi3), nlopt 2.11.0, vtk 9.6.2 | cad (3.12 only) | local, and the first run fetched the same version | **seen in the first run's log** | - | - |
   | pure-Python pins (trimesh, fastapi, uvicorn, httpx, pytest 9.2.0, ...) | all | local | py3 wheel | py3 wheel | py3 wheel |

   [E] = expected from the projects' usual release matrix, not checked. cadquery 2.8.0 and
   more-itertools 11.2.1 require Python >= 3.11; the 3.10 jobs do not install them, and pip
   ignores constraints for packages nothing asks for (expected; to be seen on the runner).
2. **Golden hashes across platforms with the pinned OpenCV.** Under OpenCV 5.1 the 48 passing
   Track B hashes were identical on Windows and Linux; whether the other 48 match the stored
   (Windows, OpenCV 4.12) values on Linux with 4.12.0.88 can only be seen there. Track A mesh
   hashes (`tests/track_a/test_generator_hashes.py`) passed on Linux in the first run. If an
   image hash differs only on Linux, decision 0036 says: per-platform value or pixel tolerance.
3. **OpenSCAD on ubuntu:** the runner's apt installed `openscad 2021.01-11`; the local one is
   `OpenSCAD version 2021.01`, the same release. Whether all scad tests pass there (fonts, CGAL
   output) is seen only on the runner; the job now prints `openscad --version`.
4. **ruff 0.17.6 with the explicit selection.** ruff is not installed here; `tools/lint_local.py`
   reproduces exactly the three F findings of the log on the committed tree (`git archive HEAD`,
   F only: 3 findings, same files and lines) and finds the 12 E7 findings above, which
   `per-file-ignores` cover. A rule the stand-in does not model could still fire.
5. **Suite time on the runners** with the slow tests included, and whether 40 minutes is enough
   for the test job on Windows: not measured.
6. **The `latest` job** is expected to fail (manifold3d 4, OpenCV 5); `continue-on-error` keeps
   the run green. Whether GitHub shows the workflow as green with a failed allowed job: on the runner.
7. Node 20 deprecation annotations on the v4/v5 actions are warnings only; newer majors were not
   adopted because their tags could not be checked here.

The workflow file parses with PyYAML 6.0.2 (`yaml.safe_load`), and
`tests/ui/test_packaging.py::test_ci_workflow_structure` / `tests/ui/test_release.py` check its jobs,
matrix, `-c constraints/tested.txt` in test, cad and wheel, `ruff==0.17.6`, `continue-on-error` of
`latest` and the allowed actions.

## 4. Suite timings

All on the development laptop (20 logical CPUs, Windows, Python 3.12) while the five other M3
packages were building in parallel; CPU load read with `Win32_Processor.LoadPercentage` before
and after each run. **No idle measurement was possible in this session**, so the 300 s target is
not shown to be met; see the estimate below.

| Command | Result | Wall time | CPU load |
|---|---|---|---|
| `pytest -q` (plain, slow deselected) | 1192 passed, 120 deselected | 932.6 s | 100 % before, 99 % after |
| `pytest -q -m "slow or not slow" tests/ui tests/model tests/track_b tests/core` | 363 passed | 372.4 s | 93 % before |
| `pytest -q tests/ui` (plain) | 159 passed | 127.7 s | loaded (not read) |
| `pytest -m "slow or not slow" --collect-only` | 1312 collected, no error (M2: 1050) | 18.9 s | loaded |
| `pytest --collect-only` (plain) | 1192/1312 collected, 120 deselected | 18.8 s | loaded |

The plain run's slowest entries (`--durations=40`) were the ranker-reversal check of package B,
`tests/track_a/test_search_m3.py::test_reversed_ranker_gives_identical_programs`, 359 s in total
over its six families (181 s for `flange`); it is now in `tests/slow_tests.txt`. Two of my own
tests were sped up after that run: the tier test now starts its two inner pytest runs with
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (42.0 s -> 6.6 s, both loaded) and `tools/lint_local.py` walks
each tree once per check instead of once per function (`lint_local.py src`: 18.0 s -> 10.2 s,
loaded).

Estimate [E]: 932.6 s minus the 359 s moved to slow is about 570 s at 100 % load. M2 measured the
same suite at 1778 s loaded against 421 s idle (factor about 4.2); if that factor holds, the plain
suite takes about 135 s idle [E]. To be confirmed by the lead on an idle machine with
`pytest -q --durations=25`.

Observed, not explained: the session-end teardown reported against the last test
(`tests/ui/test_share.py::test_pyproject_version_and_extras`) took 81 s in the loaded plain run;
`pytest -q tests/ui` alone shows no such teardown (no session fixture outside `tests/ui` and
`tests/conftest.py` exists). Worth one look on an idle machine.

## 5. Viewer timing

`python tools/measure_viewer.py --edit 20` (12-operation generated flange, server in its own
process, headless Chrome 158 with SwiftShader), CPU load 85 % before, 100 % after:

| Figure | First run | Second run |
|---|---|---|
| round trip (request sent -> mesh drawn), median | not kept | **93.5 ms** (p90 145.2, min 69.3, max 190.4) |
| fetch and parse, median | - | 81.7 ms |
| mesh geometry, median | - | 4.1 ms |
| server preview, median | 49.4 ms (p90 93.1) | - |
| edit -> drawn incl. 60 ms debounce and Playwright, median | 177.3 ms | - |

The second run's median, 93.5 ms, is under the 150 ms bound (M2: 60.7 ms, measured on a quieter
machine). The hero recording's own edit showed "round trip 83 ms (server 63 ms)".

## 6. Requests for other packages and the lead

Exact edits; `python tools/lint_local.py --no-per-file-ignores src` lists them with current line
numbers. After each is done, delete that file's line in `[tool.ruff.lint.per-file-ignores]` of
`pyproject.toml` (lead).

- **B (`src/cadflash/track_a/fitting.py`)**, E702, four lines in the boundary tracer, e.g.
  `starts.append(np.stack([i, j], 1)); dirs.append(np.zeros(len(i), np.int64))` -> put each
  `dirs.append(...)` on its own line (four times).
- **B (`src/cadflash/track_a/search_policy.py`)**, E741: `_, V, I = self._state(list(program))`,
  `C, V, I = self._state(program)` -> `Iv` (or `inside`); `for l, h in zip(lo, hi)` -> `for a, b in ...`.
- **D (`src/cadflash/track_a/generator.py`, `mesh_kernel.py`)**, E741:
  `for ax, l, h in ((ua, umin, umax), ...)` -> `for ax, lo_, hi_ in ...` (both files);
  `C, V, I, extent = state` in `mesh_kernel.py` -> `C, V, Iv, extent = state`.
- **E (`src/cadflash/track_a/simplify.py`)**, E741: two comprehensions
  `sorted((l, iid) for iid, l in losses.items() ...)` -> `loss` instead of `l`.
- **D (`tests/track_a/test_export_m2.py:11`)**: `import importlib.util` is unused (F401; tests are
  not in the ruff scope, so optional).
- **B (`tests/track_a/test_mesh_hints.py::test_speed_on_a_20k_triangle_mesh`)** failed in an
  earlier loaded full run (CPU about 80 to 100% from the other builds); it passed in the final
  plain run. Suggested: take the new
  `time_bound` fixture of `tests/conftest.py` and assert `median < time_bound(<idle bound>)`,
  or add the test to `tests/slow_tests.txt`.
- **Everyone**: a slow test goes into `tests/slow_tests.txt` (one line, with the measured time);
  `python tools/lint_local.py src` must exit 0.
- **Lead, README badge** (after the first green run, decision 0033):

  ```
  [![ci](https://github.com/hsuehntuee/cadflash/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hsuehntuee/cadflash/actions/workflows/ci.yml)
  ```
- **Lead, decision 0036 consequence**: `constraints/tested.txt` cannot hold starlette (section
  2); if the lead wants starlette tested exactly, the development environment needs a starlette
  in 0.40 to 0.41 (a download: owner).

## 7. Recordings

`python tools/record_hero.py --out docs/media/hero.gif` (defaults: seed 0, family `l_bracket`,
960 px, 12 fps, dark), run at 2026-12-10 16:05 local time on the **uncommitted working tree on
top of commit 9a3988d** (M2), with the in-progress edits of all six M3 packages as they stood
then; CPU load 99 % before the run.

- `docs/media/hero.gif`: 960x540, 101 frames, 11.5 s, 2.95 MB (limit 5 MB), 256 colours;
  `docs/media/hero.png` is the last frame. Scenes: Track A on the generated L-bracket (exact IoU
  1.0000, 5 steps, decision loop 848 ms real time, shown 4.4x slower), the Parameters panel with
  the shared-parameter chips and the new `unlink` button, the edit scene (`hole_d` 5 -> 7.5,
  "round trip 83 ms (server 63 ms)"), then Track B demo seed 0 (coverage 1.0000, 9 steps, 88.1 ms,
  shown 9.6x slower).
- `examples/track_a_trace.jsonl` (864,816 bytes, 37 events) and `examples/track_b_trace.jsonl`
  (393,715 bytes, 57 events) regenerated; both pass `python -m cadflash validate`. The Track A
  trace carries its run's `summary.json` fields in `run.end`.
- Intermediates (`cadflash_out/hero`, 2.0 MB) deleted.

If package B, C, D or E change the search or the front end before the commit, the GIF still
shows a run of this tree, not of the committed one; rerunning the command takes about 70 s.

## 8. Lead follow-up: plain suite on an idle machine (2026-12-10)

Verification measured 470 s for plain `pytest -q` on a moderately loaded machine. Rerun by the
lead with nothing else running (CPU load read with `Get-CimInstance Win32_Processor` before and
after each run):

| run | command | result | pytest time | wall | CPU before / after |
|---|---|---|---|---|---|
| 1, slow list as built | `pytest -q --durations=25` | 1206 passed, 126 deselected | 422 s | 432 s | 4% / 3% |
| 2, top 24 calls of run 1 moved to slow | `pytest -q --durations=25` | 1149 passed, 183 deselected | 298 s | 308 s | 3% / 12% |
| 3, plus one more | `pytest -q --durations=10` | 1148 passed, 184 deselected | 217 s | 226 s | 3% / 2% |

The 300 s idle target was missed with the slow list as built (422 s) and is met after the moves
(217 s; run 2 at 298 s shows the spread between idle runs is large, about 80 s, so the margin is
not wide). The moved tests are listed at the end of `tests/slow_tests.txt` with their idle call
times; they still run in CI (`-m "slow or not slow"`). All of them passed in run 1. Slowest left in
run 3: `test_ranker.py::test_split_by_part_keeps_variants_together` 10.8 s (it takes the torch
import that moves to the first model test run) and the `test_search_m1.py` module fixture, 7.1 s.
