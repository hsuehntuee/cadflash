# 0036. The first CI run: causes, and the dependency and lint policy

Status: accepted
Date: 2026-12-10

## Context
The first run of the workflow of decision 0033 (run 48385157117, commit `9a3988d`) ended with
`wheel` green and `lint`, `test` and `cad` red. The lead read the job logs (read-only).

What the logs show:
- `test (windows-latest, Python 3.10)` and `test (ubuntu-latest, Python 3.12)` fail on the
  same 266 tests; `cad (ubuntu-latest)` on 129. Nothing is specific to Python 3.10, to Linux or
  to Windows.
- The runners installed newer major versions than the tree was written and measured on:

  | Package | Tree (local) | Runner |
  |---|---|---|
  | manifold3d | 3.5.5 | 4.0.0 |
  | opencv-python-headless | 4.12.0.88 | 5.1.0.95 |
  | trimesh | 4.10.1 | 5.2.3 |
  | numpy | 2.1.3 | 2.2.6 (Python 3.10), 2.5.5, 2.6.0rc1 |
  | scipy | 1.15.2 | 1.15.3 (Python 3.10), 1.18.1 |
  | ezdxf | 1.3.5 | 1.4.5 |

- `AttributeError: module 'manifold3d' has no attribute 'FillRule'` in
  `mesh_kernel._cross_section` is behind most failures (every exact boolean; the STL, the
  judge, clean-up, editing and the exports follow from it).
- `IndexError: too many indices` at `raw[:, 0, :]` after `cv2.HoughLinesP` in Track B, and 48
  golden image hashes that differ, come from OpenCV 5.
- `lint`: ruff 0.17.6 with no rule selection reports 289 findings. Three are pyflakes findings
  (`F401` in `model/record.py` and `track_b/snap.py`, `F841` in `track_b/generator.py`). The
  others (`RUF046`, `BLE001`, `RUF022`, `B023`, ...) are style rules that nobody selected.
- Every file under `src`, `tests`, `bench` and `tools` parses under Python 3.10 (checked
  locally with a 3.10 interpreter and `ast.parse`; the 3.10 interpreter has no packages, so the
  suite itself was not run on it).

## Options
1. Chase the newest versions: port to manifold3d 4, OpenCV 5 and trimesh 5 now. None of them
   is installed here and nothing may be downloaded, so the port could not be tested.
2. Pin exact versions in `pyproject.toml`. Reproducible, but a library that pins exact
   versions is hard to install next to anything else.
3. Upper bounds in `pyproject.toml` on the majors that are known to break, plus a constraints
   file with the exact tested set for CI, plus one job without constraints that is allowed to
   fail and reports drift.

## Decision
Option 3.
1. `pyproject.toml` bounds: `manifold3d>=3.0,<4`, `trimesh>=4.4,<5`,
   `opencv-python-headless>=4.9,<5`, `numpy>=1.26,<3`, `ezdxf>=1.3,<2`, `cadquery>=2.5,<3`.
   A bound is raised only after the suite has passed on the new major.
2. `constraints/tested.txt` holds the exact versions of the development environment (the table
   above and the rest of `pip freeze` that the extras pull in). The required CI jobs install
   with `-c constraints/tested.txt`.
3. A job `latest` installs without constraints and has `continue-on-error: true`. It tells us
   when a new release breaks something; it never blocks.
4. Where a compatibility fix is certain from the log it is made as well: the Hough result is
   reshaped to `(-1, 4)`; the fill rule is looked up defensively and, on a manifold3d the code
   does not know, the kernel raises one clear error that names the supported range.
5. Lint: `[tool.ruff.lint] select = ["E4", "E7", "E9", "F"]`, written out, and
   `ruff==0.17.6` in the lint job, so that a new ruff cannot turn the job red by changing its
   defaults. `ruff check src` stays the command. More rules are added one at a time, each with
   the tree already clean.
6. Suite tiers: plain `pytest -q` deselects tests marked `slow` (target: under 300 s on the
   idle laptop); CI runs everything.
7. Python: supported 3.10 to 3.12, the versions CI runs or brackets. 3.13 is claimed only after
   a job runs on it (amends the "3.10 to 3.13" of decision 0034).

## Consequences
- Whether the pinned set installs on every runner (wheels for Python 3.10 on Windows and
  Linux) can only be seen after a push. One follow-up push is expected and is listed for the
  owner (decision 0042).
- Golden hashes are tied to the pinned OpenCV and numpy. If a hash still differs between
  Windows and Linux, the test compares against a per-platform value or a pixel tolerance; that
  can only be found on the runner.
- Users on manifold3d 4 or OpenCV 5 get a resolver message at install time instead of a
  traceback at run time. Porting to the new majors is M4 work and needs those packages
  downloaded (owner).
