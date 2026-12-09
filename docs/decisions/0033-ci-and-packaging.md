# 0033. Continuous integration and packaging

Status: accepted
Date: 2026-12-09

## Context
The repository is public. hatchling is installed, so the wheel can be built. There is no CI.
The test suite takes about three minutes locally and uses optional packages (manifold3d,
OpenCV, ezdxf, CadQuery, torch, Playwright) through `importorskip`.

## Decision
1. `.github/workflows/ci.yml`, on push and pull request to `main`:
   - `test`: matrix `ubuntu-latest` and `windows-latest` x Python 3.10 and 3.12;
     `pip install -e ".[dev,mesh,sketch]"`; `pytest -q`. No torch, no CadQuery, no browser: those
     tests skip. This job must stay under 15 minutes.
   - `cad`: `ubuntu-latest` and `windows-latest`, Python 3.12, adds the `[cad]` extra and, on
     Linux, the distribution's `openscad` package; runs the tests marked `cad` and `scad`.
   - `wheel`: builds the wheel and the sdist, installs the wheel into a fresh environment
     without the source tree, runs `cadflash demo a --seed 0` and checks that the viewer's static
     files are in the installed package.
   - `lint`: `ruff check`.
   - A step greps the tree for absolute home-directory paths and fails when it finds one.
2. pytest markers are registered in `pyproject.toml`: `cad`, `scad`, `browser`, `real`, `slow`.
   `real` tests need the real meshes and skip unless `CADFLASH_REAL_STL` points at the folder;
   CI never has them.
3. Version: the M2 tree is `0.2.0.dev0`. A PyPI release is not part of M2 and needs the owner.
4. Dependencies stay as they are. `trimesh` remains a core dependency in M2 (other formats than
   STL load through it), but is imported only when needed (cold start, plan section 4).
5. The workflow uses only actions published by GitHub (`actions/checkout`,
   `actions/setup-python`, `actions/upload-artifact`), pinned to a major version, with
   `permissions: contents: read`.

## Consequences
- The first push that contains the workflow starts CI on the public repository. Failures there
  that do not reproduce locally (Linux paths, line endings, missing fonts for OpenSCAD) are
  expected in the first runs and are fixed by the lead after the merge.
- The README gets a CI badge only after the first green run.
