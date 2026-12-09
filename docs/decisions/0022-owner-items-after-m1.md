# 0022. Items that need the owner, after M1

Status: superseded by decision 0023 (rows 1 to 7 approved and done; rows 8 and 9 carried into `docs/plan-m2.md` section 9). Superseded decision 0015.
Date: 2026-12-09

## Context
Decision 0015 listed what needs a download, the remote GPU or a public action. After M1 the
list changes: the remote GPU is no longer requested (decision 0019), and three unverified
outputs make the first rows more urgent. Sizes marked [E] are estimates, not measured.

## Decision (what is requested, in priority order)
| # | Item | Source | Size | Why | What it unblocks |
|---|---|---|---|---|---|
| 1 | `cadquery` (with `cadquery-ocp`) into `.venv` | PyPI | 250 to 400 MB installed [E] | Run the generated `model.py`, write and check STEP | The claim "editable STEP". No STEP file has ever been written by this project. |
| 2 | 20 to 40 real mechanical STLs with permissive licences, licences recorded per file | Printables / Thingiverse / GrabCAD, picked by hand | under 100 MB [E] | First numbers on parts we did not draw | Any public claim about real STLs; the decision on the learned policy |
| 3 | `hatchling` into `.venv` | PyPI | under 1 MB [E] | Build the wheel and test that the viewer files ship | `pip install cadflash` |
| 4 | OpenSCAD binary | openscad.org | about 50 MB [E] | Render the generated `.scad` in tests | Removing "experimental" from the OpenSCAD export |
| 5 | Name check for `cadflash` | pypi.org, github.com (two page views, no account action) | none | decision 0001 | Release under this name |
| 6 | Public GitHub repository and GitHub Actions CI (Windows and Linux) | GitHub | none | CI, issues | Launch; the workflow file is written in M2 and stays unused until then |
| 7 | `potracer` (and `mesh2cad` if its licence allows) | PyPI | under 50 MB [E] | External baselines | Comparison tables |
| 8 | 100 to 200 photos of hand sketches | the owner's phone and time | under 500 MB [E] | Track B numbers on real photos | Track B claims beyond synthetic images |
| 9 | PyPI release, hosted replay gallery, launch posts | PyPI / GitHub Pages / forums | none | Launch | Only after rows 1 to 6 |

Withdrawn from 0015: remote RTX 5090 time (not needed in M2; decision 0019).
Still not requested: three.js, datasets, model weights.

## Consequences
- M2 is planned so that none of these rows is on its critical path; each approved row adds a
  small, already described task (`docs/plan-next.md`, section 8).
- Rows 1 to 3 are the cheapest way to turn three "not verified" statements into measurements.
