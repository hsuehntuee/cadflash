# 0015. Items that need the owner: downloads, remote GPU, public release

Status: superseded by decision 0022 (2026-12-09)
Date: 2026-12-09

## Context
The owner's rules forbid downloads, the remote 5090, money, public repositories and posting
without approval. This record states what the lead wants, in priority order, so approvals can
be given in one pass.

## Decision (what is requested)
| # | Item | Source | Size (approx.) | Why | Blocks |
|---|---|---|---|---|---|
| 1 | `cadquery` (with `cadquery-ocp`) into `.venv` | PyPI | 250 to 400 MB installed [E] | Execute `model.py`, write and verify STEP | "editable STEP" claim |
| 2 | 20 to 40 real mechanical STLs with permissive licences | Printables / Thingiverse / GrabCAD, chosen by hand, licences recorded | under 100 MB | First real-world numbers and real demo parts | honest "works on real STLs" |
| 3 | PyPI and GitHub name check for `cadflash` | pypi.org, github.com | none | decision 0001 | release |
| 4 | Public GitHub repository and GitHub Actions CI (Windows + Linux) | GitHub | none | CI, issues, stars | launch |
| 5 | `mesh2cad` and `potracer` baselines | PyPI | under 50 MB [E]; licences to confirm first | Comparison tables | benchmark page |
| 6 | OpenSCAD binary | openscad.org | about 50 MB [E] | Execute generated `.scad` in tests | removing "experimental" |
| 7 | Remote RTX 5090 time for model training | owner's server | hours | M2 learned policy | M2 only |
| 8 | PyPI release, hosted replay gallery (GitHub Pages), launch posts | PyPI / GitHub / HN / Reddit | none | M4 | launch |
| 9 | 100 to 200 photos of hand sketches, labelled | owner's phone and time | under 500 MB | Track B real-photo numbers | Track B claims |

Not requested: three.js (decision 0010 removes the need), any dataset download before M3.

## Consequences
- M1 is planned so that none of these is on its critical path.
- Items 1 and 2 give the largest gain per approval and are the first thing to do after M1 ("M1.5").
