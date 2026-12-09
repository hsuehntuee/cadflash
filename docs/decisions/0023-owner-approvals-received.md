# 0023. Owner approvals received; what they change

Status: accepted (supersedes decision 0022; closes the open points of 0001, 0007 and 0014)
Date: 2026-12-09

## Context
Decision 0022 listed nine items that needed the owner. The owner approved all that were asked:

| Row of 0022 | State now |
|---|---|
| 1 CadQuery | `cadquery` 2.8.0 with `cadquery-ocp` is installed in the development environment |
| 2 real STLs | 40 files from Thingi10K, licences recorded per file in a manifest (CC BY-SA, CC BY, CC0, public domain); kept outside the repository |
| 3 hatchling | installed (1.33) |
| 4 OpenSCAD | installed (binary not on `PATH`) |
| 5 name check | `cadflash` is free on PyPI; GitHub has one unrelated repository of the same name with one star |
| 6 public repository | `https://github.com/hsuehntuee/cadflash`, branch `main`, M0 and M1 pushed |
| 7 baselines | `mesh2cad` 0.40.0 (MIT) and `potracer` 0.0.4 (GPL) installed |
| remote RTX 5090 | may be used if the lead decides it is worth it |
| 8 photos, 9 release and posts | not done, still need the owner |

## Decision
1. **Name (closes 0001).** The project is `cadflash`. No fallback is needed. The GitHub
   name clash is with a one-star unrelated repository and is accepted.
2. **License (0002 unchanged).** Apache-2.0 for code and for any weights or profiles we release.
3. **STEP and OpenSCAD (closes the open points of 0007 and 0014).** Both become verified
   outputs in M2; the rules are in decision 0031.
4. **Real meshes.** They become a first-class benchmark (`real_v0`, decision 0029), and the
   lead's first run on them (section "First measurements" below) re-scopes M2 (decision 0024).
5. **Baselines.** `mesh2cad` and `potracer` are run under the rules of decision 0030.
6. **CI.** A GitHub Actions workflow for Windows and Linux is written in M2 (decision 0033). It
   starts running when the orchestrator pushes it; nothing else is needed from the owner.
7. **Remote GPU.** Not requested for M2 (decision 0028). The measurements still do not show a job
   for a large model, and the fine-tuning path decided in 0028 is designed for the 6 GB laptop GPU.
8. **Everything is public from now on.** No local absolute path, user name or machine name is
   written into a committed file, a trace or an example. Benchmark numbers in committed files
   come from a quoted command.

## First measurements with the approved items (lead, 2026-12-09, M1 code, before any M2 change)
Command per file: `python -m cadflash mesh2cad <file> -o <dir>`, default settings, one process
per file. Details and the table are in `docs/plan-m2.md` section 2.

- A STEP file was written for the first time (`model.step`, through the generated `model.py`).
- With CadQuery installed, `export` grows from about 60 ms to about 4,000 ms per part
  (measured on `thingi_107066`: loop 106 ms, export 4,090 ms). Importing CadQuery and running OCP
  booleans is now inside the default path, so the M1 headline time is no longer true on a
  machine that has the `[cad]` extra. Decision 0031 moves STEP out of the timed path.
- The real-mesh numbers are in decision 0024.

## Consequences
- `docs/decisions/README.md` marks 0001 accepted and 0022 superseded.
- Items that still need the owner are listed at the end of `docs/plan-m2.md` (release, hosted
  gallery, posts, more real meshes, photos).
