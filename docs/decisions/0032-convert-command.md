# 0032. Command names: `convert`, `edit`, `learn`; batch input

Status: accepted
Date: 2026-12-09

## Context
The Track A command is `cadflash mesh2cad`. `mesh2cad` is also the name of another project's
package and command (decision 0030), which we now benchmark against. M2 adds editing (decision
0027) and personalisation (decision 0028), which need commands.

## Decision
| Command | Does |
|---|---|
| `cadflash convert PATH -o OUT` | Track A. `PATH` is a mesh file or a folder (batch: one process, one summary table). Options added in M2: `--no-step`, `--no-cleanup`, `--min-feature MM`, `--body largest\|all`, `--res auto\|N`, `--profile FILE`. |
| `cadflash mesh2cad ...` | Alias of `convert`, kept, not shown in the main help. |
| `cadflash edit OUT --set name=value [...]` | Changes named parameters of a finished run and rewrites `program.json`, `model.py`, `model.scad`, `model.stl` (and `model.step`) in a new folder. `cadflash edit OUT --list` prints the parameter table. |
| `cadflash learn DIR -o profile.json` | Builds a personal profile from a folder of the user's parts (decision 0028). |
| `cadflash ui`, `share`, `demo`, `validate`, `sketch2dxf` | Unchanged. |

Python API names (`run_mesh2cad`) do not change in M2.

The top-level `cli.py` keeps discovering tracks through `register(subparsers)`. The Track A
`register` adds `convert`, the alias, and, guarded by `try/except ImportError`, the `edit` and
`learn` commands from `cadflash.track_a.edit_cli` and `cadflash.model.learn_cli`.

## Consequences
- README and examples use `cadflash convert`.
- Old traces and scripts that call `mesh2cad` keep working.
