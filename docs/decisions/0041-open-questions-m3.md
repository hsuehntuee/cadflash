# 0041. Open questions, answered again for M3

Status: accepted
Date: 2026-12-10

## Context
The owner asks the lead to answer every open question of the SPEC at each milestone. Decision
0034 holds the full list. This record confirms what stands and decides what M2's results and
the first CI run reopened.

## Decision
| Question | Answer | Record |
|---|---|---|
| Name | `cadflash`, unchanged | 0001, 0023 |
| License | Apache-2.0 for code, profiles and any weights, unchanged. The real meshes are not ours and are not in the repository, except two CC0 files under `tests/data/real` named in `NOTICE` | 0002, 0029 |
| Lead audience | Makers with an STL they cannot edit; then people who want a watchable reference for closed-loop CAD reconstruction; laser-cutter users third. Unchanged | 0003, 0034 |
| One-line pitch | "STL in, a short clean feature list out, that you can edit and export to STEP; every decision visible; runs on a laptop." Unchanged | 0034 |
| Headline metric | On real meshes: clean success out of N, median operations, median time, with the baseline's row next to it. One table, from JSON. Generated parts come second | 0025, this record |
| What we may say against mesh2cad | It is far ahead on volume accuracy (22/23 dev at 0.97; we 11/23) and we say so. Our claim is a short editable feature list for every file, in seconds. No "better than" without the table | 0030, 0035 |
| Scope of Track A | Prismatic parts on three principal planes. No new operation kinds in M3 | 0037 |
| Multi-body files | The whole file is the target; `partial` when bodies are left out | 0038 |
| How long may a run take | 20 s by default, stated, never silent | 0039 |
| Learned model | None shipped. Ranker frozen and off. A learned proposer is reconsidered after M3 with the residual-kind table | 0035, 0037 |
| Remote GPU | Not requested | 0035 |
| Dependencies | Bounds on majors known to break, a tested constraints set in CI, a drift job that may fail | 0036 |
| Python versions | 3.10 to 3.12; CI runs 3.10 and 3.12 | 0036 |
| Lint | ruff with pyflakes and the pycodestyle error subset, selected explicitly, ruff pinned in CI | 0036 |
| Benchmarks of record | `real_v0` (40 files, 23 dev and 17 test), `a_mesh_v2`, the out-of-family set. A larger real set when the owner approves the download | 0029, 0042 |
| Track B | Stays, frozen; compatibility fixes only | 0012, 0040 |
| Version | `0.3.0.dev0` for the M3 tree | 0040 |
| Launch | Not before the gate: held-out real success at least 8/17 with every success clean, STEP verified on real results, README from JSON, CI green | 0034, 0035 |
| Star goal | Best effort. The path to it is unchanged: a stranger's STL comes back clean and fast, shown in a GIF recorded from the real viewer, with numbers anyone can reproduce | 0034 |

## Consequences
- SPEC: status line, section 4 (multi-body, time budget, limits), section 8 (options),
  section 10 (M3 and M4 rows) and section 13 are updated.
