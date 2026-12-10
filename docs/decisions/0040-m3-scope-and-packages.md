# 0040. M3 scope: six parallel packages, no phase 0

Status: accepted (supersedes `docs/plan-next.md`)
Date: 2026-12-10

## Context
The draft plan for M3 had a first phase run by one package before the others, to choose new
operation kinds, and a package that built those kinds. Decision 0037 removes both. The first
CI run failed (decision 0036). The owner cleaned the output folder (33 MB of result JSON kept,
about 16 GB free on the drive) and did not yet approve the larger real set or a local ruff.

## Decision
1. M3 is "the same forty files, right and finished": honest on multi-body input, bounded in
   time and several times faster, clean when it says `converged`, green in CI. Plan:
   `docs/plan-m3.md`.
2. Hard targets (unchanged from the M2 review): `real_v0` at least 26/40 success and dev at
   least 15/23; at most 2 successes that are not clean; real median at most 2.0 s and slowest
   at most 20 s; `multi` at least 44/48 with no false `converged`; `a_mesh_v2` clean median at
   most 260 ms; mesh2cad on all 40; CI green on Windows and Linux.
3. Six packages on disjoint files, all in parallel: A-measure, B-search, C-frontend, D-kernel,
   E-cleanup, F-release. Shared files have one owner: `pyproject.toml`, `.github/`, the
   top-level `cli.py` and `tests/conftest.py` belong to F; `track_a/cli.py` and `env.py` to C;
   `README.md`, `SPEC.md`, the decisions and the plans to the lead.
4. Interfaces between packages are contracts K7, K9 and K14 to K20 of the plan. A consumer
   imports guarded and passes a new keyword only when the callee accepts it, so the order in
   which packages land does not matter.
5. `src/cadflash/model/` and `src/cadflash/track_b/` stay frozen in behaviour; package F may
   touch them for lint and for the OpenCV shape fix only.
6. The version becomes `0.3.0.dev0`.
7. The 17 real test files are run once by the lead after the merge. The mesh2cad baseline may
   be run on them by package A, since it is not our code and nothing is tuned on it.

## Consequences
- The launch gate of decision 0034 is checked again in the M3 review; no release or post is
  proposed before.
- M4 is decided on M3's residual-kind table: operation kinds, or a learned proposer, or the
  larger benchmark first.
