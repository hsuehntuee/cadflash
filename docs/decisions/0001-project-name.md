# 0001. Project name

Status: accepted (availability checked by the owner: free on PyPI; one unrelated one-star repository of the same name on GitHub; see decision 0023)
Date: 2026-12-09

## Context
SPEC section 12 left the name open. Candidates: `cadflash`, `flashcad`, `cadloop`, `recad`,
`cadsnap`, `kerfsight`, `featurefall`, `stepwise-cad`. The name is in the package path, the CLI
and the trace `run_id`, so changing it late is cheap but not free.

## Options
1. Keep `cadflash`. Short, says "CAD" and "fast", reads well as a command.
2. `recad` / `cadsnap`: shorter, but very likely taken on PyPI or GitHub (not checked).
3. `stepwise-cad`: describes the loop, but long, and "STEP" is ambiguous with the file format.

## Decision
Keep `cadflash` as the name for all code and docs. Fallback order if it is taken at release
time: `cadloop`, then `stepwise-cad`. No rename work is done until the owner has checked
availability.

## Consequences
- Nothing changes in the repository now.
- The availability check (PyPI project name, GitHub org/repo name) is listed under owner approvals.
- If the fallback is needed, it is a mechanical rename of `src/cadflash`, the entry point and docs.
