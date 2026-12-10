# 0038. Multi-body files: the whole file is one target and one program

Status: accepted (amends decision 0035 item 8 and decision 0032)
Date: 2026-12-10

## Context
M2 converts the largest body of a file by default and scores itself against that body:
`a_mesh_v2` `multi` fell from 46/48 (M1 code) to 0/48, with 48 runs saying `converged` at a
whole-file IoU of 0.5. Decision 0035 item 8 fixed the principle (never `converged` on one body
of several) and sketched per-body runs concatenated into one program with a `body` tag per
operation. The M1 code reached 46/48 without any of that: it treated the file as one target.
All 23 real dev files have one body (`bench/surface_shares.py`).

## Options
1. Per-body runs, one program with `body` tags. Cuts cannot touch another body. Needs a new
   program semantics in the executor, the kernel, both code generators, STEP, the parameter
   table, the editor and the viewer.
2. The whole file as one target, one program, no tags (the M1 behaviour), with exact
   acceptance against the whole file. A cut meant for one body that would damage another is
   judged against the whole file and loses.
3. Keep `largest` and only change the status to `partial`.

## Decision
Option 2, with option 3's status for the cases that leave bodies out.
1. `--body whole` is the default: up to 8 bodies are one target. With more than 8, the 8
   largest are converted and the status is `partial`.
2. `--body largest` stays; on a file with several bodies its status is `partial`.
   `--body each` is the M2 `all` (one folder per body); `all` remains as an alias.
3. `exact_iou` in `summary.json` is always against the whole file as loaded. When bodies were
   left out, `exact_iou_converted` gives the IoU against the converted bodies.
   `bodies: {"n", "converted", "mode", "dropped_small"}` is always present.
4. Debris (bodies far below `min_feature`) may be left out of the search target, and is
   counted in `dropped_small`; it is never left out of the score.
5. The cleanliness count of extra bodies compares against the number of bodies of the target.

## Consequences
- No change to the program format, the kernel or the exports.
- Target: `multi` at least 44/48 and no `converged` with a body missing.
- If cuts across bodies turn out to cost successes (`multi` below 44/48 for that reason),
  option 1 is the fallback, in M4.
