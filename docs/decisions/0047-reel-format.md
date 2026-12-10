# 0047. The reel: a compact, derived file for the showcase

Status: accepted
Date: 2026-12-11

## Context
A real file's `trace.jsonl` is 22 to 33 MB (two or three 160^3 voxel grids per step). The
example traces had to stay under 1 MB, which is why only generated parts are in `examples/`.
A gallery of several real parts in one HTML file needs well under 1 MB per part. The showcase
also needs things a trace does not carry: a ghost solid per candidate, a smooth solid per step,
a residual value per point of the target surface, a few edited solids.

## Options
1. Change trace schema v1 (smaller grids, meshes in the events). Touches the loop, the
   benchmarks' traces and every stored trace.
2. Let the page derive everything from the trace. The page would need a boolean kernel in
   JavaScript, and the 30 MB stays.
3. A second, derived file written after the run from the run folder, by the code that already
   exists in Python.

## Decision
Option 3: `reel` version 1, JSON, built by `cadflash.ui.reel.build_reel(run_dir)`.
Trace schema v1 is unchanged. Full field list: `docs/plan-demo.md` section 5.

What is copied and what is derived, and from what:

| In the reel | Source | Derived how |
|---|---|---|
| step order, labels, confidence, score, the four times per step, loop IoU | trace events | copied |
| scan regions (boxes) | `observe.scan` | copied, largest 16 |
| candidates (up to 6 per step, the chosen one always) | `decision.candidates` | copied |
| ghost solid of a candidate | the candidate's action | the exact kernel builds the tool solid of that one action |
| solid after step k | the actions of `exec.applied` 0..k | the exact kernel executes the same actions; the loop itself worked on voxels, and the page says "drawn with the exact kernel" |
| residual heat on the target after step k | the `missing` and `extra` grids of `verify.metrics` | share of error voxels within 3 voxels of each surface point, one byte per point |
| final program, parameters, exact IoU, clean-up, written files | `program.json`, `params.json`, `summary.json`, the folder | copied |
| edit stops | the final program and the parameter table | `apply_params` and the exact kernel, 16 stops per parameter, time of each recorded |

Rules:
1. Nothing in a reel is invented: a field is either copied or computed by the rule above from
   the run folder. `validate_reel` checks structure; a test rebuilds one step's solid and
   compares volumes.
2. A reel carries no absolute path, no user name, no machine name beyond CPU model and OS.
3. Size targets, gzip plus base64 as embedded: real file up to 900 KB, generated part up to
   250 KB. The builder prints the size and fails over 1.5 MB unless `--allow-large`.
4. A sketch run needs no derivation: its reel is the trace events (about 400 KB) with paths
   reduced to file names, wrapped as `{"reel": 1, "kind": "sketch", ...}`.
5. Reels are data for the showcase, not a second interchange format; the version number exists
   so that an old gallery page fails with a clear message.

## Consequences
- Building a reel needs manifold3d (the `[mesh]` extra). Without it the builder stops with one
  line that says so.
- The solids on screen during the loop are exact, while the loop judged on voxels; the IoU
  shown during the loop is the loop's own and is labelled, and the exact figure replaces it at
  the end (decision 0049).
- A reel is tied to the code that wrote the run. It is rebuilt, not migrated.
