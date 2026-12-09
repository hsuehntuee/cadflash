# 0004. Headline metric

Status: accepted
Date: 2026-12-09

## Context
The SPEC wanted to quote per-step decision latency ("milliseconds"). Measured: the search
decides in 9.8 ms median (p90 58.5 ms) and scans in 16.6 ms; one synthetic part takes 164 ms
median for the whole loop. A per-step number hides the costs a user feels (load, voxelise,
export) and invites the reply "but the whole thing takes a second".

## Options
1. `decide_ms` per step. Smallest number, least honest.
2. End-to-end wall time per part (file in, program out), with a quality bar.
3. Quality only (IoU / Chamfer), like the research papers.

## Decision
The headline is a pair, always quoted together and always from the mesh benchmark
(`bench/bench_mesh.py`, decision 0013), never from voxel-kernel targets:

- **success rate**: fraction of benchmark meshes rebuilt with exact volume IoU >= 0.97 against
  the input mesh, and
- **median end-to-end time per part** on the reference laptop CPU (load + align + voxelise +
  loop + export of script and STL).

Secondary numbers, shown in a table under it: mean steps versus ground-truth operations,
Chamfer distance, and the four per-step latencies. `decide_ms` may be quoted only next to the total.

## Consequences
- The README "Measured numbers" section is rebuilt around the mesh benchmark after M1.
- Speed work is judged on time per part, so one-off costs (scan caching, voxelisation, export)
  matter as much as the decision step.
- No sentence may say "milliseconds per decision" unless p90, not just the median, is under 10 ms.
