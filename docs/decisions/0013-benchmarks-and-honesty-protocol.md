# 0013. Benchmarks and the rules for quoting numbers

Status: accepted
Date: 2026-12-09

## Context
M0 numbers come from targets the voxel kernel itself produced, on four seeds per family. That
shows the loop runs; it cannot support a public claim.

## Decision
1. **Mesh benchmark `a_mesh_v1`** (`bench/bench_mesh.py`): the six generator families, exact
   target meshes built by the manifold3d kernel from ground-truth programs, in three variants:
   `clean`; `rotated` (random rotation, seeded); `noisy` (two subdivisions, Gaussian vertex noise
   with sigma 0.1% of the part diagonal). Scored with exact volume IoU and Chamfer against the
   input mesh, steps versus ground-truth operations, and end-to-end wall time.
2. **Synthetic benchmarks** (`bench/bench_a.py`, `bench/bench_b.py`) stay as regression checks.
3. **Seeds**: development and tuning use seeds 100 and above. Reported numbers use seeds 0 to 7
   per family. No code may branch on a seed or a family name.
4. **Every benchmark writes a JSON file** under `cadflash_out/bench/` with the rows, the machine
   string, the git commit if available, and the date. A number may appear in README or SPEC only
   if such a file produced it; estimates are marked `[E]`.
5. **Each M1 package writes `docs/results/m1-<package>.md`** with before/after tables, the exact
   commands, and what did not work.
6. Baselines measured on 2026-12-09 (M0 code, this laptop) are recorded in `docs/plan-m1.md`.

## Consequences
- The README's numbers section is rewritten by the lead after M1 from the JSON files.
- External baselines (mesh2cad, CAD-Recode, Potrace) and real STL/photo sets need downloads and
  wait for owner approval; until then the README says the benchmark is synthetic meshes.
