# 0030. External baselines: mesh2cad and potracer

Status: accepted
Date: 2026-12-09

## Context
Two external tools are installed for comparison: `mesh2cad` 0.40.0 (MIT) and `potracer` 0.0.4
(GPL). SPEC 1.3 described mesh2cad as "rule-based primitive fitting, fast but brittle and
feature-less". That sentence was written from a prior-art search and was never checked. The
installed package writes STEP, CadQuery, OpenSCAD and FreeCAD output, has modules for patterns,
slots, sweeps and parameters, and ships an MCP server. It is a direct competitor on Track A, not
a strawman. Our `cadflash mesh2cad` subcommand also carries its name.

## Options
1. Keep the SPEC sentence and compare only where we win.
2. Run mesh2cad on exactly the same inputs under the same scoring, publish every column
   including the ones we lose, and correct the SPEC.
3. Drop the comparison.

## Decision
Option 2.

- **Protocol.** `bench/baselines/run_mesh2cad.py` runs the `mesh2cad` command line in a separate
  process per part (default options; its version is recorded in the JSON), with a timeout. Its
  STEP or script output is tessellated with CadQuery and scored by the same functions as
  cadflash: exact volume IoU against the input, surface distance, the cleanliness measures of
  decision 0025 where they apply (solid count, smallest feature, sliver faces), wall time of the
  cold command, and whether an output was produced at all. Both tools are timed as cold
  commands and, for cadflash, also in-process; the table says which is which.
- **What is compared.** Both benchmarks: the generated meshes (`a_mesh_v2`) and the real meshes
  (`real_v0`). "Editable" is compared by facts that can be counted: number of operations or
  parameters in the output script and whether a hole is a hole (a parameter with a diameter),
  not by adjectives.
- **Wording.** SPEC 1.3 is corrected: mesh2cad is described by what it does, and the difference
  we claim is the one we can show (closed loop with a per-step trace and viewer, accuracy-guarded
  clean-up, measured numbers on the same parts). If mesh2cad wins a column, the README says so.
- **GPL isolation.** `potracer` is never imported by anything under `src/`. It is used only by
  `bench/baselines/run_potrace.py`, a separate script started as its own process by
  `bench/bench_b.py --potrace`; it reads a PNG and writes JSON. It is not a dependency or an
  extra of the package. A test greps `src/` for `potrace` imports.
- **mesh2cad isolation.** MIT, so there is no licence problem, but it is also never imported from
  `src/`: a baseline must not become a dependency. No code is copied from either tool.
- **Our command name.** The Track A command becomes `cadflash convert` (decision 0032);
  `cadflash mesh2cad` stays as an alias so existing commands and traces keep working.

## Consequences
- A benchmark table may now show cadflash losing. That is acceptable and more useful than no table.
- The baselines are optional: the benchmark prints "baseline not installed" and continues.
- CI does not install either baseline.
