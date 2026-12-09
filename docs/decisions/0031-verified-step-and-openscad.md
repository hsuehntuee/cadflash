# 0031. STEP and OpenSCAD become verified outputs; STEP leaves the timed path

Status: accepted (amends decisions 0007 and 0014)
Date: 2026-12-09

## Context
Until now `model.py` had never been executed and `model.scad` had never been rendered. CadQuery
2.8.0 and OpenSCAD are now installed. The first run with CadQuery present wrote a STEP file and
showed a cost: the default export took about 4,000 ms per part instead of about 60 ms, because
`export_program` imports CadQuery and runs OCP booleans whenever CadQuery can be imported.

## Options
1. Keep STEP in the default path and accept seconds per part.
2. Make STEP opt-in (`--step`).
3. Keep STEP on by default when CadQuery is installed, but run it after the result is printed,
   time it separately, and never count it in the headline time.

## Decision
Option 3, with these rules.

1. **Timing.** `summary.json` gets `step_ms` (CadQuery import plus build plus write), separate from
   `export_ms`. The headline time (decision 0025) is "file in, program, script and exact STL
   out" and excludes `step_ms`; wherever the headline is printed, the STEP time is printed next
   to it. `--no-step` skips STEP; batch mode imports CadQuery once.
2. **Verification, STEP.** Tests (skipped only when CadQuery is missing) execute the generated
   `model.py` for every operation kind and for the benchmark parts, check that the result is
   one valid solid, read the written STEP back, and compare its volume with the manifold3d
   kernel: relative difference at most 0.1% (the kernel uses polygonal circles, so the limit is
   relative to the kernel volume at 256 segments, not zero). Failures are fixed in the
   generator, not in the test.
3. **Verification, OpenSCAD.** Tests render `model.scad` to STL with the OpenSCAD binary and
   compare the volume with the kernel: at most 0.5%. The binary is found through the environment
   variable `CADFLASH_OPENSCAD`, then `PATH`, then the standard install locations of each
   platform; the tests skip with a clear reason when it is not found. No path of the
   development machine is written into the repository.
4. **Labels.** "experimental" is removed from the OpenSCAD export, and "untested" from STEP,
   only when these tests pass on the merged tree; the README then states the measured agreement.
5. **Edited programs** (decision 0027) are exported through the same code, so an edited part
   also gets a verified STEP.
6. **Parameters first.** `model.py` and `model.scad` start with the named parameters of
   decision 0027 (one line each, shared values once), so that the script is the same
   "editable" object the viewer shows.

## Consequences
- The M1 headline (239 ms) stays comparable: it never included STEP.
- CI runs the STEP tests on Linux and Windows with the `[cad]` extra in one job of the matrix;
  OpenSCAD tests run only where the binary exists (the Linux job installs it from the
  distribution's package manager; decision 0033).
