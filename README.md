<div align="center">

# cadflash

### STL in. Editable CAD out. Watch every decision.

[![ci](https://github.com/hsuehntuee/cadflash/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hsuehntuee/cadflash/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![status](https://img.shields.io/badge/status-pre--release-orange)

[**Replay gallery**](https://hsuehntuee.github.io/cadflash/) · [Install](#install) · [Try it](#try-it) · [Results](#measured-numbers-m4) · [Video](docs/media/hero.mp4)

[![cadflash rebuilding a real STL (an Arduino case) feature by feature, then editing its hole diameter and notch width live](docs/media/hero.gif)](docs/media/hero.mp4)

<sub>

`thingi_65004.stl` (1,466 triangles, "Arduino Cases" by variador, CC0), one run on a laptop CPU: 14 loop steps in 7.0 s, 12 operations after the clean-up, exact IoU 0.982, 9.4 s end to end without STEP. Playback is slowed; the clock in the clip is the real one.

</sub>

| ✏️ Editable output | 💻 Runs locally | 📏 Honest numbers |
|:---:|:---:|:---:|
| CadQuery script with named parameters, STEP, OpenSCAD, exact STL, `params.json` | A laptop CPU: no LLM, no cloud, no model download | 28 of 40 real Thingi10K files at exact IoU ≥ 0.97, 22 clean, median 4.9 s ([M4 report](#measured-numbers-m4)); the rest say `approximate` |

</div>

```bash
python -m pip install "cadflash[mesh] @ https://github.com/hsuehntuee/cadflash/releases/download/v0.3.0a1/cadflash-0.3.0a1-py3-none-any.whl"
cadflash demo a --seed 0
cadflash ui cadflash_out/a-0/trace.jsonl   # replay the demo, then try your own STL
```

With your own file, run these commands in a new terminal.

```bash
cadflash convert part.stl -o out/         # program.json, params.json, model.py, model.scad, model.stl
cadflash ui out/trace.jsonl               # watch the run, drag a parameter, export again
```

<p align="center">
  <img src="docs/media/sketch.gif" width="480" alt="cadflash tracing a generated sketch into lines, arcs and circles">
</p>

<p align="center">
  <sub><b>Track B:</b> a photo or sketch of a flat part becomes a clean DXF (<code>cadflash sketch2dxf photo.png -o out/</code>); the clip is a generated sketch.</sub>
</p>

[Replay gallery](https://hsuehntuee.github.io/cadflash/) ([source](docs/gallery/index.html)) · [results](#measured-numbers-m4) · [video: MP4](docs/media/hero.mp4), [WebM](docs/media/hero.webm) · [provenance of the clips](docs/media/hero.json)

## Status and limits

[![ci](https://github.com/hsuehntuee/cadflash/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hsuehntuee/cadflash/actions/workflows/ci.yml)

> **Status: M4 preview (0.3.0a1).** Measured on 2026-12-12, on 40 mechanical STLs
> from Thingi10K that we chose ourselves: 28 come back with exact volume IoU of at least 0.97
> (median 0.978, median 7.5 operations), and 22 of those 28 are also free of countable defects.
> M3 had 24 and 21. **Read this with care.** On the 23 files we developed on the count did not
> move (16 before and after; the median rose from 0.978 to 0.982). On the 17 files held out it
> went from 9 to 12: three files moved from 0.966 to between 0.970 and 0.974. Those 17 files
> have now been run four times, and five of the six results that are not clean are among them.
> **What M4 changed for certain:** two runs of the same file give the same feature list
> (23 of 23 development files, also with the machine under load); before, the count itself
> moved between days. A cone, a countersink or a conical cap is one operation (`revolve`).
> **What it did not:** it is not faster. A file takes a median of 4.9 s on the day of the
> measurement. On that day the 23 development files took 108 s in all with the M3 code and
> 115 s with the M4 code; noisy scans take 1.5 times as long as before, dense ones 0.6 times.
> The accuracy the tool prints is the exact one and matched the benchmark on every part.
> On the same 40 files the closest open tool we know, mesh2cad 0.40.0, reaches IoU 0.97 on 38
> in a median of 52 s and writes a parametric script for 5; cadflash gives a feature list for
> all 40. The badge shows the CI run of `main`. The decisions come from a **non-learned
> search policy**. See the [benchmark table](#measured-numbers-m4).

cadflash runs a closed loop: **observe** the target and the current model, **decide** one geometry
operation, **execute** it in a fast voxel kernel, **verify** against the target, repeat. Every step
is written to an event trace that a browser viewer replays: regions scanned, features detected,
candidates, the chosen tool with its confidence, and the error map shrinking. It runs locally on
a laptop CPU, with no LLM and no cloud.

- **Track A**: STL/OBJ/PLY mesh to an editable program: a CadQuery script, an OpenSCAD file, a
  smooth exact STL (and STEP when CadQuery is installed).
- **Track B**: photo or sketch of a flat part to a clean DXF (lines, arcs, circles).

## Install

Use Python 3.10 to 3.12 in an activated virtual environment. The [GitHub preview](https://github.com/hsuehntuee/cadflash/releases/tag/v0.3.0a1) includes a wheel for Python 3.

```bash
python -m pip install "cadflash[mesh] @ https://github.com/hsuehntuee/cadflash/releases/download/v0.3.0a1/cadflash-0.3.0a1-py3-none-any.whl"
cadflash --version
```

For STEP export use `[mesh,cad]` in the command above. For sketch-to-DXF use `[mesh,sketch]`.
Run `cadflash ui` to open the local viewer. Drop a mesh into the viewer or use the CLI below.
Inspect the dimensions and the reported status before relying on a reconstruction.

### From source

```bash
git clone https://github.com/hsuehntuee/cadflash.git
cd cadflash
python -m pip install -e ".[mesh]"
```

Core dependencies: numpy, scipy, trimesh, fastapi, uvicorn. No dataset and no model download.
The package is not on PyPI; use the wheel or install from the source tree.

## Try it

```bash
cadflash convert part.stl -o out/         # Track A on a mesh file (any pose); a folder converts every mesh in it
cadflash convert part.stl -o out/ --no-step     # skip the STEP file (CadQuery import takes seconds)
cadflash edit out/ --list                 # the named parameters of the result
cadflash edit out/ --set hole_d=6.5 -o out2/    # change one and export again (names come from --list)
cadflash ui out/trace.jsonl               # replay it in the browser (http://127.0.0.1:8642), edit parameters live
cadflash ui                               # or drop a mesh or an image on the page
cadflash share out/trace.jsonl -o replay.html   # one self-contained HTML file, opens offline
cadflash sketch2dxf photo.png -o out/     # Track B (needs the [sketch] extra)
cadflash demo a --seed 0                  # generated part -> loop -> cadflash_out/a-0/
cadflash demo b --seed 0
cadflash ui examples/track_a_trace.jsonl  # a recorded trace, nothing to run
cadflash validate out/trace.jsonl
```

`python -m cadflash ...` works the same way. `convert` (the old name `mesh2cad` still works)
writes `program.json` (the operation list), `params.json` (named and shared parameters),
`model.py` (a CadQuery script that starts with those parameters), `model.scad` (OpenSCAD),
`model.stl` (exact, with the `[mesh]` extra), `model.step` (when CadQuery is installed),
`frame.json` (the rotation that straightened the input), `summary.json` and `trace.jsonl`.
`summary.json` carries the exact IoU of the written `model.stl` against the input, the status
(`converged` only at exact IoU 0.97 or more, otherwise `approximate`), a cleanliness report and
the regions the program does not explain.

Example, recorded with the M1 code (`cadflash mesh2cad rotated27.stl -o out/`: an 80 x 50 x 6 plate with four r = 3 holes,
a rib and an r = 8 cross hole, built with manifold3d and rotated by 27 degrees):

```
loaded rotated27.stl: 1072 triangles; aligned (normals, rotated 27.00 deg)
step  action                                          conf      iou  decide ms  exec ms
   0  add rect 80.0x50.0 on XY [-0.0..6.0]            0.23   0.7743       9.24     0.50
   1  add rect 50.0x30.0 on YZ [37.0..43.0]           0.20   0.9472       6.06     0.41
   2  hole r=8.0 on YZ thru                           0.20   0.9769       3.60     0.38
   3  hole r=3.0 on XY thru                           0.13   0.9828       3.20     0.43
   4  hole r=3.0 on XY thru                           0.14   0.9887       3.59     0.62
   5  hole r=3.0 on XY thru                           0.14   0.9943       2.92     0.53
   6  hole r=3.0 on XY thru                           0.18   1.0000       3.16     0.52
status=converged steps=7 iou=1.0000 | observe 25.6 ms, decide 31.8 ms, exec 3.4 ms, verify 4.9 ms, loop total 74.8 ms
```

The dimensions are the mesh's own (6 mm plate, r = 3 and r = 8 holes): planes and cylinders are
read from the mesh, and the voxel comparison only judges which candidate to keep.

## Measured numbers (M4)

Measured 2026-12-12 on the machine described below, one benchmark at a time, with 3 to 7% of
the CPU held by other programs. On this day the machine ran about half as fast as on the day
of the M3 table, so the times of the two tables are not comparable; the M3 code, run on the
same day, is given where a time matters. Definitions are in the M2 section below.

| Benchmark | Code | Success | Clean success | Median operations | Median IoU | Median time |
|---|---|---|---|---|---|---|
| 40 real meshes (`real_v0`) | M3 / M4 | 24/40 / 28/40 | 21/40 / 22/40 | 7.5 / 7.5 | 0.974 / 0.978 | 4.9 s |
| of these, 23 used during development | M3 / M4 | 15 or 16/23 / 16/23 | 14 or 15/23 / 15/23 | 7 / 7 | 0.980 / 0.982 | M3 code 5.0 s, M4 4.3 s |
| of these, 17 held out (run four times by now) | M3 / M4 | 9/17 / 12/17 | 6/17 / 7/17 | 8 / 8 | 0.970 / 0.972 | 5.1 s |
| generated, clean and rotated (`a_mesh_v2`, 96) | M4 | 96/96 | 96/96 | 4 | 1.000 | 0.9 to 1.5 s |
| generated, noisy, against the noise-free part (48) | M4 | 48/48 | 48/48 | 4 | 0.996 | M3 code 6.2 s, M4 9.5 s |
| generated, two bodies in one file (48) | M4 | 48/48 | 48/48 | 6 | 1.000 | 1.5 s |
| generated, one revolved feature (48, new) | M4 | 48/48 | 48/48 | 4 | 1.000 | 1.2 s |
| hand-built parts, held out, inside the operation set (30) | M4 | 30/30 | 30/30 | 3 | 0.999 (mean) | 1.1 to 1.6 s |
| the same, outside the operation set (14) | M3 / M4 | 7/14 / 10/14 | 6/14 / 8/14 | 6 / 4 | 0.95 / 0.97 (mean) | 1.7 to 2.2 s |

What this table does not say:

- 40 files are too few for a percentage. The 17 held-out files have been run four times; the
  three they gained sit at 0.9705, 0.9715 and 0.9736. A larger set has been asked for and is
  not there yet.
- Six of the 28 successes are not clean (sliver faces, untidy values, one extra body), five of
  them on held-out files.
- Two runs of the development files give the same 23 programs, also with four CPU-burning
  processes beside them. On noisy and dense generated parts the 20 s clock still cuts a report
  or finish stage in 11 of 384 runs; such a run says so, and may differ from the next.
- One held-out file got worse (0.937 to 0.877): a limit on counted work ended its search.
- One cold command takes a median of 2.2 s on 12 generated parts on this day, the same as the
  M3 code on this day.
- STEP and OpenSCAD output of all 40 real results and of 62 programs with a revolve were
  checked against the exact kernel: volume within 0.01% and 0.06%.
- mesh2cad (38/40, median IoU 0.9987, 52 s per file, M3 run) copies the surfaces and is much
  more accurate; cadflash gives a short feature list.

## Measured numbers (M3, kept for reference)

Measured 2026-12-11 on the machine described below, one benchmark at a time, with 10 to 25% of
the CPU held by other programs. Discussion: `docs/results/m3-report.md`; every table:
`docs/results/m3-numbers.md`. Definitions as in the M2 section below.

| Benchmark | Code | Success | Clean success | Median operations | Median IoU | Median time |
|---|---|---|---|---|---|---|
| 40 real meshes (`real_v0`) | M2 / M3 | 20/40 / 24/40 | 12/40 / 21/40 | 8.5 / 7.5 | 0.970 / 0.974 | 5.1 / 2.9 s |
| of these, 23 used during development | M2 / M3 | 11/23 / 15/23 | 7/23 / 15/23 | 9 / 7 | 0.969 / 0.980 | 5.5 / 3.0 s |
| of these, 17 held out | M2 / M3 | 9/17 / 9/17 | 5/17 / 6/17 | 8 / 8 | 0.971 / 0.970 | 3.9 / 2.9 s |
| generated, clean and rotated (`a_mesh_v2`, 96) | M3 | 96/96 | 96/96 | 4 | 1.000 | 0.55 s |
| generated, noisy, against the noise-free part (48) | M3 | 48/48 | 47/48 | 4 | 0.995 | 5.8 s |
| generated, two bodies in one file (48) | M2 / M3 | 0/48 / 48/48 | 0/48 / 47/48 | - / 6 | 0.500 / 1.000 | 0.7 / 0.8 s |
| hand-built parts, held out, inside the operation set (30) | M3 | 30/30 | 28/30 | 3 | 0.998 (mean) | 0.9 to 1.3 s |
| the same, outside the operation set (14) | M3 | 7/14 | 6/14 | 6 | 0.95 (mean) | 3.2 to 3.3 s |

What this table does not say:

- 40 files are too few for a percentage, and the 17 held-out files have now been run twice.
- A second run of the 23 development files gave 16/23 with 14 clean; eight files moved by up
  to 0.003 in IoU.
- One cold command takes a median of 1.6 s on 12 generated parts (1.1 to 2.5 s; M2: 1.2 s).
- Noisy and dense generated parts take 5 to 6 s in the median, and one noisy part ran 0.9 s
  past the 20 s time budget.
- STEP and OpenSCAD output of all 40 real results were checked against the exact kernel:
  volume within 0.03% and 0.14%.
- mesh2cad copies the surfaces and is much more accurate (38/40, median IoU 0.9987, 52 s per
  file); cadflash gives a short feature list and is faster.

## Measured numbers (M2, kept for reference)

Machine: laptop, Intel Core i9-13900H, Windows 11, Python 3.12, numpy 2.1; single-threaded CPU
search, GPU not used. Measured 2026-12-10, one benchmark at a time. Commands and discussion:
`docs/results/m2-report.md`; every table, per file and per variant:
`docs/results/m2-numbers.md` (generated by `tools/make_results.py` from the benchmark JSON).

Success = exact volume IoU of the written `model.stl` against the input of at least 0.97.
Clean success = success with no countable defect (redundant, tiny or sliver operations,
near-coincident faces, extra bodies). Time is one in-process call, STEP excluded.

| Benchmark | Code | Success | Clean success | Median operations | Median IoU | Median time |
|---|---|---|---|---|---|---|
| 40 real meshes (`real_v0`) | M1 | 8/40 | not measured | 12 | 0.938 | 0.3 s |
| 40 real meshes (`real_v0`) | M2 | 20/40 | 12/40 | 8.5 | 0.970 | 5.1 s |
| of these, 17 held out during development | M1 / M2 | 1/17 / 9/17 | - / 5/17 | - / 8 | - / 0.971 | - / 3.9 s |
| generated, clean and rotated (`a_mesh_v2`, 96) | M1 | 96/96 | 96/96 | 4 | 1.000 | 0.19 s |
| generated, clean and rotated (`a_mesh_v2`, 96) | M2 | 96/96 | 96/96 | 4 | 1.000 | 0.67 s |
| generated, noisy, against the noise-free part (48) | M1 / M2 | 42/48 / 48/48 | 25/48 / 45/48 | 4 | 0.987 / 0.993 | 0.5 s / 4.8 s |
| generated, two bodies in one file (48) | M1 / M2 | 46/48 / **0/48** | | | 0.999 / 0.500 | |
| hand-built parts the generator never makes, held out, inside the operation set (30) | M2 | 30/30 | 30/30 | 4 | 0.997 (mean) | 0.7 to 1.0 s |
| the same, outside the operation set (14) | M2 | 7/14 | 5/14 | 6 to 9 | 0.95 (mean) | 4 to 5 s |

What this table does not say:

- The 40 real meshes were picked by us from Thingi10K as "mechanical"; 40 is too few for a
  percentage. Attribution: `NOTICE`.
- The count at 0.97 is sensitive: 9 of the 20 real failures lie between 0.95 and 0.97.
- A two-body file is reported as `converged` after converting one body (a note is printed).
  This is wrong and is the first item of the next milestone.
- One cold command (`python -m cadflash convert part.stl -o out --no-step`) takes a median of
  1.2 s on 12 generated parts (0.8 to 2.3 s; M1: 3.5 s).
- STEP and OpenSCAD output were checked against the exact kernel on 62 generated and
  hand-written programs (volume within 0.01% and 0.06%), not yet on real results.

Baseline on the 23 development files (mesh2cad 0.40.0, default options, one cold command per
file): IoU 0.97 on 22/23, median IoU 0.9971, median 33 s, a parametric script for 5/23.
cadflash on the same files: 11/23, median IoU 0.9688, 5.5 s in-process, an operation list for
23/23 (median 9 operations). mesh2cad copies the surfaces and is much more accurate; cadflash
gives a short feature list and is faster.

Track B against potrace (potracer 0.0.4) on the synthetic sketches: potrace returns 52 to 84
entities per sketch where the truth has 9.2 and cadflash returns 9.2; Chamfer distance 0.56 to
0.59 mm against 0.04 to 0.11 mm.

## Measured numbers (M1, kept for reference)

Machine: laptop, Intel Core i9-13900H, Windows 11, Python 3.12, numpy 2.2; the search runs on
the CPU, single-threaded numpy; the GPU is not used. Measured 2026-12-09. Full report with
commands: `docs/results/m1-report.md`. JSON files are written under `cadflash_out/bench/`.

**Mesh benchmark `a_mesh_v1`** (`python bench/bench_mesh.py --seeds 8`): six part families x 8
seeds x 3 variants. The input is an exact mesh of a generated ground-truth program, written as
STL; `rotated` applies a random rotation; `noisy` subdivides twice and adds vertex noise of 0.1%
of the part diagonal. Success means exact volume IoU of the rebuilt program against the input
mesh of at least 0.97. Time is end to end (load, align, voxelise, loop, export) inside a warm
Python process.

| Variant | M0 code | M1: success | M1: median time (p90) | M1: mean / min IoU | steps / ground-truth ops |
|---|---|---|---|---|---|
| clean | 9/48 | 48/48 | 239 ms (343) | 0.9989 / 0.9906 | 4.19 / 4.46 |
| rotated | 0/48 | 48/48 | 233 ms (343) | 0.9988 / 0.9906 | 4.19 / 4.46 |
| noisy | 5/48 | 33/48 | 585 ms (1,854) | 0.9720 / 0.9086 | 4.58 / 4.46 |
| overall | 14/144 (10%) | 129/144 (90%) | 278 ms | | |

What this table does not say:

- The parts come from the same six families the search was developed on (on other seeds).
- 36 of the 48 clean parts reach IoU 0.999. In the others a feature is approximated: for
  example a filleted plate comes back as a polygon outline, and still counts as a success.
- Against the noise-free ground truth, 40 of 48 noisy parts reach 0.97.
- One cold command (`python -m cadflash mesh2cad ...`) takes 3.2 to 3.5 s on this machine; about
  3 s of that is Python imports. The times above apply to a running process (the viewer
  server, a script that converts several files).

**Out-of-family probe** (`python bench/bench_ood.py`): 14 hand-built parts that the generator
never produces, each clean and rotated. It is a probe, not a benchmark: the parts were picked
by us.

| Group | Success (IoU >= 0.97) | IoU >= 0.999 | Median time |
|---|---|---|---|
| 8 shapes the operation set can express (U-channel, enclosure, hex standoff, heatsink, ...) | 16/16 | 8/16 | 293 to 326 ms |
| 6 shapes it cannot (chamfers, countersinks, tapered knob, 3D rounding, angled hole, gear) | 8/12 | 0/12 | 578 to 637 ms |

Outside the operation set the loop returns an approximation; some of the "successes" in the
second row replace a feature by something else of similar volume (an angled hole by a
parallelogram cut). Decision 0020 tightens the scoring for the next milestone.

**Loop on synthetic voxel targets** (`python bench/bench_a.py --seeds 8`): mean / min IoU
0.9988 / 0.9944; observe 4.9 ms and decide 5.7 ms per step (median); whole loop 77.8 ms per part
(M0: 164 ms). On a hot laptop the same run has measured up to 120 ms.

**Track B** (`python bench/bench_b.py --seeds 8 --levels 0 1 2 3`, synthetic drawings): entity
F1 at degradation levels 0 / 1 / 2 / 3 = 1.000 / 1.000 / 0.967 / 0.940 (M0: 0.997 / 0.993 /
0.881 / 0.726); all loops closed in 100% / 100% / 99.3% / 98.3% of parts; median 126 ms per part
at level 1. A Hough-transform baseline on the same images scores F1 0.65 / 0.55 / 0.47 / 0.47.
A sheet of paper photographed in perspective is rectified first (`--rectify auto --paper a4`).
No real photo has been measured.

## How it works

- `cadflash.core`: action DSL (`Action`, `OpRegistry`), the event trace (`TraceWriter`, schema v1,
  JSONL), the `Env` and `Policy` interfaces, and `run_loop`. numpy and the standard library only.
- `cadflash.track_a`:
  - front end: load and repair, pose alignment from face normals (`align.py`), voxelisation that
    tolerates missing faces (`voxelize.py`), planes and cylinders read from the mesh
    (`mesh_hints.py`);
  - operations `extrude` (rect, circle, polygon up to 16 points, concave allowed; on XY, XZ, YZ;
    add or cut), `hole`, `fillet` (rounds the profile corners of an earlier extrude), `stop`;
  - a numpy voxel executor with prefix caching and the `GreedyResidualPolicy` search, with
    optional lookahead (`--beam`, `--depth`);
  - an exact mesh kernel on manifold3d (`mesh_kernel.py`) for the smooth STL and exact metrics;
  - CadQuery and OpenSCAD code generation.
- `cadflash.track_b`: preprocessing and perspective rectification, contour tracing, line / arc /
  circle fitting, snapping (tangent, concentric, equal radius, closing), DXF output with an audit.
- `cadflash.model`: `ActionCodec`, `TinyRSP` (3D CNN encoder + 2-layer transformer decoder) and
  `NeuralPolicy`. Untrained; with random weights it falls back to the search on nearly every step.
- `cadflash.ui`: a FastAPI server bound to 127.0.0.1 and a static page with our own WebGL2
  renderer. No build step, no external script, no network request; `cadflash share` packs the
  viewer and one trace into a single HTML file.

The search, per step: group consecutive layers of the missing/extra residual into slabs along
each axis; fit circle, axis-aligned rect, rotated rect and polygon to each slab's components;
add candidates read directly from the mesh's planes and cylinders; measure the exact IoU gain of
the best candidates with the voxel kernel; refine the winner's numbers and snap them to the
mesh's own planes and radii; try fillets when nothing else helps; stop when no candidate gains
more than 0.002.

## Limitations (M4)

- Prismatic parts with sketch planes on the three principal planes (after alignment), plus
  one revolved kind: a straight-segment profile turned about a principal axis (cone,
  countersink, conical cap). No 3D fillets on arbitrary edges, shells, patterns, angled planes
  or free-form surfaces. Such features are approximated; `summary.json` lists the unexplained
  regions with their volume and kind.
- 12 of the 40 real meshes do not reach exact IoU 0.97, and 6 of the 28 that do carry sliver
  faces, untidy values or an extra body.
- Seconds per file, more on noisy and dense meshes; every run has a 20 s time budget and says
  when it was cut. A run cut by the clock may differ from the next run of the same file.
- The recovered program is a valid construction, not the designer's feature tree.
- The parameter names are generic (`hole_1_d`); sharing is detected for equal holes, depths,
  bolt circles, rows and mirror pairs only.
- The numbers rest on 40 files we chose, 17 of them held out and run four times.
- Not on PyPI. Preview builds are available on GitHub Releases.
- Track B is unchanged since M1 and measured on synthetic drawings only.
- The learned ranker (`cadflash learn --ranker`) is an experiment: it did not reduce time and
  it lowered success on noisy parts. The neural policy stub is untrained.

## Tests

```bash
python -m pytest -q
```

## License

Apache-2.0. See `LICENSE`.
