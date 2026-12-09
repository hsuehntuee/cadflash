# cadflash

Rebuild editable CAD step by step, and watch every decision.

cadflash runs a closed loop: **observe** the target and the current model, **decide** one geometry
operation, **execute** it in a fast voxel kernel, **verify** against the target, repeat. Every step
is written to an event trace that a browser viewer replays: regions scanned, features detected,
candidates, the chosen tool with its confidence, and the error map shrinking. It runs locally on
a laptop CPU, with no LLM and no cloud.

![cadflash rebuilding an L-bracket from a mesh, then a sketch](docs/media/hero.gif)

- **Track A**: STL/OBJ/PLY mesh to an editable program: a CadQuery script, an OpenSCAD file, a
  smooth exact STL (and STEP when CadQuery is installed).
- **Track B**: photo or sketch of a flat part to a clean DXF (lines, arcs, circles).

> **Status: M1 (0.1.0.dev0).** On prismatic mechanical meshes that we build ourselves, in any
> pose, the loop rebuilds every benchmark part (96 of 96, three quarters of them to IoU 0.999)
> in about a quarter of a second inside a running process. Not yet true or not yet tested: real downloaded STLs, noisy scans (69% success),
> shapes outside the operation set (revolve, chamfer, countersink), STEP output (the CadQuery
> script has never been executed), and one cold command takes about 3 s because of imports.
> The decisions come from a **non-learned search policy**. A small network (`TinyRSP`) exists
> only as an **untrained stub**. Plans and decisions: `docs/plan-next.md`, `docs/decisions/`.

## Install

```bash
git clone <this repo> && cd cadflash
python -m venv .venv
.venv/Scripts/python -m pip install -e .          # Windows; use .venv/bin/python on Linux/macOS
# optional extras
pip install -e ".[mesh]"     # manifold3d: exact smooth STL and exact metrics (recommended)
pip install -e ".[sketch]"   # Track B: opencv-python-headless, ezdxf
pip install -e ".[cad]"      # CadQuery, for STEP (untested so far, see Limitations)
pip install -e ".[model]"    # torch, for the neural-stub policy
pip install -e ".[dev]"      # pytest, ruff
```

Core dependencies: numpy, scipy, trimesh, fastapi, uvicorn. No dataset and no model download.
The package has not been built as a wheel or published yet; install from the source tree.

## Try it

```bash
cadflash mesh2cad part.stl -o out/        # Track A on a mesh file (any pose)
cadflash ui out/trace.jsonl               # replay it in the browser (http://127.0.0.1:8642)
cadflash ui                               # or drop a mesh or an image on the page
cadflash share out/trace.jsonl -o replay.html   # one self-contained HTML file, opens offline
cadflash sketch2dxf photo.png -o out/     # Track B (needs the [sketch] extra)
cadflash demo a --seed 0                  # generated part -> loop -> cadflash_out/a-0/
cadflash demo b --seed 0
cadflash ui examples/track_a_trace.jsonl  # a recorded trace, nothing to run
cadflash validate out/trace.jsonl
```

`python -m cadflash ...` works the same way. `mesh2cad` writes `program.json` (the operation
list), `model.py` (a CadQuery script with named parameters), `model.scad` (OpenSCAD,
experimental), `model.stl` (exact and smooth with the `[mesh]` extra, otherwise the blocky voxel
mesh), `frame.json` (the rotation that straightened the input), `summary.json` and `trace.jsonl`.

Example (`cadflash mesh2cad rotated27.stl -o out/`: an 80 x 50 x 6 plate with four r = 3 holes,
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

## Measured numbers (M1)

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

## Limitations (M1)

- Only prismatic parts with sketch planes on the three principal planes (after alignment). No
  revolve, chamfer, countersink or counterbore, 3D fillets, shells, patterns or angled planes.
  Such features are approximated or left out, and the result does not yet say which.
- Tested only on meshes we built (generator families and 14 hand-built parts). No real
  downloaded STL has been run.
- Noisy meshes: 33/48 at the benchmark's noise level. Fillets are often not recovered from a
  mesh (the outline becomes a polygon).
- The recovered program is a valid construction, not the designer's feature tree. Crossing holes
  can come out as several operations, and a symmetric part can give a different program in a
  different pose.
- 64^3 voxels decide which candidate wins: details below about 1/60 of the part size are lost,
  even though the dimensions of what is found come from the mesh.
- `model.py` has only been compiled, never executed; no STEP file has been produced or checked.
  `model.scad` has never been rendered by OpenSCAD. Both need tools that are not installed here.
- One cold command is dominated by about 3 s of imports.
- Track B is measured on synthetic drawings only; arc radii at the hardest level are within 3%
  for 76% of arcs.
- The neural policy is untrained. Its codec cannot encode polygons with more than 5 points or
  rounded polygons.

## Tests

```bash
python -m pytest -q
```

## License

Apache-2.0. See `LICENSE`.
