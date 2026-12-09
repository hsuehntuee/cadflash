# cadflash

Rebuild editable CAD step by step, and watch every decision.

cadflash runs a closed loop: **observe** the target and the current model, **decide** one geometry
operation, **execute** it in a fast voxel kernel, **verify** against the target, repeat. Every step
is written to an event trace that a browser viewer replays: regions scanned, features detected,
candidates, the chosen tool with its confidence, and the error map shrinking.

- **Track A**: STL/OBJ/PLY mesh to an editable CadQuery script (and STEP when CadQuery is installed).
- **Track B**: photo or sketch of a flat part to a clean DXF (lines, arcs, circles).

> **Status: M0.** The loop, both tracks, the trace format and a basic viewer work end to end on
> procedurally generated parts. The decisions come from a **non-learned search policy**. A tiny
> decision network (`TinyRSP`, about 1.06M parameters) exists only as an **untrained stub**;
> nothing is trained yet. Real-world STLs and photos are M1. See `SPEC.md` for the plan.

## Install

```bash
git clone <this repo> && cd cadflash
python -m venv .venv
.venv/Scripts/python -m pip install -e .          # Windows; use .venv/bin/python on Linux/macOS
# optional extras
pip install -e ".[sketch]"   # Track B: opencv-python-headless, ezdxf
pip install -e ".[cad]"      # exact STEP/STL export through CadQuery
pip install -e ".[model]"    # torch, for the neural-stub policy
pip install -e ".[dev]"      # pytest, ruff
```

Core dependencies: numpy, scipy, trimesh, fastapi, uvicorn. No dataset and no model download;
all inputs are generated procedurally.

## Try it

```bash
cadflash demo a --seed 0                 # generated part -> loop -> cadflash_out/a-0/
cadflash ui cadflash_out/a-0/trace.jsonl # replay it in the browser (http://127.0.0.1:8642)
cadflash mesh2cad cadflash_out/a-0/model.stl -o cadflash_out/m   # Track A on a mesh file
cadflash demo b --seed 0                 # Track B (needs the [sketch] extra)
cadflash demo all --policy neural-stub   # untrained network + search fallback
cadflash gen a --n 6 --out cadflash_out/gen
cadflash validate cadflash_out/a-0/trace.jsonl
```

`python -m cadflash ...` works the same way. `cadflash demo a` writes `trace.jsonl`,
`program.json` (the operation list), `model.py` (a CadQuery script with named parameters) and
`model.stl`. Without CadQuery the STL is the voxel (blocky) mesh and STEP is skipped; the trace
records that.

Example output (`cadflash demo a --seed 0`, plate with holes):

```
step  action                                          conf      iou  decide ms  exec ms
   0  add rect 92.5x77.1 on XY [0.1..9.4]             0.22   0.9827       8.00     0.41
   1  hole r=4.4 on XY thru                           0.10   0.9913       2.20     0.37
   2  hole r=4.4 on XY thru                           0.16   1.0000       2.09     0.46
status=converged steps=3 iou=0.9986 | observe 16.4 ms, decide 12.3 ms, exec 1.2 ms, verify 2.1 ms, loop total 37.1 ms
```

The final IoU (0.9986) is lower than the last step's because parameters are snapped to round
millimetre values before export (the snap may cost at most 0.002 IoU).

## Measured numbers (M0, synthetic parts only)

Machine: laptop, Intel Core i9-13900H, NVIDIA RTX 4050 Laptop GPU (6 GB), Windows 11,
Python 3.12, numpy 2.2. The search policy runs on the CPU, single-threaded numpy.
Command: `python bench/bench_a.py --seeds 4` (6 families x 4 seeds, 64^3 voxels, stop at
IoU 0.998 or when no candidate gains more than 0.002).

| Family | mean IoU | min IoU | steps | ground-truth ops |
|---|---|---|---|---|
| plate_holes | 0.9990 | 0.9984 | 3.5 | 3.5 |
| plate_slot_rounded | 0.9988 | 0.9980 | 3.0 | 5.0 |
| l_bracket | 0.9980 | 0.9976 | 4.8 | 4.0 |
| stepped_block | 0.9997 | 0.9987 | 3.8 | 3.0 |
| flange | 0.9976 | 0.9944 | 8.0 | 7.0 |
| block_pocket_boss | 0.9997 | 0.9994 | 3.2 | 3.5 |
| all | 0.9988 | 0.9944 | | |

IoU is voxel IoU at 64^3 against a target that the same voxel kernel produced, so it is an easy,
in-distribution benchmark. It says the loop works; it does not say anything about real STLs yet.

| Latency (same run) | median |
|---|---|
| observe (scan residual into slabs) per step | 15.9 ms |
| decide (fit, verify 12 candidates, refine) per step | 10.1 ms (p90 53.8 ms; fillet steps replay the program) |
| execute one op (extrude / hole / fillet replay) | 0.34 / 0.28 / 0.82 ms |
| whole loop per part | 183 ms (max 496 ms) |
| voxelise a mesh at 64^3: 12 / 20,480 / 81,920 triangles | 6.4 / 21.2 / 54.0 ms |
| TinyRSP forward pass, untrained, fp16 on the RTX 4050 | about 16 ms per step |

So today the honest headline is "a whole part in about 0.2 s on a laptop CPU", not "milliseconds
per decision": the search policy's scan and decide take 10 to 50 ms per step. Making the
decision step a few milliseconds is the job of the learned policy (M2), and it is not done.

## How it works

- `cadflash.core`: action DSL (`Action`, `OpRegistry`), the event trace (`TraceWriter`, schema v1,
  JSONL), the `Env` and `Policy` interfaces, and `run_loop`. numpy and the standard library only.
- `cadflash.track_a`: ops `extrude` (rect / circle / polygon profiles on XY, XZ, YZ, add or cut),
  `hole`, `fillet` (rounds the profile corners of an earlier extrude), `stop`; a numpy voxel
  executor with prefix caching; a dependency-free mesh voxeliser (ray parity along Z); the
  `GreedyResidualPolicy` search; a generator with 6 part families; CadQuery code generation.
- `cadflash.model`: `ActionCodec` (actions to 12 numeric slots of 256 bins), `TinyRSP` (3D CNN
  encoder + 2-layer transformer decoder with 16 queries), and `NeuralPolicy`, which proposes
  candidates in one forward pass, verifies the top 4 with the voxel kernel and falls back to the
  search policy when none helps. With random weights it falls back on nearly every step.
- `cadflash.ui`: a FastAPI server and a static three.js page (no build step).

The search policy, per step: group consecutive layers of the missing/extra residual into slabs
along each axis; fit circle, axis-aligned rect, rotated rect and convex polygon to each slab's
components; propose extrude-add for missing material and extrude-cut or hole for extra material;
measure the exact IoU gain of the top 12 with the voxel kernel; refine the winner's numbers by
coordinate descent (1, 1/2, 1/4 voxel); try fillets when nothing else helps; stop when no
candidate gains more than 0.002.

## Limitations (M0)

- Only prismatic parts with sketch planes on the three principal planes. No revolve, chamfer,
  3D fillets, shells, patterns or angled planes. The mesh is assumed axis-aligned.
- 64^3 voxels: details below about 1/60 of the part size are lost. Dimensions are accurate to
  about half a voxel before snapping.
- The recovered program is a valid construction, not the designer's feature tree. An L-shaped
  body may come out as two boxes; a hole may be cut in two parts if it was cut before a boss.
- Only tested on generated parts. Real STLs (noise, tessellation, misalignment) are M1.
- Without CadQuery there is no STEP file, and `model.stl` is the blocky voxel mesh.
- The viewer loads three.js from the jsDelivr CDN (three 0.170.0); it needs a network connection
  and must be served (`cadflash ui`), not opened as a file.
- The neural policy is untrained. The codec cannot encode polygons with more than 5 points or
  rounded polygons.

## Tests

```bash
python -m pytest -q
```

## License

Apache-2.0. See `LICENSE`.
