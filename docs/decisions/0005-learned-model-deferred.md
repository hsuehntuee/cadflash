# 0005. Learned policy: deferred to M2, with an entry gate

Status: accepted
Date: 2026-12-09

## Context
`TinyRSP` is an untrained 1.06M-parameter stub. Its 64^3 3D-CNN forward pass costs about 16 ms on
the RTX 4050 (measured in M0), more than the search's decide step. The codec cannot encode
polygons with more than 5 points or rounded corners. There is no benchmark yet on which the
search fails in a way a network could fix; on voxel-kernel targets the search already reaches
mean IoU 0.9988.

## Options
1. Train now on the 4050 as an M1 package. Produces a model that, at best, matches a search that
   is about to change, on a benchmark that is too easy.
2. Defer; first make the search as strong and fast as it can be on real meshes, build the mesh
   benchmark, then train a model against the measured failure cases.
3. Drop the model entirely.

## Decision
Option 2. The model is not an M1 package. It enters M2 only for jobs the search measurably does
badly at after M1 (expected: noisy scans, ranking candidates to cut executor calls, proposing
profiles the fitters cannot). Entry gate for shipping any weights: at equal or better benchmark
success rate, lower median time per part than the search, measured on the 4050.

Design notes recorded now so they are not lost:
- Input should probably not be a 64^3 grid. Six orthographic depth maps of target and current
  (2.5D, 64x64) go through a 2D CNN and should cost a few milliseconds [estimate, unmeasured].
- The codec must cover the M1 DSL (polygons up to 16 points, `corner_r`) before any training.
- Training on the remote 5090 needs owner approval; a reduced run must work on the 4050.

## Consequences
- `src/cadflash/model/` is frozen in M1 (its tests must keep passing).
- README keeps saying the network is an untrained stub.
- The JEPA-style latent predictor stays an M3 ablation (SPEC 3.5), unchanged.
