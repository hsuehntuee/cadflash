# 0007. Exact geometry kernel: manifold3d for meshes and metrics, CadQuery only for STEP

Status: accepted (the CadQuery install part is proposed, awaiting owner approval)
Date: 2026-12-09

## Context
Without CadQuery, `model.stl` is a blocky voxel mesh and the only metric is voxel IoU against a
voxelised target. CadQuery is not installed and is a download of a few hundred MB.
`manifold3d` is already installed in the environment, is Apache-2.0, is a small wheel, and does
exact mesh booleans and 2D cross-section offsets; a difference of a box and a cylinder took
5.6 ms here (measured once, not a benchmark).

## Options
1. Wait for CadQuery. Blocks clean output and real metrics on a download.
2. Write our own polygon extrusion and boolean code. Large and fragile.
3. Use manifold3d as the exact kernel for everything that is a mesh: clean STL export, the
   target meshes of the benchmark, exact volume IoU, Chamfer. Keep CadQuery as the optional path
   to STEP.

## Decision
Option 3. New module `track_a/mesh_kernel.py` turns a program into a `manifold3d.Manifold`
(circle segments default 96). It is an optional dependency (`cadflash[mesh]`), imported lazily;
without it the blocky STL fallback stays. It must agree with the voxel executor: voxelised
kernel output versus executor grid, IoU >= 0.99 on every generator family.

## Consequences
- STL output becomes smooth and exact for every user who has manifold3d (a `pip install` of a
  few MB, versus a few hundred MB for CadQuery).
- The benchmark no longer scores the voxel kernel against itself.
- STEP still needs CadQuery; its install and the STEP smoke test stay on the approval list.
- We do not write our own STEP writer: boolean B-rep output is the hard part and OCCT already does it.
