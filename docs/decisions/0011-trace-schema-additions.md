# 0011. Trace schema: optional mesh payloads, still version 1

Status: accepted
Date: 2026-12-09

## Context
The viewer should show the real input mesh, not only its voxelisation, and the final frame should
show the exact CAD result. Schema v1 says readers ignore unknown keys, and `run_loop` forwards
everything `env.start_payload()` returns, so additions do not need a change in `core/`.

## Decision
Add one payload kind and two optional keys, without bumping the version:

| Where | Key | Value |
|---|---|---|
| payload | `kind: "mesh"` | `n_vertices`, `n_faces`, `encoding: "f32-u32-b64"`, `vertices` (base64 of little-endian float32, shape n x 3, C order, mm), `faces` (base64 of little-endian uint32, shape m x 3) |
| `run.start.data` | `target_mesh` | a `mesh` payload of the input mesh in the aligned frame; written only for mesh inputs with at most 50,000 triangles |
| `run.end.data` | `final_mesh` | a `mesh` payload of the exact result. **Not written by the loop.** The viewer server and `cadflash share` add it when a `model.stl` lies next to the trace. |

`run.start.data.input.align` = `{"rotation": 3x3, "aligned": bool}` (decision 0009).

## Consequences
- `core/events.py` is not edited in M1; the `mesh` payload is built by a helper in
  `track_a/voxelize.py` (`mesh_payload(mesh)`) and decoded in the viewer.
- Old traces stay valid; old viewers ignore the new keys.
- A 50k-triangle mesh adds about 1.6 MB of base64 to a trace; above the cap the viewer falls
  back to the voxel target.
