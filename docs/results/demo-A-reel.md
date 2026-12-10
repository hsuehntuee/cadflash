# Demo package A: reel builder, showcase writer, commands, server routes

Date: 2026-12-11. Machine: the development laptop (20 logical CPUs, Windows 11), CPU about 9%
busy when the timings below were taken (other agents were working on the machine during the
session, so the numbers are single runs, not benchmarks).

## What was built

| File | What |
|---|---|
| `src/cadflash/ui/reel.py` | `REEL_VERSION = 1`, `build_reel`, `validate_reel`, `write_reel`, `read_reel`, `embedded_size` (plan section 6.5), schema of plan section 5 |
| `src/cadflash/ui/showcase.py` | `build_showcase_html`, `write_showcase_html` (plan 5.4, 6.5) |
| `src/cadflash/cli.py` | `cadflash reel RUN_DIR -o X.reel.json [...]`, `cadflash showcase INPUT... -o page.html` |
| `src/cadflash/ui/server.py` | `GET /showcase` (the page, no-store, 404 JSON when missing), `GET /api/reel` (built once in a threadpool, cached, 404 `{"error"}`); both before the static mount |
| `tests/ui/test_reel.py`, `tests/ui/test_showcase_build.py` | 46 tests (one marked slow: the real part) |

How the builder derives what the trace does not carry:

- steps: one per `exec.applied` with `ok` true; a `stop` decision goes to `stop`. A step that the
  loop reverted (`exec.reverted`) stays a step with `reverted: true`, the previous state and heat.
- ghosts: `mesh_kernel.action_to_manifold` of the candidate's action with the target bounds grown
  by 5% as the through-all extent, intersected with that box; `null` for fillets, stops and on
  any kernel error. Cached per action (candidates repeat between steps).
- states: `mesh_kernel._apply_action` incrementally, one boolean per step; a fillet rewrites the
  referenced extrude's corner radius and only the states from that extrude on are rebuilt.
- heat: the `missing | extra` grids of each `verify.metrics`, box sum over 7x7x7 voxels via an
  integral volume, sampled trilinearly at the display vertices, `min(255, round(255 f / 0.5))`.
- `final.removed`: greedy best match of each step action to an unused cleaned action of the same
  kind and shape within 5% of the part diagonal (fillets by radius). For thingi_65004 it gives
  steps 9 and 10 (14 to 12 operations).
- sweeps: `params.apply_params` + `mesh_kernel.program_to_manifold`, 16 stops; dropped (with a
  `warnings` entry and a stderr line) when a stop is not exactly one body or the mesh is not
  closed (every directed edge paired). A value at its upper limit sweeps downwards instead.
- paths: every string that names a file through a path is reduced to its file name; absolute
  paths inside messages too; base64 payload fields are left alone.
- `cadflash demo a/b --out DIR` writes `DIR/a-0`; `find_run_dir` accepts `DIR` when it holds
  exactly one run.

### Deviation from plan 5.2, for the lead to confirm

Plan 5.2 asks for a display mesh with no edge longer than diagonal/100. Two things made that
too large:

1. Midpoint or longest-edge subdivision of the STL's fan triangles (96-gon holes fanned to the
   plate corners) gave 214,000 to 289,000 vertices at diagonal/100 on both test parts, and still
   11,700 at a 5.4 mm limit. The builder therefore remeshes each planar region (boundary
   resampled, shared with the neighbour; a triangular lattice inside; 2D Delaunay; a region that
   does not reproduce its boundary and area keeps its own triangles split at its boundary
   points). Result: watertight, same area and volume as the input. Edges are about the limit;
   at region borders some reach about 1.7 times it.
2. The edge limit is `max(diagonal / 100, 3.5 voxel pitches)`: the heat is a 7-voxel box
   average, so vertices closer than half the window sample the same value. For thingi_65004
   this is 1.84 mm instead of 1.04 mm (8,493 vertices instead of about 22,600 with the remesh
   at diagonal/100); for the 64^3 generated plate it is 5.4 mm (1,218 vertices).

Without (2) the thingi_65004 reel measured 1,048,468 bytes embedded (before the remesh, with
12,557 vertices) and the generated plate 471,776, over the 900 KB and 250 KB targets.

## Measured sizes and build times

`build_reel` wall time in a fresh process (includes about 2.6 s of trimesh import on first use).

| Run | Steps | Sweeps | Plain JSON | Embedded (gzip+b64) | Build |
|---|---|---|---|---|---|
| thingi_65004, `cadflash convert ... --no-step` | 14 | `hole_1_d`, `body_thickness` | 2,317,115 B | 832,872 B | 5.39 s, 5.56 s (two runs) |
| generated plate (`meshgen` plate_holes seed 0, converted) | 3 | `hole_d`, `plate_thickness` | 875,169 B | 170,056 B | 3.03 s |
| Track B `cadflash demo b --seed 0` | 57 events | - | 394,169 B | 364,480 B | 0.2 s |

`cadflash reel` on the thingi_65004 run with the credit and licence of the done criteria printed
`2,317,175 bytes plain, 832,932 bytes embedded` (the credit string differs from the table run).
`cadflash showcase a.reel.json b.reel.json` (with package B's page as it was during this work)
wrote a 1,391,338-byte page.

Where the thingi_65004 embedded bytes went (removing one component at a time, before the
remesh): sweeps 458 KB, target mesh 315 KB, states 131 KB, heat 116 KB, ghosts 60 KB, final
mesh 15 KB. The sweeps are now the largest part: each stop mesh is longer than gzip's 32 KB
window, so consecutive stops do not compress against each other.

## Sweeps of thingi_65004 (this run)

Default range: value0 to value0 + 0.6 (max - value0), 16 stops.

| Parameter | Result | Range | Exact rebuild per stop |
|---|---|---|---|
| `hole_1_d` | valid | 3.5 to 5.79 mm | 19.3 to 27.8 ms, median 21.5 |
| `pocket_1_z1` | valid | 1.0 to 10.18 mm | 18.7 to 26.4 ms, median 22.4 |
| `body_corner_r` | dropped: 10 mm gives 2 bodies | (5.0 to 23.0 mm requested) | - |
| `pocket_2_size_y` | valid | 10.0 to 40.0 mm | 18.4 to 31.3 ms, median 24.8 |
| `body_thickness` (auto's depth pick) | valid | 24.72 to 69.23 mm | 18.3 to 24.2 ms, median 21.5 |

`body_corner_r` over a narrower range (for example `--sweep body_corner_r=5:9`) was not measured.

## Checks

- `pytest -q tests/ui/test_reel.py tests/ui/test_showcase_build.py`: 45 passed, 1 deselected
  (slow); with `-m "slow or not slow"` the real-part test passes too (9.4 s including convert).
- Full default tier: 1213 passed, 185 deselected (with the other packages' new tests present).
- State volumes against `program_to_manifold` of the same prefix: relative difference about
  2e-7 on thingi_65004 (float32 vertices), test bound 1e-6.
- Mean heat on thingi_65004 from heat0 to the last step: 189.6, 180.4, 53.8, 49.4, ... , 7.4.

## Not done / open

- The display-mesh rule above deviates from plan 5.2 and needs the lead's agreement.
- About links are written with `:` as the JSON escape `:`, so a page holds no literal
  `https://` even when the about drawer links to the repository; the parsed JSON is unchanged.
