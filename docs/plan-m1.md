# M1 plan: real meshes, exact output, and a demo worth watching

Date: 2026-12-09. Lead decisions behind this plan: `docs/decisions/` (0003 to 0017).
Base commit: `b4e3c87` (M0).

> **Status: done (2026-12-09).** All five packages were built, merged and verified; every hard
> target in section 3 is met (one criterion only as restated). Measured results on the merged
> tree: `docs/results/m1-report.md`. Review and decisions: `docs/decisions/0018-m1-review.md`.
> Section 7 is complete (merge, full suite, headline on M0 and M1, report, README). The next
> plan is `docs/plan-next.md`. Section 8 ("M1.5") is replaced by decision 0022.

## 1. Goal

After M1, this is true and measured:

> Give cadflash a prismatic mechanical mesh it did not generate (exactly tessellated, rotated, or
> mildly noisy) and it returns an editable program with the mesh's own dimensions, a smooth exact
> STL, a CadQuery script and an OpenSCAD file, in well under a second on a laptop CPU; and you can
> replay every decision in a viewer that works offline and exports to one HTML file.

Track B (sketch to DXF) gets faster and more robust in the same milestone. The learned policy is
not part of M1 (decision 0005).

## 2. Where M0 stands (measured 2026-12-09 on the reference laptop, M0 code)

Machine: Intel Core i9-13900H, RTX 4050 Laptop 6 GB (unused by the search), Windows 11,
Python 3.12, numpy 2.2. Tests: 104 passed, 1 skipped (CadQuery missing), 98.6 s.

**Track A, synthetic voxel targets** (`python bench/bench_a.py --seeds 4`):

| Metric | M0 |
|---|---|
| mean / min IoU (6 families x 4 seeds) | 0.9988 / 0.9944 |
| observe per step, median | 16.6 ms |
| decide per step, median (p90) | 9.8 ms (58.5 ms) |
| loop total per part, median (max) | 164.2 ms (520.2 ms) |
| executor per op, median: extrude / hole / fillet | 0.293 / 0.238 / 0.715 ms |
| voxelise 12 / 20,480 / 81,920 triangles at 64^3 | 5.1 / 21.6 / 42.8 ms |

**Track A, one exact mesh** (hand-built with manifold3d: 80x50x6 plate, four r=3 through holes,
a 6x50x30 rib, one r=8 hole through the rib along X; ideal program = 7 operations;
`cadflash.track_a.cli.run_mesh2cad`, one run each, wall time includes loading and export):

| Input | status | steps | voxel IoU | wall |
|---|---|---|---|---|
| exact, axis-aligned (1,072 triangles) | stopped | 11 | 0.9679 | 1.32 s |
| same, rotated 27 degrees about (0.3, 0.5, 0.8) | max_steps | 32 | 0.8421 | 15.2 s |
| same, subdivided twice, vertex noise sigma 0.08 mm (17,152 triangles) | stopped | 11 | 0.9914 | 1.55 s |

This is the gap M1 closes: the loop is tuned to its own voxel targets. On a mesh it needs more
steps than a person would, misses the exact dimensions, and has no pose handling.

**Track B** (`python -m cadflash.track_b bench --seeds 2 --levels 0 1 2 3`, 6 families):

| Level | F1 | closed-loop rate | polyline baseline F1 | mean total per part |
|---|---|---|---|---|
| 0 clean | 0.993 | 1.00 | 0.219 | 255.8 ms |
| 1 blur/noise/rotation | 1.000 | 1.00 | 0.230 | 293.3 ms |
| 2 hand wobble, gaps, double strokes | 0.867 | 0.93 | 0.161 | 325.0 ms |
| 3 photo effects | 0.799 | 0.88 | 0.194 | 330.8 ms |

**Environment facts that shape the plan** (checked today): manifold3d, shapely, Pillow, imageio,
Playwright and Selenium are installed; Chrome 158 and Edge 158 are installed and Playwright
launches both headless with a WebGL2 context; CadQuery, potracer, nestcut, ruff and ffmpeg are
not installed.

## 3. Targets

Hard targets are done-criteria of a package. Stretch targets are reported, not required.

| Area | Metric | M0 | Hard target | Stretch |
|---|---|---|---|---|
| A search | synthetic loop total per part, median | 164 ms | <= 100 ms | <= 60 ms |
| A search | synthetic observe per step, median | 16.6 ms | <= 8 ms | <= 4 ms |
| A search | synthetic mean / min IoU, seeds 0-7 | 0.9988 / 0.9944 (4 seeds) | >= 0.998 / >= 0.990 | |
| A search | bracket mesh (with hints): IoU, steps | 0.968, 11 | >= 0.99, <= 8 | 7 steps |
| A search | bracket mesh: plate thickness and hole radius error | not measured | <= 0.05 mm | <= 0.01 mm |
| A front end | rotated bracket versus aligned bracket: IoU difference | 0.126 worse | <= 0.01 | |
| A front end | alignment error on rotated fixtures | none | <= 0.5 degrees | <= 0.1 degrees |
| A kernel | exact kernel versus voxel executor, IoU at 64^3 | n/a | >= 0.99 every sample | |
| A benchmark | `a_mesh_v1` success rate and median time (headline) | first measured in M1 | reported for M0 code and for merged M1 code | success >= 0.9 on clean and rotated |
| Viewer | external network requests | three.js from CDN | 0 | |
| Viewer | browser tests in headless Chrome | none | pass, not skipped on this machine | |
| Track B | F1 at levels 0 / 1 / 2 / 3, seeds 0-7 | 0.993 / 1.000 / 0.867 / 0.799 (2 seeds) | >= 0.99 / 0.99 / 0.92 / 0.87 | 0.95 at level 2 |
| Track B | total per part at level 1, median | about 290 ms (mean) | <= 150 ms | <= 80 ms |

The headline pair of decision 0004 (success rate and median end-to-end time on `a_mesh_v1`) can
only be measured once packages A, B and C are merged. The lead measures it after the merge and
writes the M1 report; it is not a done-criterion of a single package.

## 4. Work packages

Five packages, disjoint files. Nobody edits `src/cadflash/core/`, `src/cadflash/model/`,
`src/cadflash/track_a/generator.py`, `tests/core/`, `tests/model/`, `README.md`, `SPEC.md`,
`LICENSE` or `.gitignore`. Each package writes `docs/results/m1-<id>.md`.

| Id | Title | Owns |
|---|---|---|
| A-search | Track A search: mesh hints, concave profiles, speed, lookahead | `track_a/search_policy.py`, `track_a/mesh_hints.py` (new), `track_a/fitting.py` (new), `track_a/ops.py`, `track_a/executor.py`, `track_a/profiles.py`, `bench/bench_a.py`, `tests/track_a/test_end_to_end.py`, `test_executor.py`, `test_profiles.py`, new `test_search_m1.py`, `test_mesh_hints.py`, `meshparts.py` |
| B-frontend | Track A mesh front end: load, repair, align, voxelise, env, CLI | `track_a/align.py` (new), `track_a/voxelize.py`, `track_a/env.py`, `track_a/cli.py`, `tests/track_a/test_voxelize.py`, `test_cli.py`, new `test_align.py`, `test_frontend_m1.py`, `mesh_fixtures_b.py` |
| C-kernel | Exact kernel, exports, mesh benchmark | `track_a/mesh_kernel.py` (new), `track_a/meshgen.py` (new), `track_a/codegen_scad.py` (new), `track_a/codegen_cq.py`, `track_a/export.py`, `track_a/metrics.py`, `bench/bench_mesh.py` (new), `tests/track_a/test_generator_codegen.py`, new `test_mesh_kernel.py`, `test_export_m1.py`, `test_meshgen.py` |
| D-viewer | Zero-dependency viewer, share file, run-from-browser, hero GIF | `src/cadflash/ui/**`, `src/cadflash/cli.py`, `pyproject.toml`, `tests/ui/**`, `tools/**` (new), `docs/media/**` (new), `examples/**` (new) |
| E-trackb | Track B speed, robustness, perspective, baselines | `src/cadflash/track_b/**`, `tests/track_b/**`, `requirements-track-b.txt`, `bench/bench_b.py` (new) |

Full briefs are in the orchestrator's package list; the contracts below are the part every
package must agree on.

## 5. Contracts between packages

**C1. Mesh hints** (A-search provides, B-frontend calls). `cadflash.track_a.mesh_hints.extract_hints(mesh) -> dict`
with the structure of decision 0008. `MeshToCadEnv` has an attribute `mesh_hints` (dict or
None) and `observe()` returns `Observation(..., extra_info={"mesh_hints": self.mesh_hints})`.
B-frontend imports `extract_hints` inside `try/except ImportError` so it works before the merge.
`GreedyResidualPolicy` reads `obs.extra_info.get("mesh_hints")` and also accepts `hints=` in its
constructor (constructor wins), so A-search can test before the merge.

**C2. Policy factory.** `cadflash.track_a.cli.make_policy(name, **kw)`; for `"search"` it returns
`GreedyResidualPolicy(**kw)`. A-search guarantees the keyword arguments `beam: int = 1`,
`depth: int = 2`, `hints=None` and keeps every M0 keyword. `mesh2cad` gets `--beam` and `--depth`.

**C3. DSL.** Polygon profiles: 3 to 16 points, simple, counter-clockwise, may be concave
(decision 0017). A-search changes validation in `ops.py` and the inside test if needed;
C-kernel's kernel and code generators accept the same.

**C4. Frame.** `align_mesh(mesh) -> (R, info)`, `p_aligned = R @ p_input`. B-frontend writes
`frame.json` (`rotation`, `aligned`, `convention`) into the output directory and
`input.align` into `run.start`. All outputs are in the aligned frame. C-kernel's benchmark reads
`frame.json` when present and treats a missing file as identity.

**C5. Export.** `export_program(program, grid, origin, pitch, out_dir, log=None) -> dict` keeps
its signature. Output keys: `program`, `cadquery`, `stl`, `scad` (new), `step` (only with CadQuery).

**C6. Mesh payload** (decision 0011). B-frontend provides `cadflash.track_a.voxelize.mesh_payload(mesh) -> dict`
and adds `target_mesh` to `start_payload()` for meshes with at most 50,000 triangles. D-viewer
decodes `kind: "mesh"` and injects `run.end.data.final_mesh` from a `model.stl` next to the trace.

**C7. Entry points used by the viewer server.**
`cadflash.track_a.cli.run_mesh2cad(path, out_dir, ...) -> dict` and
`cadflash.track_b.cli.sketch2dxf(image, out, ..., verbose=True) -> dict` keep their first two
positional parameters and write `trace.jsonl` into the output directory. `run_demo(seed, out_dir, policy)`
of both tracks is unchanged. `run_mesh2cad` additionally returns
`load_ms, align_ms, voxelize_ms, hints_ms, loop_ms, export_ms, total_ms` and `frame`.

**C8. Top-level CLI.** D-viewer owns `src/cadflash/cli.py`; `--policy` becomes a free string
passed through; tracks still add their own commands through `register(subparsers)`.

**C9. Kernel API** (C-kernel provides). `mesh_kernel.HAVE_MANIFOLD: bool`,
`program_to_manifold(program, segments=96)`, `program_to_trimesh(program, segments=96)`;
`meshgen.make_mesh_sample(seed, family=None, variant="clean") -> MeshSample` with fields
`mesh, program, family, seed, variant, rotation`.

## 6. Rules for every package

- Work only inside the repository, with `.venv/Scripts/python`. No downloads, no `pip install`,
  no CDN, no git commit or push, no remote machines. Generated files go under `cadflash_out/`.
- Edit only the files you own. If you need something from another package, code against the
  contract and guard the import.
- `python -m pytest -q` must pass in full (M0: 104 passed, 1 skipped).
- Tune on seeds >= 100; report on seeds 0 to 7; never branch on a seed or family name.
- Every number in `docs/results/m1-<id>.md` comes from a command quoted next to it.
  Estimates are marked `[E]`. Things that did not work are listed.

## 7. After the packages (lead, not parallel)

1. Merge; run the full suite; run `bench/bench_mesh.py --seeds 8` on M0 and on the merged code.
2. Write `docs/results/m1-report.md` with the headline pair and everything that failed.
3. Rewrite README around the mesh benchmark and embed `docs/media/hero.gif`; re-record the GIF on
   a mesh input with the merged code.
4. Decide M2 from the failures: model training against measured failure cases, or more search.

## 8. M1.5: what waits for the owner (decision 0015)

In priority order: install CadQuery and verify STEP; a small set of real STLs with recorded
licences; name check; public repository and CI; mesh2cad and potracer baselines; OpenSCAD binary.
None of these blocks M1.

## 9. Risks

| Risk | What we do |
|---|---|
| Hints are wrong on noisy or filleted meshes | Voxel IoU remains the judge; hints only add candidates and snap targets. The noisy variant is in the benchmark. |
| Packages A and B meet only at merge | Contract C1 is a plain dict; both sides test against it; the lead runs the bracket test after the merge. |
| Own WebGL renderer looks plain | Smooth-shaded exact meshes for target and final frames; voxels only in between. The GIF is re-recorded after the merge. |
| Speed targets missed | Report the measured number; the hard criterion fails and the package is revised rather than the number rounded. |
| Track B level 2 and 3 targets need a model | Then the result file says so with the measured ceiling; that becomes the first job for the learned policy. |
