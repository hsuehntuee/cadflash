# Decision records

Each file records one decision: context, options, decision, consequences, status.
Statuses: **accepted** (in force), **proposed, awaiting owner approval** (the lead's choice, but it
needs a download, the remote GPU, money, a public repository or a post), **superseded**.

| # | Decision | Status |
|---|---|---|
| [0001](0001-project-name.md) | The name is `cadflash` | accepted (availability checked, 0023) |
| [0002](0002-license.md) | Apache-2.0 for code, data and weights | accepted |
| [0003](0003-positioning-and-lead-audience.md) | Lead with "STL to editable CAD" for makers; loop first, model later | accepted |
| [0004](0004-headline-metric.md) | Headline = success rate + median end-to-end time per part on the mesh benchmark | accepted |
| [0005](0005-learned-model-deferred.md) | Learned policy deferred behind an entry gate | accepted (timing updated by 0019; user fine-tuning in 0028) |
| [0006](0006-m1-rescope-real-meshes-first.md) | M1 re-scoped to real meshes, exactness and the demo | accepted |
| [0007](0007-exact-kernel-manifold3d.md) | manifold3d as exact mesh kernel; CadQuery only for STEP | accepted (STEP verification rules in 0031) |
| [0008](0008-mesh-aware-proposals.md) | Propose from mesh planes and cylinders, verify on voxels | accepted |
| [0009](0009-pose-alignment-and-output-frame.md) | Normal-clustering pose alignment; outputs in the aligned frame | accepted |
| [0010](0010-viewer-zero-dependency.md) | Own WebGL2 viewer, no three.js, single-file replays, no WebSocket | accepted |
| [0011](0011-trace-schema-additions.md) | Optional `mesh` payloads in trace schema v1 | accepted |
| [0012](0012-track-b-scope.md) | Track B stays as the second command | accepted |
| [0013](0013-benchmarks-and-honesty-protocol.md) | Mesh benchmark, seed split, JSON-backed numbers | accepted (scoring amended by 0020) |
| [0014](0014-export-formats.md) | Exports: CadQuery script, exact STL, OpenSCAD (experimental), STEP via CadQuery | accepted (amended by 0031) |
| [0015](0015-downloads-and-launch-items.md) | Everything that needs the owner, in priority order | superseded by 0022 |
| [0016](0016-jepa-latent-predictor.md) | JEPA latent predictor stays an M3 ablation | accepted |
| [0017](0017-dsl-and-search-extensions.md) | Concave polygons up to 16 points; beam as lookahead | accepted (item 1 amended by 0021) |
| [0018](0018-m1-review.md) | M1 review: closed; measured results, shortfalls, greedy stays default | accepted |
| [0019](0019-m2-scope-and-model-gate.md) | M2 = beyond the generator; learned policy stays gated, 5090 not requested | accepted (scope amended by 0024: new operation kinds move to M3) |
| [0020](0020-benchmark-scoring-v2.md) | Benchmark v2: success and exact tiers, feature match, noisy scored against the truth, held-out out-of-family parts, cold time | accepted (amends 0004, 0013; headline extended by 0025) |
| [0021](0021-corner-r-is-an-opening.md) | `corner_r` on a polygon is the true opening | accepted |
| [0022](0022-owner-items-after-m1.md) | Items that need the owner after M1, in priority order | superseded by 0023 |
| [0023](0023-owner-approvals-received.md) | Owner approvals received: name final, CadQuery, OpenSCAD, real meshes, baselines, public repository; 5090 not requested | accepted |
| [0024](0024-m2-rescope-real-meshes.md) | M2 re-scoped after the first real-mesh run (8/40 on M1 code): exact acceptance, resolution that follows the part, clean and editable results; new operation kinds and Track B work move out | accepted |
| [0025](0025-cleanliness-headline.md) | Cleanliness is a headline metric: countable defects, `clean success` tier | accepted |
| [0026](0026-cleanup-pass.md) | Clean-up and simplification pass under an exact accuracy guard; loop guards against small features | accepted |
| [0027](0027-user-editing.md) | Editing: named and shared parameters, live exact preview in the viewer, export of the edited part, `cadflash edit` | accepted |
| [0028](0028-user-fine-tuning.md) | Fine-tuning on the user's parts: `cadflash learn` builds a profile and an optional small candidate ranker; no large model | accepted (gate not met: ranker off by default and frozen, 0035) |
| [0029](0029-real-mesh-benchmark.md) | Real-mesh benchmark `real_v0`: 40 files used in place, 23 dev / 17 test, scoring, attribution | accepted |
| [0030](0030-external-baselines.md) | mesh2cad and potracer as baselines in separate processes; SPEC wording about mesh2cad corrected | accepted |
| [0031](0031-verified-step-and-openscad.md) | STEP and OpenSCAD verified in tests; STEP outside the timed path | accepted |
| [0032](0032-convert-command.md) | Commands `convert` (alias `mesh2cad`), `edit`, `learn`; folder input | accepted (multi-body default amended by 0035) |
| [0033](0033-ci-and-packaging.md) | GitHub Actions on Windows and Linux, wheel check, pytest markers, version 0.2.0.dev0 | accepted |
| [0034](0034-open-questions-closed.md) | Every open SPEC question with its answer; launch gate | accepted (gate not met after M2; CI run added to it, 0035) |
| [0035](0035-m2-review.md) | M2 review: closed; 20/40 real files, honest accuracy, speed regressed, multi-body files half converted; ranker frozen, no 5090, M3 scope | accepted |

New records take the next number. A decision is changed by a new record that supersedes the old one.
