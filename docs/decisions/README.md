# Decision records

Each file records one decision: context, options, decision, consequences, status.
Statuses: **accepted** (in force), **proposed, awaiting owner approval** (the lead's choice, but it
needs a download, the remote GPU, money, a public repository or a post), **superseded**.

| # | Decision | Status |
|---|---|---|
| [0001](0001-project-name.md) | Keep the name `cadflash`; fallbacks `cadloop`, `stepwise-cad` | proposed, awaiting owner approval (name availability check) |
| [0002](0002-license.md) | Apache-2.0 for code, data and weights | accepted |
| [0003](0003-positioning-and-lead-audience.md) | Lead with "STL to editable CAD" for makers; loop first, model later | accepted |
| [0004](0004-headline-metric.md) | Headline = success rate + median end-to-end time per part on the mesh benchmark | accepted |
| [0005](0005-learned-model-deferred.md) | Learned policy deferred behind an entry gate | accepted (timing updated by 0019) |
| [0006](0006-m1-rescope-real-meshes-first.md) | M1 re-scoped to real meshes, exactness and the demo | accepted |
| [0007](0007-exact-kernel-manifold3d.md) | manifold3d as exact mesh kernel; CadQuery only for STEP | accepted (CadQuery install awaiting approval) |
| [0008](0008-mesh-aware-proposals.md) | Propose from mesh planes and cylinders, verify on voxels | accepted |
| [0009](0009-pose-alignment-and-output-frame.md) | Normal-clustering pose alignment; outputs in the aligned frame | accepted |
| [0010](0010-viewer-zero-dependency.md) | Own WebGL2 viewer, no three.js, single-file replays, no WebSocket | accepted |
| [0011](0011-trace-schema-additions.md) | Optional `mesh` payloads in trace schema v1 | accepted |
| [0012](0012-track-b-scope.md) | Track B stays as the second command | accepted |
| [0013](0013-benchmarks-and-honesty-protocol.md) | Mesh benchmark, seed split, JSON-backed numbers | accepted (scoring amended by 0020) |
| [0014](0014-export-formats.md) | Exports: CadQuery script, exact STL, OpenSCAD (experimental), STEP via CadQuery | accepted (STEP test awaiting approval) |
| [0015](0015-downloads-and-launch-items.md) | Everything that needs the owner, in priority order | superseded by 0022 |
| [0016](0016-jepa-latent-predictor.md) | JEPA latent predictor stays an M3 ablation | accepted |
| [0017](0017-dsl-and-search-extensions.md) | Concave polygons up to 16 points; beam as lookahead | accepted (item 1 amended by 0021) |
| [0018](0018-m1-review.md) | M1 review: closed; measured results, shortfalls, greedy stays default | accepted |
| [0019](0019-m2-scope-and-model-gate.md) | M2 = beyond the generator (new operations, clean-up pass, cold start); learned policy stays gated, 5090 not requested | accepted |
| [0020](0020-benchmark-scoring-v2.md) | Benchmark v2: success and exact tiers, feature match, noisy scored against the truth, held-out out-of-family parts, cold time | accepted (amends 0004, 0013) |
| [0021](0021-corner-r-is-an-opening.md) | `corner_r` on a polygon is the true opening | accepted |
| [0022](0022-owner-items-after-m1.md) | Items that need the owner after M1, in priority order | proposed, awaiting owner approval |

New records take the next number. A decision is changed by a new record that supersedes the old one.
