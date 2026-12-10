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
| [0032](0032-convert-command.md) | Commands `convert` (alias `mesh2cad`), `edit`, `learn`; folder input | accepted (multi-body default amended by 0035 and 0038) |
| [0033](0033-ci-and-packaging.md) | GitHub Actions on Windows and Linux, wheel check, pytest markers, version 0.2.0.dev0 | accepted (dependencies, lint and suite tiers amended by 0036) |
| [0034](0034-open-questions-closed.md) | Every open SPEC question with its answer; launch gate | accepted (gate not met after M2; CI run added to it, 0035; Python range amended by 0036) |
| [0035](0035-m2-review.md) | M2 review: closed; 20/40 real files, honest accuracy, speed regressed, multi-body files half converted; ranker frozen, no 5090, M3 scope | accepted (item 8 amended by 0038, item 10 by 0037; owner table replaced by 0042) |
| [0036](0036-first-ci-run-and-dependency-policy.md) | First CI run failed on dependency drift (manifold3d 4, OpenCV 5, trimesh 5) and unselected lint rules; bounds, a tested constraints set, a drift job, explicit ruff rules | accepted |
| [0037](0037-no-new-operation-kinds-in-m3.md) | No new operation kinds in M3: 8 of 12 failing dev files are under 1% non-prismatic surface; kinds are decided after M3 from the residual table | accepted |
| [0038](0038-whole-file-is-the-target.md) | Multi-body files: the whole file is one target and one program; status `partial` when bodies are left out | accepted |
| [0039](0039-time-budget-and-speed.md) | Every run has a time budget (20 s by default); where the speed is to come from | accepted |
| [0040](0040-m3-scope-and-packages.md) | M3 scope: six parallel packages, no phase 0; plan in `docs/plan-m3.md` | accepted |
| [0041](0041-open-questions-m3.md) | Open questions answered again for M3 | accepted |
| [0042](0042-owner-items-after-m2.md) | Items that need the owner after M2: CI pushes, 200 more meshes, local ruff, sketch photos | proposed; owner table replaced by 0043 |
| [0043](0043-m3-review.md) | M3 review: closed; 24/40 real files (dev 15/23, held-out 9/17 unchanged), multi-body and honesty fixed, worst-case time and memory fixed, median speed and cold start missed, results vary between runs; M4: reproducible runs, thin walls and face placement from the mesh, one revolve kind, larger real set asked | accepted; owner items awaiting approval |
| [0044](0044-demo-milestone-first.md) | A demo milestone runs before M4: own player, own data file, no search or benchmark change; five packages in two waves | accepted |
| [0045](0045-hero-story-and-part.md) | Hero: the CC0 Arduino case `thingi_65004`, STL in, feature list out, then an edit; dev files only; Track B leaves the hero | accepted |
| [0046](0046-showcase-player.md) | A second page, the showcase player, beside the analysis viewer; every pixel a function of the reel and the time; stages as plug-ins | accepted (extends 0010) |
| [0047](0047-reel-format.md) | The reel: a compact file derived from the run folder for the showcase; trace schema unchanged | accepted |
| [0048](0048-visual-language.md) | Visual language: dark stage, one colour per meaning, every effect bound to data, nothing under 15 px | accepted |
| [0049](0049-demo-honesty.md) | What the demo may and may not do: one unedited run, the real clock and a computed slow-down on screen, loop IoU then exact IoU, live edit, an approximate result in the gallery, `hero.json` | accepted (applies 0013 to media) |
| [0050](0050-media-formats-and-recording.md) | Media: GIF 960 px at most 8 MB, MP4 and WebM at 1080p, recorded by seeking frame by frame in the installed Chrome, encoded with the ffmpeg already installed; frame check | accepted |
| [0051](0051-gallery.md) | One-file replay gallery `docs/gallery/index.html`: CC0, public-domain and CC BY parts with credits, generated parts, one approximate result, two sketches | accepted; GitHub Pages proposed, awaiting owner approval |
| [0052](0052-track-b-clip-and-readme.md) | Track B gets its own 6.5 s clip; the README opens with the hero, one caption of measured figures, and moves the status paragraph one section down | accepted |
| [0053](0053-owner-items-after-demo.md) | Items that need the owner after the demo: push, GitHub Pages, MP4 upload, social preview, topics, posts, sketch photos | proposed, awaiting owner approval |
| [0054](0054-demo-review.md) | Demo review: hero, Track B clip, gallery and showcase built; two defects found by looking at frames and fixed (skins in replayed states, build clock); kernel flush-cut fix approved on condition of a benchmark check; the edit segment does not read yet; M4 as planned plus package D2 | accepted (amends plan-demo 5.2 and 0050 item 4) |

New records take the next number. A decision is changed by a new record that supersedes the old one.
