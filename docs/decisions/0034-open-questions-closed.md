# 0034. Remaining open questions of the SPEC, answered

Status: accepted
Date: 2026-12-09

## Context
The owner asked the lead to answer every open question in the SPEC. Most were answered in
decisions 0001 to 0033. This record lists each question with its answer in one place and
decides the ones that were still open.

## Decision
| Question | Answer | Record |
|---|---|---|
| Name | `cadflash`; availability checked | 0001, 0023 |
| License | Apache-2.0 for code, profiles and any weights | 0002 |
| Lead audience | Makers with an STL they cannot edit. Then people who want a watchable, reproducible reference for closed-loop CAD reconstruction (researchers, agent builders). Laser-cutter users (Track B) third. | 0003, this record |
| One-line pitch | "STL in, a short clean feature list out, that you can edit and export to STEP; every decision visible; runs on a laptop." The word "model" is not used for the search. | this record |
| Headline metric | success, clean success, median operations, median end-to-end time; exact rate where the truth is known | 0004, 0020, 0025 |
| Scope of Track A | Prismatic parts on three principal planes. No new operation kinds in M2; vocabulary grows in M3 from measured `unexplained` regions. Organic shapes: out of scope, said in the README, and reported in the real-mesh table instead of being left out. | 0024 |
| Units | Millimetres. The STL has no unit; a part whose bounding box is under 5 or over 2,000 gets a printed note that the unit may not be millimetres, and `--scale` multiplies the input. | this record |
| Which exact kernel | manifold3d for the judge, the STL and previews; CadQuery only for STEP | 0007, 0031 |
| Is STEP on by default | Yes when CadQuery is installed, outside the timed path, `--no-step` to skip | 0031 |
| Learned model | Not shipped. Profile and candidate ranker in M2 under a gate; a learned proposer only if held-out real success stays below 50% | 0005, 0019, 0028, 0024 |
| Remote GPU | Not requested for M2 | 0028 |
| Benchmarks | `a_mesh_v2` (generated, with truth), out-of-family set (ours), `real_v0` (40 real meshes, dev and test) | 0020, 0029 |
| Baselines | mesh2cad on the same files, potracer for Track B, both as separate processes | 0030 |
| Track B | Stays, frozen in M2 | 0012, 0024 |
| Viewer technology | Own WebGL2 code, no third-party JavaScript, no external request | 0010 |
| Editing | Parameter table, live exact preview, export | 0027 |
| Clean output | Defect counts, clean-up pass, loop guards | 0025, 0026 |
| Commands | `convert` (alias `mesh2cad`), `edit`, `learn`, `ui`, `share`, `demo`, `validate`, `sketch2dxf` | 0032 |
| CI and packaging | GitHub Actions, Windows and Linux; wheel checked; version `0.2.0.dev0` | 0033 |
| MCP server, FreeCAD and Blender helpers, hosted demo | After M2 (M5), unchanged. The baseline already ships an MCP server; ours is worth doing only once results on real meshes are good enough to hand to an agent. | this record |
| Python versions | 3.10 to 3.13; CI tests 3.10 and 3.12 | 0033 |
| What "fast" may be claimed | Only measured medians with the benchmark named. "Well under a second" applies to generated parts in a running process; the real-mesh time is quoted separately. | 0004, 0024 |
| Star goal | Best effort. What decides it is whether a stranger's STL comes back clean; M2 is aimed at that and the launch waits for it. | this record |

Launch gate (new): the lead will not propose a public launch (PyPI release, posts) before the
held-out real meshes reach at least 8/17 success with every success clean, STEP verified, and
the README table regenerated from JSON. Below that, the tool does not yet do what the pitch
says for the lead audience.

## Consequences
- SPEC sections 1, 4, 8, 10, 12 and 13 are updated to match.
