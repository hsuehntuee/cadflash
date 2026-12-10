# 0042. Items that need the owner, after M2

Status: proposed, awaiting owner approval (items 1 to 4); items 5 and 6 are not requested
Date: 2026-12-10

## Context
Since the M2 review the owner cleaned `cadflash_out` and has not yet approved the second set of
meshes or a local ruff. The first CI run failed (decision 0036). This record replaces the
owner table of decision 0035.

## Decision
The lead wants, in this order:

| # | Item | Source | Size | Why | Blocks M3 |
|---|---|---|---|---|---|
| 1 | The push of the M3 tree, and one follow-up push for what only a runner can show | GitHub Actions on the public repository (done by the orchestrator) | none | CI green is an M3 target and cannot be confirmed locally: whether the pinned versions have wheels on each runner, and whether image hashes agree across systems | the CI target only |
| 2 | A second real set: 200 mechanical meshes with clear licences (CC0, CC BY, CC BY-SA, public domain), picked by the written rule of `bench/select_real.py`, with a manifest | Thingi10K, the source of the first 40 | 100 to 300 MB [E] | 40 files cannot carry a percentage; a rule removes our selection bias; it gives a test set nobody has seen | no |
| 3 | `ruff` in the development environment | PyPI | about 15 MB [E] | the lint job cannot be run locally; M3 uses a small AST check instead | no |
| 4 | 100 to 200 photos of hand sketches | the owner's phone | under 500 MB [E] | Track B on real photos (unchanged since decision 0022) | no |
| 5 | PyPI release, hosted gallery, posts | | | not asked for: the launch gate is not met | |
| 6 | Remote RTX 5090 | | | not requested (decision 0035 item 5) | |

Later, not asked for now: manifold3d 4, OpenCV 5 and trimesh 5 in a second environment, to port
to the new majors (M4; three wheels, about 120 MB together [E]).

## Consequences
- M3 proceeds without any of items 2 to 4.
- Nothing is downloaded until the owner says so.
