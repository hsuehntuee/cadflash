# 0003. Positioning and lead audience

Status: accepted
Date: 2026-12-09

## Context
The SPEC listed four audiences (makers, laser cutters, CAD/ML researchers, agent builders) and
described the product as "a small local model that picks one geometry tool per step". After M0
the facts are: the decisions come from a verified search, not a model; the untrained network's
forward pass (about 16 ms, measured) is slower than the search's decide step (9.8 ms median,
measured 2026-12-09); and on a hand-built 7-operation bracket mesh the M0 code reaches only
IoU 0.968 in 11 steps and 1.3 s, and fails when the mesh is rotated 27 degrees (IoU 0.842,
32 steps, 15 s). Those last numbers were measured today and are in `docs/plan-m1.md`.

## Options
1. Lead with the model ("tiny decision model"). Not true today; would have to be walked back.
2. Lead with the research environment. Honest, but CAD-ML research repositories top out at a few
   hundred stars.
3. Lead with the maker pain: "my STL is not editable". Large audience, visual demo, and the
   claim can be checked by anyone with an STL.

## Decision
Lead with Track A for makers and 3D-printing users: **STL in, editable parametric CAD out, in
well under a second, on a laptop, with no LLM and no cloud, and you can watch every step.**
The mechanism is described as a *closed loop of propose, execute, verify*; "learned policy" is
mentioned only as roadmap until weights exist. Order of audiences: (1) makers with STLs,
(2) laser-cutter users via Track B, (3) agent builders (one fast local tool, later an MCP
server), (4) researchers (environment, trace format, benchmark).

## Consequences
- README hero, GIF and first command are Track A on a mesh file.
- SPEC 1.1 is reworded; the model sections stay but are marked as M2+.
- Quality on real, unaligned, imperfect meshes becomes the M1 priority (decision 0006).
