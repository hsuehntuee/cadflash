# 0019. Next milestone: beyond the generator; the learned policy stays gated

Status: accepted
Date: 2026-12-09

## Context
SPEC section 10 named M2 "learned policy v1", with the entry gate of decision 0005: the model
enters only for jobs the search measurably does badly, and ships only if it lowers median time
per part at equal or better success. After M1 the measurements are:

- On clean and rotated meshes the search succeeds on 96/96 parts in about 240 ms, of which the
  loop is 112 ms. The untrained stub's forward pass alone measured about 16 ms per step in M0,
  that is about 67 ms for a 4.2-step part before any verification. A model cannot raise the
  success rate there and has little time to win.
- Where the search does fail, the causes found so far are not ones a policy network fixes:
  hints that were not built for noise, fillets that are never proposed on mesh input, operations
  the DSL does not have (revolve, chamfer, countersink), a 16-point polygon limit, and 3 s of
  imports.
- No real STL has been run, so the failure cases a model would be trained against do not exist
  yet.

## Options
1. Start model training now (needs the remote 5090 and a codec for the M1 DSL).
2. Spend the milestone on what the measurements point at: robustness to noise and tessellation,
   exact features, more of the mechanical vocabulary, shorter programs, cold start, a harder
   benchmark; keep the model gated.
3. Go to launch now (needs the owner for everything public) and fix things afterwards.

## Decision
Option 2. The next milestone is **M2 "beyond the generator"**; the plan is `docs/plan-next.md`.

- New operations, chosen from the probe's failures and from what mechanical parts commonly
  contain: counterbore and countersink as parameters of `hole`; `chamfer` on profile corners
  (the 2D twin of `fillet`); `revolve` about a principal axis. The polygon limit rises from 16 to
  64 points. Not in M2: 3D edge fillets and chamfers, angled sketch planes, patterns as
  operations (patterns are detected and annotated, see below), shells.
- A program clean-up pass after the loop: merge split holes, drop redundant operations, group
  equal radii and bolt circles into shared named parameters. Every change is kept only if the
  exact IoU does not drop.
- An explicit statement in every result of what was not explained (`unexplained` in
  `summary.json`: residual volume and where it is), so an approximation is never silent.
- **Learned policy: not in M2, and the remote 5090 is not requested.** M2 delivers the evidence
  for the gate instead, at no training cost: an oracle study on the benchmark traces (how much
  loop time a perfect candidate ranker would save) and the list of parts the search fails on
  after M2. Training is proposed only if the oracle saving exceeds 30% of the median end-to-end
  time, or if there is a class of real input (after real STLs are approved) on which the search
  stays below 80% success. Otherwise the model moves to research status and the README says so.
- SPEC section 10 is renumbered: M2 = this milestone; the learned policy becomes M3
  (conditional); coverage and research M4; launch M5. The public launch can happen after M2 if
  the owner approves the items of decision 0022; it does not depend on the model.
  Records and SPEC sections written before this one use the old numbers: where they say M2 for
  the model, M3 for coverage or the JEPA ablation and M4 for launch, read M3, M4 and M5.

## Consequences
- `src/cadflash/model/` stays frozen for another milestone. Its codec will not cover the new
  operations; it keeps rejecting what it cannot encode.
- The one-sentence description in SPEC 1.1 already says the decisions come from a verified
  search; nothing in the public text promises a model.
- If the oracle study shows a large saving, the lead writes the training plan and the 5090
  request as a new record.
