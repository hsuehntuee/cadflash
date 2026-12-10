# 0044. A demo milestone runs before M4

Status: accepted
Date: 2026-12-11

## Context
M3 is closed (decision 0043). The README hero is a 12 s GIF recorded from the analysis viewer:
a generated L-bracket, then a Track B replay; its last frame, and most of its length, is a still
Track B sketch. The owner asked for a demo that is eye-catching in the way the popular
open-source vision projects are: the decision loop visibly at work, things sweeping, candidates
appearing and disappearing, the chosen tool locking in, the error map shrinking, fast.
The engineering plan for M4 (`docs/plan-next.md`) is written and unchanged by this request.

## Options
1. Fold the demo into M4. The demo would wait for the reproducibility and thin-wall work and
   compete with it for the viewer files.
2. Restyle the analysis viewer and record it again. Cheapest, but the viewer is an inspection
   tool (dense side panel, light theme, 22 to 33 MB traces for a real file) and its tests pin
   its behaviour.
3. A separate demo milestone, now, with its own player and its own compact data file, touching
   no search, kernel or benchmark code.

## Decision
Option 3. The milestone is called "demo" (between M3 and M4). Plan and storyboard:
`docs/plan-demo.md`. It changes no number of the benchmark tables and no file under
`src/cadflash/core`, `track_a`, `track_b` or `model`. Its records are 0044 to 0053.
M4 starts from the tree the demo milestone leaves; `docs/plan-next.md` stays as written, with
one note at the top.

Five packages in two waves (plan section 8): A reel builder and command, B the player and the
3D stage, C the sketch stage, then D recording, media and README, E the gallery and NOTICE.

## Consequences
- The launch gate of decision 0034 is not touched: nothing is pushed, published or posted by
  this milestone. The orchestrator's push of the tree makes the new README public; that is the
  same step as every milestone.
- The demo shows the M3 code as it is. Where the code is weak (16 of 40 real files under 0.97,
  results that vary between runs) the demo material says so (decision 0049).
- M4 changes results; the hero must then be recorded again with one command (decision 0050).
