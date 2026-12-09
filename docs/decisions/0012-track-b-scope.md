# 0012. Track B stays, as the second command

Status: accepted
Date: 2026-12-09

## Context
Two products in one repository can dilute the story. Track B (photo or sketch to DXF) works:
measured today on 6 families x 2 seeds, F1 is 0.993 / 1.000 / 0.867 / 0.799 at degradation
levels 0 / 1 / 2 / 3, against 0.16 to 0.23 for the polyline baseline, at 256 to 331 ms per part.
Its weak points are speed (the verify step, which encodes a PNG every step) and hand-drawn or
photographed input.

## Options
1. Split Track B into its own repository now.
2. Keep it in the repository, second in the README, sharing the loop, trace and viewer.
3. Freeze it until Track A is launched.

## Decision
Option 2. One package in M1 works on it with three goals: cut time per part to at most 150 ms
median at level 1, raise F1 at levels 2 and 3 (targets 0.92 and 0.87), and rectify perspective
from a detected paper sheet. The Hough baseline is added because it needs nothing new; the
Potrace baseline stays stubbed until `potracer` may be installed. A split into a separate
package is reconsidered at launch (M4) if the install or the README suffers.

## Consequences
- Track B keeps its own directory, tests and requirements file; it does not edit `core/`
  (it builds its own image payload with OpenCV instead of the slow shared PNG encoder).
- Real-photo numbers still do not exist; they need a hand-labelled set (owner time, M2).
