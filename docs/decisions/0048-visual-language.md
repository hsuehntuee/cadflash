# 0048. Visual language of the showcase: every effect is bound to data

Status: accepted
Date: 2026-12-11

## Context
"Flashy" is easy to do dishonestly: particles and glows that mean nothing. The projects the
owner points to are convincing because each moving thing is the algorithm's state. The clip is
watched muted, at 960 px or smaller, often for under five seconds.

## Decision
1. **Dark stage only** for the showcase: background `#0a0d13` to `#111723`, parts in cool grey
   `#c9d2e0` with dark edge lines, one accent per meaning:

   | Meaning | Colour | Where |
   |---|---|---|
   | scan / observe | cyan `#35d0ff` | sweep planes, region boxes, the observe share of the time bar |
   | candidate | white at 35% | ghost solids and their chips |
   | chosen / decide | amber `#ffb020` (the brand colour) | lock-in flash, confidence bar, program line being written |
   | add | green `#3ee08a` | solid growing in, `+` lines of the program |
   | cut | orange-red `#ff6a3d` | solid being removed, `-` lines |
   | residual | heat ramp `#1b2233` (none) through `#7a2cff`, `#ff3d6e` to `#ffd23d` (all) | target surface |
   | exact / verified | white | final numbers, export badges |

2. **Effects and the data each one shows.** No effect without a row here.

   | Effect | Data |
   |---|---|
   | sweep plane crossing the target with a bright intersection band | the axis being scanned; one sweep per axis at the start, one short sweep along the chosen plane's normal per step |
   | region boxes that pop and fade | boxes of `observe.scan` |
   | ghost solids flashing in one after another, each with a score chip | the candidates of that step, in score order |
   | all ghosts but one vanish, the remaining one flashes amber | `decision.chosen`; the chip shows its confidence and decide time |
   | the solid grows along its extrusion direction (add) or the cutter sinks in and the material disappears (cut) | the chosen action, clipped by a moving plane between the solid before and after the step |
   | heat on the target cools | residual after the step against before, blended over the apply beat |
   | number roll of IoU, tick of the operation count, the real-time clock | `verify.metrics`, step index, `t_ms` of the trace |
   | program lines typed in, then two lines struck and merged | the chosen labels; the clean-up's before and after |
   | slider moving, solid following, "exact rebuild N ms" | the edit of decision 0049 item 5 |
   | file badges popping | the files that exist in the run folder, with their sizes |

3. **Layout** (design size 1280 x 720 CSS pixels, 16:9): target with heat on the left (40% of
   the width), rebuild on the right of it (60%), both sharing one slowly orbiting camera; a
   metric strip across the top (IoU, operations, real time, phase); the program listing as a
   translucent column at the right edge; one line at the bottom with the timeline and the
   speed statement. Details: plan section 4.
4. **Type**: one system monospace stack for numbers and the program, one system sans stack for
   labels; no web font (none may be downloaded, and decision 0010 forbids external requests).
   Nothing under 15 CSS pixels in the recorded layout, because the GIF is scaled to 75%.
   Numbers use tabular figures so that they do not jitter.
5. **Motion**: the camera never stops (about 50 degrees of orbit over the build), every beat
   eases in and out, nothing blinks faster than 3 times per second, no full-frame flash.
   The first three steps are slow enough to read (0.9 s each); later steps run faster.
6. The 3D look is our own WebGL2 shading (decision 0010): a key light, a rim light, screen-space
   edge lines, a faint ground grid with a soft contact shadow. No post-processing that hides
   geometry (no heavy bloom, no depth of field).

## Consequences
- The showcase has no light theme. The analysis viewer keeps both.
- The colour of "missing" changes from the viewer's flat red to a ramp; the legend on screen
  names it "residual".
- A person with reduced colour vision can still read the story: the chosen candidate is also
  the only one that stays, add and cut also differ by the `+` and `-` signs, and the residual
  ramp rises in brightness as well as hue.
