# 0049. What the demo may and may not do

Status: accepted (applies decision 0013 to media)
Date: 2026-12-11

## Context
The owner's rule: the animation may be slowed for readability, the real time must be on screen,
no fake steps, every frame from a real trace. The project's standing rule: no number that was
not measured. A demo is where projects usually break both.

## Decision
1. **One run, unedited.** A clip or a reel shows one run of a released command on one input.
   No step is dropped, reordered, merged or added. A step that the loop took and the clean-up
   later removed is shown and then shown being removed.
2. **Time.** During the loop a clock shows the trace's own elapsed milliseconds, and the line at
   the bottom states `real time X ms of Y ms, shown N x slower` (or `faster`), where N is
   computed from the reel and the playback, never typed. Slow steps and fast steps keep their
   real share of the clock even though the first steps get more screen time; the statement is
   then per segment. Loading, clean-up and export times are shown as their measured totals.
3. **Accuracy.** During the loop the figure is the loop's voxel IoU and is labelled `IoU (loop)`.
   At the end it is replaced by the exact IoU of the written solid, labelled `exact IoU`.
   The status word is the one in `summary.json`.
4. **Geometry.** Solids are drawn with the exact kernel from the trace's actions; the legend
   says so. Ghosts are the candidates the policy scored, at most six per step, and the chip
   says `6 of 23` when there were more.
5. **Editing.** In the recorded hero the edit is live: each frame's slider value is sent to the
   local server and the returned exact solid is drawn; the readout is the measured round trip.
   The pointer is drawn by the page and labelled `scripted` once. From `file://` the page uses
   stops stored in the reel and says `recorded edit`, with the time each stop took when it was
   built.
6. **Which parts.** Development files and generated parts only. The gallery includes at least
   one result that is `approximate`, shown as such with its residual left hot, and a line with
   the benchmark figure (24 of 40 at 0.97 in the M3 run) and a link to the report.
7. **Numbers in text.** Every number in the README's top section and in the gallery's text is
   read from `docs/media/hero.json` or `docs/results/m3-numbers.md`. A test compares the README
   caption with `hero.json`.
8. **Provenance.** `docs/media/hero.json` records, for each media file: input file and licence,
   command, cadflash version and commit, date, CPU and OS, attempts, loop and total time, exact
   IoU, operations, the slow-down factor of each segment, frame rate, size in bytes, and that
   the pointer was scripted.
9. **What is not claimed.** No "real-time", no "AI", no comparison figure on screen. The words
   on the end card are: `no LLM, no cloud, laptop CPU`, each of which is true of the run.

## Consequences
- The build segment of the hero runs at roughly half speed, which is less dramatic than "30 x
  slower than real time" would read. The dramatic and true figures are the per-step
  milliseconds and the edit round trip.
- A recording fails (non-zero exit) when a statement on screen cannot be computed, rather than
  showing a placeholder.
