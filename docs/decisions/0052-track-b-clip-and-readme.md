# 0052. Track B gets its own short clip; the README opens with the hero

Status: accepted (amends decision 0012 only in presentation)
Date: 2026-12-11

## Context
The old hero ended on Track B, so the frame most people saw was a flat sketch. The README's
first screen is a 20-line status paragraph of careful caveats. The caveats are right and stay;
their position costs the project its first impression.

## Decision
1. **Track B clip** (`docs/media/sketch.gif`, 5 to 7 s), same page, sketch stage: the scanned
   sketch appears; a scan line sweeps it and the stroke centre lines light up in cyan; fitted
   lines, arcs and circles snap on one by one in amber, each with its fit error; the
   constraint pass flashes the pairs it made equal, concentric or parallel; the raster fades
   and the clean drawing remains with its entity count; the `part.dxf` badge. Real time on
   screen (about 90 ms for the example; the clip is about 60 times slower and says so).
   Input: a generated sketch of the hardest readable level, chosen by package C from at
   least five seeds; a photo of a hand sketch replaces it when the owner supplies photos
   (decision 0042 item 4, still open).
2. **README, top section**, in this order and nothing else above the fold:
   a. name and one line: `STL in. Editable CAD out. Watch every decision.`
   b. the hero GIF, linked to `docs/media/hero.mp4`;
   c. one caption line with the measured figures of that run and the credit of the part, and
      the sentence `Playback is slowed; the clock in the clip is the real one.`;
   d. three short lines: what it writes (CadQuery script, STEP, OpenSCAD, exact STL, named
      parameters), how it runs (laptop CPU, no LLM, no cloud, no model download), how honest it
      is (benchmark sentence: 24 of 40 real files at exact IoU 0.97, median 2.9 s, with the
      link to the report);
   e. a three-line quick start;
   f. the Track B GIF at half width with one line;
   g. links: gallery, results, plan.
   The long status paragraph moves, unchanged in substance, to a section `Status and limits`
   directly below, so no caveat is lost.
3. No badge that is not true (CI has not been green; no badge). No star count, no "fastest".
4. README numbers come from `docs/media/hero.json` and `docs/results/m3-numbers.md`
   (decision 0049 item 7).

## Consequences
- The first screen makes a narrower claim than before (one part, its numbers) and points to the
  full picture one scroll below.
- Track B is visible but second, as decision 0003 positioned it.
