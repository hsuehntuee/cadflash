# 0054. Demo milestone review: what was built, what the frames show, what changes

Status: accepted
Date: 2026-12-11

## Context
The five packages of `docs/plan-demo.md` were built in one shared tree in two waves, verified,
and fixed once. The lead then ran the plain suite, decoded frames from the shipped GIFs, opened
them, opened every reel of the gallery at 1280 x 720 and 844 x 390, and read the reel of the
hero run field by field. Reports of the packages: `docs/results/demo-A-reel.md` to
`demo-E-gallery.md`. Provenance of the media: `docs/media/hero.json`.

Looking at the frames found two defects that the tests and the frame check had passed. Both
were in the reel builder, both were fixed by the lead in this review, and the hero clip and the
gallery were built again from the same run (items 1 and 2 below). The figures in this record
are those of the final files.

## What was achieved against the plan

| # | Deliverable | Target | Measured | |
|---|---|---|---|---|
| 1 | `hero.gif` | 960 px, at most 8 MB, target 6 MB | 864 x 486, 10 fps, 128 colours, 16.5 s, 7,629,215 B | budget met; width and target missed |
| 1 | `hero.mp4`, `hero.webm`, `hero.png` | 1080p, 6 MB, 5 MB, 0.6 MB | 4,610,029 B, 4,879,484 B, 264,970 B | met |
| 2 | `sketch.gif`, `sketch.mp4` | 2.5 MB, 2 MB | 960 x 540, 6.8 s, 1,525,012 B; 894,858 B | met |
| 3 | `hero.json` | every number on screen, no local path | written by the recorder; a test compares the README caption with it | met |
| 4 | Gallery, one file | at most 6 MB, target 4 MB, one approximate result | 4,693,554 B, 9 reels (5 real: 2 CC0, 3 CC BY; 2 generated; 2 sketches), `thingi_70921` approximate at exact IoU 0.947 | budget met; target missed |
| 5 | `cadflash reel`, `cadflash showcase`, `/showcase`, `/api/reel` | as plan 6.5 | built; hero reel 488,448 B embedded (limit 900,000) | met |
| 6 | README top section | hero, one caption of measured figures, status one section down | done | met |
| 7 | `tools/record_demo.py`, `check_frames.py`, `build_gallery.py` | one command each | done; `check_frames.py` on the kept frames of the final recording: passed | met |
| | Plain suite | green | 1262 passed, 185 deselected (slow tier, not run), 235 s | met |

The hero run (one run, laptop CPU, machine not empty): `thingi_65004`, 14 loop steps, 12
operations after the clean-up, exact IoU 0.978, loop 4,016 ms, 5,144 ms end to end without
STEP. Live edit during the recording: 75 frames, 26.9 to 52 ms per exact rebuild, median
37.9 ms. Track B clip: 24 steps, coverage 1.000, loop 110 ms.

## What the lead found by looking, and fixed in this review

1. **Skins over the open faces during the build.** In the first recording the rebuild view
   showed flat panels standing in front of and behind the case from step 3 to step 14, and the
   poster `hero.png` was one of those frames. Cause: the trace stores coordinates with four
   decimals. The block is 81.9291 wide and ends at 40.96455; the cavity polygon is written as
   40.9645. Replayed from the trace, the cut ends 0.00005 mm short of the outer face and leaves
   a watertight skin over the opening (measured: 1,483 mm2 of inward-facing triangles on the
   +x face in states 1 to 13, 0 in `model.stl`, which is built from unrounded numbers). The
   reel builder now moves a cut's polygon corners and extrusion limits that lie within
   0.001 mm of the material's bounding box onto the box before it replays the action
   (`reel.py`, `_States._flush`; display only). After the fix: 0 mm2 in all 14 states, volumes
   unchanged to 0.1 mm3. A test builds the case and fails without the fix.
2. **The build clock.** The first recording ended the build on `real time 2,343 ms of
   4,016 ms`. Plan 5.2 counted a step from its `observe.scan` event; the loop writes that
   event after the step has observed and decided, so step 0's 1.2 s were missing. The reel now
   counts from `run.start`: a step ends at the loop time of its verify event and starts where
   the one before it ended. The final recording ends the build on `real time 3,644 ms of
   4,016 ms, shown 2.0 x slower`; the last 372 ms are the stop decision and the end of the
   loop. The slow-down figure was right before and is unchanged (8.2 s of build for 4,016 ms).
   This amends plan 5.2.
3. **GIF ladder.** With the skins gone the frames carry more detail and the 900 px GIF is
   8,136,009 B, over budget. One more step was added after 900 px: 864 px (7,629,215 B). This
   amends decision 0050 item 4. A width must give an even 16:9 height; 840 and 848 do not and
   the frame check rejects them.

## Decisions on the open points of the builders

4. **Display mesh of the target (package A against plan 5.2): approved.** The edge limit is
   max(diagonal / 100, 3.5 voxel pitches). The heat is sampled in a window of 7 voxels, so
   shorter edges carry no information, and diagonal / 100 gave 214,000 to 289,000 vertices.
5. **Kernel edit (`mesh_kernel.py`, on the do-not-edit list): approved, with a condition.** A
   cut that lies flush with the material's bounding box is grown outward, so that the cavity
   cut no longer leaves a zero-thickness lid in the exported `model.stl`. That was a defect of
   the product, not of the demo: every CAD user would have seen a closed box. The volume
   argument is sound, the new test fails without the fix, and the suite is green. Condition:
   the fix has not been run on `real_v0` or `a_mesh_v2`. The first job of M4 runs both and
   compares counts and IoU with the M3 tables before anything else changes.
6. **Frame-check motion threshold 0.03 with holds at the turns of an edit drag: approved**, for
   the reasons measured in `demo-D-media.md`.
7. **Review folders.** The stills the criteria asked for now exist: frames decoded from the
   final GIFs in `cadflash_out/demo/review_gif/`, gallery stills at both sizes in
   `cadflash_out/gallery/review/` (not committed).

## What fell short

Is the clip impressive? The build is: a real downloaded part, residual cooling on the left,
ghost candidates, a growing feature list, the real clock. The last third is not yet.

| # | Gap | Evidence | Size |
|---|---|---|---|
| a | **The edit does not read.** The camera does not move to the edited feature (plan section 3 asked for it). The hole whose diameter is dragged is a few pixels seen edge-on; the notch change is visible but small. The slider shows the parameter's own range (0.35 to 7.31) while the drag is 3.5 to 6.5. | frames at 12.8 s and 14.3 s | the main gap |
| b | **The rebuild is visibly not the target in two places**: the right lug is a plain block without its rounded top and hole, and the corner ribs differ. Honest (exact IoU 0.978 is on screen) and the residual shows it, but a viewer compares the two pictures. | frames at 11.5 s and 15.3 s | search quality, M4 |
| c | Confidence bars are short (0.03 to 0.20) and read as "unsure". The number is the policy's own margin, not a probability. | every build frame | wording |
| d | The GIF is 864 px and 7.6 MB; GitHub shows it, but it loads slowly on a phone. The MP4 is 4.6 MB at 1080p. | sizes above | owner item (MP4 in the README) |
| e | The gallery at 844 x 390 (a phone held sideways) does not fit one screen: header and metric strip take 40% of the height and the stage is cut; the page scrolls. | `sheet_end_844x390.png` | layout |
| f | Export shows three badges and a code card; `model.py` has no badge of its own, and STEP is absent in the gallery runs made with `--no-step`. | frames at 15.3 s | small |
| g | In the Track B clip eleven snaps share 0.8 s and none can be read; a third of the stage is empty; the input is a generated sketch, not a photo. | sketch frames | needs the owner's photos (0053 item 7) |
| h | Results still vary between runs, so a new recording can show a different feature list. | decision 0043 | M4 package R |
| i | Not measured: headed playback against the screen refresh, any browser other than Chrome, any phone. | | |

## Decisions for the next milestone

8. **M4 goes ahead as planned** (`docs/plan-next.md`: reproducible runs, thin walls from the
   mesh, one revolve kind, speed). The demo does not change its targets.
9. **A small package D2 runs inside M4**, in the showcase files only: the edit camera and
   slider range (gap a), the confidence wording (c), the phone-landscape layout (e), the
   fourth badge (f), snaps spread over the fit beats in the sketch stage (g, first part).
   Acceptance is by frames opened by the builder and again by the lead.
10. **A reviewer looks at frames before a package is called done.** Both defects of this
    review were visible in the first still and passed every automatic check. The frame check
    gains a test for item 1: no state of a mesh reel may carry inward-facing triangles on a
    face of its bounding box that the final solid does not have.
11. **The media are recorded again at the end of M4**, after package R makes runs repeatable,
    and only then is a post considered (decision 0053 item 6 stands: green CI and the M4
    held-out result first).
12. **The trace keeps four decimals.** The replay tolerance of item 1 is the fix; six decimals
    would grow every trace and change the hashes M4 is about to freeze.

## Consequences
- Plan 5.2 (`t0_ms`, `t1_ms`) and decision 0050 item 4 (GIF ladder) are amended by items 2
  and 3; `docs/plan-demo.md` is closed.
- `tools/record_hero.py` and the M1 media tests are retired at the end of M4, as decision
  0050 item 6 says.
- Owner items: decision 0053 stands unchanged; nothing new needs a download.
