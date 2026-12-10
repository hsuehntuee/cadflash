# Demo package D: the clips, hero.json and the README

Date: 2026-12-11. Plan: `docs/plan-demo.md` sections 3, 7 and 9. Decisions 0045, 0049, 0050, 0052.

## What was built

| File | What |
|---|---|
| `tools/record_demo.py` | `hero`, `sketch`, `all`. Runs the command, builds the reel, records the showcase page frame by frame in headless Chrome (1280 x 720, device scale factor 1.5, `await __showcase.seek(k / 25)` per frame), encodes with the ffmpeg of `imageio-ffmpeg`, runs the frame check, writes `docs/media/*` and `hero.json`, prints the stills to look at. |
| `tools/check_frames.py` | The frame check of plan section 7 (blank, motion, flash, loop, text, budgets), stills and a contact sheet. Usable on its own: `python tools/check_frames.py FRAMES --plan plan.json [--media docs/media] [--stills DIR]`. |
| `docs/media/hero.gif`, `hero.mp4`, `hero.webm`, `hero.png` | The hero clip and poster. |
| `docs/media/sketch.gif`, `sketch.mp4` | The Track B clip. |
| `docs/media/hero.json` | Provenance and the numbers on screen (decision 0049 item 8), one entry per clip. |
| `README.md` | New top section (decision 0052 item 2); the old status paragraph moved unchanged to `Status and limits`. |
| `tests/ui/test_demo_media.py` | Frame check on synthetic clips, recorder helpers, `cadflash demo b --family --level`, hero.json against the files and budgets, README top section and caption against hero.json. |

The hero is recorded with the edit live: the recorder starts the local server of `cadflash ui` on the run's trace and
puts the reel it built (with the credit line) into the server's own reel cache, so `/api/reel` serves exactly that reel
and every edit frame is rebuilt by `/api/execute`. The recording fails when the page reports no live edit. The sketch
is recorded from a self-contained page over `file://`.

## The recorded run (one run, busy laptop, not a benchmark)

`cadflash convert thingi_65004.stl -o run` (with STEP), attempt 1 of 1, 13th Gen Intel Core i9-13900H, Windows 11:
`converged`, 14 loop steps, 14 operations before and 12 after the clean-up, exact IoU 0.9781 (loop voxel IoU 0.9863),
40 parameters (4 shared). Loop 4,016 ms, total 5,144 ms without STEP, STEP 3,078 ms. The planning run had 0.9794;
three more runs of the same command on this tree gave 0.9794, 0.9794 and 0.9781 (results vary between runs until M4).

Edits (plan 3.2), chosen by looking at frames: `hole_1_d` 3.5 to 6.5 mm (the lug hole; the automatic range 0.35 to
7.3 mm ends with the lug nearly cut away), then `pocket_2_size_y` 6 to 20 mm (the cable notch in the front wall, which
the camera faces). The automatic second choice, `body_thickness` 2.5 to 99 mm, leaves the lugs and ribs standing as
pillars. Live round trip during the recording: 28.1 to 47.9 ms, median 38.9 ms (75 frames). The hole is small at
960 px; the notch is the clearly visible edit.

## Media

| File | Bytes | Budget | Format |
|---|---|---|---|
| `hero.gif` | 7,629,215 | 8,000,000 (target 6,000,000) | 864 x 486, 10 fps, 128 colours, 16.5 s |
| `hero.mp4` | 4,610,029 | 6,000,000 | 1920 x 1080, 25 fps, H.264 crf 23, yuv420p, faststart |
| `hero.webm` | 4,879,484 | 5,000,000 | 1920 x 1080, 25 fps, VP9 crf 32 |
| `hero.png` | 264,970 | 600,000 | 1920 x 1080, end of the build (10.64 s) |
| `sketch.gif` | 1,525,012 | 2,500,000 | 960 x 540, 12.5 fps, 256 colours, 6.8 s |
| `sketch.mp4` | 894,858 | 2,000,000 | 1920 x 1080, 25 fps, H.264 crf 18 |

The hero figures are those of the lead's re-recording of the same run after the review (decision 0054: the reel's
step clock and the skins in the replayed states were fixed, so the frames changed). The hero GIF went down the
whole ladder of decision 0050 item 4 and one step further: 256 colours 12.5 fps 960 px 12.2 MB; 128 colours 9.7 MB;
10 fps 8.8 MB; 900 px 8.1 MB, over budget; 864 px 7.6 MB (step added by decision 0054). Both views orbit, so most
pixels change every frame; `dither=none` saved only 8 to 10 % in a side test, so the decision's Bayer dither was
kept. The GIF is within its budget but over the 6 MB target and is 864 px wide, not 960; the MP4 is the
full-quality version. Capture time: 124 s for 412 frames (hero), 81 s for 170 frames (sketch); a full
`record_demo.py hero` takes about 4 to 7 minutes, most of it encoding. Live round trip in the final recording:
26.9 to 52 ms, median 37.9 ms (75 frames).

## Frame check: final thresholds

| Check | Value | Measured on the hero |
|---|---|---|
| not blank (std, of 255) | 4, skipped in the first 0.4 s and the last 0.25 s (the fades) | lowest 25.1 |
| motion (mean absolute difference at 480 px) | 0.03 (plan: 0.15), never two identical frames | scan 0.33 to 0.68, build 0.43 to 1.12, edit 0.008 to 0.30 |
| holds | runs of frames where the edit slider value does not change, plus 3 frames of easing | 2 holds, at the turn of each drag |
| no flash | 25 | passed |
| loop | first and last frame mean under 30 | 0.0 and 2.65 |
| text | metric strip (x 640 to 1276, y 6 to 50) and bottom line (x 900 to 1276, y 682 to 712) not empty after the intro | passed |

The plan's 0.15 failed on frames that do move: in the edit only the knob and one feature change (0.04 to 0.15), and in
the sketch clip a thin scan line or one entity being drawn over a still drawing changes few pixels (lowest 0.043).
Identical frames are still refused everywhere outside the holds.

## Stills (looked at)

`cadflash_out/demo/hero/stills/` and `cadflash_out/demo/sketch/stills/` (not committed), at 1920 x 1080 and as GIF
frames: intro, scan, step 1, step 3, build end, clean-up, edit, export, end card; sketch intro, scan, fit, fit end,
constraints, export. Judged against plan section 7: text readable at 960 px; no text over text; the credit is on
screen with the part; the speed statement is on screen for the whole build; add (green) and cut (orange) differ; the
heat shrinks between step 1, step 3 and the end. The rebuild of the hero is now an open box like the target (see
below), and the scan's region boxes lie inside the part.

## Defects found and fixed outside this package (lead fixes after wave 1)

- **Closed lid over the hollow rebuild** (`src/cadflash/track_a/mesh_kernel.py`). A cut whose profile ends exactly on
  the part's outer face left a zero-thickness sheet: the cross-section code quantises 2D coordinates (24.7239 became
  24.72389999777) while the add's extrusion limits are not quantised, so the two faces missed by about 2e-9 mm and
  manifold3d kept both. `model.stl` of `thingi_65004` carried 9,736 mm^2 of faces at the top. `program_to_manifold`
  now grows a cut's tool outward where its faces lie on the material's bounding box (a strip outside each such
  profile edge, and the extrusion limits); everything added lies outside the material, so volumes and IoU are
  unchanged (12,813.106 mm^3 before and after on that program). The search's `ExactJudge` is untouched. Test:
  `tests/track_a/test_mesh_kernel.py::test_cut_flush_with_the_top_face_leaves_no_sheet` (fails before the fix).
- **Region boxes in the wrong frame** (`src/cadflash/ui/reel.py`). The search writes a scan region's `bbox` in its
  sketch plane's frame (u, v, n); the reel copied it as world coordinates, so YZ and XZ regions were rotated (z from
  -37.3 to 28.4 on a part spanning 0 to 24.7). `_world_box` maps them through `PLANE_AXES`. Tests in
  `tests/ui/test_reel.py`.
- **Sketch layout** (`showcase.js`): a sketch reel showed the mesh labels `target` and `rebuild` over one view; it
  now shows `sketch and fit` only. The program column scrolled by a fraction of a line, leaving a half-cut line under
  its heading in the 24-step sketch; it now scrolls by whole lines.
- `cadflash demo` gained `--family` and `--level`, so the sketch command is the plan's `cadflash demo b --seed N` form.

## Build clock (open item of the first version, closed by decision 0054)

The first recording ended the build on `real time 2,343 ms of 4,016 ms, shown 2.0 x slower`: the reel counted a
step from its `observe.scan` event, which the loop writes after the step has observed and decided, and from the
first such event, so step 0's 1.2 s were not on the clock. The reel now counts from `run.start`; a step ends at
the loop time of its verify event and starts where the one before ended. The final recording ends the build on
`real time 3,644 ms of 4,016 ms, shown 2.0 x slower`; the remaining 372 ms are the stop decision and the end of the
loop, after the last step, and the clean-up segment shows 4,016 ms.
