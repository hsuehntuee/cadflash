# 0050. Media: formats, budgets and how they are recorded

Status: accepted
Date: 2026-12-11

## Context
GitHub shows a GIF in a README from a repository file; a video plays inline only when it was
uploaded through the web editor (it then lives on GitHub's attachment host, which is a step for
the owner). M1 recorded the GIF with Playwright driving the installed Chrome and Pillow writing
the GIF. Checked on the development machine on 2026-12-11: Playwright launches Chrome with
`channel="chrome"`; the `imageio-ffmpeg` package that is already installed carries an ffmpeg 7.1
binary with `libx264`, `libvpx-vp9` and the `gif` encoder. Nothing needs a download.

## Decision
1. **Deliverables** under `docs/media/`:

   | File | What | Budget |
   |---|---|---|
   | `hero.gif` | Track A hero, 960 x 540, 12.5 frames per second (80 ms per frame), 14 to 18 s, loops | at most 8 MB; target 6 MB |
   | `hero.mp4` | same clip, 1920 x 1080, 25 frames per second, H.264 yuv420p, `+faststart` | at most 6 MB |
   | `hero.webm` | same, VP9 | at most 5 MB |
   | `hero.png` | poster: the frame at the end of the build, 1920 x 1080 | at most 600 KB |
   | `sketch.gif` | Track B clip, 960 x 540, 12.5 frames per second, 5 to 7 s | at most 2.5 MB |
   | `sketch.mp4` | same, 1920 x 1080 | at most 2 MB |
   | `hero.json` | provenance and every number on screen (decision 0049 item 8) | text |

2. **Recording** is `python tools/record_demo.py`: run the command on the input, build the
   reel, start the local server, open `/showcase?capture=1` in headless Chrome (Edge as a
   fallback) at 1280 x 720 with a device scale factor of 1.5, then for every frame call
   `await __showcase.seek(k / 25)` and take a screenshot (one pass, 25 frames per second). Frames are PNG files under
   `cadflash_out/demo/frames/` (gitignored). No screen capture, no real-time capture: software
   WebGL is slow, and seeking makes the motion exact.
3. **Encoding**: the videos from all frames with the ffmpeg binary of `imageio-ffmpeg`, located
   through `imageio_ffmpeg.get_ffmpeg_exe()`. The GIF from every second frame (12.5 frames per
   second), scaled to 960 with Lanczos, one global palette (ffmpeg `palettegen` with
   `stats_mode=diff`, `paletteuse` with `dither=bayer:bayer_scale=5:diff_mode=rectangle`).
   Pillow with the M1 palette code is the fallback when ffmpeg is missing; then no video is
   written and the tool says so.
4. **If the GIF is over budget**, in this order: 128 colours; 10 frames per second; 900 px wide;
   shorten the hold at the end. Never by cutting steps (decision 0049 item 1).
5. **Frame check** is part of the tool (`tools/check_frames.py`): no frame is blank or
   near-uniform, consecutive frames differ during motion segments and are not identical for
   more than the planned holds, no frame differs from its neighbours so much that it reads as a
   flash, the last frame and the first are close enough to loop, sizes are within budget.
   It also writes a contact sheet and six full-size stills, which a person or an agent must
   look at: text readable at 960 px, nothing overlapping, nothing cut off.
6. `tools/record_hero.py` stays for now, because tests reference it; it is not used for the
   README any more and is removed when those tests are updated in M4.
7. `imageio-ffmpeg` is a recording-time tool only. It is not added to any extra; the recorder
   says what is missing when it is not installed.

## Consequences
- The hero can be recorded again after any change with one command; M4 must do so.
- The MP4 can be put at the top of the README only by the owner, through GitHub's web editor
  (decision 0053). Until then the README shows the GIF and links the video files.
- About 450 PNG frames of 1920 x 1080 are written per recording, about 150 to 300 MB, under
  `cadflash_out/`; the tool deletes them unless `--keep-frames`.
