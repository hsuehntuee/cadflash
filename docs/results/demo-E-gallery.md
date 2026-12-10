# Demo package E: the replay gallery and the credits

Date: 2026-12-11. Plan: `docs/plan-demo.md` sections 5.4, 8 and 9. Decisions 0049 and 0051.

## What was built

| File | What |
|---|---|
| `tools/build_gallery.py` | Runs every slot with the released commands into `cadflash_out/gallery/` (not committed), builds the reels, writes `docs/gallery/index.html`, `gallery.json` and `README.md`. `--reuse` keeps earlier run folders. |
| `docs/gallery/index.html` | One self-contained showcase page, 9 reels and a picker, the `About` drawer. 4,693,554 bytes (budget 6 MB, target 4 MB). Opens from `file://`; no URL and no path outside itself except the two relative `About` links (`README.md` next to it and `../results/m3-report.md`, both inside `docs/`, so GitHub Pages from `/docs` serves them). |
| `docs/gallery/gallery.json` | Inputs, commands, licences, status, exact IoU, operations, loop and total time, sweeps and embedded size per reel. |
| `docs/gallery/README.md` | How it was built, a table of the runs, the credits. |
| `bench/make_notice.py`, `NOTICE` | Section 4, written from `gallery.json`: every embedded real file with title, author, licence, source link and the re-encoded, re-oriented statement. Sections 1 to 3 are byte-identical to before. |
| `tests/ui/test_gallery.py` | Page against `gallery.json`, no external reference, licences, an approximate reel present, NOTICE section 4 and the gallery README list every embedded file, `make_notice` on a synthetic gallery, and every reel loaded and played to its end from `file://` in headless Chrome with its credit on screen. |

## Contents (one run each, 2026-12-11, i9-13900H laptop, busy machine)

| # | Part | Licence | Status | Exact IoU | Ops | Loop | Embedded |
|---|---|---|---|---|---|---|---|
| 1 | `thingi_65004` Arduino case (the hero reel, same run as `docs/media/hero.*`) | CC0 | converged | 0.9781 | 12 | 4,016 ms | 488,448 B |
| 2 | `thingi_65002` Arduino case, lid side | CC0 | converged | 0.9718 | 10 | 3,188 ms | 438,212 B |
| 3 | `thingi_57854` bracket | CC BY | converged | 0.9950 | 3 | 618 ms | 138,688 B |
| 4 | `thingi_69264` parts tray | CC BY | converged | 0.9776 | 5 | 3,097 ms | 116,660 B |
| 5 | `thingi_70921` cartridge housing | CC BY | approximate | 0.9466 | 19 | 5,177 ms | 992,956 B |
| 6 | generated flange (`a_mesh_v2` family `flange`, seed 3, clean) | generated | converged | 1.0000 | 7 | 1,023 ms | 1,215,120 B |
| 7 | generated L bracket (`l_bracket`, seed 2, clean) | generated | converged | 0.9983 | 4 | 416 ms | 216,648 B |
| 8 | sketch `rounded_rect_plate_holes`, level 3, seed 1 | generated | converged (coverage 1.000) | - | 24 steps | 109 ms | 460,684 B |
| 9 | sketch `l_bracket_filleted`, level 3, seed 1 | generated | converged (coverage 1.000) | - | 16 steps | 86 ms | 427,164 B |

The approximate slot tried `thingi_46529` first (public domain, approximate in the M3 benchmark run); this time it
converged, so the builder took the next candidate, `thingi_70921`, which ended approximate and is shown with its
residual. Reel 8 is a fresh run of the same sketch command as the Track B clip (109 ms against 110 ms there). The
reels after the hero use a display mesh of at most 20,000 vertices (the hero's reel keeps 40,000). No CC BY-SA file is
embedded, so the page carries no share-alike condition.

All nine reels were loaded and screenshotted at the end of their build or fit and with the `About` drawer open:
every view is non-empty, every real part shows its credit (`"Atari 2600 Cartridge Housing" by joegrand, CC BY` and so
on), no console error. The `About` text states the version, date, machine, that edits are recorded stops, and the
benchmark line (24 of 40 at 0.97 in the M3 run) with the link to the report.

## Commands

    python tools/record_demo.py hero      # first, so slot 1 reuses the hero reel
    python tools/build_gallery.py
    python bench/make_notice.py           # NOTICE section 4 from gallery.json
