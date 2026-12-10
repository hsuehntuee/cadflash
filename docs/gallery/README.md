# cadflash replay gallery

`index.html` is one self-contained page: open it in a browser after cloning (it works from `file://`,
no server, nothing loaded from the network). Pick a part at the bottom, play, scrub the timeline,
drag on the view to orbit. Every frame is computed from the run's trace; the clock on screen is the
run's own and the bottom line says how much slower it is shown. Edits are recorded stops (each rebuilt
by the exact kernel when the page was built); `cadflash ui RUN/trace.jsonl`, then `/showcase`, makes
the edit live.

Built with `python tools/build_gallery.py` from cadflash 0.3.0.dev0 (commit cfbdaf6) on 2026-12-11, 13th Gen Intel(R) Core(TM) i9-13900H, Windows 11. One run per part, unedited. Numbers per reel are in
`gallery.json`. Benchmark context: 24 of 40 real Thingi10K files reach exact IoU 0.97 in the M3 run
(`docs/results/m3-report.md`); results vary between runs until M4.

| # | Part | Command | Status | Exact IoU | Ops | Loop |
|---|---|---|---|---|---|---|
| 1 | Arduino case | `cadflash convert thingi_65004.stl -o run` | converged | 0.9781 | 12 | 4,016 ms |
| 2 | Arduino case, lid side | `cadflash convert thingi_65002.stl -o run --no-step` | converged | 0.9718 | 10 | 3,188 ms |
| 3 | Bracket | `cadflash convert thingi_57854.stl -o run --no-step` | converged | 0.9950 | 3 | 618 ms |
| 4 | Parts tray | `cadflash convert thingi_69264.stl -o run --no-step` | converged | 0.9776 | 5 | 3,097 ms |
| 5 | Cartridge housing | `cadflash convert thingi_70921.stl -o run --no-step` | approximate | 0.9466 | 19 | 5,177 ms |
| 6 | Flange (generated) | `cadflash convert flange_3.stl -o run --no-step` | converged | 1.0000 | 7 | 1,023 ms |
| 7 | L bracket (generated) | `cadflash convert l_bracket_2.stl -o run --no-step` | converged | 0.9983 | 4 | 416 ms |
| 8 | Sketch: plate with holes | `cadflash demo b --seed 1 --family rounded_rect_plate_holes --level 3` | converged | coverage 1.000 | 24 steps | 109 ms |
| 9 | Sketch: filleted L bracket | `cadflash demo b --seed 1 --family l_bracket_filleted --level 3` | converged | coverage 1.000 | 16 steps | 86 ms |

## Credits

The real parts are files of Thingi10K (Q. Zhou and A. Jacobson, 2016) from Thingiverse, embedded in
the page as re-encoded, re-oriented display meshes. Each keeps its licence; no CC BY-SA file is
embedded. The same list is in `NOTICE`, section 4.

- Arduino case: "Arduino Cases" by variador, CC0, https://www.thingiverse.com/thing:20739 (Thingi10K file `thingi_65004.stl`)
- Arduino case, lid side: "Arduino Cases" by variador, CC0, https://www.thingiverse.com/thing:20739 (Thingi10K file `thingi_65002.stl`)
- Bracket: "Bracket for Panasonic Oral Irrigator Tips Holder" by takuya, CC BY, https://www.thingiverse.com/thing:17789 (Thingi10K file `thingi_57854.stl`)
- Parts tray: "Bike Stand Tool & Parts Tray  // Park & Spin Doctor" by cdaringe, CC BY, https://www.thingiverse.com/thing:22569 (Thingi10K file `thingi_69264.stl`)
- Cartridge housing: "Atari 2600 Cartridge Housing" by joegrand, CC BY, https://www.thingiverse.com/thing:23216 (Thingi10K file `thingi_70921.stl`)

The generated parts and sketches are made by cadflash's own generators; they carry no third-party
rights.
