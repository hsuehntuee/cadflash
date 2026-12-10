# 0051. A one-file replay gallery under `docs/gallery/`

Status: accepted; publishing it with GitHub Pages is proposed, awaiting owner approval (0053)
Date: 2026-12-11

## Context
A GIF is watched; a page that can be scrubbed, orbited and edited is believed. SPEC M5 lists a
hosted gallery as a launch item. The showcase page and the reel make it cheap now: several
reels in one HTML file that opens from `file://` and can later be served unchanged by GitHub
Pages from `docs/`.

## Decision
1. `docs/gallery/index.html` is one self-contained file written by
   `python tools/build_gallery.py`: the showcase page with several embedded reels and a part
   picker. No other file is needed to open it. Budget: at most 6 MB, target 4 MB. A second,
   small file `docs/gallery/README.md` says how it was built and lists the credits.
2. Contents (final choice by package E, by looking at each reel; all from the development
   split or generated):

   | Slot | Part | Why |
   |---|---|---|
   | 1 | `thingi_65004` Arduino case, CC0 | the hero part; the same reel as the GIF when package D has written it |
   | 2 | `thingi_65002` Arduino case lid side, CC0 | second real file without attribution burden |
   | 3, 4 | two of `thingi_153951` (RasPi case, CC BY), `thingi_57854` (bracket, CC BY), `thingi_59492` (mount, CC BY), `thingi_69264` (tray, CC BY) | real, credited on screen and in NOTICE |
   | 5 | one dev file that ends `approximate` (for example `thingi_46529`, public domain, or `thingi_70921`, CC BY) | the honest failure (decision 0049 item 6) |
   | 6, 7 | two generated parts (a flange and a bracket from `a_mesh_v2`) | exact results in a fraction of a second |
   | 8, 9 | two sketches (Track B) | the second command |

3. Licences: CC0, public-domain and CC BY files only. No CC BY-SA file is embedded, so the page
   as a whole carries no share-alike condition. Each reel shows its credit on screen whenever
   the part is on screen; NOTICE gets a section that lists every embedded file with title,
   author, licence, source link and the statement that the mesh is embedded in a re-encoded,
   re-oriented form.
4. The page states what it is at the top: recorded runs of cadflash 0.3.0.dev0, date, machine,
   that edits are recorded stops, and the benchmark line of decision 0049 item 6 with a link to
   `docs/results/m3-report.md`.
5. With the local server the same reels are live: `cadflash ui RUN_DIR/trace.jsonl` then
   `/showcase`.
6. The gallery is built from run folders under `cadflash_out/gallery/`; those are not
   committed. The builder writes `docs/gallery/gallery.json` (inputs, commands, sizes, numbers
   per reel) so that the page can be rebuilt and checked.
7. GitHub Pages is not enabled by us. `docs/gallery/index.html` uses no absolute URL and no
   path outside itself, so "Pages from `/docs` on `main`" would serve it at
   `/cadflash/gallery/` without a change.

## Consequences
- A file of several MB is committed and changes whenever it is rebuilt; it is rebuilt at
  milestones, not on every commit.
- Three CC BY meshes are redistributed inside the page (re-encoded). This is within the
  owner's rule (small CC0 or CC BY files with attribution in NOTICE).
- The README links the file; on github.com a click shows the HTML source until Pages is on.
  The README therefore also says `open docs/gallery/index.html after cloning`.
