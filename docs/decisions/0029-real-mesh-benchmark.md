# 0029. Real-mesh benchmark `real_v0`: protocol, split, licences

Status: accepted
Date: 2026-12-09

## Context
Forty meshes from Thingi10K are available outside the repository with a manifest (file, name,
source URL, licence, author, attribution text, triangles, bounding box, watertight, category).
Licences: CC BY-SA, CC BY, CC0 and public domain. They were picked for being mechanical; some
are still outside what axis-aligned extrudes can express. The lead has already run all 40 on
the M1 code (decision 0024) and six of them at other resolutions.

## Decision
1. **Location.** The benchmark reads the folder named by the environment variable
   `CADFLASH_REAL_STL`; when it is unset it looks for `../cadflash-data/real_stl` next to the
   repository. The files are used in place and are not copied into the repository or into
   benchmark output (outputs hold results and our own rebuilt meshes only). No committed file
   contains a path of the development machine.
2. **Split.** Fixed now, by rule, in `bench/real_split.json`:
   - `dev` (23 files): the six files the lead probed at other resolutions (`thingi_107066`,
     `129107`, `145331`, `153951`, `65002`, `70921`) and every second file of the remaining 34
     in file-name order, starting with the first.
   - `test` (17 files): the others (`thingi_136023`, `240292`, `363052`, `37568`, `42638`,
     `42974`, `44710`, `482738`, `54820`, `58069`, `65003`, `65561`, `70923`, `735907`, `84916`,
     `85860`, `98163`).
   The packages may open, view and tune on `dev`. They do not run, open or look at results of
   `test` files; the lead runs `test` once on the merged tree. M1-code baseline by split:
   dev 7/23 success, test 1/17.
3. **Scoring** (no ground truth exists): exact volume IoU of the rebuilt program against the
   input in the input frame (128^3 voxel IoU when the input is not a valid manifold, flagged);
   `success` at 0.97 and `tight` at 0.995; surface distance; the cleanliness report and
   `clean success` (decision 0025); operations; `unexplained` fraction; in-process time, cold
   time and STEP time separately. Every one of the 40 files appears in the table. No file is
   removed after its result is known. The category from the manifest is shown, so a reader can
   see which failures are organic or angled shapes.
4. **Wording.** The numbers are quoted as "40 mechanical meshes from Thingi10K, chosen by us":
   it is a small, hand-picked set, and the README says so next to the number.
5. **Honest self-report check.** For every file the IoU in `summary.json` must agree with the
   benchmark's independent score within 0.002. This is a test of the tool, not of the part.
6. **Attribution.** `NOTICE` at the repository root lists every file of the set with the
   manifest's attribution text, because result tables and images derived from them are
   published. Pictures of CC BY-SA parts in the README or the gallery carry the attribution in
   the caption and are marked CC BY-SA.
7. **Files in the repository.** At most three small CC0 files (`thingi_65002`, `65003`, `65004`,
   "Arduino Cases") may be copied to `tests/data/real/` for tests that must run in CI, listed in
   `NOTICE` with source and licence. `65003` is a `test` file, so only `65002` and `65004` are
   copied. The originals are ASCII STL (251 KB and 370 KB); the copies are re-encoded as binary
   STL with the same triangles (under 100 KB each), and `NOTICE` says so.
8. **Size.** Forty parts is too few for percentages to mean much; counts are quoted (`16/40`),
   not percentages alone. A larger set is requested from the owner (`docs/plan-m2.md`,
   section 9).

## Consequences
- Tests that need the full set carry the `real` marker and skip when the folder is missing.
- The lead's own first look (all 40 on the M1 code) is the published baseline; it involved no
  tuning. The six probed files are in `dev` for that reason.
