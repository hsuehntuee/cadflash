# 0025. Cleanliness is a headline metric

Status: accepted (amends decisions 0004 and 0020; their other points stand)
Date: 2026-12-09

## Context
The owner's worry: the result could be a pile of small dirty features and slivers that happens to
have the right volume. The measurements agree that this can happen. Volume IoU does not see it:
in M1 three crossing holes came back as eight operations (IoU 0.9972), an enclosure as 14
operations against an ideal 11, and on the real meshes (decision 0024) programs of 20 to 28
steps appear. Nothing in the result tells the user which of those operations matter.
A CAD user judges a rebuilt part by the feature list first: is it short, is every feature
something they would have drawn, are the numbers the numbers of the part.

## Options
1. Keep success and time; mention program length as a secondary number.
2. Add a "cleanliness" score as a weighted sum. One number, but nobody can check it.
3. Define cleanliness as a short list of countable defects, each with a rule that needs no
   ground truth (so it works on real meshes), report the counts, and make "clean" a pass/fail
   tier next to success.

## Decision
Option 3.

### Defects (computed by `cadflash.track_a.cleanliness.cleanliness_report`)
All are computed from the final program, the exact kernel and the target mesh. `min_feature`
is `max(0.4 mm, 0.4% of the bounding-box diagonal of the target)` unless the user sets
`--min-feature`.

| Field | Meaning | Clean when |
|---|---|---|
| `redundant_ops` | operations whose removal changes the exact volume IoU against the target by less than 1e-4 or improves it | 0 |
| `tiny_ops` | operations whose own effect (volume of the symmetric difference when the operation is removed) is below 0.02% of the part volume | 0 |
| `sliver_ops` | operations with a dimension below `min_feature`: extrude depth, profile width (rectangle side, circle diameter, polygon minimum width), fillet or chamfer size | 0 |
| `near_coincident` | pairs of parallel planar faces of different operations whose offsets differ by more than 1e-6 mm and less than `min_feature` (a step or a wall nobody designed) | 0 |
| `bodies_extra` | connected bodies of the result minus those of the input | 0 |
| `sliver_faces` | triangles of `model.stl` with an aspect ratio above 1,000 that are not on a cylinder (a sign of nearly coincident booleans) | reported, not part of the tier |
| `n_ops`, `n_params`, `n_shared` | operations; free numeric parameters after sharing; parameters used by more than one operation | reported |
| `untidy_values` | parameters that are not a multiple of 0.01 mm | reported |
| `min_feature_mm` | smallest dimension of any operation | reported |
| `ops_vs_ideal` | `n_ops - ideal_ops`, only where the benchmark knows the ideal program | reported; part of `exact` (decision 0020) |

`clean` = the first five rows are all satisfied. `dirt` = the sum of the first five counts.

### Headline
The headline of every Track A table is four numbers, always together:

1. **success**: exact volume IoU >= 0.97 against the input (unchanged);
2. **clean success**: success and `clean`;
3. **median operations** (with `ops_vs_ideal` where the truth is known), so that a short clean
   program and a long clean program are distinguishable;
4. **median end-to-end time** (decision 0004; STEP excluded and shown separately, decision 0031).

Where the ground truth is known, `exact` (decision 0020) stays as a fifth column. On real meshes
there is no `exact`; `clean success` is the strict tier there.

### Rules
- The same report is written to `summary.json` (`cleanliness`), shown in the viewer and printed
  by the command line as one line (`clean: yes, 7 operations, 9 parameters (3 shared),
  smallest feature 3.0 mm`), or with the defects named.
- The baseline (decision 0030) is scored with the fields that apply to it (bodies, sliver faces,
  smallest face, parameter count); fields that need our program are left empty, not guessed.
- Cleanliness never excuses accuracy: a result that is clean but not a success is a failure.
- The thresholds above are fixed before M2's packages start and are not tuned on results.
  If one turns out to be wrong it is changed by a new decision record with both numbers shown.

## Consequences
- M1's numbers get a `clean success` column measured on the M1 code (phase 0 of the bench
  package), and it will be lower than 96/96.
- The clean-up pass (decision 0026) is judged by this report; the report is written by the
  benchmark package, not by the package that writes the clean-up.
