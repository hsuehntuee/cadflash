# 0045. Hero: a real Arduino case, STL in, feature list out, then an edit

Status: accepted (supersedes the storyboard of SPEC 1.4 as written for M1)
Date: 2026-12-11

## Context
The hero must be Track A on a real part or a striking generated one. Candidates were taken only
from the 23 development files of `real_v0`; the 17 held-out files are not looked at for a demo
either (decision 0043 item 5). Of the dev files that succeed and are clean in the M3 run:

| File | Licence | Operations | Exact IoU | Loop | Note |
|---|---|---|---|---|---|
| `thingi_65004` "Arduino Cases" by variador | CC0 | 12 | 0.980 | 4.2 s | already in `tests/data/real`, recognisable object, lid tabs, screw lugs, cable notch |
| `thingi_65002` same author | CC0 | 10 | 0.972 | 2.4 s | already in the repository; 0.972 is close to the 0.97 line and runs vary |
| `thingi_153951` "RasPi Case" by MakerBot | CC BY | 14 | 0.983 | 3.5 s | recognisable; most steps are thin walls of 1 mm, small on screen |
| `thingi_59492`, `thingi_57854`, `thingi_85826` | CC BY | 3 to 4 | 0.99+ | about 0.5 s | too few steps for a 10 s story |
| generated flange or bracket | ours | 4 to 7 | 1.000 | 0.1 to 0.5 s | fastest and exact, but "it made its own test part" is the weaker claim |

A planning run of `cadflash convert thingi_65004.stl --no-step` on 2026-12-11 (one run, busy
laptop, not a benchmark) gave 14 loop steps, 12 operations after the clean-up, exact IoU 0.9794,
40 named parameters, loop 4.0 s, total 5.6 s.

## Decision
1. The hero part is `thingi_65004` (CC0). The caption and the on-screen chip credit it:
   `"Arduino Cases" by variador, CC0, via Thingi10K (file 65004)`.
2. Story, in this order: the STL appears; it is scanned; the loop rebuilds it one feature at a
   time with the residual on the target cooling; the clean-up tightens the list; a parameter is
   dragged and the exact solid follows; the written files appear. Shot list: `docs/plan-demo.md`
   section 3.
3. The recorded run is one real run of the released command, with STEP written, kept as a reel
   (decision 0047). If the run that is recorded does not reach `converged`, it is run again and
   the number of attempts is written to `docs/media/hero.json`; a part is not swapped silently.
   If three attempts in a row fail, the fallback is `thingi_153951` with its CC BY credit, and
   the report says so.
4. Track B gets its own short clip (decision 0052) and leaves the hero.
5. The generated parts appear in the gallery, where their speed (a fraction of a second) is
   shown next to the real files.

## Consequences
- The hero's real time is seconds, not milliseconds. The clip therefore runs at about half
  speed in the build segment and says so on screen. The "milliseconds" claim is made only where
  it is true: per decision, per exact rebuild in the edit, and for the generated parts.
- Exact IoU on screen is about 0.98, not 1.000. That is the honest figure for a real file.
- A dev file is shown, which is the split the code was tuned on; the caption says "one of the
  files we developed on".
