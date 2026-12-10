# 0039. Every run has a time budget; where the time is to come from

Status: accepted (carries out decision 0035 item 9)
Date: 2026-12-10

## Context
Real files take a median of 5.1 s in-process and one took 89 s (loop 39 s, cleanliness report
14.6 s, snap 8.7 s). On the dev files the stage shares differ wildly: `thingi_42839` spends
34 s of 35 s in the loop for 6 operations; `thingi_497408` spends 15.8 s of 20 s in the finish
stages. Clean generated parts take 544 ms against 192 ms for the M1 code. Processes held 1.5 to
2.6 GB. Nothing bounds a run.

## Decision
1. `convert` has `--time-budget SECONDS`, default 20, 0 for none. It covers the in-process run
   from loading to `summary.json`; STEP is outside, as before (decision 0031).
2. The budget is a deadline, not a kill: the loop stops at its next decision, later passes are
   not started when they cannot finish, and finish stages degrade in a fixed order (cosmetic
   snap first, then clean-up) rather than being cut in the middle. The outputs are always
   written. `summary.json` says `budget: {"seconds", "exhausted", "stage"}` and the command
   prints one line.
3. A stop by budget does not change the meaning of the status: `converged` still means exact
   IoU of at least 0.97 against the whole file.
4. Speed targets (plan section 3): real median 2.0 s, p90 6.0 s, slowest 20 s; `a_mesh_v2`
   clean 260 ms. The work is split by owner: fewer exact judgements per decision (package B),
   finish stages once per run and a bounded snap (package C), a bounded cleanliness report
   (package A), a cheaper judge state (package D), a clean-up that respects the deadline
   (package E).
5. Peak memory of one run is measured by the benchmark and has a target of 1.2 GB.
6. Benchmarks run with the default budget, and count the runs that exhausted it.

## Consequences
- The benchmark's time column can no longer contain an 89 s row; a file that needed more than
  the budget shows as a lower IoU with `budget.exhausted`, which is the honest trade.
- A user who wants the old behaviour passes `--time-budget 0`.
