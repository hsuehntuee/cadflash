# M2 package G-learn: personal profile, candidate ranker, oracle study

Decision 0028: users can fine-tune on their own parts in two layers that cannot make a result
wrong. Layer 1 is a personal profile of preferred values (contract K8). Layer 2 is a learned
candidate ranker that only changes the order in which the search verifies candidates (contract K7).
This package also measures how much a ranker can help at all (oracle study) and whether the
layers meet the gate of decision 0028: median end-to-end time at least 15% lower at equal success.

All numbers below were measured on this laptop (Intel x86-64 CPU, Windows 11, Python 3.12, torch
2.6.0+cu124, RTX 4050 Laptop 6 GB) by the commands shown, while other packages' agents were
running their own jobs on the same machine. Timings therefore carry load noise; the gate run
includes a `search_again` arm that measures it.

## What was built

| File | What |
|---|---|
| `src/cadflash/model/profile.py` | `build_profile`, `save_profile`, `load_profile` (K8; values clustered within 0.02 mm; numpy/stdlib only) |
| `src/cadflash/model/learn_cli.py` | `cadflash learn DIR -o profile.json [--ranker] [--min-iou] [--augment] [--epochs] [--device] [--base] [--res]`; `register(subparsers)` |
| `src/cadflash/model/record.py` | `RecordingPolicy`: the search policy plus a per-decision record (verified candidates, per-candidate verification time, the chosen candidate, the full candidate list through the K7 hook); `run_episode` |
| `src/cadflash/model/oracle.py` | the oracle study (`python -m cadflash.model.oracle`) |
| `src/cadflash/model/ranker.py` | the 37 candidate features (listed in the module docstring), `NumpyRanker`, `load_ranker(path) -> ranker(obs, candidates) -> list[float]` (numpy only, no torch import), `.npz` format |
| `src/cadflash/model/dataset.py` | `DecisionSet` (flat arrays, `.npz`), program jitter (sizes +/-20%, positions +/-10% of the feature size, one feature dropped with p = 0.3) rebuilt with the exact kernel, data collection |
| `src/cadflash/model/train.py` | MLP training with torch (base weights from generated parts, fine-tuning), held-out split by source part, hit rates |
| `src/cadflash/model/gate.py` | the online gate measurement (`python -m cadflash.model.gate`) |
| `tests/model/test_profile.py, test_learn.py, test_ranker.py, test_augment.py, test_oracle.py` | tests (the pre-existing `test_model.py` is unchanged and passes) |

`codec.py`, `tiny.py` and `neural_policy.py` are unchanged; `TinyRSP` stays an untrained stub.

### How the recorder sees a decision

The search policy changed under this package during M2 (package B: chunked verification, the
exact judge, cavity lookahead). The recorder therefore hooks only small, stable points of the
policy: it times each one-candidate voxel verification (`_measure`), tags the verified
candidate's `meta` with a private id that every later stage copies (refinement, exact landing,
lookahead), so the action the search finally chose is traced back to the verified candidate it
came from, and removes the id before the decision is returned. With `pool=True` it also passes a
recorder ranker through the K7 hook (`GreedyResidualPolicy(ranker=...)`); that ranker returns the
priors and records every candidate the policy would score, verified or not. Training data is
recorded this way, so the ranker learns on the same candidate lists it scores at run time. A test
asserts that recording changes no program (default and K7 regime) and that the id does not leak
into the decision.

## 1. Oracle study

Command:

```
PYTHONPATH=src python -m cadflash.model.oracle --seeds 8 --json cadflash_out/bench/oracle_m2.json
```

The default search (`GreedyResidualPolicy()`, no ranker, 64^3 voxels, at most 32 steps) on the six
generator families, seeds 0-7, clean and noisy meshes (`track_a.meshgen`), and the 23 real dev
files of `bench/real_split.json`. End-to-end here is load + align + voxelize + hints + loop
(export excluded: it does not depend on the ranker). "Wasted verify" is voxel verification time
spent on candidates that were not chosen (all of it on a decision that stops). The perfect ranker
verifies only the chosen candidate at each step. The chosen rank is the rank of the chosen
candidate in the prior order among the verified candidates.

| Variant | Parts | Decisions | Loop ms (median) | Wasted verify ms (median) | Wasted share of loop (all parts) | End-to-end ms (median) | Perfect ranker end-to-end ms (median) | Saving, share of end-to-end median | Chosen rank 1 / 2 / 3 / 4 / 5-8 / >8 |
|---|---|---|---|---|---|---|---|---|---|
| generated_clean | 48 | 200 | 454.9 | 25.5 | 0.046 | 550.0 | 527.2 | **0.041** (22.7 ms) | 37 / 53 / 12 / 39 / 41 / 17 |
| generated_noisy | 48 | 234 | 2380.7 | 35.4 | 0.021 | 2783.3 | 2757.9 | **0.009** (25.4 ms) | 11 / 60 / 16 / 35 / 40 / 32 |
| real_dev | 23 | 250 | 2673.1 | 115.9 | 0.084 | 2754.0 | 2687.6 | **0.024** (66.4 ms) | 5 / 28 / 19 / 9 / 60 / 99 |

Under contract K7 (a chunk of 4 verified, the chosen one first; an estimate that prices the
other three at their measured mean cost) the perfect ranker saves 0.033 / 0.007 / 0.022 of the
end-to-end median.

**What this says.** Voxel verification is now cheap: its median is 27 ms (clean), 37 ms (noisy)
and 125 ms (real) per part, against loops of 0.45-2.7 s. A perfect ranker in the K7 hook can save
at most 4.1% (clean), 0.9% (noisy) and 2.4% (real) of the end-to-end median. The 15% gate is out
of reach for any ranker that only orders verification.

Where the time went instead: the exact re-scoring of the leading candidates (`_exact_choice`,
package B) takes a median of 346.5 ms (clean), 1890.5 ms (noisy) and 1510.7 ms (real) per part. If
only the chosen candidate were also re-scored exactly, the bound would be 0.486 / 0.518 / 0.362
of the end-to-end median; but that is a change to the exact judge (choosing without judging the
runners-up), not something the K7 hook allows, and it could change results. It is reported here
as the place where time could be saved, not as a ranker saving.

The prior order puts the chosen candidate first in 18.6% (clean), 5.7% (noisy) and 2.3% (real) of
decisions with a choice and in the first 4 in 70.9% / 62.9% / 27.7%. Most of the gap is hint and
snapped candidates (the mesh's exact numbers) that the designed order prefers over a raw
candidate with a higher prior.

The first run of the study died with a native crash (exit 139) before printing anything; the
re-run with unbuffered output and `-X faulthandler` completed. During this package the machine's
commit memory was nearly exhausted by concurrent jobs (about 3 GB free of 24 GB, `MemoryError`
on 1 MB allocations in the training log), which is the likely cause; see "What did not work".

## 2. Profile (layer 1, contract K8)

`build_profile(programs)` counts per kind (diameter: holes and circle profiles; depth: blind cuts
and blind holes inside the part; fillet_r: fillets and corner radii; length: add heights and rect
sides), clusters values within 0.02 mm and lists them most used first. `load_profile` validates
version and types (`ProfileError`). The profile from 20 generated parts (seeds 1000-1019):

```
PYTHONPATH=src python -m cadflash.model.learn_cli learn cadflash_out/model/gen20 -o cadflash_out/model/profile_gen20.json
-> accepted 20 of 20 parts; most used values: diameter 5, 4, 8, 3, 6; depth 7, 10, 10.5, 15;
   fillet_r 3.5, 6, 4, 5, 6.5; length 5.5, 6, 7, 8, 54
```

(`gen20` holds the 20 generator programs as `program.json`; a test checks they equal
`generate(1000..1019)`.) The consumer side (snap and clean-up prefer these values under the exact
accuracy guard) is packages C and E; `run_mesh2cad(profile=...)` takes it.

## 3. `cadflash learn`

`register(subparsers)` adds `learn DIR -o profile.json [--ranker] [--min-iou 0.99] [--augment N]
[--epochs E] [--device auto|cpu|cuda] [--base W] [--res R]`; package C registers it from the
Track A CLI. Meshes run through `run_mesh2cad` in this process with `step=False`; a result is
accepted at exact IoU >= `--min-iou` (summary `exact_iou`, else `metrics.mesh_volume_iou` of
`model.stl` against the input in the output frame) and when `track_a.cleanliness` says it is
clean. STEP files are tessellated with CadQuery when it imports, else skipped with a message.
`program.json` files are accepted when they parse and validate. The command prints each part's
verdict and reason, the count, and the most used values. Nothing leaves the machine; nothing but
the profile (and with `--ranker`, `<stem>.ranker.npz`) is written.

## 4. Ranker (layer 2)

**Features** (37 per candidate, only what is known before verification): op and profile one-hot,
plane, prior (relative to the part, to the decision's largest prior, its rank, top-1/top-4 flags),
candidate count, sizes along u/v/normal and estimated volume relative to the part and to the
residual of its kind, polygon points, corner radius, variant flags (extended slab, hole from a
circle, hint-backed, snapped), full-length flag, fit score when present, and the observation:
step, current IoU, missing and extra fractions, program length, voxel pitch.

**Model**: MLP 37 -> 128 -> 128 -> 2, ReLU, **21,634 parameters** (limit 200,000, asserted in a
test). Output 0 is the score (softmax cross-entropy over the decision's candidates with the chosen
one as target), output 1 regresses 10x the verified gain (only for verified candidates).

**Base weights** (generator seeds 1000-1199, each part plus 2 jittered variants rebuilt with the
exact kernel, 30% of the variants with the benchmark's noise):

```
PYTHONPATH=src python -m cadflash.model.train base --seeds 1000:1200 --augment 2 --epochs 60 \
    --data cadflash_out/model/base_data.npz -o cadflash_out/model/ranker_base.npz \
    --json cadflash_out/model/train_base.json
```

- data: 539 parts (seeds 1020-1199 with their variants; the shard of seeds 1000-1019 crashed three
  times under the memory pressure and was left out, one more part failed with `MemoryError`),
  **2,290 decisions, 55,025 candidates**, 1,355 s of search runs in child processes;
- split by source part (a part and its variants are on the same side): 1,851 decisions for
  training, 439 held out;
- training: **6.3 s on CUDA (RTX 4050 Laptop)**, 60 epochs; weights 92 KB.

| Decisions with a choice | Ranker top-1 | Ranker top-4 | Prior order top-1 | Prior order top-4 |
|---|---|---|---|---|
| training set (1,779) | 0.847 | 0.987 | 0.462 | 0.930 |
| **held out (431)** | **0.791** | **0.963** | **0.480** | **0.921** |

The ranker learns which candidate the search will choose much better than the prior does, but
the oracle study bounds what that is worth in time.

`cadflash learn DIR --ranker` collects decisions from the accepted parts and `--augment N`
jitters of each (default 8), fine-tunes `--base` (or `CADFLASH_RANKER_BASE`) weights or trains
from scratch, writes `<profile stem>.ranker.npz` and sets `profile["ranker"]` to that name.
`python -m cadflash.model.train finetune --data D.npz --init base.npz -o mine.npz` does the same
from a saved decision set.

## 5. Gate measurement (online)

Package B's K7 hook is present (`GreedyResidualPolicy(ranker=...)`), so the gate was measured
online, through the whole pipeline:

```
PYTHONPATH=src python -m cadflash.model.gate --ranker cadflash_out/model/ranker_base.npz     --profile cadflash_out/model/profile_gen20.json --seeds 8 --json cadflash_out/bench/gate_m2.json
```

Every part runs `run_mesh2cad(..., step=False)` (resolution `auto`) once per arm, the arms back to
back on the same part in an order that alternates from part to part:

- `search`: `make_policy("search")`, the default;
- `search_again`: the same once more: **the run-to-run timing noise** (an A/A comparison);
- `prior_k7`: `make_policy("search", ranker=prior_ranker)`: the K7 regime (score order, chunks
  of 4, early stop) with the prior as the score, to separate the regime from the learned scores;
- `ranker`: `make_policy("search", ranker=load_ranker("ranker_base.npz"))`;
- `profile`: the default search with the profile of 20 generated parts (`profile_gen20.json`).

Success is the pipeline's status `converged` (exact IoU >= 0.97). End-to-end is `total_ms`
(load to export, STEP off). Saving is against the `search` median. 119 parts x 5 arms, 1,881 s
wall, no crashed part.

| Variant | Arm | Success | Ops (median) | Loop ms (median) | End-to-end ms (median) | Saving vs search |
|---|---|---|---|---|---|---|
| generated_clean (48) | search | 48 | 4 | 337.0 | 503.5 | |
| | search_again (noise) | 48 | 4 | 338.4 | 449.1 | 0.108 |
| | prior_k7 | 48 | 4 | 319.7 | 461.8 | 0.083 |
| | ranker | 48 | 4 | 330.1 | 458.7 | 0.089 |
| | profile | 48 | 4 | 364.3 | 492.8 | 0.021 |
| generated_noisy (48) | search | 42 | 4 | 1667.0 | 3611.3 | |
| | search_again (noise) | 42 | 4 | 1634.6 | 3435.6 | 0.049 |
| | prior_k7 | **41** | 4 | 1490.5 | 3161.3 | 0.125 |
| | ranker | **39** | 4 | 1502.1 | 2661.4 | 0.263 |
| | profile | 42 | 4 | 1618.8 | 3203.5 | 0.113 |
| real_dev (23) | search | 11 | 9 | 1732.0 | 3537.2 | |
| | search_again (noise) | 11 | 9 | 1681.1 | 3763.3 | -0.064 |
| | prior_k7 | 11 | 9 | 1711.8 | 3595.7 | -0.017 |
| | ranker | 11 | 9 | 1784.0 | 3549.6 | -0.004 |
| | profile | 11 | 9 | 1778.6 | 3559.7 | -0.006 |

Reading it:

- Two identical runs of the default search differ by up to 10.8% in median end-to-end time
  (clean) on this loaded machine. No arm's saving on clean or real parts is outside that noise.
- On noisy parts the ranker is 26% faster in median, but it loses 3 of 42 successes
  (`l_bracket_s2_noisy`, `flange_s3_noisy` and `plate_slot_rounded_s1_noisy` end `approximate`
  instead of `converged`); the prior in the K7 regime loses 1 (`plate_slot_rounded_s1_noisy`).
  So the speed comes with fewer successes, and the condition "at equal success" fails. The K7
  early stop (verify in score order, stop once a candidate beats the threshold and the remaining
  prior bound) can change which candidates the exact judge sees, so in this regime a ranker *can*
  change a result. That contradicts the premise of decision 0028 that layer 2 cannot make a result
  wrong; it is reported to the lead and package B (owners of the K7 stop rule), not fixed here.
- The profile changes no success and no median operation count. Its timings are within the noise
  on clean and real parts (11% on noisy, about twice the A/A difference there). It is not meant to
  save time but to make values the user's own; whether it does is measured by packages C and E.
- This agrees with the oracle study: a perfect ranker in the K7 hook could save at most 4.1%,
  0.9% and 2.4% of the end-to-end median in this search, because verification is no longer where
  the time goes (the exact re-scoring is).

**Gate (decision 0028): not met.** Neither the ranker nor the profile lowers median end-to-end time
by 15% at equal success on every variant.

## What did not work

- The machine was short of memory during this package (other agents' jobs; about 3 GB physical
  and 6.7 GB commit free of 24 GB at one check). Native crashes (exit 139 / 0xC0000005) and
  `MemoryError`s on 1 MB allocations followed. Data collection now runs in child processes per
  block of 20 seeds with retries, and the gate in a child process per variant that resumes after
  a crashed part; the oracle has no such guard (its second run completed).
- The first recorder wrapped the policy's private `_verify(obs, ev, proposals, H)`; package B
  changed that signature during M2 and recording broke. The recorder now wraps `_measure`,
  `_land`, `_exact_choice`, `_fillet_candidates` and `_rollout` with `*args` and traces the choice
  through `meta`, and it falls back to the `Decision`'s candidates when `_measure` is missing.
- An earlier oracle run (before package B's exact judge and chunked verification) measured a
  perfect-ranker saving of 0.245 / 0.121 / 0.181. Those numbers no longer describe the search
  and are superseded by the table above.

## Tests

`python -m pytest -q tests/model` covers: the K8 schema on a profile of 20 generated programs
(seeds 1000-1019) saved and reloaded, with the most frequent hole diameter first; `cadflash learn`
(own parser) on a folder with 3 generated STL meshes, 2 `program.json` files and a broken one;
`--ranker` writing `<stem>.ranker.npz`; ranker training on CPU in under 60 s, `.npz` export,
`load_ranker(path)(obs, candidates)` giving one finite float per candidate, and `torch` absent
from `sys.modules` after loading and running the ranker in a subprocess; fewer than 200,000
parameters; at least 90% of 50 single-attempt jitters of generator programs rebuilt as valid,
non-empty, watertight meshes; recording changing no program and leaking no id; the full candidate
list recorded through the K7 hook; the oracle CLI JSON; the gate summary. The full suite passed
after this package's changes (1043 passed, 1 xfailed).
