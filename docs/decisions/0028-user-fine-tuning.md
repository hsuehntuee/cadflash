# 0028. Fine-tuning on the user's own parts: a profile and a small candidate ranker

Status: accepted (5090 training: not requested)
Date: 2026-12-09

## Context
The owner asked whether users can fine-tune the model on their own parts, for example with
training data generated from their CAD through the kernel, on a 6 GB laptop GPU.
Facts: the decisions come from a verified search, not a network. `TinyRSP` is an untrained stub
whose forward pass (about 16 ms) is slower than the search's decide step (5.7 ms median).
Decisions 0005 and 0019 gate any model on a measured job. On real meshes (decision 0024) the
loop takes 0.3 to 2 s and produces long programs; that is the first place where learning from
a user's parts could pay: which candidates to try first, and which values a shop actually uses.

What "the user's parts" can teach a tool like this:
1. Their **values**: hole diameters, plate thicknesses, fillet radii, standard lengths.
2. Their **habits**: which candidate the loop should try first for parts like theirs.
3. New **shapes** the proposers cannot produce. This needs a generative model and is the
   expensive, unproven case.

## Options
1. Train the full set-predictor network per user. Needs the model to exist and to be worth
   using; today it is neither.
2. No learning; tell users to edit thresholds.
3. Two small, safe layers on top of the search, both built from the user's own parts with the
   kernel, both unable to make a result wrong.
4. As 3, plus a large pre-trained model from the 5090 to fine-tune.

## Decision
Option 3 in M2. Option 4 is not requested.

### `cadflash learn DIR -o profile.json`
Input: a folder of the user's parts as meshes (STL, OBJ, PLY, 3MF), STEP files (read and
tessellated with CadQuery when it is installed) or cadflash `program.json` files.
Each mesh is run through the pipeline in one process; a result is **accepted** when its exact
IoU is at least 0.99 and it is clean (decision 0025). Programs given directly are accepted as
they are. Everything stays on the user's machine.

**Layer 1: the profile (no network).** From the accepted programs: the values the user uses
(diameters, depths, fillet radii, lengths, each with a count) and operation statistics.
`cadflash convert --profile profile.json` then prefers these values when it snaps and tidies
numbers, under the same accuracy guard as every other snap (a preferred value is taken only if
the exact IoU does not drop). Effect: a 6.02 mm hole becomes the user's 6 mm, or their 6.35.
Deterministic, readable (JSON), explainable in the viewer ("from your profile").

**Layer 2: the candidate ranker (small network, optional).** While the pipeline runs on the
user's parts and on generated parts, every decision yields candidates with their verified
gains. A small MLP (target under 200,000 parameters) learns to score a candidate from a fixed
feature vector (operation and profile kind, sizes relative to the part, fit quality, whether
it comes from a mesh hint, residual fractions, step). The search then verifies candidates in
the ranker's order and stops early; if the first group contains no useful candidate it
verifies the rest as today. So a wrong ranker costs time, never accuracy.
- Training: `cadflash learn DIR --ranker` (needs the `[model]` extra). Base weights are trained
  on generated parts (seeds 1000 and above); the user's parts fine-tune them. Target: minutes on
  the laptop CPU or the 6 GB GPU, measured and reported; no remote machine.
- Inference: the weights are stored as `.npz` and evaluated with numpy. torch is not imported
  at run time, so the cold start does not change.
- Data from CAD through the kernel, as the owner suggested: accepted programs are also
  **augmented** (parameters jittered inside their limits, features dropped, the part rebuilt by
  the exact kernel, re-meshed and re-run), so a handful of parts gives thousands of decisions.

### Gate (decisions 0005 and 0019 still apply)
M2 first runs the **oracle study**: how much time a perfect ranker would save. The ranker is
turned on by default only if, on `a_mesh_v2` and on the real `dev` meshes, median time drops by
at least 15% with equal success and clean success. Otherwise it ships as an option, off by
default, and the report says what was measured. The result is published either way.

### Not in M2
- No large model, no weights download, no 5090 run. The model that would justify the 5090 is a
  learned **proposer** for shapes the search cannot produce; decision 0024 names the condition
  under which the lead will ask for it (held-out real success below 50% after M2).
- `TinyRSP` stays an untrained stub and the README keeps saying so.
- No telemetry and no upload: profiles are local files.

## Consequences
- "Fine-tune on your own parts" becomes a true sentence in a narrow, checkable sense: the
  profile always, the ranker when measured to help.
- A profile trained on one person's parts must not make another person's parts worse: the
  benchmark runs with and without a profile learned from the generator families and reports both.
- Released profiles or weights, if any, are Apache-2.0 and trained only on generated data
  (SPEC 6.2 rule unchanged).
