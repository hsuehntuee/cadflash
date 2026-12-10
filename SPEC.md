# cadflash: specification

Status: v0.5 (2026-12-11), updated for the demo milestone that runs between M3 and M4 (decisions
0044 to 0053; plan: `docs/plan-demo.md`). Before that: v0.4 (2026-12-10), after M2 and the first
CI run (decisions 0035 to 0042). Measured results: `docs/results/m3-report.md` and
`docs/results/m3-numbers.md`; next engineering plan: `docs/plan-next.md`. The decision records in `docs/decisions/` take precedence over this
document where they differ. Name: `cadflash` (decision 0001, availability checked).
License of the project: Apache-2.0 (decision 0002).

Evidence tags used in this document: **[M]** measured on the target laptop, **[V]** read from a
cited source, **[E]** estimate that must be measured before it appears in the README. Every number below marked [E] is a design target, not a result. Numbers measured on the M0 code
are in `README.md` and `docs/plan-m1.md` section 2.

---

## 1. Product

### 1.1 One sentence

cadflash turns an STL into editable parametric CAD (and a photo of a flat part into a DXF) with
a closed loop that proposes one geometry operation per step, executes it, checks the result
against the target, and shows every decision; it runs locally on a laptop CPU, with no LLM and
no cloud. The result is a short feature list with named parameters that the user can edit and
export (decision 0027).

Speed, as measured: about a quarter of a second per part on generated meshes inside a running
process (M1). On real downloaded meshes the M1 code is fast and often wrong (8 of 40 parts
reach exact IoU 0.97, decision 0024); M2 fixes the accuracy first and reports the time it then
measures.

The decisions come from a verified search. There is no learned model in the product; a personal
profile and a small optional candidate ranker are planned for M2 (decision 0028), and a learned
proposer only if the measurements call for it (decisions 0005, 0019, 0024). The lead audience is
makers with STLs (Track A); researchers and agent builders, then Track B users, follow
(decision 0034).

Headline metric (decisions 0004, 0020, 0025): four numbers, always together, from a named
benchmark: success rate (exact volume IoU >= 0.97 against the input), clean success rate
(success and no cleanliness defect), median number of operations, and median end-to-end time
per part (STEP export excluded and quoted next to it, decision 0031). Where the ground truth is
known the exact rate is added. Benchmarks: `a_mesh_v2` (generated), the out-of-family set (drawn
by us), and `real_v0` (40 real meshes, decision 0029). Per-step decision latency is a secondary
number and is never quoted without the total.

### 1.2 Who it is for

| User | Problem today | What cadflash gives |
|---|---|---|
| 3D-printing and maker users | An STL from the web cannot be edited (move a hole, change a thickness). | STL in, CadQuery script and STEP out, with named features and editable numbers. |
| Laser-cutting users (and nestcut users) | A hand sketch or a photo of a flat part must be redrawn by hand in CAD. | Photo in, clean DXF out (real LINE, ARC, CIRCLE, closed loops), ready for nestcut. |
| CAD/ML researchers | CAD reconstruction models are 1B+ parameter black boxes with non-commercial licenses. | A small open policy, a step-level environment (reset/step/metrics), procedural data, and a trace format. |
| Agent builders | LLM CAD agents spend seconds and tokens per tool call. | A fast local tool-use policy they can call as one tool (later: MCP server). |

### 1.3 What is different from prior art

| Work | Approach | Model size | Why we differ |
|---|---|---|---|
| CAD-Recode | point cloud to CadQuery code, one shot | 1.5B (LLM) | We are closed-loop, under 20M params, and show each step. Checkpoint reported non-commercial (unverified). |
| CAD-Coder | image to CadQuery with a VLM | LLaVA-class | Same difference; no verification loop. |
| CADReasoner | iterative LLM program editing | LLM | Same idea of iteration, but seconds per iteration; we target milliseconds. |
| CADFit | mesh to CadQuery by optimization | optimizer + prior | Not real-time, CC BY-NC, provisional patent. We are Apache-2.0. |
| CADMAGEDDON | LLM agent with geometry tools | 27B-class | Closest in spirit (tool use). We replace the LLM with a tiny policy. |
| mesh2cad | rule-based surface and primitive fitting to STEP, with CadQuery / OpenSCAD / FreeCAD scripts for a subset of parts, parameter editing and an MCP server (version 0.40.0, MIT, checked locally) | none | The closest open tool and our main baseline (decision 0030). An earlier version of this table called it "brittle and feature-less" without having run it; that was wrong. It reproduces surfaces exactly where it can; we rebuild a feature list in a visible loop. Both are measured on the same files and every column is published. |
| Potrace / VTracer | bitmap tracing | none | Output is Beziers or SVG, not CAD primitives. Baseline for Track B. |

Claims we may make only after measuring them: per-step decision latency, total time per part,
IoU/Chamfer against mesh2cad on the same parts, DXF entity count against potrace.

### 1.4 Hero demo (the README clip, about 16 seconds, computed frame by frame from one real run)

Rewritten for the demo milestone (decisions 0045, 0048, 0049, 0050); the M1 storyboard that stood
here (a generated bracket, Track B as the last shot) is superseded. Full shot list with times:
`docs/plan-demo.md` section 3.

| Segment | Length | What is on screen |
|---|---|---|
| intro | 1.2 s | A real STL (`thingi_65004`, an Arduino case, CC0) fades in and turns; file name, triangle count and credit. |
| scan | 1.3 s | Three cyan planes sweep it along X, Y and Z; region boxes pop; the surface turns hot: everything is residual. |
| build | about 8 s | One beat per loop step: a short sweep, up to six ghost candidates flash in with their scores, one locks in with its confidence and decide time, the solid grows or is cut, the residual on the target cools. IoU, operation count and the real clock run in a strip; the program is typed line by line. |
| clean-up | 1.2 s | Removed operations are struck from the list; the exact solid replaces the step solids; the exact IoU replaces the loop's. |
| edit | 3 s | A slider of a named parameter (a hole diameter first) is dragged and the exact solid follows, live from the local server, with the measured round trip. |
| export | 0.8 s | Badges of the files that were written (STEP, STL, OpenSCAD, CadQuery script) and the head of the script. |
| end card | 0.8 s | The command, `no LLM, no cloud, laptop CPU`, and the run's own figures. |

Rules (decision 0049): one run, no step dropped or added; the clock is the trace's; the line at
the bottom says how much slower than real the playback is, computed, not typed; the figure
during the loop is the loop's voxel IoU and the final one is the exact IoU; solids are drawn by
the exact kernel from the trace's actions. Track B has its own 6.5 s clip. Media, budgets and
the recording command: decision 0050.

### 1.5 Why this can be popular, and what limits it

Reasons it can travel:
- A visual, legible demo. Watching a model decide is more shareable than a metrics table.
- Two real pains with large audiences (uneditable STLs; redrawing sketches) and no polished open tool.
- One command to try: `pip install cadflash` then `cadflash demo`. No dataset, no API key, works offline.
- Permissive license where most CAD-ML repos are non-commercial.
- A speed headline that can be reproduced on a laptop.

Limits, stated plainly:
- CAD-only research repos sit at 25 to 500 stars [V, prior-art report]. TripoSR, a broader 3D tool, has about 7.6k [V].
  50k stars is a stretch goal that needs audiences beyond CAD researchers: makers, laser cutters, agent builders.
- The levers that matter most are a hosted browser demo, the hero GIF, and working on real STLs from
  Printables/Thingiverse-style parts. M1 delivered the GIF, single-file replays and robustness on
  meshes we build ourselves. On 40 real meshes the M1 code succeeds on 8 (decision 0024); M2 is
  aimed at that number, at clean output and at editing, and the launch waits for it (decision 0034).
- An open competitor exists (mesh2cad, see 1.3). "No polished open tool" is no longer a claim we make.
- The MVP only handles prismatic parts (axis-aligned sketch planes). Organic meshes are out of scope and the README must say so.

---

## 2. Shared architecture

```
            +------------------- cadflash.core -------------------+
 input ---> | Env (per track)                                      |
            |   observe() -> Observation                           |
            |        |                                             |
            |        v                                             |
            |   Policy.decide(obs) -> Decision (regions, features, |
            |        |                 candidates, chosen)         |
            |        v                                             |
            |   Env.step(action) -> StepResult (state, ok)         |
            |        |                                             |
            |        v                                             |
            |   Env.metrics() -> metrics + error map               |
            |        |                                             |
            |        +--> TraceWriter (JSONL events) --> UI / file |
            +------------------------------------------------------+
```

One loop, two environments. `track_a` and `track_b` each provide an `Env`, an op set, a
search policy and a generator. The core never imports a track.

### 2.1 Action DSL

An action is `{"op": <name>, "params": {...}}`. A program is a list of actions. Programs
serialise to JSON. Each track registers its ops as `OpSpec`s (name, typed parameter list, ranges)
so that validation, quantisation for the model, and UI labels come from one table.

Units: Track A uses millimetres in a right-handed frame. Track B uses millimetres in the drawing
plane with Y up (DXF convention); pixel input is converted with a scale factor.

#### Track A ops (MVP)

| Op | Parameters | Meaning |
|---|---|---|
| `extrude` | `plane` in {`XY`,`XZ`,`YZ`}; `profile` (see below); `z0`, `z1` (mm along the plane normal, `z0 < z1`); `mode` in {`add`,`cut`} | Sketch the profile on the plane, extrude from `z0` to `z1`, union or subtract. |
| `hole` | `plane`; `cx`, `cy`, `r`; optional `z0`, `z1` (default: through all) | Circular cut. Sugar for `extrude` + circle + `cut`, kept separate because it is the most common feature and reads well in the UI and in the CadQuery output. |
| `fillet` | `step` (index of an earlier `extrude` with a rect or polygon profile); `r` | Rounds the profile corners of that step (vertical-edge fillet). The program is re-executed. |
| `stop` | none | Ends the episode. |

Profiles (2D, in plane coordinates `u`,`v`):

| Profile | Parameters |
|---|---|
| `rect` | `cx`, `cy`, `w`, `h`, `rot` (degrees, default 0), `corner_r` (default 0; set by `fillet`) |
| `circle` | `cx`, `cy`, `r` |
| `polygon` | `points`: 3 to 16 `[u, v]` pairs, counter-clockwise, simple, may be concave (M1, decision 0017; M0 allowed 8, convex in practice); `corner_r` (default 0, applies to convex corners) |

Plane axes: `XY` has (u,v,n) = (x,y,z); `XZ` has (x,z,y); `YZ` has (y,z,x).

Not in the MVP: arbitrary planes, revolve, chamfer, 3D edge fillet, shell, patterns, splines.
They are added in M3 with the same table mechanism.

#### Track B ops (MVP)

| Op | Parameters | Meaning |
|---|---|---|
| `line` | `x1`,`y1`,`x2`,`y2` | Straight segment. |
| `arc` | `cx`,`cy`,`r`,`a0`,`a1` (degrees, counter-clockwise from `a0` to `a1`) | Circular arc. |
| `circle` | `cx`,`cy`,`r` | Full circle. |
| `snap` | `kind` in {`axis`,`weld`,`equal_radius`,`tangent`,`concentric`}; `ids` (entity indices); `value` (optional) | Constraint clean-up applied to earlier entities; recorded as an action so the UI can show it. |
| `stop` | none | Ends the episode. |

Loops are derived (entities whose endpoints coincide within tolerance), not an action.

### 2.2 Executors

**Track A fast executor (the loop executor).** A program is evaluated analytically on an
occupancy grid of `N^3` voxels (default `N = 64`) covering the padded bounding box of the target.
Each profile has a closed-form inside test (rotated rect, circle, crossing-number polygon,
rounded variants through a 2D signed distance). Extrude = profile mask AND slab mask along the
normal. Add = OR, cut = AND NOT. numpy, vectorised; target cost 1 to 3 ms per op at 64^3 [E].
The executor caches the grid after each step so `step()` is incremental; `fillet` triggers a replay.

**Track A exact executor (export only).** The same program is translated to a CadQuery script
(`codegen_cq.py`), which is plain text and needs no CadQuery to generate. When `cadquery` is
installed (`pip install cadflash[cad]`) the script is run to write STEP and STL and to compute the
final Chamfer distance. OCP booleans cost roughly 1 to 50 ms each and fillets more [E], so OCP is
never inside the decision loop.

**Exact acceptance (M2, decisions 0024 and 0031).** The IoU that a run reports, that decides
`converged` and that benchmarks count is the exact kernel IoU against the input mesh
(`mesh_kernel.ExactJudge`), not the voxel IoU of the loop. The voxel IoU stays the loop's
internal signal. When the two differ by more than 0.01 the run is repeated at a resolution
chosen from the part's thinnest wall. STEP is written after the timed path and timed
separately (`step_ms`); the generated script and the STEP solid are checked against the kernel
in the tests, and so is the OpenSCAD file rendered by OpenSCAD.

**Track A mesh kernel (M1, decision 0007).** `track_a/mesh_kernel.py` turns the same program into
an exact triangle mesh with manifold3d (optional extra `cadflash[mesh]`). It writes the smooth
`model.stl`, builds the target meshes of the mesh benchmark, and gives exact volume IoU and
Chamfer distance. It must agree with the voxel executor (IoU >= 0.99 at 64^3). CadQuery remains
the only path to STEP.

**Track B executor.** State is a list of entities. `step()` appends or edits entities and
rasterises them to a distance field at the working resolution (OpenCV line/ellipse drawing plus
`distanceTransform`), target cost under 2 ms [E].

### 2.3 Verifier and metrics

Loop metrics (cheap, every step) and final metrics (once):

| Track | Loop metric (drives decisions and the heatmap) | Final metrics |
|---|---|---|
| A | voxel IoU; `missing = target & ~current`; `extra = current & ~target` | IoU at 64^3 and 128^3; Chamfer distance and normal consistency on 4096 surface points (when CadQuery is available, else from voxel surface points and labelled as such); program length; validity of the exported solid; latency breakdown |
| B | symmetric edge Chamfer in pixels between target ink skeleton and rendered entities; coverage (fraction of target ink within tolerance) and spurious (fraction of rendered length far from any ink) | primitive precision/recall/F1 against ground truth (synthetic only); parameter error; closed-loop rate; entity count; latency breakdown |

Cleanliness (M2, decision 0025) is reported with every Track A result and needs no ground truth:
redundant operations, tiny operations, sliver operations, nearly coincident parallel faces,
extra bodies (these five define `clean`), plus sliver triangles, operation and parameter counts,
untidy values and the smallest feature size. A clean-up pass after the loop (decision 0026)
merges, drops and unifies operations under an exact accuracy guard and lists what it removed.

Termination: `stop` chosen, or loop metric above threshold (A: IoU >= 0.985; B: coverage >= 0.98
and spurious <= 0.02), or no candidate improves the metric by more than `eps`, or `max_steps`.

Latency is always reported as four separate numbers per step: `observe_ms`, `decide_ms`,
`exec_ms`, `verify_ms`. The README headline may quote `decide_ms`, and must show the total next to it.

### 2.4 Decision-model interface

```python
# cadflash/core/policy.py
@dataclass
class Candidate:
    action: Action
    score: float          # policy's own score (e.g. predicted or measured gain)
    confidence: float     # 0..1, calibrated as well as the policy can
    meta: dict            # e.g. {"feature_id": 3, "verified_gain": 0.12}

@dataclass
class Decision:
    chosen: Candidate
    candidates: list[Candidate]      # top-k, includes chosen
    regions: list[dict]              # what was scanned (for the UI)
    features: list[dict]             # what was detected (for the UI)
    timings_ms: dict[str, float]     # {"observe": .., "decide": ..}

class Policy(Protocol):
    name: str
    def decide(self, obs: Observation) -> Decision: ...
```

`Observation` is a small dataclass per track with at least `target`, `current`, `program`,
`step`, and the residuals. A learned policy and a search policy are interchangeable. A learned
policy is normally wrapped by **propose-and-verify**: the network proposes K candidates in one
forward pass, the fast executor measures the true gain of the top few, and the best verified one
is applied. That keeps a wrong network output from corrupting the model, at a cost of a few
executor calls.

### 2.5 The closed loop

```python
def run_loop(env, policy, trace, max_steps=32):
    obs = env.reset()                          # emits run.start
    for step in range(max_steps):
        decision = policy.decide(obs)          # observe.scan, feature.detected,
                                               # decision.candidates, decision.chosen
        if decision.chosen.action.op == "stop": break
        result = env.step(decision.chosen.action)   # exec.applied
        m = env.metrics()                      # verify.metrics (with error map)
        if not result.ok or m.delta < -tol: env.undo()   # exec.reverted
        if env.done(m): break
        obs = env.observe()
    return env.finish()                        # run.end, writes outputs
```

Rules: an action that fails or makes the metric worse beyond `tol` is reverted and banned for
the next decision. All events go through one `TraceWriter`; the loop itself has no prints.

### 2.6 Event trace schema (version 1)

A trace is a JSON Lines file, UTF-8, one event per line. The UI consumes only this. The same
events are streamed over WebSocket in live mode.

Envelope (every event):

```json
{"v": 1, "run_id": "a-20261209-153012-4f2c", "seq": 17, "t_ms": 38.412,
 "track": "a", "step": 3, "type": "decision.chosen", "data": { }}
```

`seq` increases by 1 from 0. `t_ms` is wall time since `run.start` (monotonic clock). `step` is
-1 outside steps. Unknown `type`s and unknown keys must be ignored by readers.

| `type` | `data` keys |
|---|---|
| `run.start` | `input` {`kind`, `path`, extra}, `config` (dict), `policy` (name), `target` (payload, see below), `units` |
| `observe.scan` | `regions`: list of {`id`, `kind`, `bbox`, track extras}, `ms` |
| `feature.detected` | `features`: list of {`id`, `kind`, `region_id`, `params`, `score`} |
| `decision.candidates` | `candidates`: list of {`action`, `score`, `confidence`, `meta`}, `ms` |
| `decision.chosen` | `action`, `confidence`, `score`, `policy`, `ms`, `label` (short human text, e.g. `cut circle r=3.0 on XY`) |
| `exec.applied` | `action`, `ok`, `ms`, `state` (payload) |
| `exec.reverted` | `action`, `reason` |
| `verify.metrics` | `metrics` (dict of floats), `delta` (dict), `error` (payload), `ms` |
| `run.end` | `status` in {`converged`,`stopped`,`max_steps`,`failed`}, `steps`, `metrics`, `timing` {`observe_ms`,`decide_ms`,`exec_ms`,`verify_ms`,`total_ms`, each with `sum` and `mean`}, `program` (list of actions), `outputs` {name: path} |
| `log` | `level`, `msg` |

Payloads (the only geometry encodings in version 1):

| `kind` | Keys | Used for |
|---|---|---|
| `voxels` | `shape` [nx,ny,nz], `origin` [x,y,z] mm, `pitch` mm, `encoding`: `"bitpack-b64"`, `data` (base64 of `np.packbits(grid.astype(bool).ravel(order="C"))`) | Track A target and state |
| `voxels_pair` | same header, `missing` and `extra` (two base64 strings) | Track A error |
| `entities2d` | `entities`: list of Track B actions (`line`/`arc`/`circle`), `bounds` [xmin,ymin,xmax,ymax], `units` | Track B state |
| `image` | `w`, `h`, `encoding`: `"png-b64"`, `data` | Track B target (downscaled to at most 512 px on the long side) and error map |
| `mesh` (M1, optional) | `n_vertices`, `n_faces`, `encoding`: `"f32-u32-b64"`, `vertices`, `faces` | `run.start.data.target_mesh` (input mesh, aligned frame, at most 50,000 triangles) and `run.end.data.final_mesh` (added by the viewer server or `cadflash share` from `model.stl`); decision 0011 |

`run.start.data.input.align` = `{"rotation": 3x3, "aligned": bool}` with `p_aligned = rotation @ p_input`
(decision 0009). These are additions that version-1 readers ignore.

A 64^3 grid is 32 KB packed, about 44 KB as base64; a 20-step Track A trace is about 2 MB. If
that becomes a problem, version 2 adds run-length encoding.

**Reel (demo milestone, decision 0047).** The trace of a real file at resolution 160 is 22 to
33 MB [M], too large to embed several in one page. The showcase page therefore reads a second,
derived file, the reel (version 1, JSON, at most about 900 KB embedded for a real file [E]),
built after the run from the run folder by `cadflash reel`: per step the regions, up to six
candidates with a ghost solid each, the chosen action, the times, the exact solid of the
program so far and one residual byte per point of the target surface; then the cleaned program,
the parameter table, the written solid and up to two recorded parameter sweeps. Every field is
copied from the run or computed from it by a stated rule; the trace schema is unchanged. Field
list: `docs/plan-demo.md` section 5.

---

## 3. Decision model

### 3.1 Requirements

- Runs on an RTX 4050 Laptop (6 GB), Windows, torch 2.6 + cu124, fp16.
- Under 20M parameters (hard ceiling 100M). Forward pass target 2 to 5 ms at batch 1 [E].
- One forward pass per step. No autoregressive token decoding in the loop.
- Works without the network: the search policy in 3.2 is the fallback and the teacher.

### 3.2 Non-learned baseline (ships first, in M0)

**Track A: greedy residual fitting.**

1. Residuals: `missing` and `extra` grids.
2. Scan (emits `observe.scan`): for each of the 3 axes, compute per-layer cross-sections of the
   residual and group consecutive layers whose cross-sections match (2D IoU >= 0.95) into slabs.
   A slab is a region: axis, `z0`, `z1`, representative cross-section.
3. Detect (emits `feature.detected`): label connected components in each slab cross-section
   (`scipy.ndimage.label`). Fit to each component: circle (centroid and area radius), rect
   (axis-aligned box and a PCA-rotated box), polygon (convex hull simplified to at most 8 vertices).
   Fit score is the 2D IoU between the rasterised primitive and the component.
4. Propose: each fit becomes a candidate action. `missing` slabs give `extrude add`; `extra` slabs
   give `extrude cut`, or `hole` when the profile is a circle and the cut spans the part.
5. Verify: execute each of the top `K` candidates (ranked by fit score times slab volume,
   `K = 12`) on a copy of the state and measure the IoU gain. Choose the largest gain.
   Confidence = gain share among verified candidates, clipped to [0, 1].
6. Refine: coordinate descent on the chosen action's continuous parameters by plus or minus one
   voxel pitch, at most 2 passes, keeping changes that raise IoU.
7. Fillet pass: once no add/cut helps, for each rect or polygon extrude try `r` in a small set
   and keep the best if IoU improves.
8. Final snap: round parameters to a grid (default 0.1 mm, or 0.5 mm when the error stays within
   tolerance) so the output has clean numbers.

Beam (M1, decision 0017) is lookahead: with `beam=B, depth=D` the policy expands the B best
verified candidates D steps ahead and returns the first action of the sequence with the best
`IoU - 0.002 * length`. Default is greedy (`beam=1`). In M0 `beam > 1` raised `NotImplementedError`.

**Mesh hints (M1, decision 0008).** When the target is a mesh, `track_a/mesh_hints.py` extracts
the axis-aligned planes and cylinders of the mesh once. The search snaps `z0`/`z1` to hint
planes and proposes holes and bosses directly from cylinders; the voxel IoU still judges every
candidate. Polygon fitting gains a contour-tracing fit for concave outlines.

Known weaknesses: features not aligned to the three axes; thin walls under 2 voxels; profiles
that are neither rect, circle, nor convex polygon; it may explain one L-shaped body as two boxes
(valid but less "designed"). These are where the learned model has to win.

**Track B: fit and choose.** Described in section 5.2. Same shape: scan contours, split into
segments, fit line and arc to each, choose by residual, verify by re-rasterising.

### 3.3 Learned model: residual set predictor ("RSP")

Status: design only, not scheduled. Not part of M1 or M2 (decisions 0005, 0019, 0028). What M2
does instead of this network: a personal profile of preferred values and a small candidate
ranker (an MLP on candidate features, evaluated with numpy, unable to change the result, only
the order of verification), both built by `cadflash learn` from the user's own parts and from
generated parts (decision 0028). The set predictor below would enter only for the cases the search
measurably fails at (the condition is in decision 0024), and ships only if it lowers median time per part at equal or better
benchmark success rate. Open design change to evaluate first: replace the 64^3 grid input by
six orthographic depth maps of target and current (2D CNN), because the 3D-CNN stub's forward
pass measured about 16 ms on the RTX 4050, slower than the search's decide step.

The policy is a set predictor over the remaining features, not a sequence model. Many CAD
operations commute (the four holes can be cut in any order), so the network predicts the *set* of
useful next actions and the verifier picks.

**Inputs (Track A).** A 4-channel 64^3 grid: target, current, missing, extra. Optional: the program
so far as tokens (off in v1; the grids already contain its effect).

**Inputs (Track B).** A 4-channel 256^2 image: target ink, target distance field, current render,
residual.

**Architecture.**

| Part | Track A | Track B | Params [E] |
|---|---|---|---|
| Encoder | 3D CNN, 5 stride-2 stages, channels 32-64-128-192-256, to 4^3 = 64 tokens of dim 256 | 2D CNN (ResNet-18 at half width), to 8^2 = 64 tokens of dim 256 | 4 to 6M |
| Decoder | 4-layer transformer decoder, d = 256, 8 heads, `Q = 16` learned queries, cross-attends to encoder tokens | same weights layout, separate weights | about 5M |
| Heads per query | op logits (ops + `none`); categorical slots (plane, profile type, mode); `P = 12` numeric slots, each 256 bins over the normalised bounding box; predicted gain (scalar); per-query confidence | same, with the Track B op table | about 1M |
| Global heads | value (predicted final IoU or coverage), stop logit | same | small |

Total about 10 to 12M parameters per track. Memory at fp16 batch 1 is far below 1 GB [E].
Each query decodes to one candidate action. One forward pass yields up to 16 candidates.

**Inference step.** Forward pass (target 2 to 5 ms [E]); decode queries with op != `none`; sort by
confidence times predicted gain; verify the top `k` (default 4) with the fast executor; apply the
best. "Burst mode" applies several non-overlapping verified candidates in one step. If no
verified candidate improves the metric, fall back to the search policy for that step and log it
(`policy: "search-fallback"`), so the fallback rate is a visible metric.

**Quantisation.** All numeric parameters are normalised to the target's padded bounding box and
binned to 256 levels (same idea as DeepCAD's 8-bit parameters). A sub-bin offset head (regression
in [-0.5, 0.5]) is added if binning error limits IoU. The refine step (3.2 step 6) cleans up after
the network either way.

### 3.4 Training

All data comes from the procedural generators in section 6. No download is needed.

**Phase 1: behaviour cloning (set form).**
- Sample a program `P` from the generator. Sample a random valid partial execution: a random
  subset of ops that respects dependencies (a cut needs the body it cuts; a fillet needs its extrude).
- Input: grids of (target, current). Label set: the remaining ops of `P`.
- Loss: Hungarian matching between the 16 queries and the label set; cross-entropy on op and
  categorical slots; cross-entropy with Gaussian-smoothed targets on numeric bins; L1 on gain,
  where the true gain of each label op comes from the executor; value regression.
- Augmentation: random axis permutation and flips (remap the plane labels), random scale and
  translation inside the grid, voxel noise on the target surface, and parameter noise on the
  executed prefix so the model sees imperfect states.
- Scale: 2 to 5M states, generated on the fly by CPU workers (target about 1k states per second on
  20 threads [E]). On the 5090: a few hours [E]. A reduced run (200k states) must also train on the
  4050 so contributors can reproduce a small model.

**Phase 2: on-policy correction (DAgger / expert iteration).** Run the model in the loop, collect
the states it actually visits, and label them with (a) the remaining ground-truth ops that still
raise IoU and (b) the search policy's verified best action when the state has drifted away from
any ground-truth prefix. Retrain on the union. Repeat 2 or 3 rounds.

**Phase 3: search distillation instead of plain RL.** Beam search guided by the model's
confidence finds shorter or more accurate programs than greedy; the beam's result becomes the new
label. Reward for selection: final IoU minus `lambda` times program length. Policy-gradient RL is
kept as a later experiment only; with a verifier in the loop, distillation is simpler and more stable.

**Evaluation of the model against the search baseline** on held-out generator seeds and held-out
part families: final IoU, steps, executor calls per part, total time, fallback rate. The model
ships only if it wins on time at equal or better IoU.

### 3.5 Where a JEPA-style latent predictor fits

Design: an action-conditioned predictor `z_next = f(z_current, a)` in the encoder's token space,
trained on (state, action, next state) triples from the generator with an EMA target encoder and
a latent regression loss; the value head scores `z_next` against the target embedding. At
inference the predictor scores many candidates (or CEM samples over continuous parameters) in one
batched GPU pass without calling an executor, and can look ahead two or three steps.

Is it worth it? Honest assessment:
- Against the 64^3 voxel executor (1 to 3 ms per op [E]) it does not pay off for the top-4
  verification we need. A real executor that fast beats an approximate latent one.
- It can pay off in three cases: (1) scoring hundreds of candidates at once, for example CEM
  over continuous parameters; (2) when the executor has to be OCP (true 3D fillets, shells), at 20
  to 100 ms per call [E]; (3) multi-step lookahead for order-dependent features.
- The planning literature warns that failures often come from the scoring function rather than
  the search [V, arXiv 2611.25347], so the value head needs its own validation.

Decision: not in M0 to M2. In M3 it is an ablation: greedy RSP vs RSP + verify vs RSP + latent
lookahead, at equal latency budgets. It ships only if the ablation shows a gain; the result is
published either way. Applying a latent world model to CAD tool use appears to be new, which is
a reason to run the experiment, not a reason to claim a benefit in advance.

### 3.6 M0 model stub

`cadflash.model` contains the interface and an untrained `TinyRSP` (same heads, small widths,
about 1 to 2M params), an action codec (action to slots/bins and back), and a `NeuralPolicy`
wrapper using propose-and-verify with search fallback. With random weights it falls back on
nearly every step; that is expected and tested. Torch is imported lazily and is an optional dependency.

---

## 4. Track A: mesh to editable CAD

**Input.** STL, OBJ, PLY or 3MF mesh (anything trimesh loads), watertight or nearly so. Or a
procedurally generated target (`cadflash demo a`).

**Output.** `program.json` (the DSL program after clean-up), `program_raw.json` (before),
`params.json` (named and shared parameters, decision 0027), `model.py` (a CadQuery script that
starts with those parameters), `model.scad`, `model.stl` (exact kernel), `frame.json`,
`summary.json` (exact IoU, cleanliness, what was removed, what is unexplained, timings),
`trace.jsonl`, and, when CadQuery is installed, `model.step`.

**Pipeline.**
1. Load; merge vertices; check watertightness (warn, do not fail).
2. Pose normalisation: M0 assumes the mesh is axis-aligned. M1 adds `track_a/align.py`
   (area-weighted face-normal clustering, oriented-bounding-box fallback); outputs are in the
   aligned frame and `frame.json` records the rotation (decision 0009).
3. Voxelise to 64^3 over the padded bounding box with a dependency-free column parity test
   (cast rays along Z through voxel centres, count triangle crossings). Target under 150 ms for
   50k triangles [E]; this is the largest one-off cost and is reported as `observe_ms` of step 0.
4. Closed loop with the selected policy.
5. Snap parameters, generate CadQuery, export.

**Several bodies (decision 0038).** By default the whole file is one target and one program
(`--body whole`, up to 8 bodies), and the exact IoU in `summary.json` is against the whole file.
`--body largest` and files with more than 8 bodies give the status `partial`; `--body each`
writes one folder per body.

**Time budget (decision 0039).** A run has a wall-clock budget (`--time-budget`, 20 s by
default, 0 for none) covering everything in-process except STEP. Past it the loop stops at its
next decision, the outputs are written and the summary says so. Targets for M3: median 2.0 s
and at most 20 s on the 40 real files [E until measured].

**Residual kinds (decision 0037).** Each `unexplained` region carries a kind: `prismatic` (the
operation set could have made it), `cone`, `curved`, `small_features`, `thin_wall`,
`extra_body` or `unknown`.

**MVP scope.** Prismatic parts built from at most about 12 operations on the three principal
planes: plates with holes and slots, L and U brackets, stepped blocks, flanges, bosses, pockets,
rounded outlines.

**Metrics.** Section 2.3. Reported on (a) the synthetic benchmark `bench/a_synth_v1` (500 parts
from fixed seeds, 5 families), (b) from M1, a small hand-collected set of permissively licensed
real STLs, (c) from M3, the DeepCAD and Fusion 360 test splits (evaluation only).

**Baselines.**
| Baseline | How compared |
|---|---|
| Single bounding box | Floor for IoU. Built in. |
| Our search policy | The learned model must beat it on time at equal IoU. |
| mesh2cad 0.40.0 (MIT) | Same files, same scoring, run as a separate process: exact IoU, surface distance, bodies, sliver faces, parameter count, whether a script was produced, cold time (decision 0030). |
| CAD-Recode | From its paper on shared test splits, plus a local run if the checkpoint fits 6 GB; note its non-commercial license and that it takes point clouds. |
| CADFit | From its paper only (non-commercial, patent pending); we do not run or copy its code. |

**Honest limitations.**
- Axis-aligned sketch planes only. Angled features are approximated or missed. On the 23 real
  dev files this is not the main limit: 8 of the 12 that fail have under 1% of their surface
  outside the operation set [M] (decision 0037); the search is.
- 64^3 resolution limits detail to about 1/64 of the part size; small fillets and thin walls are lost.
  The final CAD is clean, but dimensions are accurate to about half a voxel before snapping.
- The recovered program is *a* valid construction, not the designer's original feature tree.
- No free-form surfaces, threads, text, or draft angles. Scans with noise and holes are M1+.
- Image to CAD is not in this track yet. The plan (M3+) is an image front end (an existing
  image-to-mesh model such as TripoSR, or a direct image encoder) feeding the same loop; meshes
  from those models are bumpy, so this needs the noise-robust policy first.

---

## 5. Track B: photo or sketch to DXF

**Input.** A raster image (PNG/JPEG) of one flat part drawn as dark outlines on a light
background: a scan, a phone photo, or a rendered drawing. Or a procedurally generated one
(`cadflash demo b`). Scale comes from `--mm-per-px`, or `--width-mm` (sets the bounding-box
width); default is 1 px = 1 mm with a warning in the trace.

**Output.** `part.dxf` (R2010; LINE, ARC, CIRCLE on layer `CUT`; `--polyline` writes each closed
loop as one LWPOLYLINE with bulges, which is what nestcut prefers), `program.json`, `trace.jsonl`,
and `overlay.png` (entities drawn over the input).

### 5.1 MVP scope

One part per image, outer contour plus inner cut-outs, made of straight lines, circular arcs
and full circles. Clean to mildly degraded input: blur, sensor noise, rotation of a few degrees,
uneven stroke width, light hand wobble. No perspective correction, no dimension text, no
multiple parts, no splines in the MVP.

### 5.2 Pipeline (search policy)

1. Preprocess: grayscale, illumination flattening (divide by a large blur), adaptive threshold,
   small morphological open/close. Estimate stroke width from the distance transform.
2. Scan (emits `observe.scan`): extract closed stroke loops as centreline contours. Recommended
   method: fill each loop to a silhouette, take its boundary, and offset by half the stroke width;
   skeletonisation is the alternative. Each loop is a region with its nesting depth (outer or hole).
3. Detect (emits `feature.detected`): for each loop, first test a full-circle fit (algebraic
   least squares; accept when the RMS residual is under tolerance). Otherwise split the contour at
   corners (curvature peaks on the smoothed contour) and at line/arc transitions (recursive split
   when neither a line nor an arc fits within tolerance). Each segment is a feature with both a
   line fit and an arc fit (least squares inside RANSAC) and their residuals.
4. Decide, execute, verify, one entity per step: candidates are the line and the arc version of
   every unexplained segment. Score = target ink explained minus a complexity penalty (prefer a
   line unless the arc reduces the residual clearly, and reject arcs with a radius above a multiple
   of the part size). Apply, re-rasterise, update coverage and the residual map.
5. Snap actions (each is a step and an event): `axis` (lines within 2 degrees of 0/90 degrees, or of each
   other's parallel/perpendicular, are aligned), `weld` (adjacent endpoints are joined at the
   intersection of their primitives), `tangent` (line-arc joints within a few degrees of tangent are made
   exactly tangent, which is what a filleted corner should be), `equal_radius` and `concentric`
   (cluster near-equal radii and centres). A snap is kept only if coverage stays within tolerance.
6. Export DXF and overlay; check that every loop is closed (gap = 0 after weld).

The learned model for Track B (M2+) is the same RSP with a 2D encoder. It matters for hand
sketches with overdrawn strokes, gaps and overshoot, where contour heuristics break.

### 5.3 Metrics and baselines

Metrics: section 2.3. On synthetic data ground truth is exact, so primitive-level F1 is the main
number. A predicted primitive matches a ground-truth one when types agree and parameters agree
within tolerance (endpoints/centres within 1.5% of the part diagonal, radii within 3%).

| Baseline | Why |
|---|---|
| Polyline-only (`approxPolyDP` on the same contours) | Built in. Shows the value of arc/circle recognition: entity count and F1. |
| potracer (pure-Python Potrace) to DXF | Optional dependency. The standard tracer; outputs Beziers, so compare entity count, closed-loop rate and Chamfer. |
| Hough lines and circles | Classic CV reference for primitive detection. |

Degradation levels of the synthetic benchmark `bench/b_synth_v1`: 0 clean render; 1 blur, noise,
small rotation, stroke-width variation; 2 hand wobble, gaps, overshoot, double strokes; 3 photo
effects (lighting gradient, perspective, paper texture). MVP targets: level 0 F1 >= 0.95,
level 1 F1 >= 0.85 [design targets]. Levels 2 and 3 are reported without a target until the learned model exists.

### 5.4 Honest limitations

- No real-photo ground truth exists publicly as far as two searches found; real-photo numbers will come from a
  small hand-labelled test set (100 to 200 photos, M2) and the README must say how small it is.
- Scale needs a user-supplied number or a reference object until M1 adds marker/paper detection.
- Freehand sketches that are far from the intended geometry are "beautified" by assumption
  (near-straight becomes straight). That can be wrong; the overlay and per-entity confidence show it.
- Splines and ellipses are approximated by arcs.

### 5.5 nestcut handoff

`cadflash sketch2dxf photo.jpg --polyline -o part.dxf` then `nestcut` on the result. M1 adds a
round-trip test that feeds generated DXFs to nestcut when it is installed, and a demo that
photographs several sketched parts and nests them.

---

## 6. Data plan

### 6.1 Procedural generators (the only data in M0 to M2)

**Track A generator** (`track_a/generator.py`).
- Part families with sampled parameters: plate with holes, plate with slot and rounded corners,
  L-bracket, U-bracket, stepped block, flange (disc with bolt circle and bore), block with pocket
  and boss. Later: 30 to 60 families, using cadquarry's (CC0) parameter schemas as a guide.
- A random grammar on top: start from a base extrude, add bosses and ribs on faces, cut holes,
  pockets and slots, round some profiles. Rejection rules: every op must change the grid by a
  minimum volume; the solid must stay one connected component; minimum wall of 2 voxels.
- Each sample gives the program (the labels), the intermediate grid after every op, and the
  final target. Determinism: `generate(seed, family)` is reproducible across machines.
- Augmentations for training (M2): axis permutations and flips, scale, mesh noise, decimation,
  small rotations, missing patches.
- Cost target: about 10 ms per part with the voxel executor [E]. Nothing is stored; data is
  generated on the fly, and benchmarks are fixed seed lists.

**Track B generator** (`track_b/generator.py`).
- Part families: rounded rectangle plate with holes, stadium slot, L-bracket with fillets, flange
  ring with bolt circle, regular polygon with centre hole, plate with a rectangular window.
- Ground truth: the entity list (`line`/`arc`/`circle` actions) and the loops.
- Rendering: OpenCV anti-aliased strokes; degradation levels 0 to 3 as in section 5.3.
- Primitive mix guided by published SketchGraphs statistics (the dataset itself is not downloaded).

### 6.2 Public datasets (later, optional, never bundled)

| Dataset | Use | License note | Phase |
|---|---|---|---|
| cadquarry | extra training programs, benchmark, schema templates | CC0-1.0 | M2 |
| CADFS | pretraining and benchmark with real programs | CC BY 4.0 on the card; underlying models come from Onshape, so confirm what the CC BY covers | M3 |
| DeepCAD | evaluation split (sketch + extrude) | code MIT; data license unclear (Onshape-derived) | M3, evaluation only |
| Fusion 360 Gallery (reconstruction) | evaluation on human timelines | non-commercial research; read LICENSE.md first | M3, evaluation only |
| ABC | mesh/STEP pairs | dataset MIT but model copyright stays with creators; very large | not planned |
| Text2CAD, Text-to-CadQuery, CAD-Coder data | reference only | CC BY-NC-SA (and a conflicting Apache-2.0 card for CAD-Coder) | not used for training |
| CADParser, CADEvolve, CAD-Recode data | generator design reference | licenses not yet checked | read papers only |
| SketchGraphs | primitive statistics only | no clear license; 15 to 43 GB | never downloaded |

Rules: released weights are trained only on our synthetic data plus CC0/CC BY data. Datasets with
unclear or non-commercial terms are used for evaluation only, are downloaded by the user with a
script, and are listed with their terms in the README. The disk limit (about 27 GB free on the
development machine) rules out anything large before M3.

---

## 7. Repository layout

```
cadflash/
  SPEC.md  README.md  LICENSE  pyproject.toml  .gitignore
  requirements-track-b.txt          # Track B's own optional deps
  src/cadflash/
    __init__.py  __main__.py  cli.py
    core/
      dsl.py          # Action, Program, OpSpec, ParamSpec, OpRegistry, validation, JSON
      events.py       # event types, TraceWriter (JSONL + subscribers), read_trace, payload codecs
      policy.py       # Candidate, Decision, Policy protocol
      env.py          # Observation base, StepResult, Env protocol
      loop.py         # run_loop
      timing.py       # Stopwatch helpers
    model/
      codec.py        # action <-> slots/bins
      tiny.py         # TinyRSP (torch, lazy import)
      neural_policy.py# propose-and-verify wrapper with search fallback
    track_a/
      ops.py  profiles.py  executor.py  voxelize.py  env.py  metrics.py
      search_policy.py  generator.py  codegen_cq.py  export.py  cli.py
    track_b/
      ops.py  preprocess.py  contours.py  fitting.py  raster.py  env.py  metrics.py
      search_policy.py  snap.py  generator.py  dxf_io.py  baseline.py  cli.py  _compat.py
    ui/
      server.py       # FastAPI: static files, /api/trace, /api/execute, /showcase, /api/reel
      static/index.html  static/app.js  static/style.css   # the analysis viewer
      reel.py         # (demo) build_reel, validate_reel: the compact file the showcase plays
      showcase.py     # (demo) one self-contained showcase or gallery HTML from reels
      static/showcase.html  showcase.css  showcase.js      # (demo) the showcase shell
      static/showcase_stage3d.js  showcase_fx.js  showcase_sketch.js   # (demo) its stages
  tests/
    core/  model/  track_a/  track_b/
  bench/              # seed lists and benchmark runners (M1)
  examples/           # small generated traces checked in for the UI (under 1 MB each)
  docs/               # decisions, plans, results
    media/            # hero.gif, hero.mp4, hero.webm, hero.png, sketch.gif, hero.json (demo)
    gallery/          # index.html: one-file replay gallery (demo, decision 0051)
  tools/              # record_demo.py, check_frames.py, build_gallery.py (demo); make_results.py
```

Ownership rule for parallel work: `core/`, `model/`, `track_a/`, `ui/`, `cli.py`, `pyproject.toml`
and their tests belong to the core/Track A developer. `track_b/`, `tests/track_b/` and
`requirements-track-b.txt` belong to the Track B developer. `cli.py` discovers tracks by
importing `cadflash.track_a.cli` and `cadflash.track_b.cli` and calling `register(subparsers)`;
a missing track is skipped silently.

## 8. Packaging and CLI

- `pip install cadflash` installs the core, Track A search, the UI server and the replay viewer:
  numpy, scipy, trimesh, fastapi, uvicorn.
- Extras: `[sketch]` (opencv-python-headless, ezdxf), `[mesh]` (manifold3d: exact STL and mesh metrics, M1),
  `[cad]` (cadquery; a few hundred MB; the STEP it writes is verified in the tests, decision 0031),
  `[model]` (torch; never pinned to a CUDA build so an existing install is left alone),
  `[all]`, `[dev]` (pytest, ruff).
- Python 3.10 to 3.12; CI runs 3.10 and 3.12 on Windows and Linux. Dependencies carry upper
  bounds on majors known to break (manifold3d 4, OpenCV 5, trimesh 5); CI installs the tested
  set from `constraints/tested.txt`, and one job without constraints reports drift (decision 0036).
- CadQuery, not build123d: their OCP pins conflict (7.9 vs 8.0 [V]) and CadQuery is the common
  output format of the prior work.

Commands:

| Command | Does |
|---|---|
| `cadflash demo [a\|b] [--seed N] [--out DIR] [--policy search\|neural-stub]` | Generates a target, runs the loop, writes outputs and `trace.jsonl`, prints a summary table. |
| `cadflash convert PATH -o out/ [--res auto] [--no-step] [--no-cleanup] [--min-feature MM] [--profile FILE] [--body whole\|largest\|each] [--time-budget S]` | Track A on a mesh file, or on every mesh of a folder in one process. `--body` and `--time-budget` are M3 (decisions 0038, 0039). `cadflash mesh2cad` remains as an alias (decision 0032). |
| `cadflash edit out/ --list` / `--set name=value ... -o out2/` | (M2) Lists or changes the named parameters of a finished run and writes every output again (decision 0027). |
| `cadflash learn DIR -o profile.json [--ranker]` | (M2) Builds a personal profile, and optionally a small candidate ranker, from a folder of the user's parts (decision 0028). |
| `cadflash sketch2dxf photo.png -o out/ [--mm-per-px F] [--polyline]` | Track B on a real image. |
| `cadflash ui [trace.jsonl] [--port 8642]` | Serves the viewer; replays a trace, or (M1) runs the pipeline on a mesh or image dropped on the page and replays the result. |
| `cadflash share trace.jsonl -o replay.html` | (M1) Writes one self-contained HTML file with the viewer and the trace; opens from `file://`. |
| `cadflash reel RUN_DIR -o part.reel.json [--sweep NAME[=LO:HI]] [--credit TEXT]` | (demo) Builds the reel of a finished run (decision 0047). Needs the `[mesh]` extra for a mesh run. |
| `cadflash showcase INPUT... -o showcase.html` | (demo) Writes one self-contained showcase page from run folders or reels; several inputs give a gallery with a picker (decisions 0046, 0051). `cadflash ui RUN_DIR/trace.jsonl` serves the same page at `/showcase`, with live editing. |
| `cadflash bench a\|b [--n 100]` | Runs the synthetic benchmark and prints metrics and latency (M1 for the full version). |
| `cadflash gen a\|b --n N --out DIR` | Writes generated samples for inspection. |

UI: a single page, no build step, no third-party JavaScript. M0 loaded three.js from a CDN; M1
replaces it with a small WebGL2 renderer of our own (decision 0010), so the viewer works offline
and makes no external request. Panels: target, rebuild with error overlay, decision feed, error
curve, timing bar. The page opens a trace by drag and drop; with the local server it also accepts
a mesh or an image and runs the pipeline. There is no WebSocket stream: a run takes a fraction of
a second, so the viewer runs first and replays. Additional outputs in M1: `model.scad`
(OpenSCAD, experimental) and `frame.json` (decision 0014).

Showcase (demo milestone, decision 0046): a second page beside the viewer, dark, built to be
watched rather than inspected. Same constraints (no build step, no third-party JavaScript, no
external request). Its one structural rule is that every pixel is a function of the reel and
the time `t`, so that playing and frame-by-frame recording are the same code. The viewer is the
tool for reading a run; the showcase is the tool for showing one.

## 9. Testing

- Unit: DSL validation and JSON round trip; each profile's inside test against hand-computed cases;
  executor volume checks (a 10x20x30 box has the expected voxel count within a tolerance); voxeliser on a
  box and a cylinder; event schema validation of every emitted event; codec round trip.
- Property: a generated program re-executed gives the identical grid (determinism);
  generator programs always validate.
- End to end: for a fixed seed list per family, the search policy reaches the IoU or F1 floor
  within the step budget; the trace validates; outputs exist. Floors are set from measured runs
  with a margin and recorded in the test file with the date.
- Performance (reported, not asserted in CI): per-phase latency from `cadflash bench`.
- Optional-dependency tests use `pytest.importorskip` (cadquery, torch, potracer).

## 10. Milestones

| Milestone | Contents | Demoable |
|---|---|---|
| **M0** Working loop, no training | Core, both tracks with search policies, generators, trace, basic replay viewer, model stub, tests. | `cadflash demo a` and `cadflash demo b` run end to end and write traces; the viewer replays them. |
| **M1** Meshes it did not generate, exact output, the look (re-scoped, decision 0006; plan in `docs/plan-m1.md`) | Mesh hints and concave profiles in the search, lookahead beam, speed; pose alignment and robust voxelisation; exact manifold3d kernel, smooth STL, OpenSCAD export, mesh benchmark `a_mesh_v1`; own WebGL2 viewer, single-file replays, run from the browser, hero GIF recorded from the real UI; Track B speed, level 2/3 robustness, perspective, Hough baseline. | An exact, rotated or noisy mesh becomes an editable program with the mesh's own dimensions in well under a second; `replay.html` opens offline; the hero GIF. |
| **M2** Out of the generator (decisions 0023 to 0034; plan in `docs/plan-m2.md`) | Exact acceptance and a resolution that follows the part; a search that works beyond 64^3 and on thin walls; cleanliness as a headline, a clean-up pass and loop guards; named and shared parameters, editing with live exact preview and export; `cadflash learn` (profile, candidate ranker, oracle study); real-mesh benchmark `real_v0` with a held-out part and the mesh2cad baseline; benchmark v2; verified STEP and OpenSCAD; cold start, batch input; CI and a checked wheel. No new operation kinds, no Track B work, no large model. | A downloaded STL comes back as a short clean feature list with an honest accuracy; a named parameter is changed in the viewer and the edited part is exported as STEP. |
| **M3** The same forty files, right and finished (decisions 0035 to 0042; plan in `docs/plan-m3.md`) | Whole-file conversion of multi-body input and the status `partial`; a time budget for every run; a loop and finish stages several times faster; clean results (no extra bodies, no near-coincident faces); the prismatic near misses of the real dev files; residual regions with a kind; STEP and OpenSCAD verified on real results; mesh2cad on all 40 files; CI green on Windows and Linux with a tested dependency set; viewer: residual kinds, body list, budget notice; new hero GIF. No new operation kinds (decision 0037), no model, no Track B features. | A downloaded STL, with one body or several, comes back within a stated time as a short clean feature list; the same commit is green in CI. |
| **Demo** The loop, visibly at work (between M3 and M4; decisions 0044 to 0053; plan in `docs/plan-demo.md`) | The showcase page and the reel; a hero clip of a real CC0 part rebuilt step by step with candidates, lock-in, cooling residual, live edit and exports; a Track B clip; GIF, MP4 and WebM recorded by seeking frame by frame; a one-file replay gallery under `docs/gallery/`; the README opens with the hero. No search, kernel or benchmark change. | `docs/media/hero.gif`; `docs/gallery/index.html` opens from `file://`; `python tools/record_demo.py all` records everything again. |
| **M4** Coverage and research | Operation kinds chosen from M3's residual-kind table (first candidates: revolve, cone features: countersink and chamfer), the larger real benchmark if the owner approves it, ports to manifold3d 4 and OpenCV 5, Track B arc accuracy and SVG, a learned proposer only if the residual table argues for it (decisions 0024, 0035). More ops (3D fillets and chamfers, patterns as operations, angled planes, shells); DAgger and search distillation; JEPA ablation; evaluation on public test splits; noisy-scan robustness; image-to-CAD front-end experiment. | Benchmark page against prior work. Ablation report. A photo of a 3D object to CAD, if the experiment works. |
| **M5** Launch (may follow M2 directly once the launch gate of decision 0034 is met; it does not depend on a model; each public step needs the owner, decision 0042) | PyPI release, docs site, hosted demo (Hugging Face Space or in-browser replay gallery), MCP server and FreeCAD/Blender import helpers, contribution guide, launch posts. | Public demo link; `pip install cadflash && cadflash demo` on a clean machine in under 2 minutes. |

Each milestone ends with a short written report: what was measured, what failed, what changed in the plan.

## 11. Risks

| Risk | Mitigation |
|---|---|
| "Milliseconds" is not true end to end (voxelisation, export). | Report four latencies per step and the one-off costs separately. Quote only measured numbers. |
| Search baseline is good enough that the model adds little on synthetic parts. | Then the story is "fast verified search, model for hard cases". Measure on noisy and real inputs where heuristics fail. |
| Synthetic-to-real gap (real STLs, real sketches). | Augmentations; small real test sets early (M1) so the gap is known before training. |
| CadQuery install on Windows/Python 3.12 (nlopt, size). | CadQuery is optional; codegen is text. Smoke-test the extra in a clean venv in M1. |
| 64^3 resolution too coarse. | Two-level scheme: decide at 64^3, refine parameters at 128^3 or against mesh distances for the final snap. |
| Star goal not reached. | Ship the two useful tools regardless; the goal is best effort. |

## 12. Naming

Decision 0001: the name is `cadflash`. The owner checked availability: free on PyPI; GitHub has
one unrelated repository of the same name with one star. The repository is
`https://github.com/hsuehntuee/cadflash`.

## 13. Decisions

The questions this document left open are answered in `docs/decisions/` (index in its README):
name (0001), license (0002), lead audience (0003), headline metric (0004), when the learned
policy starts (0005), M1 scope (0006), exact kernel (0007), mesh hints (0008), pose alignment
(0009), viewer (0010), trace additions (0011), Track B scope (0012), benchmark rules (0013),
export formats (0014), JEPA (0016), DSL and beam
(0017), the M1 review (0018), M2 scope and the model gate (0019), benchmark scoring v2 (0020),
the meaning of `corner_r` (0021), the owner's approvals (0023), the M2 re-scope after the first
real-mesh run (0024), cleanliness (0025), the clean-up pass (0026), editing (0027), fine-tuning
on the user's parts (0028), the real-mesh benchmark (0029), baselines (0030), verified STEP and
OpenSCAD (0031), command names (0032), CI and packaging (0033), and the full list of questions
with their answers (0034), the M2 review (0035), the first CI run and the dependency policy
(0036), no new operation kinds in M3 (0037), multi-body files (0038), the time budget (0039),
the M3 scope (0040) and the questions answered again for M3 (0041), the M3 review (0043), and
for the demo milestone: its place before M4 (0044), the hero part and story (0045), the
showcase page (0046), the reel (0047), the visual language (0048), what a demo may and may
not do (0049), media formats and recording (0050), the gallery (0051), the Track B clip and
the README's top section (0052). What still needs the owner is in decisions 0043 and 0053.
