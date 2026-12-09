"""FitAndChoosePolicy ("search"): the non-learned Track B decision maker.

First call: scan (closed stroke loops = regions) and detect (segments with both a line
and an arc fit = features); cached, and their cost is reported as ``observe`` time.
Each later call adds ONE entity: the best-scoring line / arc / circle version of an
unexplained feature. Score = target ink explained (feature length x fit quality) minus a
complexity penalty, so a line wins unless the arc lowers the residual clearly; arcs with
a radius above 5x the part diagonal are rejected. Confidence comes from the margin
between the best and second-best fit of that feature. When every feature is explained it
emits the pending snaps one per step (axis -> weld -> tangent -> equal_radius ->
concentric), then ``stop``.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import geom
from ._compat import Action, Candidate, Decision, action_key
from .contours import extract_loops
from .env import snap_action
from .fitting import SegParams, is_flat_arc, resample_closed, segment_loop
from .snap import KINDS_ORDER

MAX_R_DIAG = 5.0
# Noise floor of the fits as a fraction of the image diagonal. Measured on the synthetic
# benchmark (seeds 0-3, all families): 0.0012 gives level-0/1/2 F1 0.997/0.990/0.863;
# 0 gives 0.997/0.998/0.676 (wobble over-splits); 0.002 gives 0.951/0.948/0.871.
SIGMA_DIAG_LO = 0.0
# Loosest per-loop scale tried by the adaptive pass in fitting.segment_loop (equal to the
# floor = adaptive pass off; raising it did not beat the fixed floor in our sweeps).
SIGMA_DIAG = 0.0


def _r4(x):
    return round(float(x), 4)


# M1 segmentation: a low noise floor keeps small fillets (level 0/1), the wobble merge
# pass undoes the extra splits it causes on hand-drawn strokes (level 2/3), and arcs between
# two lines are refitted as tangent fillets. Tolerances in px of the working image and in
# stroke widths; tuned on development seeds >= 100.
SIGMA_PX = 0.4          # noise floor, px
SIGMA_W = 0.15          # noise floor, stroke widths
MERGE_PX = 2.5          # wobble merge tolerance (max deviation), px
MERGE_W = 0.6           # ... and in stroke widths (the larger one applies)
MERGE_DEG = 8.0
FLAT_PX = 0.6           # arcs bulging less than this from their chord are lines
FILLET_REFIT = True
OTHER_KIND_FACTOR = 0.5
REGION_POINTS = 64  # outline points per region in the trace (the viewer draws them)


def seg_params(stroke_px: float, s: float, diag_mm: float) -> SegParams:
    w = float(stroke_px)
    return SegParams(sigma=max(SIGMA_PX * s, SIGMA_W * w * s, SIGMA_DIAG_LO * diag_mm), min_len=max(4.0, 2.5 * w) * s,
                     trim=(0.5 * w + 0.5) * s, max_r=MAX_R_DIAG * diag_mm, min_r=1.0 * w * s,
                     merge_tol=max(MERGE_PX, MERGE_W * w) * s, merge_deg=MERGE_DEG, flat_tol=FLAT_PX * s,
                     fillet_refit=FILLET_REFIT)


def sigma_hi(sp, diag_mm: float, s: float) -> float:
    """Loosest noise scale tried per loop (hand wobble), a fraction of the image diagonal."""
    return max(sp.sigma, SIGMA_DIAG * diag_mm)


def px_to_mm(pts, H, s):
    return np.stack([pts[:, 0] * s, (H - pts[:, 1]) * s], axis=1)


def _support(target, P, s: float) -> np.ndarray:
    """True where a loop point is backed by ink (False on bridges drawn over stroke gaps)."""
    H, W = target.ink.shape
    c = np.clip(np.rint(P[:, 0] / s).astype(int), 0, W - 1)
    r = np.clip(np.rint(H - P[:, 1] / s).astype(int), 0, H - 1)
    return target.dist_to_ink[r, c] <= 1.0


def scan(target, s: float):
    """Loops and segments of a target. Returns (loops, segments, sp, loops_mm)."""
    H, W = target.ink.shape
    loops = extract_loops(getattr(target, "loop_ink", target.ink), target.stroke_px, target.gray)
    diag_mm = math.hypot(H, W) * s
    sp = seg_params(target.stroke_px, s, diag_mm)
    segs, loops_mm = [], []
    for lp in loops:
        P = resample_closed(px_to_mm(lp.pts, H, s), s)
        loops_mm.append(P)
        segs.extend(segment_loop(P, sp, lp.id, first_id=len(segs), sigma_hi=sigma_hi(sp, diag_mm, s),
                                 support=_support(target, P, s)))
    return loops, segs, sp, loops_mm


def _candidates_for(seg, sp) -> list[tuple[Action, float, float, dict]]:
    """(action, score, quality, meta) for the line / arc / circle versions of a segment.

    cost = chi^2 of the fit (n * rms^2 / sigma^2) + the arc's complexity penalty, the same
    criterion the segmentation uses; score = L * 4n / (4n + cost) is the explained ink length
    shrunk by misfit, so the arc wins exactly when it lowers the residual by more than its
    penalty. quality = exp(-rms^2 / (8 sigma^2)) feeds the confidence.
    """
    L = seg.length
    n = max(len(seg.pts), 1)
    sig2 = sp.sigma ** 2
    out = []

    def score(rms, extra):
        cost = n * rms * rms / sig2 + extra
        return L * 4 * n / (4 * n + cost), math.exp(-rms * rms / (8 * sig2)), cost

    if seg.kind == "circle":
        c = seg.circle
        sc, q, cost = score(c["rms"], 0.0)
        a = Action("circle", {"cx": _r4(c["cx"]), "cy": _r4(c["cy"]), "r": _r4(c["r"])})
        out.append((a, sc, q, {"fit_rms": c["rms"], "cost": cost}))
        return out
    ln = seg.line
    # the segmentation's own choice (DP + wobble merge) ranks first; the other primitive
    # stays available as a fallback should the first be reverted
    other = OTHER_KIND_FACTOR
    sc, q, cost = score(ln["rms"], 0.0)
    if seg.kind == "arc":
        sc *= other
    a = Action("line", {k: _r4(ln[k]) for k in ("x1", "y1", "x2", "y2")})
    out.append((a, sc, q, {"fit_rms": ln["rms"], "cost": cost}))
    ar = seg.arc
    flat = is_flat_arc(ar, sp)
    if ar is not None and ar["r"] <= sp.max_r and not flat:
        sc, q, cost = score(ar["rms"], sp.lam_arc)
        if seg.kind != "arc":
            sc *= other
        a = Action("arc", {k: _r4(ar[k]) for k in ("cx", "cy", "r", "a0", "a1")})
        out.append((a, sc, q, {"fit_rms": ar["rms"], "cost": cost}))
    return out


def _label(a: Action) -> str:
    p = a.params
    if a.op == "line":
        return f"line {math.hypot(p['x2'] - p['x1'], p['y2'] - p['y1']):.1f} mm"
    if a.op == "arc":
        return f"arc r={p['r']:.2f} sweep={geom.sweep_deg(p['a0'], p['a1']):.0f} deg"
    if a.op == "circle":
        return f"circle r={p['r']:.2f}"
    if a.op == "snap":
        return f"snap {p['kind']} x{len(p['ids'])}"
    return a.op


class FitAndChoosePolicy:
    name = "search"

    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        self._feats = None
        self._keys: dict = {}
        self._tried_snaps: set = set()

    def reset(self):
        self._feats = None
        self._tried_snaps = set()

    # ---------------------------------------------------------------- scan + detect
    def _scan(self, obs):
        t = obs.target
        s = obs.mm_per_px
        loops, segs, sp, loops_mm = scan(t, s)
        self.sp = sp
        self.regions = []
        for lp, P in zip(loops, loops_mm):
            stride = max(1, len(P) // REGION_POINTS)
            self.regions.append({
                "id": lp.id, "kind": "loop", "role": "outer" if lp.depth % 2 == 0 else "hole",
                "depth": lp.depth, "method": lp.method,
                "bbox": [_r4(P[:, 0].min()), _r4(P[:, 1].min()), _r4(P[:, 0].max()), _r4(P[:, 1].max())],
                "length_mm": _r4(lp.perimeter * s), "points": np.round(P[::stride], 3).tolist()})
        self._feats = []
        self._keys = {}
        self.features = []
        for g in segs:
            cands = _candidates_for(g, sp)
            keys = [action_key(c[0]) for c in cands]
            for c, k in zip(cands, keys):
                self._keys[id(c[0])] = (c[0], k)  # the action object stays referenced
            self._feats.append({"seg": g, "cands": cands, "keys": keys})
            best = max(c[1] for c in cands)
            params = {"length_mm": _r4(g.length), "dp_kind": g.kind}
            if g.line:
                params["line"] = {k: _r4(v) for k, v in g.line.items()}
            if g.arc:
                params["arc"] = {k: _r4(v) for k, v in g.arc.items()}
            if g.circle:
                params["circle"] = {k: _r4(v) for k, v in g.circle.items()}
            self.features.append({"id": g.id, "kind": g.kind, "region_id": g.loop_id, "params": params,
                                  "score": _r4(best / max(g.length, 1e-9))})

    def _key(self, a) -> str:
        hit = self._keys.get(id(a))
        if hit is not None and hit[0] is a:
            return hit[1]
        k = action_key(a)
        self._keys[id(a)] = (a, k)
        return k

    # ---------------------------------------------------------------- decide
    def decide(self, obs) -> Decision:
        t0 = time.perf_counter()
        first = self._feats is None
        if first:
            self._scan(obs)
        t1 = time.perf_counter()
        prog = {self._key(a) for a in obs.program}
        pool = []  # (score, conf, action, meta)
        for f in self._feats:
            keys = f["keys"]
            if any(k in prog for k in keys):
                continue
            viable = [(c, k) for c, k in zip(f["cands"], keys) if k not in obs.banned]
            if not viable:
                continue
            viable.sort(key=lambda ck: -ck[0][1])
            L = max(f["seg"].length, 1e-9)
            best_cost = viable[0][0][3]["cost"]
            for rank, ((a, sc, q, meta), _) in enumerate(viable):
                if len(viable) == 1:
                    conf = q
                elif rank == 0:  # margin to the runner-up, in units of the arc penalty
                    conf = q * float(np.clip((viable[1][0][3]["cost"] - meta["cost"]) / self.sp.lam_arc, 0.0, 1.0))
                else:
                    conf = q * float(np.clip(1.0 - (meta["cost"] - best_cost) / self.sp.lam_arc, 0.0, 1.0))
                m = dict(meta, feature_id=f["seg"].id, loop_id=f["seg"].loop_id, rank=rank,
                         length_mm=_r4(L), policy=self.name)
                pool.append((sc, conf, a, m))
        if pool:
            pool.sort(key=lambda x: -x[0])
            cands = [Candidate(a, _r4(sc), _r4(conf), m) for sc, conf, a, m in pool[: self.top_k]]
            chosen = cands[0]
        else:
            cands = []
            for kind in KINDS_ORDER:
                for g in obs.pending_snaps.get(kind, []):
                    a = snap_action(kind, g)
                    if action_key(a) in self._tried_snaps:
                        continue
                    cands.append(Candidate(a, 0.0, 0.9, {"snap": kind, "policy": self.name}))
            if cands:
                chosen = cands[0]
                self._tried_snaps.add(action_key(chosen.action))
                cands = cands[: self.top_k]
            else:
                chosen = Candidate(Action("stop", {}), 0.0, 1.0, {"policy": self.name})
                cands = [chosen]
        t2 = time.perf_counter()
        return Decision(chosen=chosen, candidates=cands,
                        regions=self.regions if first else [], features=self.features if first else [],
                        timings_ms={"observe": (t1 - t0) * 1000.0 if first else 0.0, "decide": (t2 - t1) * 1000.0},
                        label=_label(chosen.action))
