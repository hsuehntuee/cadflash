"""GreedyResidualPolicy: the non-learned Track A baseline (SPEC section 3.2).

Per decision:
1. scan: for each axis and for the ``missing`` and ``extra`` residuals, group consecutive
   layers whose cross-sections match (2D IoU >= 0.95) into slabs. For ``missing`` the same is
   also done on hole-filled cross-sections, so a plate with holes is seen as one outline.
2. detect: label the components of each slab's majority cross-section and fit a circle
   (centroid + area radius), an axis-aligned rect, a PCA-rotated rect and a convex polygon
   (hull simplified to <= 8 vertices). Fit score = 2D IoU of the rasterised fit vs the component.
3. propose: missing -> extrude add; extra -> extrude cut, or a through hole when the fit is a
   circle and the current solid has nothing outside the slab inside the circle's footprint.
4. verify: rank by fit score x slab volume, measure the exact IoU gain of the top K (=12) with
   the voxel executor, keep the best; confidence = its share of the positive gains.
   Ordering rule: among candidates whose gain is at least 0.4 x the best gain, prefer adds before
   cuts, then clean ones (>= 90% of the voxels they change move toward the target). This
   gives "designed" programs (bodies first, then holes) at almost no IoU cost.
5. refine: coordinate descent on the chosen action's numbers with steps of 1, 1/2 and 1/4 pitch
   (the brief says +-1 pitch for 2 passes; the finer steps fix area-based radii).
6. fillet: when no add/cut gains more than ``eps``, try r in {1,2,3,4,6} x pitch on every
   rect/polygon extrude without a fillet.
7. otherwise stop.
Parameter snapping to a 1.0/0.5/0.1 mm grid happens in ``MeshToCadEnv.finish``.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from ..core.dsl import Action
from ..core.policy import Candidate, Decision
from .metrics import iou as iou_fn
from .ops import NORMAL_TO_PLANE, PLANE_AXES, REGISTRY, action_label
from .profiles import inside

__all__ = ["GreedyResidualPolicy", "GainEvaluator", "scan_slabs"]

_PLANE_STRUCT = {}


def _plane_struct(axis: int) -> np.ndarray:
    if axis not in _PLANE_STRUCT:
        s = np.zeros((3, 3, 3), bool)
        s2 = ndimage.generate_binary_structure(2, 1)
        sl = [slice(None)] * 3
        sl[axis] = 1
        s[tuple(sl)] = s2
        _PLANE_STRUCT[axis] = s
    return _PLANE_STRUCT[axis]


class GainEvaluator:
    """Exact IoU after one action, computed only inside the action's bounding box."""

    def __init__(self, obs):
        self.obs = obs
        self.ex = obs.executor
        self.target = obs.target
        self.current = obs.current
        self.missing = obs.missing
        self.extra = obs.extra
        self.both = obs.current & obs.target
        self.inter = int(np.count_nonzero(self.both))
        self.union = int(np.count_nonzero(obs.current | obs.target))
        self.base = self.inter / self.union if self.union else 1.0
        self.calls = 0

    def detail(self, action: Action) -> tuple[float, float]:
        """(IoU after the action, precision): precision is the fraction of the voxels the action
        changes that it changes in the right direction (1.0 = it creates no new error)."""
        self.calls += 1
        if action.op == "fillet":
            try:
                g = self.ex.execute(list(self.obs.program) + [action])
            except ValueError:  # refers to a step that is not a rect/polygon extrude
                return self.base, 0.0
            return iou_fn(g, self.target), 1.0
        reg = self.ex.region(action)
        if reg is None:
            return self.base, 0.0
        sl, sub = reg
        if action.op == "extrude" and action.params["mode"] == "add":
            d_i = np.count_nonzero(sub & self.missing[sl])
            d_u = np.count_nonzero(sub & ~(self.current[sl] | self.target[sl]))
            i, u = self.inter + d_i, self.union + d_u
            good, bad = d_i, d_u
        else:
            d_i = np.count_nonzero(sub & self.both[sl])
            d_u = np.count_nonzero(sub & self.extra[sl])
            i, u = self.inter - d_i, self.union - d_u
            good, bad = d_u, d_i
        prec = good / (good + bad) if good + bad else 0.0
        return (i / u if u else 1.0), prec

    def iou_after(self, action: Action) -> float:
        return self.detail(action)[0]

    def gain(self, action: Action) -> float:
        return self.iou_after(action) - self.base


# ---------------------------------------------------------------- scan

def _group_layers(G: np.ndarray, min_area: int, thr: float):
    """G: (n, a, b) bool. Returns [(k0, k1)] of slabs of consecutive similar layers."""
    area = G.sum(axis=(1, 2))
    inter = (G[:-1] & G[1:]).sum(axis=(1, 2))
    union = (G[:-1] | G[1:]).sum(axis=(1, 2))
    sim = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    slabs = []
    k, n = 0, G.shape[0]
    while k < n:
        if area[k] < min_area:
            k += 1
            continue
        k0 = k
        while k + 1 < n and area[k + 1] >= min_area and sim[k] >= thr:
            k += 1
        slabs.append((k0, k))
        k += 1
    return slabs


def scan_slabs(obs, min_area: int = 4, thr: float = 0.95, max_slabs: int = 24):
    """Return a list of slab dicts (region + representative cross-section)."""
    slabs = []
    sources = [("missing", obs.missing), ("extra", obs.extra)]
    for source, full in sources:
        if np.count_nonzero(full) < min_area:
            continue
        # work on the residual's bounding box only; results are mapped back to full-grid indices
        nzx = [np.flatnonzero(np.any(full, axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
        lo = [int(v[0]) for v in nzx]
        hi = [int(v[-1]) + 1 for v in nzx]
        grid = full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        for axis in (2, 1, 0):
            others = [a for a in range(3) if a != axis]
            variants = [("raw", grid)]
            if source == "missing":
                filled = ndimage.binary_fill_holes(grid, structure=_plane_struct(axis))
                if np.count_nonzero(filled) != np.count_nonzero(grid):
                    variants.append(("filled", filled))
            for variant, g in variants:
                G = np.moveaxis(g, axis, 0)
                for k0, k1 in _group_layers(G, min_area, thr):
                    rep_c = G[k0 : k1 + 1].mean(0) >= 0.5
                    if np.count_nonzero(rep_c) < min_area:
                        continue
                    rep = np.zeros((full.shape[others[0]], full.shape[others[1]]), bool)
                    rep[lo[others[0]]:hi[others[0]], lo[others[1]]:hi[others[1]]] = rep_c
                    nz = np.argwhere(rep)
                    (a0, b0), (a1, b1) = nz.min(0), nz.max(0)
                    slabs.append({
                        "axis": axis, "k0": int(k0) + lo[axis], "k1": int(k1) + lo[axis], "source": source,
                        "variant": variant, "rep": rep, "bbox2": (int(a0), int(b0), int(a1), int(b1)),
                        "volume": int(np.count_nonzero(G[k0 : k1 + 1])),
                    })
    slabs.sort(key=lambda s: -s["volume"])
    return slabs[:max_slabs]


# ---------------------------------------------------------------- fitting (index space: pixel i spans [i, i+1])

def _raster_iou(prof: dict, comp: np.ndarray, off: tuple[int, int]) -> float:
    """2D IoU between a profile (index coords) rasterised on the crop and the component."""
    a, b = comp.shape
    uu = np.arange(a)[:, None] + off[0] + 0.5
    vv = np.arange(b)[None, :] + off[1] + 0.5
    m = inside(uu, vv, prof)
    union = np.count_nonzero(m | comp)
    return np.count_nonzero(m & comp) / union if union else 0.0


def _simplify_hull(pts: np.ndarray, max_v: int = 8, min_area: float = 0.25) -> np.ndarray:
    pts = [tuple(p) for p in pts]

    def tri(i):
        a, b, c = np.array(pts[i - 1]), np.array(pts[i]), np.array(pts[(i + 1) % len(pts)])
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2

    while len(pts) > 3:
        areas = [tri(i) for i in range(len(pts))]
        i = int(np.argmin(areas))
        if len(pts) > max_v or areas[i] < min_area:
            pts.pop(i)
        else:
            break
    return np.array(pts, dtype=np.float64)


def _fits(comp: np.ndarray, off: tuple[int, int]):
    """Yield (kind, profile in index coords, score) for one component crop."""
    idx = np.argwhere(comp).astype(np.float64) + 0.5
    area = len(idx)
    cu, cv = idx.mean(0) + np.array(off)
    out = []
    r = math.sqrt(area / math.pi)
    prof = {"type": "circle", "cx": cu, "cy": cv, "r": r}
    out.append(("circle", prof, _raster_iou(prof, comp, off)))
    a, b = comp.shape
    prof = {"type": "rect", "cx": off[0] + a / 2, "cy": off[1] + b / 2, "w": float(a), "h": float(b)}
    rect_score = _raster_iou(prof, comp, off)
    out.append(("rect", prof, rect_score))
    circle_score = out[0][2]
    if area >= 6 and rect_score < 0.97 and circle_score < 0.97:
        c = idx - idx.mean(0)
        cov = c.T @ c / area
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, 1]
        ang = math.degrees(math.atan2(major[1], major[0]))
        ang = (ang + 90) % 180 - 90
        if 3 < abs(ang) < 87:
            ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            pu = c[:, 0] * ca + c[:, 1] * sa
            pv = -c[:, 0] * sa + c[:, 1] * ca
            w = pu.max() - pu.min() + 1.0
            h = pv.max() - pv.min() + 1.0
            mu, mv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
            ccu = cu + mu * ca - mv * sa
            ccv = cv + mu * sa + mv * ca
            prof = {"type": "rect", "cx": ccu, "cy": ccv, "w": w, "h": h, "rot": ang}
            out.append(("rect_rot", prof, _raster_iou(prof, comp, off)))
        if area >= 8:
            corners = np.concatenate([idx + d for d in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))])
            try:
                hull = ConvexHull(corners)
                hp = _simplify_hull(corners[hull.vertices]) + np.array(off)
                if len(hp) >= 3:
                    prof = {"type": "polygon", "points": hp.tolist()}
                    out.append(("polygon", prof, _raster_iou(prof, comp, off)))
            except (QhullError, ValueError):
                pass
    return out


def _to_mm(prof: dict, ou: float, ov: float, p: float) -> dict:
    t = prof["type"]
    if t == "circle":
        return {"type": "circle", "cx": ou + prof["cx"] * p, "cy": ov + prof["cy"] * p, "r": prof["r"] * p}
    if t == "rect":
        out = {"type": "rect", "cx": ou + prof["cx"] * p, "cy": ov + prof["cy"] * p, "w": prof["w"] * p,
               "h": prof["h"] * p}
        if prof.get("rot"):
            out["rot"] = float(prof["rot"])
        return out
    return {"type": "polygon", "points": [[ou + u * p, ov + v * p] for u, v in prof["points"]]}


def _round_action(a: Action) -> Action:
    return Action.from_dict(a.to_dict())  # 4 dp, plain Python types


# ---------------------------------------------------------------- refinement

def _numeric_paths(a: Action):
    p = a.params
    paths = []
    if a.op == "extrude":
        prof = p["profile"]
        if prof["type"] == "rect":
            paths += [("profile", k) for k in ("cx", "cy", "w", "h")]
        elif prof["type"] == "circle":
            paths += [("profile", k) for k in ("cx", "cy", "r")]
        else:
            for i in range(len(prof["points"])):
                paths += [("profile", "points", i, 0), ("profile", "points", i, 1)]
        paths += [("z0",), ("z1",)]
    elif a.op == "hole":
        paths += [("cx",), ("cy",), ("r",)]
        if p.get("z0") is not None:
            paths += [("z0",), ("z1",)]
    return paths


def _bump(a: Action, path, d: float) -> Action:
    params = copy.deepcopy(a.params)
    node = params
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = float(node[path[-1]]) + d
    return Action(a.op, params)


def _valid(a: Action) -> bool:
    try:
        REGISTRY.validate(a)
        return True
    except ValueError:
        return False


class GreedyResidualPolicy:
    name = "search"

    def __init__(self, k: int = 12, eps: float = 0.002, min_area: int = 4, slab_iou: float = 0.95,
                 refine_passes: int = 3, fillet_radii=(1, 2, 3, 4, 6), beam: int = 1, max_features: int = 160,
                 pool_frac: float = 0.4, clean_prec: float = 0.9):
        if beam > 1:
            raise NotImplementedError("beam search (beam > 1) is not implemented in M0")
        self.k = k
        self.eps = eps
        self.min_area = min_area
        self.slab_iou = slab_iou
        self.refine_passes = refine_passes
        self.fillet_radii = tuple(fillet_radii)
        self.max_features = max_features
        self.pool_frac = pool_frac
        self.clean_prec = clean_prec
        self.last_stats: dict = {}

    # -------------------------------------------------------- scan + detect
    def scan(self, obs):
        t0 = time.perf_counter()
        slabs = scan_slabs(obs, self.min_area, self.slab_iou)
        o, p = obs.origin, obs.pitch
        # a feature of volume V changes IoU by at most about V / union, so anything below
        # eps * union / 2 cannot pass the eps test: skip it before fitting
        union = int(np.count_nonzero(obs.current | obs.target))
        min_vol = 0.5 * self.eps * union
        regions, features, proposals = [], [], []
        cur = obs.current
        for si, s in enumerate(slabs):
            axis = s["axis"]
            plane = NORMAL_TO_PLANE[axis]
            ua, va, na = PLANE_AXES[plane]
            rid = f"r{si}"
            if s["volume"] < min_vol:
                continue
            a0, b0, a1, b1 = s["bbox2"]
            z0 = float(o[na] + s["k0"] * p)
            z1 = float(o[na] + (s["k1"] + 1) * p)
            regions.append({
                "id": rid, "kind": "slab", "axis": "xyz"[axis], "plane": plane, "source": s["source"],
                "variant": s["variant"], "z0": z0, "z1": z1, "volume": s["volume"],
                "bbox": [float(o[ua] + a0 * p), float(o[va] + b0 * p), z0,
                         float(o[ua] + (a1 + 1) * p), float(o[va] + (b1 + 1) * p), z1],
            })
            lab, n = ndimage.label(s["rep"])
            if n == 0:
                continue
            objs = ndimage.find_objects(lab)
            sizes = ndimage.sum_labels(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            curm = np.moveaxis(cur, axis, 0)
            for ci in np.argsort(-sizes)[:12]:
                if sizes[ci] < self.min_area or sizes[ci] * (s["k1"] - s["k0"] + 1) < min_vol:
                    continue
                sl = objs[ci]
                comp = lab[sl] == ci + 1
                if sizes[ci] < 0.25 * comp.size:  # thin sliver (e.g. a voxel ring left by a circle): no primitive fits
                    continue
                off = (sl[0].start, sl[1].start)
                nlay = s["k1"] - s["k0"] + 1
                for kind, prof_i, score in _fits(comp, off):
                    if score < 0.5:
                        continue
                    fid = f"f{len(features)}"
                    prof = _to_mm(prof_i, o[ua], o[va], p)
                    features.append({"id": fid, "kind": kind, "region_id": rid, "params": prof,
                                     "score": float(score)})
                    prior = score * sizes[ci] * nlay
                    mode = "add" if s["source"] == "missing" else "cut"
                    act = Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})
                    proposals.append((prior, act, fid, rid))
                    if mode == "cut" and kind == "circle":
                        fp = np.zeros(s["rep"].shape, bool)
                        fp[sl] = comp
                        outside = curm[: s["k0"]][:, fp].any() or curm[s["k1"] + 1:][:, fp].any()
                        if not outside:
                            hole = Action("hole", {"plane": plane, "cx": prof["cx"], "cy": prof["cy"],
                                                   "r": prof["r"]})
                            proposals.append((prior * 1.001, hole, fid, rid))
                if len(features) >= self.max_features:
                    break
        return regions, features, proposals, (time.perf_counter() - t0) * 1000.0

    # -------------------------------------------------------- refine
    def refine(self, ev: GainEvaluator, a: Action, g: float, pitch: float):
        steps = [pitch, pitch / 2, pitch / 4][: self.refine_passes]
        for step in steps:
            improved = True
            while improved:
                improved = False
                for path in _numeric_paths(a):
                    for d in (step, -step):
                        b = _bump(a, path, d)
                        if not _valid(b):
                            continue
                        gb = ev.gain(b)
                        if gb > g + 1e-9:
                            a, g, improved = b, gb, True
                            break
        return a, g

    # -------------------------------------------------------- decide
    def decide(self, obs) -> Decision:
        regions, features, proposals, obs_ms = self.scan(obs)
        t0 = time.perf_counter()
        ev = GainEvaluator(obs)
        banned = obs.banned
        seen = set()
        ranked = []
        for prior, act, fid, rid in sorted(proposals, key=lambda x: -x[0]):
            act = _round_action(act)
            key = act.key()
            if key in seen or key in banned or not _valid(act):
                continue
            seen.add(key)
            ranked.append((prior, act, fid, rid))
            if len(ranked) >= self.k:
                break
        verified = []
        for prior, act, fid, rid in ranked:
            new_iou, prec = ev.detail(act)
            g = new_iou - ev.base
            verified.append(Candidate(act, g, 0.0, {"feature_id": fid, "region_id": rid, "prior": float(prior),
                                                     "verified_gain": float(g), "precision": float(prec)}))
        verified.sort(key=lambda c: -c.score)
        if verified and verified[0].score > self.eps:
            # "designed" order: among candidates within a factor of the best gain, prefer adds
            # before cuts, then clean ones (precision >= clean_prec, little new error)
            top = verified[0].score
            pool = [c for c in verified if c.score >= self.pool_frac * top and c.score > self.eps]
            pool.sort(key=lambda c: (c.action.params.get("mode") == "add", c.meta["precision"] >= self.clean_prec, c.score),
                      reverse=True)
            verified.remove(pool[0])
            verified.insert(0, pool[0])
        best = verified[0] if verified else None
        stage = "add/cut"
        if best is not None and best.score > self.eps:
            a, g = self.refine(ev, best.action, best.score, obs.pitch)
            a = _round_action(a)
            if a.key() not in banned and a.key() != best.action.key():
                best = Candidate(a, g, 0.0, dict(best.meta, refined=True, verified_gain=float(g),
                                                 gain_before_refine=float(best.score)))
                verified[0] = best
        else:
            stage = "fillet"
            fil = sorted(self._fillet_candidates(obs, ev, banned), key=lambda c: -c.score)
            verified = fil + verified
            best = fil[0] if fil and fil[0].score > self.eps else None
        if best is None:
            stage = "stop"
            best = Candidate(Action("stop", {}), 0.0, 1.0, {"reason": "no candidate gains more than eps",
                                                             "eps": self.eps})
            verified.insert(0, best)
        else:
            tot = sum(max(c.score, 0.0) for c in verified)
            for c in verified:
                c.confidence = float(min(1.0, max(0.0, c.score / tot))) if tot > 0 else 0.0
        best.meta["stage"] = stage
        cands = [best] + [c for c in verified if c is not best][: self.k - 1]
        dec_ms = (time.perf_counter() - t0) * 1000.0
        self.last_stats = {"executor_calls": ev.calls, "proposals": len(proposals)}
        best.meta["executor_calls"] = ev.calls
        return Decision(best, cands, regions, features, {"observe": obs_ms, "decide": dec_ms},
                        label=action_label(best.action))

    def _fillet_candidates(self, obs, ev: GainEvaluator, banned):
        out = []
        filleted = {int(a.params["step"]) for a in obs.program if a.op == "fillet"}
        for i, a in enumerate(obs.program):
            if a.op != "extrude" or a.params["profile"]["type"] not in ("rect", "polygon") or i in filleted:
                continue
            for m in self.fillet_radii:
                act = _round_action(Action("fillet", {"step": i, "r": m * obs.pitch}))
                if act.key() in banned:
                    continue
                g = ev.gain(act)
                out.append(Candidate(act, g, 0.0, {"verified_gain": float(g), "target_step": i}))
        return out
