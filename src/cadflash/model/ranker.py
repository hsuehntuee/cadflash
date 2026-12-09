"""Candidate ranker (decision 0028, layer 2): features, numpy inference, ``.npz`` weights.

``load_ranker(path)`` returns a callable ``ranker(obs, candidates) -> list[float]`` usable as the
``ranker`` of the search policy (contract K7): one score per candidate, higher = verify first.
Inference is numpy only; this module never imports torch (training lives in ``train.py``).

Features (``FEATURE_NAMES``, one fixed-length float vector per candidate). Only what is known
*before* a candidate is verified is used: never its verified gain, precision or cleanliness.

====  ===================  ======================================================================
 0-3  op_*                 extrude add / extrude cut / hole / other (one-hot)
 4-7  prof_*               rect / circle / polygon / rotated rect (one-hot-ish)
 8-10 plane_*              XY / XZ / YZ (one-hot)
 11   prior_frac           ``meta["prior"]`` / target voxels (capped at 4)
 12   prior_rel            prior / largest prior of the decision
 13   prior_rank           rank in the prior order / (n - 1), 0 = first
 14   prior_top1           1 if first in the prior order
 15   prior_top4           1 if among the first 4
 16   log_n                log(n candidates) / log(64)
 17   size_u               profile extent along u / part diagonal
 18   size_v               profile extent along v / part diagonal
 19   length_n             extent along the normal / part diagonal (through hole: the part's extent)
 20   vol_frac             estimated volume / target volume (capped at 4)
 21   vol_resid            estimated volume / residual of its kind (missing for an add, extra for a
                           cut) (capped at 4)
 22   n_points             polygon points / 16
 23   corner_r             1 if the profile has a corner radius
 24   variant_ext          1 if the slab was extended to neighbouring layers
 25   variant_hole         1 if a through hole proposed from a fitted circle
 26   hint                 1 if proposed from a mesh-hint cylinder
 27   snapped              1 if a snapped twin (values moved onto mesh-hint planes)
 28   full_length          1 if the extent along the normal covers >= 95% of the part
 29   fit                  fit score in meta (``fit``/``fit_score``) when present, else 0
 30   has_fit              1 if a fit score was present
 31   step                 decision step / 32
 32   iou                  current voxel IoU
 33   missing_frac         missing voxels / target voxels
 34   extra_frac           extra voxels / target voxels
 35   n_ops                program length / 32
 36   pitch_rel            voxel pitch / part diagonal
====  ===================  ======================================================================

Weights file (``.npz``): ``W0, b0, W1, b1, ...`` (dense layers, ReLU between them), ``mu`` and
``sd`` (feature normalisation), ``feature_names`` and ``version``. The first output column is the
ranking score; a second column (if present) is the predicted gain and is not used at run time.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

__all__ = ["FEATURE_NAMES", "N_FEATURES", "RANKER_VERSION", "candidate_features", "obs_context",
           "NumpyRanker", "load_ranker", "save_ranker_npz", "prior_ranker"]

RANKER_VERSION = 1
FEATURE_NAMES = (
    "op_add", "op_cut", "op_hole", "op_other",
    "prof_rect", "prof_circle", "prof_polygon", "prof_rect_rot",
    "plane_XY", "plane_XZ", "plane_YZ",
    "prior_frac", "prior_rel", "prior_rank", "prior_top1", "prior_top4", "log_n",
    "size_u", "size_v", "length_n", "vol_frac", "vol_resid", "n_points", "corner_r",
    "variant_ext", "variant_hole", "hint", "snapped", "full_length", "fit", "has_fit",
    "step", "iou", "missing_frac", "extra_frac", "n_ops", "pitch_rel",
)
N_FEATURES = len(FEATURE_NAMES)
_PLANES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}
_PLANE_IDX = {"XY": 0, "XZ": 1, "YZ": 2}


def _get_action(c):
    if hasattr(c, "action"):
        return c.action
    if isinstance(c, dict):
        return c.get("action")
    if isinstance(c, (tuple, list)) and len(c) >= 2:
        return c[1]
    return None


def _get_meta(c) -> dict:
    if hasattr(c, "meta"):
        return c.meta or {}
    if isinstance(c, dict):
        return c.get("meta") or {}
    if isinstance(c, (tuple, list)) and len(c) >= 5:
        m = dict(c[4] or {})
        m.setdefault("prior", float(c[0]))
        return m
    return {}


def _op_params(a):
    if a is None:
        return "", {}
    if isinstance(a, dict):
        return str(a.get("op", "")), a.get("params") or {}
    return str(a.op), a.params or {}


def obs_context(obs) -> dict:
    """The observation numbers the features need. ``obs`` may be an Observation or a dict made
    by :func:`cadflash.model.record.obs_summary`."""
    if isinstance(obs, dict):
        return obs
    tgt = obs.target
    n_t = int(np.count_nonzero(tgt))
    o = np.asarray(obs.origin, float)
    p = float(obs.pitch)
    lo = np.zeros(3)
    hi = np.zeros(3)
    for ax in range(3):
        idx = np.flatnonzero(np.any(tgt, axis=tuple(i for i in range(3) if i != ax)))
        if len(idx):
            lo[ax] = o[ax] + idx[0] * p
            hi[ax] = o[ax] + (idx[-1] + 1) * p
    return {"n_target": n_t, "n_missing": int(np.count_nonzero(obs.missing)),
            "n_extra": int(np.count_nonzero(obs.extra)), "iou": float(getattr(obs, "iou", 0.0)),
            "step": int(getattr(obs, "step", 0)), "n_ops": len(getattr(obs, "program", []) or []),
            "pitch": p, "lo": lo.tolist(), "hi": hi.tolist()}


def _profile_geom(prof: dict):
    """(extent u, extent v, area) of a profile in mm."""
    t = prof.get("type")
    if t == "circle":
        r = float(prof.get("r", 0.0))
        return 2 * r, 2 * r, math.pi * r * r
    if t == "rect":
        w, h = float(prof.get("w", 0.0)), float(prof.get("h", 0.0))
        rot = math.radians(float(prof.get("rot", 0.0) or 0.0))
        c, s = abs(math.cos(rot)), abs(math.sin(rot))
        return w * c + h * s, w * s + h * c, w * h
    if t == "polygon":
        pts = np.asarray(prof.get("points") or [[0, 0]], float).reshape(-1, 2)
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        return float(x.max() - x.min()), float(y.max() - y.min()), area
    return 0.0, 0.0, 0.0


def candidate_features(obs, candidates) -> np.ndarray:
    """``(n, N_FEATURES)`` float32 matrix (see the module docstring)."""
    ctx = obs_context(obs)
    n = len(candidates)
    X = np.zeros((n, N_FEATURES), np.float32)
    if n == 0:
        return X
    lo = np.asarray(ctx["lo"], float)
    hi = np.asarray(ctx["hi"], float)
    ext = np.maximum(hi - lo, 0.0)
    diag = float(np.linalg.norm(ext)) or 1.0
    pitch = float(ctx["pitch"])
    vox = pitch ** 3
    n_t = max(int(ctx["n_target"]), 1)
    v_t = n_t * vox
    v_m = max(int(ctx["n_missing"]), 1) * vox
    v_e = max(int(ctx["n_extra"]), 1) * vox
    metas = [_get_meta(c) for c in candidates]
    priors = np.array([float(m.get("prior", 0.0) or 0.0) for m in metas])
    order = sorted(range(n), key=lambda i: (-priors[i], i))
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    pmax = float(priors.max()) if n and priors.max() > 0 else 1.0
    common = [min(ctx["step"], 64) / 32.0, float(ctx["iou"]), ctx["n_missing"] / n_t, ctx["n_extra"] / n_t,
              min(ctx["n_ops"], 64) / 32.0, pitch / diag]
    log_n = math.log(max(n, 1)) / math.log(64)
    for i, c in enumerate(candidates):
        op, p = _op_params(_get_action(c))
        m = metas[i]
        f = X[i]
        mode = p.get("mode")
        if op == "extrude" and mode == "add":
            f[0] = 1
        elif op == "extrude":
            f[1] = 1
        elif op == "hole":
            f[2] = 1
        else:
            f[3] = 1
        plane = p.get("plane", "XY")
        ua, va, na = _PLANES.get(plane, (0, 1, 2))
        f[8 + _PLANE_IDX.get(plane, 0)] = 1
        prof = p.get("profile") or {}
        if op == "hole":
            r = float(p.get("r", 0.0))
            su = sv = 2 * r
            area = math.pi * r * r
            if "z0" in p and "z1" in p:
                ln = abs(float(p["z1"]) - float(p["z0"]))
            else:
                ln = float(ext[na])
            f[5] = 1
        else:
            t = prof.get("type")
            if t == "rect":
                f[4] = 1
                if prof.get("rot"):
                    f[7] = 1
            elif t == "circle":
                f[5] = 1
            elif t == "polygon":
                f[6] = 1
                f[22] = len(prof.get("points") or []) / 16.0
            su, sv, area = _profile_geom(prof)
            ln = abs(float(p.get("z1", 0.0)) - float(p.get("z0", 0.0)))
            # the part of the slab inside the part's extent is what can change voxels
            z0, z1 = sorted((float(p.get("z0", 0.0)), float(p.get("z1", 0.0))))
            ln = max(0.0, min(z1, hi[na]) - max(z0, lo[na])) if ext[na] > 0 else ln
        if prof.get("corner_r"):
            f[23] = 1
        vol = area * ln
        prior = priors[i]
        f[11] = min(prior / n_t, 4.0)
        f[12] = prior / pmax
        f[13] = rank[i] / max(n - 1, 1)
        f[14] = float(rank[i] == 0)
        f[15] = float(rank[i] < 4)
        f[16] = log_n
        f[17] = su / diag
        f[18] = sv / diag
        f[19] = ln / diag
        f[20] = min(vol / v_t, 4.0)
        f[21] = min(vol / (v_m if f[0] else v_e), 4.0)
        variant = str(m.get("variant", ""))
        f[24] = float("ext" in variant)
        f[25] = float(variant == "hole")
        f[26] = float(bool(m.get("hint")) or variant.startswith("hint"))
        f[27] = float(bool(m.get("snapped")) or bool(m.get("twin")))
        f[28] = float(ext[na] > 0 and ln >= 0.95 * ext[na])
        fit = m.get("fit", m.get("fit_score"))
        if isinstance(fit, (int, float)) and not isinstance(fit, bool) and math.isfinite(fit):
            f[29] = float(fit)
            f[30] = 1
        f[31:37] = common
    return X


class NumpyRanker:
    """A dense ReLU network evaluated with numpy. Calling it scores candidates (K7)."""

    def __init__(self, layers, mu, sd, feature_names=FEATURE_NAMES):
        self.layers = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in layers]
        self.mu = np.asarray(mu, np.float32)
        self.sd = np.asarray(sd, np.float32)
        self.feature_names = tuple(feature_names)
        if self.feature_names != FEATURE_NAMES:
            raise ValueError("ranker weights were trained on a different feature list; retrain them")

    @property
    def n_params(self) -> int:
        return int(sum(W.size + b.size for W, b in self.layers))

    def forward(self, X: np.ndarray) -> np.ndarray:
        h = (np.asarray(X, np.float32) - self.mu) / self.sd
        last = len(self.layers) - 1
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < last:
                np.maximum(h, 0.0, out=h)
        return h

    def score_features(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, np.float32)
        return self.forward(X)[:, 0]

    def __call__(self, obs, candidates) -> list[float]:
        X = candidate_features(obs, list(candidates))
        s = self.score_features(X)
        s = np.where(np.isfinite(s), s, -1e9)
        return [float(v) for v in s]


def save_ranker_npz(path, layers, mu, sd, extra: dict | None = None) -> Path:
    """Write weights (a list of ``(W, b)`` with ``W`` of shape ``(in, out)``) as ``.npz``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrs = {}
    for i, (W, b) in enumerate(layers):
        arrs[f"W{i}"] = np.asarray(W, np.float32)
        arrs[f"b{i}"] = np.asarray(b, np.float32)
    arrs["mu"] = np.asarray(mu, np.float32)
    arrs["sd"] = np.asarray(sd, np.float32)
    arrs["feature_names"] = np.array(FEATURE_NAMES)
    arrs["version"] = np.array(RANKER_VERSION)
    for k, v in (extra or {}).items():
        arrs["meta_" + k] = np.asarray(v)
    with open(p, "wb") as fh:
        np.savez(fh, **arrs)
    return p


def load_ranker(path) -> NumpyRanker:
    """Weights file -> ``ranker(obs, candidates) -> list[float]`` (numpy only)."""
    with np.load(Path(path), allow_pickle=False) as z:
        if int(z["version"]) != RANKER_VERSION:
            raise ValueError(f"unsupported ranker version {int(z['version'])}")
        layers = []
        i = 0
        while f"W{i}" in z.files:
            layers.append((z[f"W{i}"], z[f"b{i}"]))
            i += 1
        if not layers:
            raise ValueError("no layers in the ranker file")
        names = tuple(str(s) for s in z["feature_names"])
        return NumpyRanker(layers, z["mu"], z["sd"], names)


def prior_ranker(obs, candidates) -> list[float]:
    """The M1 order as a ranker: the prior itself."""
    return [float(_get_meta(c).get("prior", 0.0) or 0.0) for c in candidates]
