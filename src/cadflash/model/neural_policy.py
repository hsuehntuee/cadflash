"""NeuralPolicy: propose-and-verify wrapper around TinyRSP with a search fallback.

One forward pass proposes up to Q candidate actions; the top ``k`` (by confidence x predicted
gain) are verified with the exact voxel executor; the best verified gain is applied. A candidate counts
only if it improves IoU by more than ``eps`` and is clean (at least ``min_precision`` of the
voxels it changes move toward the target; without this an untrained network "wins" step 0 with
any random add). Otherwise the step is delegated to the fallback
policy and ``chosen.meta["fallback"]`` is True. With untrained weights nearly every step falls
back; that is expected in M0.
"""
from __future__ import annotations

import time

import numpy as np

from ..core.policy import Candidate, Decision
from .codec import ActionCodec

__all__ = ["NeuralPolicy"]


class NeuralPolicy:
    name = "neural-stub"

    def __init__(self, model=None, executor=None, fallback=None, k: int = 4, eps: float = 0.002,
                 device: str | None = None, fp16: bool = True, min_precision: float = 0.9, warmup: bool = True):
        import torch

        from ..track_a.search_policy import GreedyResidualPolicy
        from .tiny import build_tiny

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = (model if model is not None else build_tiny()).to(self.device).eval()
        self.executor = executor
        self.fallback = fallback if fallback is not None else GreedyResidualPolicy()
        self.k = k
        self.eps = eps
        self.fp16 = fp16 and self.device.type == "cuda"
        self.min_precision = min_precision
        self.stats = {"steps": 0, "fallbacks": 0, "forward_ms": []}
        if warmup:  # first CUDA call pays for context and kernel setup; keep it out of step timings
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
                self.model(torch.zeros(1, 4, 64, 64, 64, device=self.device))

    def _input(self, obs):
        torch = self.torch
        x = np.stack([obs.target, obs.current, obs.missing, obs.extra]).astype(np.float32)
        t = torch.from_numpy(x)[None].to(self.device)
        if t.shape[-3:] != (64, 64, 64):
            t = torch.nn.functional.interpolate(t, size=(64, 64, 64), mode="nearest")
        return t

    def propose(self, obs):
        """Forward pass + decoding. Returns (candidates sorted by prior, forward_ms)."""
        from ..track_a.ops import REGISTRY

        torch = self.torch
        codec = ActionCodec(obs.origin, obs.pitch, obs.target.shape)
        x = self._input(obs)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            out = self.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        fwd_ms = (time.perf_counter() - t) * 1000.0
        op = out["op"][0].float().argmax(-1).cpu().numpy()
        cats = np.stack([c[0].float().argmax(-1).cpu().numpy() for c in out["cat"]], axis=1)
        num = out["num"][0].float().argmax(-1).cpu().numpy()
        gain = out["gain"][0].float().cpu().numpy()
        conf = out["conf"][0].float().cpu().numpy()
        props = []
        for q in range(op.shape[0]):
            if op[q] >= 3:  # "stop" and "none" do not produce candidates here
                continue
            a = codec.decode(int(op[q]), cats[q], num[q])
            if a is None:
                continue
            try:
                REGISTRY.validate(a)
            except ValueError:
                continue
            props.append(Candidate(a, float(gain[q]), float(conf[q]), {"query": q, "pred_gain": float(gain[q])}))
        props.sort(key=lambda c: -(c.confidence * max(c.score, 1e-6)))
        return props, fwd_ms

    def decide(self, obs) -> Decision:
        from ..track_a.ops import action_label
        from ..track_a.search_policy import GainEvaluator

        t0 = time.perf_counter()
        props, fwd_ms = self.propose(obs)
        self.stats["steps"] += 1
        self.stats["forward_ms"].append(fwd_ms)
        ev = GainEvaluator(obs)
        verified = []
        for c in props[: self.k]:
            if c.action.key() in obs.banned:
                continue
            new_iou, prec = ev.detail(c.action)
            g = new_iou - ev.base
            verified.append(Candidate(c.action, g, c.confidence,
                                      dict(c.meta, verified_gain=g, precision=prec, policy=self.name)))
        verified.sort(key=lambda c: -c.score)
        own_ms = (time.perf_counter() - t0) * 1000.0
        good = [c for c in verified if c.score > self.eps and c.meta["precision"] >= self.min_precision]
        if good:
            best = good[0]
            return Decision(best, verified, [], [], {"observe": 0.0, "decide": own_ms, "forward": fwd_ms},
                            label=action_label(best.action))
        self.stats["fallbacks"] += 1
        d = self.fallback.decide(obs)
        d.chosen.meta.update({"fallback": True, "policy": "search-fallback", "neural_proposals": len(props),
                              "neural_verified": len(verified), "forward_ms": fwd_ms})
        d.timings_ms = {"observe": d.timings_ms.get("observe", 0.0),
                        "decide": d.timings_ms.get("decide", 0.0) + own_ms, "forward": fwd_ms}
        d.candidates = d.candidates + verified
        return d
