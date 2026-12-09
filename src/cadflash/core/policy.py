"""Decision-model interface shared by search and learned policies."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .dsl import Action

__all__ = ["Candidate", "Decision", "Policy"]


@dataclass
class Candidate:
    action: Action
    score: float
    confidence: float
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "action": self.action.to_dict(),
            "score": float(self.score),
            "confidence": float(self.confidence),
            "meta": dict(self.meta),
        }


@dataclass
class Decision:
    chosen: Candidate
    candidates: list[Candidate]  # top-k, includes chosen
    regions: list[dict]  # each {"id", "kind", "bbox", ...}
    features: list[dict]  # each {"id", "kind", "region_id", "params", "score"}
    timings_ms: dict  # {"observe": float, "decide": float}
    label: str = ""  # short human text for the UI


@runtime_checkable
class Policy(Protocol):
    name: str

    def decide(self, obs: Any) -> Decision: ...
