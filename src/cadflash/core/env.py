"""Environment interface shared by the tracks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .dsl import Action

__all__ = ["StepResult", "Metrics", "Env"]


@dataclass
class StepResult:
    ok: bool
    state_payload: dict
    info: dict = field(default_factory=dict)


@dataclass
class Metrics:
    values: dict
    delta: dict
    error_payload: dict
    primary: str  # values[primary] is higher-is-better


@runtime_checkable
class Env(Protocol):
    track: str

    def reset(self) -> Any: ...
    def observe(self) -> Any: ...  # exposes .target .current .program .step .banned
    def step(self, action: Action) -> StepResult: ...
    def undo(self) -> None: ...
    def ban(self, action: Action) -> None: ...
    def metrics(self) -> Metrics: ...
    def done(self, m: Metrics) -> bool: ...
    def start_payload(self) -> dict: ...  # {"input", "config", "target", "units"}
    def program(self) -> list[Action]: ...
    def finish(self, out_dir) -> dict: ...  # {name: path}
