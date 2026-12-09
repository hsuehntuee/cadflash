"""Single import point for the shared-core names used by Track B.

Uses ``cadflash.core`` when it imports cleanly, otherwise (or when the environment
variable ``CADFLASH_TRACK_B_STANDALONE=1`` is set) the local fallback in
``_fallback_core``. ``CORE`` says which one is active.
"""
from __future__ import annotations

import os

__all__ = [
    "Action", "ParamSpec", "OpSpec", "OpRegistry", "TraceWriter", "read_trace", "validate_trace",
    "image_payload", "entities2d_payload", "Candidate", "Decision", "StepResult", "Metrics", "run_loop",
    "CORE", "action_key",
]

try:
    if os.environ.get("CADFLASH_TRACK_B_STANDALONE", "") == "1":
        raise ImportError("standalone mode requested")
    from cadflash.core.dsl import Action, OpRegistry, OpSpec, ParamSpec
    from cadflash.core.env import Metrics, StepResult
    from cadflash.core.events import (
        TraceWriter,
        entities2d_payload,
        image_payload,
        read_trace,
        validate_trace,
    )
    from cadflash.core.loop import run_loop
    from cadflash.core.policy import Candidate, Decision

    CORE = "cadflash.core"
except Exception:  # noqa: BLE001 - any failure means "use the fallback"
    from ._fallback_core import (  # noqa: F401
        Action,
        Candidate,
        Decision,
        Metrics,
        OpRegistry,
        OpSpec,
        ParamSpec,
        StepResult,
        TraceWriter,
        entities2d_payload,
        image_payload,
        read_trace,
        run_loop,
        validate_trace,
    )

    CORE = "fallback"


def action_key(a) -> str:
    """Canonical string for comparing / banning actions (works with either core)."""
    import json

    k = getattr(a, "key", None)
    if callable(k):
        return k()
    return json.dumps(a.to_dict(), sort_keys=True, separators=(",", ":"))
