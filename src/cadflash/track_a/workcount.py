"""Counted voxel work of the search (M4 phase 0, decision 0055; the speed baseline in counts).

Off by default: ``add`` returns at once when no count is running, and nothing here reads the
clock or changes a result. ``start()`` begins a count, ``stop()`` returns it.

Unit: one *cell* is one element of a voxel array (or of a 2D profile mask) read by one numpy pass
(a reduction, a comparison, a copy, a labelling, an inside test). A pass over an array of ``n``
elements adds ``n``. The count is a model of the work, not a trace of numpy: each instrumented
site states the passes it stands for. It depends only on the path the search took, so two runs
that make the same decisions give the same count.

Phases (``python tools/count_voxel_work.py`` reports them per part):

``scan``       slab scan of the residuals, hole filling, component labelling, the fit of a
               component (one pass over the component per proposal call), grid hashing for the
               scan caches
``refine``     gain evaluations and prefix sums made inside ``GreedyResidualPolicy.refine``
``lookahead``  everything done inside a rollout (``_rollout``): its scans, evaluations,
               refinements, grid copies and hypothetical observations
``verify``     every other voxel pass of a decision: measuring proposals, the landing filters,
               fillet candidates, the evaluator's and the context's whole-grid counts

Not counted: the environment's own passes per accepted step (``observe``, ``step``), the
voxelisation of the mesh, the clean-up, and the triangles the exact judge handles (its
judgements are counted as events).

Keys of the returned dict: ``<phase>`` (cells), ``<phase>_calls`` (instrumented passes),
``decisions`` (calls of ``decide``), ``gain_evaluations`` (voxel evaluations of one action) and
``exact_judgements`` (booleans of the exact judge, the ``exact_calls`` of the trace)."""
from __future__ import annotations

import functools

__all__ = ["start", "stop", "running", "add", "tick", "in_phase", "PHASES"]

PHASES = ("scan", "verify", "refine", "lookahead")

_counts: dict | None = None
_stack: list = []


def start() -> None:
    """Begin a new count (drops a running one)."""
    global _counts
    _counts = {}
    del _stack[:]


def stop() -> dict:
    """End the count and return it (empty when none was running)."""
    global _counts
    out = dict(_counts or {})
    _counts = None
    del _stack[:]
    for ph in PHASES:
        out.setdefault(ph, 0)
        out.setdefault(ph + "_calls", 0)
    for k in ("decisions", "gain_evaluations", "exact_judgements"):
        out.setdefault(k, 0)
    return out


def running() -> bool:
    return _counts is not None


def add(cells, phase: str | None = None) -> None:
    """Add ``cells`` to ``phase`` (default: the innermost ``in_phase`` function on the stack,
    else ``verify``). Inside a rollout everything counts as ``lookahead``."""
    c = _counts
    if c is None:
        return
    if "lookahead" in _stack:
        ph = "lookahead"
    else:
        ph = phase or (_stack[-1] if _stack else "verify")
    c[ph] = c.get(ph, 0) + int(cells)
    k = ph + "_calls"
    c[k] = c.get(k, 0) + 1


def tick(key: str) -> None:
    """Count one event (``decisions``)."""
    c = _counts
    if c is not None:
        c[key] = c.get(key, 0) + 1


def in_phase(name: str):
    """Decorator: voxel work done while the function runs belongs to phase ``name``."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kw):
            if _counts is None:
                return fn(*args, **kw)
            _stack.append(name)
            try:
                return fn(*args, **kw)
            finally:
                if _stack:
                    _stack.pop()

        return wrapper

    return deco
