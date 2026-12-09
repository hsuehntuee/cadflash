"""Small timing helpers."""
from __future__ import annotations

import time

__all__ = ["Stopwatch", "summarize"]


class Stopwatch:
    """``with Stopwatch() as sw: ...`` then ``sw.ms``."""

    def __init__(self):
        self.ms = 0.0
        self._t = 0.0

    def __enter__(self) -> "Stopwatch":
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.ms = (time.perf_counter() - self._t) * 1000.0


def summarize(values: list[float]) -> dict:
    s = float(sum(values))
    return {"sum": round(s, 3), "mean": round(s / len(values), 3) if values else 0.0}
