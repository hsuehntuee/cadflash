"""Event trace (schema version 1): writer, reader, validation and payload codecs.

A trace is JSON Lines, one event per line, with the envelope
``{"v", "run_id", "seq", "t_ms", "track", "step", "type", "data"}``.
Depends on the standard library and numpy only.
"""
from __future__ import annotations

import base64
import json
import os
import random
import struct
import time
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .dsl import jsonable

__all__ = [
    "SCHEMA_VERSION",
    "EVENT_TYPES",
    "REQUIRED_DATA_KEYS",
    "TraceWriter",
    "read_trace",
    "validate_event",
    "validate_trace",
    "voxels_payload",
    "voxels_pair_payload",
    "decode_voxels",
    "image_payload",
    "decode_image",
    "entities2d_payload",
    "new_run_id",
]

SCHEMA_VERSION = 1
EVENT_TYPES = (
    "run.start",
    "observe.scan",
    "feature.detected",
    "decision.candidates",
    "decision.chosen",
    "exec.applied",
    "exec.reverted",
    "verify.metrics",
    "run.end",
    "log",
)
REQUIRED_DATA_KEYS = {
    "run.start": ("input", "config", "policy", "target", "units"),
    "observe.scan": ("regions", "ms"),
    "feature.detected": ("features",),
    "decision.candidates": ("candidates", "ms"),
    "decision.chosen": ("action", "confidence", "score", "policy", "ms", "label"),
    "exec.applied": ("action", "ok", "ms", "state"),
    "exec.reverted": ("action", "reason"),
    "verify.metrics": ("metrics", "delta", "error", "ms"),
    "run.end": ("status", "steps", "metrics", "timing", "program", "outputs"),
    "log": ("level", "msg"),
}
RUN_END_STATUS = ("converged", "stopped", "max_steps", "failed")
ENVELOPE_KEYS = ("v", "run_id", "seq", "t_ms", "track", "step", "type", "data")


def new_run_id(track: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{track}-{stamp}-{random.getrandbits(16):04x}"


class TraceWriter:
    """Collects events in memory, optionally appends them to a JSONL file and
    forwards them to subscribers (callables taking the event dict)."""

    def __init__(
        self,
        path: str | os.PathLike | None = None,
        track: str = "a",
        run_id: str | None = None,
        subscribers: Iterable[Callable[[dict], Any]] | None = None,
    ):
        self.track = track
        self.run_id = run_id or new_run_id(track)
        self.path = Path(path) if path is not None else None
        self.subscribers = list(subscribers or [])
        self.events: list[dict] = []
        self._t0 = time.perf_counter()
        self._seq = 0
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "w", encoding="utf-8", newline="\n")

    def emit(self, type: str, data: dict, step: int = -1) -> dict:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {type!r}")
        ev = {
            "v": SCHEMA_VERSION,
            "run_id": self.run_id,
            "seq": self._seq,
            "t_ms": round((time.perf_counter() - self._t0) * 1000.0, 3),
            "track": self.track,
            "step": int(step),
            "type": type,
            "data": jsonable(data if data is not None else {}),
        }
        self._seq += 1
        self.events.append(ev)
        if self._fh is not None:
            self._fh.write(json.dumps(ev, separators=(",", ":"), allow_nan=False) + "\n")
            self._fh.flush()
        for sub in self.subscribers:
            sub(ev)
        return ev

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_trace(path: str | os.PathLike) -> list[dict]:
    events = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"line {i + 1}: invalid JSON ({e})") from None
    return events


def validate_event(ev: dict) -> None:
    if not isinstance(ev, dict):
        raise ValueError("event must be a dict")
    for k in ENVELOPE_KEYS:
        if k not in ev:
            raise ValueError(f"event missing envelope key {k!r}")
    if ev["v"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version {ev['v']!r}")
    if not isinstance(ev["run_id"], str) or not ev["run_id"]:
        raise ValueError("run_id must be a non-empty string")
    if not isinstance(ev["seq"], int) or isinstance(ev["seq"], bool) or ev["seq"] < 0:
        raise ValueError("seq must be a non-negative int")
    if not isinstance(ev["t_ms"], (int, float)) or ev["t_ms"] < 0:
        raise ValueError("t_ms must be a non-negative number")
    if ev["track"] not in ("a", "b"):
        raise ValueError(f"track must be 'a' or 'b', got {ev['track']!r}")
    if not isinstance(ev["step"], int) or ev["step"] < -1:
        raise ValueError("step must be an int >= -1")
    if ev["type"] not in EVENT_TYPES:
        raise ValueError(f"unknown event type {ev['type']!r}")
    data = ev["data"]
    if not isinstance(data, dict):
        raise ValueError("data must be a dict")
    for k in REQUIRED_DATA_KEYS[ev["type"]]:
        if k not in data:
            raise ValueError(f"{ev['type']}: data missing key {k!r}")
    if ev["type"] == "run.end" and data["status"] not in RUN_END_STATUS:
        raise ValueError(f"run.end: bad status {data['status']!r}")
    if ev["type"] == "log" and data["level"] not in ("debug", "info", "warning", "error"):
        raise ValueError(f"log: bad level {data['level']!r}")


def validate_trace(events: list[dict]) -> None:
    if not events:
        raise ValueError("empty trace")
    for i, ev in enumerate(events):
        validate_event(ev)
        if ev["seq"] != i:
            raise ValueError(f"seq gap: event {i} has seq {ev['seq']}")
        if ev["run_id"] != events[0]["run_id"]:
            raise ValueError(f"event {i} has a different run_id")
        if i and ev["t_ms"] < events[i - 1]["t_ms"]:
            raise ValueError(f"event {i}: t_ms goes backwards")
    if events[0]["type"] != "run.start":
        raise ValueError("first event must be run.start")
    if events[-1]["type"] != "run.end":
        raise ValueError("last event must be run.end")
    if sum(ev["type"] == "run.start" for ev in events) != 1:
        raise ValueError("exactly one run.start expected")
    if sum(ev["type"] == "run.end" for ev in events) != 1:
        raise ValueError("exactly one run.end expected")


# ---------------------------------------------------------------- payloads

def _pack(grid: np.ndarray) -> str:
    return base64.b64encode(np.packbits(np.asarray(grid).astype(bool).ravel(order="C")).tobytes()).decode("ascii")


def _header(kind: str, shape, origin, pitch) -> dict:
    return {
        "kind": kind,
        "shape": [int(s) for s in shape],
        "origin": [float(o) for o in origin],
        "pitch": float(pitch),
        "encoding": "bitpack-b64",
    }


def voxels_payload(grid, origin, pitch) -> dict:
    grid = np.asarray(grid)
    if grid.ndim != 3:
        raise ValueError("voxel grid must be 3D")
    p = _header("voxels", grid.shape, origin, pitch)
    p["data"] = _pack(grid)
    return p


def voxels_pair_payload(missing, extra, origin, pitch) -> dict:
    missing = np.asarray(missing)
    extra = np.asarray(extra)
    if missing.shape != extra.shape or missing.ndim != 3:
        raise ValueError("missing and extra must be 3D grids of the same shape")
    p = _header("voxels_pair", missing.shape, origin, pitch)
    p["missing"] = _pack(missing)
    p["extra"] = _pack(extra)
    return p


def _unpack(b64: str, shape) -> np.ndarray:
    n = int(np.prod(shape))
    bits = np.unpackbits(np.frombuffer(base64.b64decode(b64), dtype=np.uint8), count=n)
    return bits.astype(bool).reshape(tuple(shape), order="C")


def decode_voxels(payload: dict) -> np.ndarray:
    """Decode a ``voxels`` payload to a bool grid. For ``voxels_pair`` returns
    an array of shape (2, nx, ny, nz): [missing, extra]."""
    if payload.get("encoding") != "bitpack-b64":
        raise ValueError(f"unsupported encoding {payload.get('encoding')!r}")
    shape = payload["shape"]
    if payload.get("kind") == "voxels":
        return _unpack(payload["data"], shape)
    if payload.get("kind") == "voxels_pair":
        return np.stack([_unpack(payload["missing"], shape), _unpack(payload["extra"], shape)])
    raise ValueError(f"not a voxel payload: {payload.get('kind')!r}")


def _png_chunk(tag: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)


def encode_png(arr) -> bytes:
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        raise ValueError("image must be uint8")
    if a.ndim == 2:
        color_type, h, w = 0, a.shape[0], a.shape[1]
        rows = a.reshape(h, w)
    elif a.ndim == 3 and a.shape[2] == 3:
        color_type, h, w = 2, a.shape[0], a.shape[1]
        rows = a.reshape(h, w * 3)
    else:
        raise ValueError("image must be HxW or HxWx3")
    raw = np.concatenate([np.zeros((h, 1), np.uint8), np.ascontiguousarray(rows)], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, 6))
        + _png_chunk(b"IEND", b"")
    )


def image_payload(arr_uint8) -> dict:
    a = np.asarray(arr_uint8)
    png = encode_png(a)
    return {
        "kind": "image",
        "w": int(a.shape[1]),
        "h": int(a.shape[0]),
        "encoding": "png-b64",
        "data": base64.b64encode(png).decode("ascii"),
    }


def decode_image(payload: dict) -> np.ndarray:
    """Decode an ``image`` payload written by :func:`image_payload` (filter type 0 only)."""
    png = base64.b64decode(payload["data"])
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, w, h, color_type = 8, b"", 0, 0, 0
    while pos < len(png):
        (n,) = struct.unpack(">I", png[pos : pos + 4])
        tag = png[pos + 4 : pos + 8]
        body = png[pos + 8 : pos + 8 + n]
        pos += 12 + n
        if tag == b"IHDR":
            w, h, _, color_type = struct.unpack(">IIBB", body[:10])
        elif tag == b"IDAT":
            idat += body
    ch = 3 if color_type == 2 else 1
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * ch)
    if np.any(raw[:, 0] != 0):
        raise ValueError("only PNG filter type 0 is supported")
    img = raw[:, 1:]
    return img.reshape(h, w, 3) if ch == 3 else img.reshape(h, w)


def entities2d_payload(entities: list[dict], bounds, units: str = "mm") -> dict:
    ents = [e.to_dict() if hasattr(e, "to_dict") else dict(e) for e in entities]
    return {
        "kind": "entities2d",
        "entities": jsonable(ents),
        "bounds": [float(b) for b in bounds],
        "units": units,
    }
