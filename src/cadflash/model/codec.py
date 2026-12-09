"""ActionCodec: Track A actions <-> fixed-size slots for the decision model (no torch needed).

Layout of one encoded action:
- ``op``: index into ``OPS`` (``NONE`` = len(OPS) means "no action" for an unused query)
- ``cat``: 3 categorical slots [plane, profile type, mode], -1 when unused
- ``num``: 12 numeric slots, each an int bin in [0, 255]; ``mask`` marks the used slots

Numeric slot meaning per op (u, v, n are the plane axes; coordinates are normalised to the
grid's extent along that axis, lengths to the grid's longest side, angles to [-90, 90]):

    extrude rect     0 cx  1 cy  2 w  3 h  4 rot  5 corner_r          10 z0  11 z1
    extrude circle   0 cx  1 cy  2 r                                  10 z0  11 z1
    extrude polygon  0..9 = up to 5 points (u0, v0, u1, v1, ...)      10 z0  11 z1
    hole             0 cx  1 cy  2 r                                  10 z0  11 z1 (optional)
    fillet           0 step (bin = step index)  1 r
    stop             -

Limits: polygons with more than 5 points, or with corner_r > 0, cannot be encoded
(``encode`` raises ValueError); the search policy is unaffected.
"""
from __future__ import annotations

import numpy as np

from ..core.dsl import Action

__all__ = ["ActionCodec", "OPS", "PLANES", "PROFILES", "MODES", "N_NUM", "N_BINS"]

OPS = ("extrude", "hole", "fillet", "stop")
PLANES = ("XY", "XZ", "YZ")
PROFILES = ("rect", "circle", "polygon")
MODES = ("add", "cut")
N_CAT = 3
N_NUM = 12
N_BINS = 256
MAX_POLY = 5
_PLANE_AXES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}


class ActionCodec:
    def __init__(self, origin, pitch, shape=(64, 64, 64), n_bins: int = N_BINS):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.pitch = float(pitch)
        self.shape = tuple(int(s) for s in shape)
        self.n_bins = n_bins
        self.lo = self.origin
        self.hi = self.origin + np.asarray(self.shape) * self.pitch
        self.length = float(np.max(self.hi - self.lo))

    # ----------------------------------------------------------- scalar bins
    def _to_bin(self, x: float, lo: float, hi: float) -> int:
        t = (float(x) - lo) / (hi - lo)
        return int(np.clip(round(t * (self.n_bins - 1)), 0, self.n_bins - 1))

    def _from_bin(self, b: int, lo: float, hi: float) -> float:
        return lo + (hi - lo) * int(b) / (self.n_bins - 1)

    def bin_width(self, kind: str, axis: int = 0) -> float:
        if kind == "coord":
            return (self.hi[axis] - self.lo[axis]) / (self.n_bins - 1)
        if kind == "len":
            return self.length / (self.n_bins - 1)
        return 180.0 / (self.n_bins - 1)

    def _coord(self, x, axis):
        return self._to_bin(x, self.lo[axis], self.hi[axis])

    def _uncoord(self, b, axis):
        return self._from_bin(b, self.lo[axis], self.hi[axis])

    def _len(self, x):
        return self._to_bin(x, 0.0, self.length)

    def _unlen(self, b):
        return self._from_bin(b, 0.0, self.length)

    def _ang(self, x):
        return self._to_bin(x, -90.0, 90.0)

    def _unang(self, b):
        return self._from_bin(b, -90.0, 90.0)

    def _unrot(self, b):
        r = self._unang(b)
        return 0.0 if abs(r) <= self.bin_width("angle") else r  # 0 deg falls between two bins

    # ----------------------------------------------------------- encode
    def encode(self, a: Action) -> dict:
        op = OPS.index(a.op)
        cat = np.full(N_CAT, -1, dtype=np.int64)
        num = np.zeros(N_NUM, dtype=np.int64)
        mask = np.zeros(N_NUM, dtype=bool)
        p = a.params

        def put(i, b):
            num[i] = b
            mask[i] = True

        if a.op in ("extrude", "hole"):
            ua, va, na = _PLANE_AXES[p["plane"]]
            cat[0] = PLANES.index(p["plane"])
            if a.op == "extrude":
                prof = p["profile"]
                cat[1] = PROFILES.index(prof["type"])
                cat[2] = MODES.index(p["mode"])
                if prof["type"] == "rect":
                    put(0, self._coord(prof["cx"], ua))
                    put(1, self._coord(prof["cy"], va))
                    put(2, self._len(prof["w"]))
                    put(3, self._len(prof["h"]))
                    put(4, self._ang(((float(prof.get("rot", 0.0) or 0.0) + 90) % 180) - 90))
                    put(5, self._len(prof.get("corner_r", 0.0) or 0.0))
                elif prof["type"] == "circle":
                    put(0, self._coord(prof["cx"], ua))
                    put(1, self._coord(prof["cy"], va))
                    put(2, self._len(prof["r"]))
                else:
                    pts = prof["points"]
                    if len(pts) > MAX_POLY or (prof.get("corner_r") or 0) > 0:
                        raise ValueError("codec: polygons need <= 5 points and no corner_r")
                    for i, (u, v) in enumerate(pts):
                        put(2 * i, self._coord(u, ua))
                        put(2 * i + 1, self._coord(v, va))
                put(10, self._coord(p["z0"], na))
                put(11, self._coord(p["z1"], na))
            else:
                put(0, self._coord(p["cx"], ua))
                put(1, self._coord(p["cy"], va))
                put(2, self._len(p["r"]))
                if p.get("z0") is not None:
                    put(10, self._coord(p["z0"], na))
                    put(11, self._coord(p["z1"], na))
        elif a.op == "fillet":
            put(0, int(np.clip(int(p["step"]), 0, self.n_bins - 1)))
            put(1, self._len(p["r"]))
        return {"op": op, "cat": cat, "num": num, "mask": mask}

    # ----------------------------------------------------------- decode
    def decode(self, op: int, cat, num, mask=None) -> Action | None:
        """Inverse of :meth:`encode`. Returns None for the ``none`` op or inconsistent slots.
        For extrude polygons the number of points comes from ``mask`` (default: all 5)."""
        if not 0 <= int(op) < len(OPS):
            return None
        name = OPS[int(op)]
        cat = [int(c) for c in cat]
        num = [int(b) for b in num]
        mask = [True] * N_NUM if mask is None else [bool(m) for m in mask]
        if name == "stop":
            return Action("stop", {})
        if name == "fillet":
            return Action("fillet", {"step": num[0], "r": self._unlen(num[1])})
        if not 0 <= cat[0] < len(PLANES):
            return None
        plane = PLANES[cat[0]]
        ua, va, na = _PLANE_AXES[plane]
        if name == "hole":
            p = {"plane": plane, "cx": self._uncoord(num[0], ua), "cy": self._uncoord(num[1], va),
                 "r": self._unlen(num[2])}
            if mask[10] and mask[11]:
                p["z0"], p["z1"] = self._uncoord(num[10], na), self._uncoord(num[11], na)
            return Action("hole", p)
        if not (0 <= cat[1] < len(PROFILES) and 0 <= cat[2] < len(MODES)):
            return None
        t = PROFILES[cat[1]]
        if t == "rect":
            prof = {"type": "rect", "cx": self._uncoord(num[0], ua), "cy": self._uncoord(num[1], va),
                    "w": self._unlen(num[2]), "h": self._unlen(num[3]), "rot": self._unrot(num[4]),
                    "corner_r": self._unlen(num[5])}
        elif t == "circle":
            prof = {"type": "circle", "cx": self._uncoord(num[0], ua), "cy": self._uncoord(num[1], va),
                    "r": self._unlen(num[2])}
        else:
            n = sum(1 for i in range(MAX_POLY) if mask[2 * i] and mask[2 * i + 1])
            pts = [[self._uncoord(num[2 * i], ua), self._uncoord(num[2 * i + 1], va)] for i in range(n)]
            prof = {"type": "polygon", "points": pts}
        return Action("extrude", {"plane": plane, "profile": prof, "z0": self._uncoord(num[10], na),
                                  "z1": self._uncoord(num[11], na), "mode": MODES[cat[2]]})
