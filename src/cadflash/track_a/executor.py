"""Fast voxel executor for Track A programs (numpy only).

The grid has shape (nx, ny, nz), indexed [i, j, k] for x, y, z. Voxel centres are
``origin + (index + 0.5) * pitch``. A voxel belongs to a feature when its *sample point*, the
centre plus ``SAMPLE_OFFSET`` (a tiny fixed offset in voxel units, about 1e-4), is inside it.

Why the offset: real parts have round dimensions, and with a round pitch a face often lies
exactly on a plane of voxel centres (the M1 bracket's rib top at z = 36 mm, or a hole whose
circle passes through a centre). A closed inside test then disagrees with the mesh voxeliser,
which casts its rays through the same offset points (``voxelize._NUDGE3``), and the exact
program scores worse than a wrong one. With the same sample points on both sides, an exact
program reproduces the voxelised mesh voxel for voxel (up to tessellation), and every boundary
case is decided half-open in the +x, +y, +z direction.

A revolve (M4, contract K22) uses the same sample points: a sample is inside when its distance to
the axis and its coordinate along the axis lie in the (r, h) profile (``profiles.inside_revolve``).
"""
from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict, defaultdict

import numpy as np

from ..core.dsl import Action
from .ops import PLANE_AXES, REVOLVE_PLANE
from .profiles import inside, inside_revolve, profile_bounds, revolve_extent

__all__ = ["VoxelExecutor", "resolve_fillets", "grid_frame", "SAMPLE_OFFSET"]

# Sample-point offset in voxel units, per axis. Must equal ``voxelize._NUDGE3`` (tested).
SAMPLE_OFFSET = (1.234567e-4, 2.718281e-4, 1.414213e-4)


def grid_frame(lo, hi, res: int = 64, pad: int = 2):
    """Cubic-pitch frame for a part with bounding box lo..hi: pitch from the longest side,
    ``pad`` empty voxels on each side of the longest axis, the part centred in the grid."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    size = float(np.max(hi - lo))
    if size <= 0:
        raise ValueError("empty bounding box")
    pitch = size / (res - 2 * pad)
    centre = (lo + hi) / 2.0
    origin = centre - res * pitch / 2.0
    return (res, res, res), origin, pitch


def resolve_fillets(program: list[Action]) -> list[Action | None]:
    """Return the effective program: each fillet writes its radius into the profile of the
    referenced extrude and becomes ``None`` (no geometry of its own)."""
    eff: list[Action | None] = []
    for i, a in enumerate(program):
        if a.op == "fillet":
            s = int(a.params["step"])
            if not 0 <= s < i or eff[s] is None or eff[s].op != "extrude":
                raise ValueError(f"fillet at {i}: step {s} is not an earlier extrude")
            prof = eff[s].params["profile"]
            if prof["type"] not in ("rect", "polygon"):
                raise ValueError(f"fillet at {i}: step {s} has a {prof['type']} profile")
            params = copy.deepcopy(eff[s].params)
            params["profile"]["corner_r"] = float(a.params["r"])
            eff[s] = Action("extrude", params)
            eff.append(None)
        elif a.op == "stop":
            eff.append(None)
        else:
            eff.append(a)
    return eff


class VoxelExecutor:
    def __init__(self, grid_shape=(64, 64, 64), origin=(0.0, 0.0, 0.0), pitch: float = 1.0, cache_size: int = 96):
        self.shape = tuple(int(s) for s in grid_shape)
        self.origin = np.asarray(origin, dtype=np.float64)
        self.pitch = float(pitch)
        # sample coordinates (mm) per axis: centre + SAMPLE_OFFSET
        self.centres = [self.origin[a] + (np.arange(self.shape[a]) + (0.5 + SAMPLE_OFFSET[a])) * self.pitch
                        for a in range(3)]
        self.cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()
        self.timings: dict[str, list[float]] = defaultdict(list)

    # ------------------------------------------------------------ geometry
    def empty(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=bool)

    def _irange(self, axis: int, lo: float, hi: float) -> tuple[int, int]:
        """Index range of the samples with lo <= sample <= hi along ``axis``."""
        o, p, n = self.origin[axis], self.pitch, self.shape[axis]
        c = 0.5 + SAMPLE_OFFSET[axis]
        a = min(max((lo - o) / p - c, -1.0), n + 1.0)  # clamp first: lo/hi may be infinite
        b = min(max((hi - o) / p - c, -2.0), n + 1.0)
        i0 = max(0, math.ceil(a - 1e-9))
        i1 = min(n - 1, math.floor(b + 1e-9))
        return i0, i1

    def _revolve_region(self, action: Action, window=None):
        """``(slices, mask)`` of a revolve (contract K22) in grid indices, or inside ``window``
        (three ``(start, stop)`` index pairs) with slices relative to the window; ``None`` when
        it covers no sample point."""
        p = action.params
        ua, va, na = PLANE_AXES[REVOLVE_PLANE[p["axis"]]]
        cx, cy = float(p["cx"]), float(p["cy"])
        rmax, hmin, hmax = revolve_extent(p["profile"])
        i0, i1 = self._irange(ua, cx - rmax, cx + rmax)
        j0, j1 = self._irange(va, cy - rmax, cy + rmax)
        k0, k1 = self._irange(na, hmin, hmax)
        off = [0, 0, 0]
        if window is not None:
            w = window
            i0, i1 = max(i0, w[ua][0]), min(i1, w[ua][1] - 1)
            j0, j1 = max(j0, w[va][0]), min(j1, w[va][1] - 1)
            k0, k1 = max(k0, w[na][0]), min(k1, w[na][1] - 1)
            off = [w[0][0], w[1][0], w[2][0]]
        if i1 < i0 or j1 < j0 or k1 < k0:
            return None
        du = self.centres[ua][i0:i1 + 1, None] - cx
        dv = self.centres[va][None, j0:j1 + 1] - cy
        rad = np.sqrt(du * du + dv * dv)
        near = rad <= rmax
        if not near.any():
            return None
        hs = self.centres[na][k0:k1 + 1]
        sub = np.zeros((i1 - i0 + 1, j1 - j0 + 1, k1 - k0 + 1), dtype=bool)
        sub[near] = inside_revolve(rad[near][:, None], hs[None, :], p["profile"])
        if not sub.any():
            return None
        sl = [None, None, None]
        sl[ua] = slice(i0 - off[ua], i1 + 1 - off[ua])
        sl[va] = slice(j0 - off[va], j1 + 1 - off[va])
        sl[na] = slice(k0 - off[na], k1 + 1 - off[na])
        return tuple(sl), np.transpose(sub, np.argsort((ua, va, na)))

    def region(self, action: Action):
        """Solid of an extrude/hole/revolve action, restricted to its bounding box.

        Returns ``(slices, mask)`` where ``grid[slices]`` has the shape of ``mask``,
        or ``None`` when the solid covers no voxel centre."""
        if action.op == "revolve":
            return self._revolve_region(action)
        p = action.params
        ua, va, na = PLANE_AXES[p["plane"]]
        if action.op == "extrude":
            prof = p["profile"]
            z0, z1 = float(p["z0"]), float(p["z1"])
        elif action.op == "hole":
            prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
            z0 = -math.inf if p.get("z0") is None else float(p["z0"])
            z1 = math.inf if p.get("z1") is None else float(p["z1"])
        else:
            raise ValueError(f"op {action.op!r} has no region")
        umin, vmin, umax, vmax = profile_bounds(prof)
        i0, i1 = self._irange(ua, umin, umax)
        j0, j1 = self._irange(va, vmin, vmax)
        k0, k1 = self._irange(na, z0, z1)
        if i1 < i0 or j1 < j0 or k1 < k0:
            return None
        m2 = inside(self.centres[ua][i0 : i1 + 1, None], self.centres[va][None, j0 : j1 + 1], prof)
        if not m2.any():
            return None
        sl = [None, None, None]
        sl[ua], sl[va], sl[na] = slice(i0, i1 + 1), slice(j0, j1 + 1), slice(k0, k1 + 1)
        sub = np.broadcast_to(m2[:, :, None], (m2.shape[0], m2.shape[1], k1 - k0 + 1))
        order = np.argsort((ua, va, na))  # sub axes are (u, v, n); reorder to (x, y, z)
        return tuple(sl), np.transpose(sub, order)

    def apply(self, grid: np.ndarray, action: Action) -> np.ndarray:
        """Apply one extrude/hole (or no-op stop) to a copy of ``grid``. Fillets need the
        program context; use :meth:`execute` for them."""
        t = time.perf_counter()
        out = np.array(grid, dtype=bool, copy=True)
        if action.op in ("extrude", "hole", "revolve"):
            reg = self.region(action)
            if reg is not None:
                sl, sub = reg
                if action.op in ("extrude", "revolve") and action.params["mode"] == "add":
                    out[sl] |= sub
                else:
                    out[sl] &= ~sub
        elif action.op == "fillet":
            raise ValueError("fillet needs the program: use execute(program)")
        elif action.op != "stop":
            raise ValueError(f"unknown op {action.op!r}")
        self.timings[action.op].append((time.perf_counter() - t) * 1000.0)
        return out

    def execute(self, program: list[Action]) -> np.ndarray:
        """Evaluate a whole program, reusing cached prefixes. The returned array is read-only."""
        t = time.perf_counter()
        eff = resolve_fillets(program)
        grid = self.empty()
        grid.flags.writeable = False
        key = ()
        for a in eff:
            key = (hash(key), a.key() if a is not None else "-")
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                grid = hit
                continue
            if a is not None:
                grid = self.apply(grid, a)
                grid.flags.writeable = False
            self._cache[key] = grid
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        if any(a.op == "fillet" for a in program):
            self.timings["fillet"].append((time.perf_counter() - t) * 1000.0)
        return grid

    def execute_window(self, program: list[Action], window) -> np.ndarray:
        """``execute(program)[window]`` computed only inside ``window`` (a tuple of three slices
        with explicit start/stop): each action's inside test runs on the window's samples only.
        Used to score a fillet, whose effect is confined to the corners it rounds, without
        replaying the whole grid. Identical to slicing the full result (tested)."""
        eff = resolve_fillets(program)
        w = [(int(sl.start), int(sl.stop)) for sl in window]
        out = np.zeros(tuple(b - a for a, b in w), dtype=bool)
        for a in eff:
            if a is not None and a.op == "revolve":
                reg = self._revolve_region(a, w)
                if reg is not None:
                    if a.params["mode"] == "add":
                        out[reg[0]] |= reg[1]
                    else:
                        out[reg[0]] &= ~reg[1]
                continue
            if a is None or a.op not in ("extrude", "hole"):
                continue
            p = a.params
            ua, va, na = PLANE_AXES[p["plane"]]
            if a.op == "extrude":
                prof = p["profile"]
                z0, z1 = float(p["z0"]), float(p["z1"])
            else:
                prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
                z0 = -math.inf if p.get("z0") is None else float(p["z0"])
                z1 = math.inf if p.get("z1") is None else float(p["z1"])
            umin, vmin, umax, vmax = profile_bounds(prof)
            i0, i1 = self._irange(ua, umin, umax)
            j0, j1 = self._irange(va, vmin, vmax)
            k0, k1 = self._irange(na, z0, z1)
            i0, i1 = max(i0, w[ua][0]), min(i1, w[ua][1] - 1)
            j0, j1 = max(j0, w[va][0]), min(j1, w[va][1] - 1)
            k0, k1 = max(k0, w[na][0]), min(k1, w[na][1] - 1)
            if i1 < i0 or j1 < j0 or k1 < k0:
                continue
            m2 = inside(self.centres[ua][i0:i1 + 1, None], self.centres[va][None, j0:j1 + 1], prof)
            if not m2.any():
                continue
            sl = [None, None, None]
            sl[ua] = slice(i0 - w[ua][0], i1 + 1 - w[ua][0])
            sl[va] = slice(j0 - w[va][0], j1 + 1 - w[va][0])
            sl[na] = slice(k0 - w[na][0], k1 + 1 - w[na][0])
            sub = np.broadcast_to(m2[:, :, None], (m2.shape[0], m2.shape[1], k1 - k0 + 1))
            sub = np.transpose(sub, np.argsort((ua, va, na)))
            if a.op == "extrude" and p["mode"] == "add":
                out[tuple(sl)] |= sub
            else:
                out[tuple(sl)] &= ~sub
        return out

    def op_ms(self) -> dict:
        return {op: {"n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v))}
                for op, v in self.timings.items() if v}
