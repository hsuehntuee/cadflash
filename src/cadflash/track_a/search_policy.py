"""GreedyResidualPolicy: the non-learned Track A search (SPEC section 3.2, M1).

Per decision:
1. scan: for each axis and for the ``missing`` and ``extra`` residuals, group consecutive
   layers whose cross-sections match (2D IoU >= 0.95) into slabs. For ``missing`` the same is
   also done on hole-filled cross-sections, so a plate with holes is seen as one outline. Each
   slab also gets an *extended* range: the neighbouring layers that still cover >= 85% of its
   cross-section and add < 5% outside it (an L-shaped body whose base is cut by holes is still
   one extrude; a bore split where its surroundings change is still one hole).
   Scans are cached per residual (content hash), components and fits per cross-section, and
   components are fitted lazily in order of an upper bound of their prior, so a step only pays
   for what can still reach the verified top ``k``.
2. detect: label the components of each slab's majority cross-section and fit a circle, an
   axis-aligned rect, a PCA-rotated rect, a convex polygon and a concave contour polygon
   (``track_a.fitting``). Fit score = 2D IoU of the rasterised fit vs the component.
3. propose: missing -> extrude add; extra -> extrude cut, or a through hole when the fit is a
   circle and the target has nothing in the circle's footprint outside the slab.
   With mesh hints (decision 0008; ``hints=`` or ``obs.extra_info["mesh_hints"]``): every
   proposal also gets a snapped twin (slab ends and rect/polygon edges moved to the nearest hint
   plane within 1 pitch, circles replaced by a matching hint cylinder), and every hint cylinder
   proposes itself (concave: through hole and cut over n0..n1; convex: add over n0..n1).
4. verify: rank by fit score x slab volume, measure the exact IoU gain of the top ``k`` (8) plus
   the snapped twins and all hint proposals (``GainEvaluator``: exact column counts with the
   executor's geometry, prefix sums around the action being refined). Hints never bypass
   verification; a snapped twin replaces its raw twin unless it loses more than a small slack.
   Ordering rule: among candidates whose gain is at least 0.4 x the best gain, prefer adds before
   cuts, then clean ones (>= 90% of the voxels they change move toward the target; voxels in
   enclosed holes of the cross-section do not count against an add), then the gain discounted by
   the share of wrong voxels; near-ties go to the simpler action (hole < circle < rect < polygon).
5. refine: coordinate descent on the chosen action's numbers (rect edges, axis-parallel polygon
   edges, other polygon vertices, circle, slab ends) with steps of 1, 1/2 and 1/4 pitch (faces
   parallel to an axis only move by whole pitches: a fraction crosses no new sample plane). A move
   must raise the IoU, may not add more than 1/1.5 wrong voxels per right one, and a value on a
   hint only moves when the gain exceeds ``eps``; at the end the action lands on the hints when
   that costs (almost) nothing.
6. fillet: when no add/cut gains more than ``eps``, try r in {1,2,3,4,6} x pitch (and the radii
   of partial convex hint cylinders) on every rect/polygon extrude without a fillet; a fillet is
   scored by replaying the program only around the corners it changes.
7. lookahead (``beam > 1``, decision 0017): the ``beam`` best verified candidates are each
   rolled out ``depth`` steps with the greedy policy on copies of the state; the first action of
   the sequence with the best ``IoU - 0.002 * length`` is returned. ``beam=1`` is greedy.
8. otherwise stop.
Parameter snapping to a 1.0/0.5/0.1 mm grid happens in ``MeshToCadEnv.finish``.
"""
from __future__ import annotations

import heapq
import json
import math
import time

import numpy as np
from scipy import ndimage

from ..core.dsl import Action, jsonable
from ..core.policy import Candidate, Decision
from .executor import resolve_fillets
from .fitting import FitCache, to_mm
from .ops import NORMAL_TO_PLANE, PLANE_AXES, REGISTRY, action_label, polygon_is_simple
from .profiles import inside, profile_bounds

__all__ = ["GreedyResidualPolicy", "GainEvaluator", "scan_slabs", "fill_holes_planar", "HintIndex",
           "snap_action", "LOOKAHEAD_LAMBDA"]

LOOKAHEAD_LAMBDA = 0.002

_PLANE_STRUCT = {}
_STRUCT2 = ndimage.generate_binary_structure(2, 1)


def _plane_struct(axis: int) -> np.ndarray:
    if axis not in _PLANE_STRUCT:
        s = np.zeros((3, 3, 3), bool)
        s2 = ndimage.generate_binary_structure(2, 1)
        sl = [slice(None)] * 3
        sl[axis] = 1
        s[tuple(sl)] = s2
        _PLANE_STRUCT[axis] = s
    return _PLANE_STRUCT[axis]


# ---------------------------------------------------------------- gain evaluation

def _grid_key(g: np.ndarray) -> tuple:
    return g.shape, hash(np.packbits(g).tobytes())


class GainEvaluator:
    """Exact IoU after one action.

    Extrude/hole solids are a 2D profile mask times a slab along the plane normal, so the voxels
    an action changes are masked column sums over its bounding box. By default these are summed
    directly over the box (cost ~ box volume, no full-grid temporaries). ``focus(action)`` builds
    column prefix sums over the action's box plus a margin, after which any action whose box
    fits inside costs one 2D mask and one masked difference of two layers: that is what makes
    coordinate-descent refinement cheap. Counts are identical to intersecting the executor's 3D
    region with the residuals (tested against that reference)."""

    def __init__(self, obs):
        self.obs = obs
        self.ex = obs.executor
        self.target = obs.target
        self.current = obs.current
        self.missing = obs.missing
        self.extra = obs.extra
        n_cur = int(np.count_nonzero(obs.current))
        self.inter = n_cur - int(np.count_nonzero(obs.extra))
        self.union = n_cur + int(np.count_nonzero(obs.target)) - self.inter
        self.base = self.inter / self.union if self.union else 1.0
        self.calls = 0
        self._moved: dict = {}
        self._focus: dict = {}  # normal axis -> (i0, i1, j0, j1, {kind: prefix (n+1, a, b)})
        self._masks: dict = {}

    def _views(self, na: int):
        v = self._moved.get(na)
        if v is None:
            v = (np.moveaxis(self.target, na, 0), np.moveaxis(self.current, na, 0))
            self._moved[na] = v
        return v

    @staticmethod
    def _kind_block(T, C, kind):
        if kind == "missing":
            return T & ~C
        if kind == "neither":
            return ~(T | C)
        if kind == "both":
            return T & C
        return C & ~T  # extra

    def focus(self, action: Action, margin: int = 6) -> None:
        """Build prefix sums around ``action``'s footprint (all layers, box + margin) for the two
        residual kinds its mode needs."""
        fp = self.footprint(action)
        if fp is None:
            return
        na, k0, k1, i0, j0, m2 = fp
        add = action.op == "extrude" and action.params["mode"] == "add"
        kinds = ("missing", "neither") if add else ("both", "extra")
        i1, j1 = i0 + m2.shape[0] - 1, j0 + m2.shape[1] - 1
        f = self._focus.get(na)
        if f is not None and all(k in f[4] for k in kinds) and f[0] <= i0 and i1 <= f[1] and f[2] <= j0 and j1 <= f[3]:
            return
        T, C = self._views(na)
        a0, a1 = max(0, i0 - margin), min(T.shape[1] - 1, i1 + margin)
        b0, b1 = max(0, j0 - margin), min(T.shape[2] - 1, j1 + margin)
        Tb = T[:, a0:a1 + 1, b0:b1 + 1]
        Cb = C[:, a0:a1 + 1, b0:b1 + 1]
        dt = np.int8 if T.shape[0] < 127 else np.int16
        pre = {}
        for kind in kinds:
            X = self._kind_block(Tb, Cb, kind)
            c = np.empty((X.shape[0] + 1,) + X.shape[1:], dt)
            c[0] = 0
            for k in range(X.shape[0]):  # a layer loop is ~3x faster than np.cumsum on axis 0 here
                np.add(c[k], X[k], out=c[k + 1])
            pre[kind] = c
        self._focus[na] = (a0, a1, b0, b1, pre)

    def footprint(self, action: Action):
        """(normal axis, k0, k1, i0, j0, 2D mask) of an extrude/hole, or None if it covers no voxel."""
        p = action.params
        ua, va, na = PLANE_AXES[p["plane"]]
        if action.op == "extrude":
            prof = p["profile"]
            z0, z1 = float(p["z0"]), float(p["z1"])
        else:
            prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
            z0 = -math.inf if p.get("z0") is None else float(p["z0"])
            z1 = math.inf if p.get("z1") is None else float(p["z1"])
        ex = self.ex
        k0, k1 = ex._irange(na, z0, z1)
        if k1 < k0:
            return None
        # the 2D mask depends only on the profile: refinement moves of z0/z1 keep the same profile
        # object, so it is memoised by identity (the memo holds the object, so ids stay unique)
        hit = self._masks.get(id(prof)) if action.op == "extrude" else None
        if hit is not None and hit[0] is prof and hit[1] == p["plane"]:
            i0, j0, m2 = hit[2]
        else:
            umin, vmin, umax, vmax = profile_bounds(prof)
            i0, i1 = ex._irange(ua, umin, umax)
            j0, j1 = ex._irange(va, vmin, vmax)
            if i1 < i0 or j1 < j0:
                m2 = None
            else:
                m2 = inside(ex.centres[ua][i0:i1 + 1, None], ex.centres[va][None, j0:j1 + 1], prof)
                if not m2.any():
                    m2 = None
            if action.op == "extrude":
                if len(self._masks) > 256:
                    self._masks.clear()
                self._masks[id(prof)] = (prof, p["plane"], (i0, j0, m2))
        if m2 is None:
            return None
        return na, k0, k1, i0, j0, m2

    def _sums(self, na, kinds, k0, k1, i0, j0, m2) -> list[int]:
        a, b = m2.shape
        f = self._focus.get(na)
        if (f is not None and f[0] <= i0 and i0 + a - 1 <= f[1] and f[2] <= j0 and j0 + b - 1 <= f[3]
                and all(k in f[4] for k in kinds)):
            pre = f[4]
            si, sj = i0 - f[0], j0 - f[2]
            out = []
            for kind in kinds:
                c = pre[kind]
                d = c[k1 + 1, si:si + a, sj:sj + b].astype(np.int16) - c[k0, si:si + a, sj:sj + b]
                out.append(int(d[m2].sum(dtype=np.int64)))
            return out
        T, C = self._views(na)
        Tb = T[k0:k1 + 1, i0:i0 + a, j0:j0 + b]
        Cb = C[k0:k1 + 1, i0:i0 + a, j0:j0 + b]
        out = []
        for kind in kinds:
            col = self._kind_block(Tb, Cb, kind).sum(axis=0, dtype=np.int32)
            out.append(int(col[m2].sum(dtype=np.int64)))
        return out

    def counts(self, action: Action):
        """(d_inter, d_union, good, bad) for an extrude/hole; None when it changes nothing."""
        fp = self.footprint(action)
        if fp is None:
            return None
        na, k0, k1, i0, j0, m2 = fp
        if action.op == "extrude" and action.params["mode"] == "add":
            d_i, d_u = self._sums(na, ("missing", "neither"), k0, k1, i0, j0, m2)
            return d_i, d_u, d_i, d_u
        d_i, d_u = self._sums(na, ("both", "extra"), k0, k1, i0, j0, m2)
        return -d_i, -d_u, d_u, d_i

    def detail(self, action: Action) -> tuple[float, float]:
        """(IoU after the action, precision): precision is the fraction of the voxels the action
        changes that it changes in the right direction (1.0 = it creates no new error)."""
        r = self.detail_counts(action)
        return r[0], r[1]

    def detail_counts(self, action: Action) -> tuple[float, float, int, int]:
        """(IoU after, precision, good voxels, bad voxels)."""
        self.calls += 1
        if action.op == "fillet":
            return self._fillet_detail(action)
        if action.op not in ("extrude", "hole"):
            return self.base, 0.0, 0, 0
        c = self.counts(action)
        if c is None:
            return self.base, 0.0, 0, 0
        d_i, d_u, good, bad = c
        i, u = self.inter + d_i, self.union + d_u
        prec = good / (good + bad) if good + bad else 0.0
        return (i / u if u else 1.0), prec, good, bad

    def _fillet_detail(self, action: Action):
        """A fillet only removes corner voxels of one extrude: replay the program inside the
        bounding box of those voxels (``execute_window``) instead of the whole grid."""
        prog = list(self.obs.program) + [action]
        try:
            eff_new = resolve_fillets(prog)
        except ValueError:  # refers to a step that is not a rect/polygon extrude
            return self.base, 0.0, 0, 0
        s = int(action.params["step"])
        eff_old = resolve_fillets(list(self.obs.program))
        a_old, a_new = eff_old[s], eff_new[s]
        p = a_new.params
        ua, va, na = PLANE_AXES[p["plane"]]
        ex = self.ex
        umin, vmin, umax, vmax = profile_bounds(p["profile"])
        i0, i1 = ex._irange(ua, umin, umax)
        j0, j1 = ex._irange(va, vmin, vmax)
        k0, k1 = ex._irange(na, float(p["z0"]), float(p["z1"]))
        if i1 < i0 or j1 < j0 or k1 < k0:
            return self.base, 1.0, 0, 0
        cu = ex.centres[ua][i0:i1 + 1, None]
        cv = ex.centres[va][None, j0:j1 + 1]
        diff = inside(cu, cv, a_old.params["profile"]) != inside(cu, cv, p["profile"])
        if not diff.any():
            return self.base, 1.0, 0, 0
        ra = np.flatnonzero(diff.any(1))
        rb = np.flatnonzero(diff.any(0))
        w = [None, None, None]
        w[ua] = slice(i0 + int(ra[0]), i0 + int(ra[-1]) + 1)
        w[va] = slice(j0 + int(rb[0]), j0 + int(rb[-1]) + 1)
        w[na] = slice(k0, k1 + 1)
        w = tuple(w)
        g = ex.execute_window(prog, w)
        T = self.target[w]
        C = self.current[w]
        d_i = int(np.count_nonzero(g & T)) - int(np.count_nonzero(C & T))
        d_u = int(np.count_nonzero(g | T)) - int(np.count_nonzero(C | T))
        i, u = self.inter + d_i, self.union + d_u
        return (i / u if u else 1.0), 1.0, 0, 0

    def iou_after(self, action: Action) -> float:
        return self.detail(action)[0]

    def gain(self, action: Action) -> float:
        return self.iou_after(action) - self.base


# ---------------------------------------------------------------- scan

def fill_holes_planar(grid: np.ndarray, axis: int) -> np.ndarray:
    """Fill the enclosed holes of every cross-section perpendicular to ``axis`` (4-connected
    background, the crop border counts as outside). Same result as
    ``ndimage.binary_fill_holes(grid, structure=_plane_struct(axis))``, from one labelling pass."""
    bg = ~grid
    lab, n = ndimage.label(bg, structure=_plane_struct(axis))
    if n == 0:
        return grid.copy()
    others = [a for a in range(3) if a != axis]
    touch = np.zeros(n + 1, bool)
    for a in others:
        for idx in (0, grid.shape[a] - 1):
            touch[np.take(lab, idx, axis=a)] = True
    touch[0] = True
    return grid | ~touch[lab]


def _group_layers(G: np.ndarray, min_area: int, thr: float, area=None):
    """G: (n, a, b) bool. Returns [(k0, k1)] of slabs of consecutive similar layers."""
    if area is None:
        area = G.sum(axis=(1, 2))
    if G.shape[0] > 1:
        inter = np.count_nonzero((G[:-1] & G[1:]).reshape(G.shape[0] - 1, -1), axis=1)
        union = area[:-1] + area[1:] - inter
        sim = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    else:
        sim = np.zeros(0)
    slabs = []
    k, n = 0, G.shape[0]
    while k < n:
        if area[k] < min_area:
            k += 1
            continue
        k0 = k
        while k + 1 < n and area[k + 1] >= min_area and sim[k] >= thr:
            k += 1
        slabs.append((k0, k))
        k += 1
    return slabs


def _scan_source(full: np.ndarray, source: str, min_area: int, thr: float, ext_cov: float,
                 ext_spill: float = 0.05, max_slabs: int = 16):
    """The ``max_slabs`` largest slabs of one residual (unsorted)."""
    slabs = []
    if np.count_nonzero(full) < min_area:
        return slabs
    nzx = [np.flatnonzero(np.any(full, axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
    lo = [int(v[0]) for v in nzx]
    hi = [int(v[-1]) + 1 for v in nzx]
    grid = full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    ranges = []
    for axis in (2, 1, 0):
        others = [a for a in range(3) if a != axis]
        variants = [("raw", grid)]
        if source == "missing":
            filled = fill_holes_planar(grid, axis)
            if np.count_nonzero(filled) != np.count_nonzero(grid):
                variants.append(("filled", filled))
        # layer-major contiguous copies: every later reduction runs over contiguous memory
        Graw = np.ascontiguousarray(np.moveaxis(grid, axis, 0))
        Gfill = np.ascontiguousarray(np.moveaxis(variants[1][1], axis, 0)) if len(variants) > 1 else None
        for variant, G in (("raw", Graw),) + ((("filled", Gfill),) if Gfill is not None else ()):
            area = np.count_nonzero(G.reshape(G.shape[0], -1), axis=1)
            for k0, k1 in _group_layers(G, min_area, thr, area):
                ranges.append((int(area[k0:k1 + 1].sum()), axis, variant, k0, k1, G, area, Graw, Gfill, others))
    # cross-sections only for the largest slabs (scan_slabs keeps max_slabs of them anyway)
    ranges.sort(key=lambda r: -r[0])
    for volume, axis, variant, k0, k1, G, area, Graw, Gfill, others in ranges[:max_slabs]:
        nl = k1 - k0 + 1
        if nl == 1:
            rep_c = G[k0]
        else:  # majority of the slab's layers (same as mean >= 0.5)
            rep_c = G[k0:k1 + 1].sum(0, dtype=np.int16) * 2 >= nl
        rep_area = int(np.count_nonzero(rep_c))
        if rep_area < min_area:
            continue
        rep = np.zeros((full.shape[others[0]], full.shape[others[1]]), bool)
        rep[lo[others[0]]:hi[others[0]], lo[others[1]]:hi[others[1]]] = rep_c
        ra = np.flatnonzero(rep_c.any(1))
        rb = np.flatnonzero(rep_c.any(0))
        a0, a1, b0, b1 = ra[0], ra[-1], rb[0], rb[-1]
        fill = None
        if Gfill is not None:  # per pixel: how many of the slab's layers have an enclosed hole there
            fc = (Gfill[k0:k1 + 1] & ~Graw[k0:k1 + 1]).sum(0, dtype=np.int32)
            fill = np.zeros(rep.shape, np.int32)
            fill[lo[others[0]]:hi[others[0]], lo[others[1]]:hi[others[1]]] = fc
        k0e, k1e = k0, k1
        if rep_area:
            # extend through neighbouring layers that cover most of the cross-section and add
            # little outside it (holes through a body: yes; a different body: no). For cuts the
            # same rule joins one hole that the scan split at a layer where its surroundings change.
            # spill is counted near the cross-section only (its box grown by one pixel), so an
            # unrelated residual elsewhere in the layer does not stop the extension
            bx = (slice(max(0, a0 - 1), a1 + 2), slice(max(0, b0 - 1), b1 + 2))
            rep_b = rep_c[bx]

            def ok(k):
                if area[k] < ext_cov * rep_area:  # cannot cover enough of the cross-section
                    return False
                Gk = G[k][bx]
                inter = int(np.count_nonzero(Gk & rep_b))
                return inter >= ext_cov * rep_area and int(np.count_nonzero(Gk)) - inter <= ext_spill * rep_area

            while k0e > 0 and ok(k0e - 1):
                k0e -= 1
            while k1e + 1 < G.shape[0] and ok(k1e + 1):
                k1e += 1
        slabs.append({
            "axis": axis, "k0": int(k0) + lo[axis], "k1": int(k1) + lo[axis], "source": source,
            "variant": variant, "rep": rep, "fill": fill,
            "bbox2": (int(a0) + lo[others[0]], int(b0) + lo[others[1]], int(a1) + lo[others[0]],
                      int(b1) + lo[others[1]]),
            "volume": volume, "k0e": int(k0e) + lo[axis], "k1e": int(k1e) + lo[axis], "rep_area": rep_area,
        })
    return slabs


def scan_slabs(obs, min_area: int = 4, thr: float = 0.95, max_slabs: int = 24, ext_cov: float = 0.85,
               cache: dict | None = None):
    """Return a list of slab dicts (region + representative cross-section), largest first.
    ``cache`` (optional dict) memoises the per-residual scan by content."""
    slabs = []
    for source, full in (("missing", obs.missing), ("extra", obs.extra)):
        if cache is not None:
            key = (source, min_area, thr, ext_cov, max_slabs) + _grid_key(full)
            hit = cache.get(key)
            if hit is None:
                hit = _scan_source(full, source, min_area, thr, ext_cov, max_slabs=max_slabs)
                if len(cache) > 64:
                    cache.clear()
                cache[key] = hit
            slabs.extend(hit)
        else:
            slabs.extend(_scan_source(full, source, min_area, thr, ext_cov, max_slabs=max_slabs))
    slabs = sorted(slabs, key=lambda s: -s["volume"])
    return slabs[:max_slabs]


# ---------------------------------------------------------------- hints

class HintIndex:
    """Mesh hints (decision 0008) in a form the search can query quickly."""

    def __init__(self, hints: dict):
        planes = hints.get("planes") or {}
        self.planes = {}
        for a in range(3):
            v = planes.get(a, planes.get(str(a), []))
            self.planes[a] = np.asarray(sorted(float(x) for x in v), dtype=np.float64)
        self.cylinders = [dict(c) for c in (hints.get("cylinders") or [])]

    def snap(self, axis: int, x: float, tol: float) -> float:
        p = self.planes[axis]
        if len(p) == 0:
            return x
        i = int(np.argmin(np.abs(p - x)))
        return float(p[i]) if abs(p[i] - x) <= tol else x

    def on_plane(self, axis: int, x: float, eps: float = 2e-4) -> bool:
        p = self.planes[axis]
        return bool(len(p)) and bool(np.min(np.abs(p - x)) <= eps)

    def match_circle(self, axis: int, cu: float, cv: float, r: float, tol: float, concave=None):
        best, bd = None, math.inf
        for c in self.cylinders:
            if c["axis"] != axis or (concave is not None and c["concave"] != concave):
                continue
            d = math.hypot(c["cu"] - cu, c["cv"] - cv)
            if d <= tol and abs(c["r"] - r) <= tol and d + abs(c["r"] - r) < bd:
                best, bd = c, d + abs(c["r"] - r)
        return best

    def on_cylinder(self, axis: int, cu: float, cv: float, r: float, eps: float = 2e-4) -> bool:
        return self.match_circle(axis, cu, cv, r, eps) is not None


_INDEX_CACHE: dict = {}


def _hint_index(hints) -> HintIndex | None:
    if not hints:
        return None
    key = id(hints)
    hit = _INDEX_CACHE.get(key)
    if hit is not None and hit[0] is hints:
        return hit[1]
    if len(_INDEX_CACHE) > 32:
        _INDEX_CACHE.clear()
    h = HintIndex(hints)
    _INDEX_CACHE[key] = (hints, h)
    return h


def _clean_polygon(pts: list) -> list | None:
    """Drop repeated and collinear vertices; None if fewer than 3 remain."""
    out = []
    for p in pts:
        if not out or (abs(out[-1][0] - p[0]) > 1e-9 or abs(out[-1][1] - p[1]) > 1e-9):
            out.append([float(p[0]), float(p[1])])
    while len(out) > 1 and abs(out[0][0] - out[-1][0]) <= 1e-9 and abs(out[0][1] - out[-1][1]) <= 1e-9:
        out.pop()
    changed = True
    while changed and len(out) >= 3:
        changed = False
        for i in range(len(out)):
            a, b, c = out[i - 1], out[i], out[(i + 1) % len(out)]
            if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) <= 1e-9:
                del out[i]
                changed = True
                break
    return out if len(out) >= 3 else None


def snap_action(a: Action, H: HintIndex, tol: float) -> Action | None:
    """Snapped twin of an extrude/hole (slab ends and axis-aligned edges to hint planes within
    ``tol``, circles to a matching hint cylinder), or None when nothing moves or it is invalid."""
    if a.op not in ("extrude", "hole"):
        return None
    p = a.params
    ua, va, na = PLANE_AXES[p["plane"]]
    q = dict(p)
    if a.op == "extrude":
        q["z0"] = H.snap(na, float(p["z0"]), tol)
        q["z1"] = H.snap(na, float(p["z1"]), tol)
        prof = dict(p["profile"])
        t = prof["type"]
        if t == "rect" and not prof.get("rot"):
            u0 = H.snap(ua, prof["cx"] - prof["w"] / 2, tol)
            u1 = H.snap(ua, prof["cx"] + prof["w"] / 2, tol)
            v0 = H.snap(va, prof["cy"] - prof["h"] / 2, tol)
            v1 = H.snap(va, prof["cy"] + prof["h"] / 2, tol)
            prof.update(cx=(u0 + u1) / 2, cy=(v0 + v1) / 2, w=u1 - u0, h=v1 - v0)
        elif t == "circle":
            c = H.match_circle(na, prof["cx"], prof["cy"], prof["r"], tol)
            if c is not None:
                prof.update(cx=c["cu"], cy=c["cv"], r=c["r"])
        elif t == "polygon":
            pts = _clean_polygon([[H.snap(ua, u, tol), H.snap(va, v, tol)] for u, v in prof["points"]])
            if pts is None:
                return None
            prof["points"] = pts
        q["profile"] = prof
    else:
        c = H.match_circle(na, p["cx"], p["cy"], p["r"], tol, concave=True)
        if c is not None:
            q.update(cx=c["cu"], cy=c["cv"], r=c["r"])
        if p.get("z0") is not None:
            q["z0"] = H.snap(na, float(p["z0"]), tol)
            q["z1"] = H.snap(na, float(p["z1"]), tol)
    b = _round_action(Action(a.op, q))
    if _numbers(b.params) == _numbers(_round_action(a).params) or not _valid(b):
        return None
    return b


def _numbers(x) -> list:
    """All numbers of a params tree as floats, in a fixed order (ints and floats compare equal)."""
    if isinstance(x, dict):
        return [v for k in sorted(x) for v in _numbers(x[k])]
    if isinstance(x, (list, tuple)):
        return [v for e in x for v in _numbers(e)]
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [float(x)]
    return [x]


# ---------------------------------------------------------------- refinement helpers

def _r4(x):
    """``core.dsl.jsonable`` (4 dp) for the plain types actions hold, without the generic dispatch."""
    if isinstance(x, float):
        return round(float(x), 4) if math.isfinite(x) else None
    if x is None or isinstance(x, (str, bool)):
        return x
    if isinstance(x, int):
        return int(x)
    if isinstance(x, dict):
        return {str(k): _r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r4(v) for v in x]
    return jsonable(x)


def _round_action(a: Action) -> Action:
    """4 dp, plain Python types (same values as ``Action.from_dict(a.to_dict())``)."""
    return Action(str(a.op), _r4(dict(a.params)))


def _key(a: Action) -> str:
    """``a.key()`` for an action whose params are already rounded plain types (``_round_action``)."""
    return json.dumps({"op": a.op, "params": a.params}, sort_keys=True, separators=(",", ":"))


def _valid(a: Action) -> bool:
    try:
        REGISTRY.validate(a)
        return True
    except ValueError:
        return False


def _numeric_paths(a: Action):
    p = a.params
    paths = []
    if a.op == "extrude":
        prof = p["profile"]
        if prof["type"] == "rect":
            if prof.get("rot"):
                paths += [("profile", k) for k in ("cx", "cy", "w", "h")]
            else:  # move one edge at a time (an edge can sit on a hint plane on its own)
                paths += [("edge", k) for k in ("u0", "u1", "v0", "v1")]
        elif prof["type"] == "circle":
            paths += [("profile", k) for k in ("cx", "cy", "r")]
        else:
            paths += _polygon_paths(prof["points"])
        paths += [("z0",), ("z1",)]
    elif a.op == "hole":
        paths += [("cx",), ("cy",), ("r",)]
        if p.get("z0") is not None:
            paths += [("z0",), ("z1",)]
    return paths


_PLANE_LIKE = ("edge", "pedge", "z0", "z1")


def _polygon_paths(pts):
    """Axis-parallel edges move as a whole (("pedge", i, coord)); a vertex coordinate moves on its
    own only when no axis-parallel edge depends on it (moving one end of an axis-parallel edge
    would tilt it)."""
    n = len(pts)
    horiz = [pts[i][1] == pts[(i + 1) % n][1] for i in range(n)]
    vert = [pts[i][0] == pts[(i + 1) % n][0] for i in range(n)]
    paths = []
    for i in range(n):
        if horiz[i]:
            paths.append(("pedge", i, 1))
        elif vert[i]:
            paths.append(("pedge", i, 0))
    for i in range(n):
        e_in, e_out = i - 1, i  # edges into and out of vertex i
        if not (vert[e_in] or vert[e_out]):
            paths.append(("profile", "points", i, 0))
        if not (horiz[e_in] or horiz[e_out]):
            paths.append(("profile", "points", i, 1))
    return paths


def _bump(a: Action, path, d: float) -> Action | None:
    """Copy of ``a`` with one number moved by ``d``; None when the result is obviously invalid."""
    params = dict(a.params)
    head = path[0]
    if head == "edge":
        prof = dict(params["profile"])
        k = path[1]
        if k in ("u0", "u1"):
            sgn = -1.0 if k == "u0" else 1.0
            prof["w"] = float(prof["w"]) + sgn * d
            prof["cx"] = float(prof["cx"]) + d / 2
            if prof["w"] <= 0:
                return None
        else:
            sgn = -1.0 if k == "v0" else 1.0
            prof["h"] = float(prof["h"]) + sgn * d
            prof["cy"] = float(prof["cy"]) + d / 2
            if prof["h"] <= 0:
                return None
        params["profile"] = prof
        return Action(a.op, params)
    if head == "pedge":
        prof = dict(params["profile"])
        pts = [list(pt) for pt in prof["points"]]
        i, c = path[1], path[2]
        j = (i + 1) % len(pts)
        pts[i][c] = float(pts[i][c]) + d
        pts[j][c] = float(pts[j][c]) + d
        prof["points"] = pts
        params["profile"] = prof
        return Action(a.op, params)
    if head == "profile":
        prof = dict(params["profile"])
        if path[1] == "points":
            pts = [list(pt) for pt in prof["points"]]
            pts[path[2]][path[3]] = float(pts[path[2]][path[3]]) + d
            prof["points"] = pts
        else:
            prof[path[1]] = float(prof[path[1]]) + d
            if path[1] in ("r", "w", "h") and prof[path[1]] <= 0:
                return None
        params["profile"] = prof
        return Action(a.op, params)
    params[head] = float(params[head]) + d
    if head == "r" and params["r"] <= 0:
        return None
    if head in ("z0", "z1") and params.get("z0") is not None and not float(params["z0"]) < float(params["z1"]):
        return None
    return Action(a.op, params)


def _quick_valid(a: Action, path) -> bool:
    """Validity after a bump; only polygons need the full check."""
    if a.op == "extrude":
        if path[0] == "pedge" or (path[0] == "profile" and path[1] == "points"):
            pts = a.params["profile"]["points"]
            area = 0.0
            for i in range(len(pts)):
                (x0, y0), (x1, y1) = pts[i - 1], pts[i]
                area += x0 * y1 - x1 * y0
            return area > 0 and polygon_is_simple(pts)
        return float(a.params["z0"]) < float(a.params["z1"])
    return True


def _locked(a: Action, path, H: HintIndex | None) -> bool:
    """True when the number at ``path`` sits on a hint (plane or cylinder)."""
    if H is None:
        return False
    p = a.params
    ua, va, na = PLANE_AXES[p["plane"]]
    head = path[0]
    if head in ("z0", "z1"):
        return H.on_plane(na, float(p[head]))
    if head == "edge":
        prof = p["profile"]
        k = path[1]
        if k in ("u0", "u1"):
            return H.on_plane(ua, prof["cx"] + (-0.5 if k == "u0" else 0.5) * prof["w"])
        return H.on_plane(va, prof["cy"] + (-0.5 if k == "v0" else 0.5) * prof["h"])
    if head == "pedge":
        return H.on_plane(ua if path[2] == 0 else va, float(p["profile"]["points"][path[1]][path[2]]))
    if head == "profile":
        prof = p["profile"]
        if path[1] == "points":
            return H.on_plane(ua if path[3] == 0 else va, float(prof["points"][path[2]][path[3]]))
        if prof["type"] == "circle":
            return H.on_cylinder(na, prof["cx"], prof["cy"], prof["r"])
        return False
    if head in ("cx", "cy", "r"):  # hole
        return H.on_cylinder(na, p["cx"], p["cy"], p["r"])
    return False


def _value(c: Candidate) -> float:
    """Gain discounted by the share of the action's changes that are wrong (voxels in enclosed
    holes of a filled cross-section are not counted as wrong): two candidates with the same gain
    differ in how much clean-up they leave for later steps."""
    return c.score * c.meta.get("net_precision", 1.0)


def _is_add(a: Action) -> bool:
    return a.op == "extrude" and a.params.get("mode") == "add"


def _complexity(a: Action) -> float:
    """How much there is to read in an action (for tie-breaks)."""
    if a.op == "hole":
        return 0.0
    if a.op != "extrude":
        return 5.0
    prof = a.params["profile"]
    t = prof["type"]
    if t == "circle":
        return 1.0
    if t == "rect":
        return 2.5 if prof.get("rot") else 2.0
    return 3.0 + 0.1 * len(prof["points"])


def _path_value(a: Action, path):
    """(axis, value) of a plane-like number at ``path``; None for circle numbers and rotations."""
    p = a.params
    ua, va, na = PLANE_AXES[p["plane"]]
    head = path[0]
    if head in ("z0", "z1"):
        return na, float(p[head])
    if head == "edge":
        prof = p["profile"]
        k = path[1]
        if k in ("u0", "u1"):
            return ua, prof["cx"] + (-0.5 if k == "u0" else 0.5) * prof["w"]
        return va, prof["cy"] + (-0.5 if k == "v0" else 0.5) * prof["h"]
    if head == "pedge":
        return (ua if path[2] == 0 else va), float(p["profile"]["points"][path[1]][path[2]])
    if head == "profile" and path[1] == "points":
        return (ua if path[3] == 0 else va), float(p["profile"]["points"][path[2]][path[3]])
    return None


def _snap_path(a: Action, path, H: HintIndex, tol: float) -> Action | None:
    pv = _path_value(a, path)
    if pv is None:
        return None
    axis, x = pv
    y = H.snap(axis, x, tol)
    if y == x or abs(y - x) < 1e-9:
        return None
    return _bump(a, path, y - x)


def _make_obs(obs, program: list, grid: np.ndarray):
    """Observation of a hypothetical state (for lookahead rollouts)."""
    from .env import Observation

    inter = int(np.count_nonzero(grid & obs.target))
    union = int(np.count_nonzero(grid)) + int(np.count_nonzero(obs.target)) - inter
    return Observation(
        target=obs.target, current=grid, missing=obs.target & ~grid, extra=grid & ~obs.target,
        program=list(program), step=obs.step + 1, banned=set(obs.banned), origin=obs.origin, pitch=obs.pitch,
        executor=obs.executor, iou=inter / union if union else 1.0,
        extra_info=dict(getattr(obs, "extra_info", None) or {}),
    )


# ---------------------------------------------------------------- policy

class GreedyResidualPolicy:
    name = "search"

    def __init__(self, k: int = 8, eps: float = 0.002, min_area: int = 4, slab_iou: float = 0.95,
                 refine_passes: int = 3, fillet_radii=(1, 2, 3, 4, 6), beam: int = 1, max_features: int = 160,
                 pool_frac: float = 0.4, clean_prec: float = 0.9, depth: int = 2, hints=None,
                 ext_cov: float = 0.85, snap_tol: float = 1.0, hint_min_frac: float = 0.5,
                 lookahead_lambda: float = LOOKAHEAD_LAMBDA, contour: bool = True, tie_tol: float = 1e-4,
                 twin_slack: float = 0.1, refine_ratio: float = 1.5, max_slabs: int = 12,
                 keep_factor: float = 1.5, polygon_passes: int = 3):
        if int(beam) < 1:
            raise ValueError("beam must be >= 1")
        if int(depth) < 1:
            raise ValueError("depth must be >= 1")
        self.k = k
        self.eps = eps
        self.min_area = min_area
        self.slab_iou = slab_iou
        self.refine_passes = refine_passes
        self.fillet_radii = tuple(fillet_radii)
        self.beam = int(beam)
        self.depth = int(depth)
        self.max_features = max_features
        self.pool_frac = pool_frac
        self.clean_prec = clean_prec
        self.hints = hints
        self.ext_cov = ext_cov
        self.snap_tol = snap_tol  # in pitches
        self.hint_min_frac = hint_min_frac
        self.lookahead_lambda = lookahead_lambda
        self.contour = contour
        self.tie_tol = tie_tol
        self.refine_ratio = refine_ratio
        self.max_slabs = max_slabs
        self.polygon_passes = polygon_passes  # refinement passes for free polygon vertices
        self.keep_factor = keep_factor  # components are fitted until keep_factor * k proposals beat the rest
        self.twin_slack = twin_slack  # a snapped twin may lose this fraction of its raw twin's gain
        self.last_stats: dict = {}
        self._fit_cache = FitCache()
        self._scan_cache: dict = {}
        self._comp_cache: dict = {}

    # -------------------------------------------------------- hints
    def _hints_for(self, obs) -> HintIndex | None:
        """Constructor hints win; ``hints=None`` reads ``obs.extra_info["mesh_hints"]``;
        ``hints=False`` switches hints off even when the observation carries them."""
        h = self.hints
        if h is False:
            return None
        if h is None:
            h = (getattr(obs, "extra_info", None) or {}).get("mesh_hints")
        return _hint_index(h)

    # -------------------------------------------------------- scan + detect
    def _components(self, rep: np.ndarray):
        key = _grid_key(rep)
        hit = self._comp_cache.get(key)
        if hit is not None:
            return hit
        lab, n = ndimage.label(rep, structure=_STRUCT2)
        comps = []
        if n:
            objs = ndimage.find_objects(lab)
            sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
            for ci in np.argsort(-sizes, kind="stable")[:12]:
                sl = objs[ci]
                comps.append((int(sizes[ci]), sl, lab[sl] == ci + 1))
        if len(self._comp_cache) > 512:
            self._comp_cache.clear()
        self._comp_cache[key] = comps
        return comps

    def scan(self, obs):
        """Scan + detect + propose. Components are fitted lazily in order of an upper bound of
        their prior (area x layers; a fit score is at most 1): once ``2 k`` proposals exist, a
        component whose bound is below the ``2 k``-th best prior cannot reach the verified top
        ``k`` and is not fitted."""
        t0 = time.perf_counter()
        slabs = scan_slabs(obs, self.min_area, self.slab_iou, max_slabs=self.max_slabs, ext_cov=self.ext_cov,
                           cache=self._scan_cache)
        o, p = obs.origin, obs.pitch
        # a feature of volume V changes IoU by at most about V / union, so anything below
        # eps * union / 2 cannot pass the eps test: skip it before fitting
        union = int(np.count_nonzero(obs.current | obs.target))
        min_vol = 0.5 * self.eps * union
        regions, features, proposals = [], [], []
        cur = obs.current
        order = []  # (bound, slab index): no component of a slab can beat its area x layers
        for si, s in enumerate(slabs):
            if s["volume"] < min_vol:
                continue
            axis = s["axis"]
            plane = NORMAL_TO_PLANE[axis]
            ua, va, na = PLANE_AXES[plane]
            a0, b0, a1, b1 = s["bbox2"]
            z0 = float(o[na] + s["k0"] * p)
            z1 = float(o[na] + (s["k1"] + 1) * p)
            regions.append({
                "id": f"r{si}", "kind": "slab", "axis": "xyz"[axis], "plane": plane, "source": s["source"],
                "variant": s["variant"], "z0": z0, "z1": z1, "volume": s["volume"],
                "bbox": [float(o[ua] + a0 * p), float(o[va] + b0 * p), z0,
                         float(o[ua] + (a1 + 1) * p), float(o[va] + (b1 + 1) * p), z1],
            })
            nmax = max(s["k1"] - s["k0"] + 1, s["k1e"] - s["k0e"] + 1)
            order.append((s["rep_area"] * nmax * 1.001, si))
        order.sort(key=lambda w: -w[0])
        priors: list[float] = []  # min-heap of the best 2k priors so far
        keep = int(round(self.keep_factor * self.k))
        work = []
        for bound_s, si in order:
            if len(priors) >= keep and bound_s < priors[0]:
                break
            s = slabs[si]
            nlay = s["k1"] - s["k0"] + 1
            nmax = max(nlay, s["k1e"] - s["k0e"] + 1)
            work.clear()
            for size, sl, comp in self._components(s["rep"]):  # largest first
                if size < self.min_area or size * nlay < min_vol:
                    continue
                if size < 0.25 * comp.size:  # thin sliver (e.g. a voxel ring left by a circle): no primitive fits
                    continue
                work.append((size * nmax * 1.001, si, size, sl, comp))
            for bound, si, size, sl, comp in work:
                if len(priors) >= keep and bound < priors[0]:
                    break
                if len(features) >= self.max_features:
                    break
                self._propose(obs, s, si, size, sl, comp, features, proposals, priors, keep)
        return regions, features, proposals, (time.perf_counter() - t0) * 1000.0

    def _propose(self, obs, s, si, size, sl, comp, features, proposals, priors, keep):
        """Fit one component and append its proposals (and their priors to the bound heap)."""
        o, p = obs.origin, obs.pitch
        axis = s["axis"]
        plane = NORMAL_TO_PLANE[axis]
        ua, va, na = PLANE_AXES[plane]
        rid = f"r{si}"
        z0 = float(o[na] + s["k0"] * p)
        z1 = float(o[na] + (s["k1"] + 1) * p)
        nlay = s["k1"] - s["k0"] + 1
        ext = (s["k0e"], s["k1e"]) != (s["k0"], s["k1"])
        nlay_e = s["k1e"] - s["k0e"] + 1
        off = (sl[0].start, sl[1].start)
        enclosed = 0  # voxels of enclosed holes (within this component's box) an extrude may fill
        if s["fill"] is not None:
            enclosed = int(s["fill"][sl].sum())
        mode = "add" if s["source"] == "missing" else "cut"
        for kind, prof_i, score in self._fit_cache.fits(comp, off, self.contour):
            if score < 0.5:
                continue
            fid = f"f{len(features)}"
            prof = to_mm(prof_i, o[ua], o[va], p)
            features.append({"id": fid, "kind": kind, "region_id": rid, "params": prof, "score": float(score)})
            prior = score * size * nlay
            act = Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})
            new = [(prior, act, fid, rid, {"enclosed": enclosed, "variant": s["variant"]})]
            if ext:
                ze0 = float(o[na] + s["k0e"] * p)
                ze1 = float(o[na] + (s["k1e"] + 1) * p)
                act = Action("extrude", {"plane": plane, "profile": prof, "z0": ze0, "z1": ze1, "mode": mode})
                new.append((score * size * nlay_e * 0.999, act, fid, rid,
                            {"enclosed": enclosed, "variant": s["variant"] + "+ext"}))
            if mode == "cut" and kind == "circle":
                # a through hole is proposed when it would remove nothing of the target outside
                # the slab inside the component's footprint
                tgm = np.moveaxis(obs.target, axis, 0)
                fp = np.zeros(s["rep"].shape, bool)
                fp[sl] = comp
                outside = tgm[: s["k0"]][:, fp].any() or tgm[s["k1"] + 1:][:, fp].any()
                if not outside:  # a through hole reaches at least as far as the extended slab
                    hole = Action("hole", {"plane": plane, "cx": prof["cx"], "cy": prof["cy"], "r": prof["r"]})
                    hp = max(prior, score * size * nlay_e) * 1.001
                    new.append((hp, hole, fid, rid, {"enclosed": 0, "variant": "hole"}))
            for prop in new:
                proposals.append(prop)
                if len(priors) < keep:
                    heapq.heappush(priors, prop[0])
                elif prop[0] > priors[0]:
                    heapq.heapreplace(priors, prop[0])

    def _hint_proposals(self, H: HintIndex, obs):
        """Candidates straight from hint cylinders (exact centre and radius)."""
        out = []
        p3 = obs.pitch ** 3
        for ci, c in enumerate(H.cylinders):
            if c.get("area_frac", 1.0) < self.hint_min_frac or c["n1"] <= c["n0"]:
                continue
            plane = NORMAL_TO_PLANE[int(c["axis"])]
            prof = {"type": "circle", "cx": c["cu"], "cy": c["cv"], "r": c["r"]}
            prior = math.pi * c["r"] ** 2 * (c["n1"] - c["n0"]) / p3
            fid = f"h{ci}"
            if c["concave"]:
                out.append((prior * 1.001, Action("hole", {"plane": plane, "cx": c["cu"], "cy": c["cv"], "r": c["r"]}),
                            fid, "hints", {"enclosed": 0, "variant": "hint-hole", "cyl": ci}))
                out.append((prior, Action("extrude", {"plane": plane, "profile": prof, "z0": c["n0"], "z1": c["n1"],
                                                      "mode": "cut"}),
                            fid, "hints", {"enclosed": 0, "variant": "hint-cut", "cyl": ci}))
            else:
                out.append((prior, Action("extrude", {"plane": plane, "profile": prof, "z0": c["n0"], "z1": c["n1"],
                                                      "mode": "add"}),
                            fid, "hints", {"enclosed": 0, "variant": "hint-add", "cyl": ci}))
        return out

    # -------------------------------------------------------- refine
    def _slack(self, g: float) -> float:
        """How much voxel gain an exact (hint) value may cost against a voxel-fitted one."""
        return max(self.tie_tol, min(self.twin_slack * abs(g), 0.5 * self.eps))

    def refine(self, ev: GainEvaluator, a: Action, g: float, pitch: float, H: HintIndex | None = None):
        a, g = self._descend(ev, a, g, pitch, H)
        if H is not None:  # land on the hints: the whole action at once, else one number at a time
            tol = self.snap_tol * pitch
            b = snap_action(a, H, tol)
            if b is not None:
                gb = ev.gain(b)
                if gb >= g - self._slack(g):
                    return self._descend(ev, b, gb, pitch, H)
            moved = False
            for path in _numeric_paths(a):
                b = _snap_path(a, path, H, tol)
                if b is None or not _quick_valid(b, path):
                    continue
                gb = ev.gain(b)
                if gb >= g - self.tie_tol:
                    a, g, moved = b, gb, True
            if moved:
                a, g = self._descend(ev, a, g, pitch, H)
        return a, g

    def _descend(self, ev: GainEvaluator, a: Action, g: float, pitch: float, H: HintIndex | None):
        """Coordinate descent with steps of 1, 1/2 and 1/4 pitch. A move must raise the IoU (by
        more than ``eps`` when it leaves a hint value) and, when it adds wrong voxels, add at
        least ``refine_ratio`` times as many right ones: early in an episode IoU alone would
        accept a layer that is one third wrong, which a later step then has to cut away."""
        if a.op in ("extrude", "hole"):
            ev.focus(a)
        _, _, good, bad = ev.detail_counts(a)
        steps = [pitch, pitch / 2, pitch / 4][: self.refine_passes]
        for si, step in enumerate(steps):
            improved = True
            while improved:
                improved = False
                for path in _numeric_paths(a):
                    if si and path[0] in _PLANE_LIKE:
                        # an axis-parallel face moved by a fraction of a pitch crosses no new sample
                        # plane, or lands on the same set of samples as a whole-pitch move
                        continue
                    if si >= self.polygon_passes and path[0] == "profile" and path[1] == "points":
                        continue
                    for d in (step, -step):
                        moved = False
                        while True:  # line search: keep going while the same move helps
                            need = self.eps if _locked(a, path, H) else 1e-9
                            b = _bump(a, path, d)
                            if b is None or not _quick_valid(b, path):
                                break
                            ib, _, gb_, bb = ev.detail_counts(b)
                            gb = ib - ev.base
                            if gb > g + need and not (bb > bad and gb_ - good < self.refine_ratio * (bb - bad)):
                                a, g, good, bad, improved, moved = b, gb, gb_, bb, True, True
                            else:
                                break
                        if moved:
                            break
        return a, g

    # -------------------------------------------------------- verify
    def _verify(self, obs, ev: GainEvaluator, proposals, H: HintIndex | None):
        banned = obs.banned
        seen = set()
        ranked = []
        for prop in sorted(proposals, key=lambda x: -x[0]):
            prior, act, fid, rid, meta = prop
            act = _round_action(act)
            key = _key(act)
            if key in seen or key in banned or not _valid(act):
                continue
            seen.add(key)
            ranked.append((prior, act, fid, rid, meta))
            if len(ranked) >= self.k:
                break
        extra = []
        tol = self.snap_tol * obs.pitch
        if H is not None:
            for prior, act, fid, rid, meta in ranked:
                b = snap_action(act, H, tol)
                bk = _key(b) if b is not None else None
                if b is not None and bk not in seen and bk not in banned:
                    seen.add(bk)
                    extra.append((prior, b, fid, rid, dict(meta, snapped=True, twin=_key(act))))
            applied = {_key(_round_action(a)) for a in obs.program}
            hint_props = [(prior, _round_action(act), fid, rid, meta)
                          for prior, act, fid, rid, meta in self._hint_proposals(H, obs)]
            done = {meta["cyl"] for _, act, _, _, meta in hint_props if _key(act) in applied}
            for prior, act, fid, rid, meta in hint_props:
                key = _key(act)
                if meta["cyl"] in done or key in seen or key in banned or not _valid(act):
                    continue  # a cylinder already in the program has nothing left to give
                seen.add(key)
                extra.append((prior, act, fid, rid, dict(meta, hint=True)))
        verified = []
        by_key = {}
        twin_of, cyl_of = {}, {}
        for prior, act, fid, rid, meta in ranked + extra:
            new_iou, prec, good, bad = ev.detail_counts(act)
            g = new_iou - ev.base
            enclosed = meta.get("enclosed", 0)
            adj = good / (good + max(0, bad - enclosed)) if good + bad else 0.0
            m = {"feature_id": fid, "region_id": rid, "prior": float(prior), "verified_gain": float(g),
                 "precision": float(prec), "clean": bool(adj >= self.clean_prec), "net_precision": float(adj)}
            for k in ("variant", "snapped", "hint"):
                if k in meta:
                    m[k] = meta[k]
            c = Candidate(act, g, 0.0, m)
            twin_of[id(c)] = meta.get("twin")
            cyl_of[id(c)] = meta.get("cyl")
            verified.append(c)
            by_key[_key(act)] = c
        # a snapped twin replaces its raw twin unless it is clearly worse in voxels (the hint is
        # exact; a few voxels of difference are tessellation or voxelisation noise)
        drop = set()
        for c in verified:
            tw = twin_of[id(c)]
            if tw is not None and tw in by_key:
                raw = by_key[tw]
                if c.score >= raw.score - self._slack(raw.score):
                    drop.add(id(raw))
                else:
                    drop.add(id(c))
        # a through hole from a hint cylinder replaces the equivalent cut
        holes = {cyl_of[id(c)]: c for c in verified if cyl_of[id(c)] is not None and c.action.op == "hole"}
        for c in verified:
            if cyl_of[id(c)] is not None and c.action.op == "extrude" and c.action.params["mode"] == "cut":
                h = holes.get(cyl_of[id(c)])
                if h is not None:
                    drop.add(id(c) if h.score >= c.score - 1e-9 else id(h))
        verified = [c for c in verified if id(c) not in drop]
        verified.sort(key=lambda c: -c.score)
        return verified

    def _order(self, verified):
        """'Designed' order: among candidates within a factor of the best gain, prefer adds before
        cuts, then clean ones, then the highest gain; gains within ``tie_tol`` of that count as a
        tie, broken toward the simpler action (hole < circle < rect < polygon, fewer points),
        then toward hint-based or snapped ones."""
        if verified and verified[0].score > self.eps:
            top = verified[0].score
            pool = [c for c in verified if c.score >= self.pool_frac * top and c.score > self.eps]
            pool.sort(key=lambda c: (_is_add(c.action), c.meta["clean"], _value(c)), reverse=True)
            lead = pool[0]
            # hint-based candidates carry the mesh's exact numbers: a few voxels of tessellation
            # difference (a 64-gon is not a circle) must not let a voxel-fitted polygon win
            def tied(c):
                if _is_add(c.action) != _is_add(lead.action) or c.meta["clean"] != lead.meta["clean"]:
                    return False
                if c.meta.get("hint") or c.meta.get("snapped"):
                    return c.score >= lead.score - min(self.twin_slack * abs(lead.score), 2 * self.eps)
                return _value(c) >= _value(lead) - self.tie_tol

            ties = [c for c in pool if tied(c)]
            ties.sort(key=lambda c: (_complexity(c.action), not (c.meta.get("hint") or c.meta.get("snapped")),
                                     -c.score))
            win = ties[0]
            verified.remove(win)
            verified.insert(0, win)
        return verified

    # -------------------------------------------------------- decide
    def _greedy(self, obs, H):
        """One greedy decision: (best candidate or None, verified list, stage, ev, scan output)."""
        regions, features, proposals, obs_ms = self.scan(obs)
        t0 = time.perf_counter()
        ev = GainEvaluator(obs)
        verified = self._order(self._verify(obs, ev, proposals, H))
        best = verified[0] if verified else None
        stage = "add/cut"
        if best is not None and best.score > self.eps:
            a, g = self.refine(ev, best.action, best.score, obs.pitch, H)
            a = _round_action(a)
            if _key(a) not in obs.banned and _key(a) != _key(best.action) and _valid(a):
                best = Candidate(a, g, 0.0, dict(best.meta, refined=True, verified_gain=float(g),
                                                 gain_before_refine=float(best.score)))
                verified[0] = best
        else:
            stage = "fillet"
            fil = sorted(self._fillet_candidates(obs, ev, obs.banned, H), key=lambda c: -c.score)
            verified = fil + verified
            best = fil[0] if fil and fil[0].score > self.eps else None
        dec_ms = (time.perf_counter() - t0) * 1000.0
        return best, verified, stage, ev, (regions, features, proposals, obs_ms, dec_ms)

    def _apply(self, obs, action: Action):
        if action.op == "fillet":
            return obs.executor.execute(list(obs.program) + [action])
        return obs.executor.apply(obs.current, action)

    def _rollout(self, obs, first: Candidate, H) -> tuple[float, int]:
        """Apply ``first`` then follow the greedy policy for ``depth - 1`` more steps; return the
        sequence's (IoU, length)."""
        grid = self._apply(obs, first.action)
        prog = list(obs.program) + [first.action]
        length = 1
        o = _make_obs(obs, prog, grid)
        for _ in range(self.depth - 1):
            best, _, _, _, _ = self._greedy(o, H)
            if best is None:
                break
            grid = self._apply(o, best.action)
            prog.append(best.action)
            length += 1
            o = _make_obs(o, prog, grid)
        return o.iou, length

    def decide(self, obs) -> Decision:
        H = self._hints_for(obs)
        best, verified, stage, ev, (regions, features, proposals, obs_ms, dec_ms) = self._greedy(obs, H)
        t0 = time.perf_counter()
        lookahead = None
        if self.beam > 1 and best is not None and stage == "add/cut":
            firsts = [best]
            for c in verified[1:]:
                if len(firsts) >= self.beam:
                    break
                if c.score > self.eps and _key(c.action) != _key(best.action):
                    a, g = self.refine(ev, c.action, c.score, obs.pitch, H)
                    a = _round_action(a)
                    if not _valid(a):
                        a, g = c.action, c.score
                    if _key(a) in obs.banned or any(_key(a) == _key(f.action) for f in firsts):
                        continue
                    firsts.append(Candidate(a, g, 0.0, dict(c.meta, refined=True, verified_gain=float(g))))
            scored = []
            for i, c in enumerate(firsts):
                iou_seq, n = self._rollout(obs, c, H)
                scored.append((iou_seq - self.lookahead_lambda * n, -i, c, iou_seq, n))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            win = scored[0][2]
            # the greedy choice keeps its place on a near-tie when it carries the mesh's exact
            # numbers (hint or snapped): a voxel-fitted polygon may score a few voxels better
            # against a tessellated circle without being the better program
            g_obj = next(x[0] for x in scored if x[2] is best)
            if (best.meta.get("hint") or best.meta.get("snapped")) and g_obj >= scored[0][0] - 2 * self.eps:
                win = best
            lookahead = [{"label": action_label(s[2].action), "objective": float(s[0]), "iou": float(s[3]),
                          "length": int(s[4])} for s in scored]
            if win is not best:
                verified = [win] + [c for c in verified if c is not win and c is not best] + [best]
                best = win
            best.meta["lookahead"] = lookahead
        if best is None:
            stage = "stop"
            best = Candidate(Action("stop", {}), 0.0, 1.0, {"reason": "no candidate gains more than eps",
                                                             "eps": self.eps})
            verified.insert(0, best)
        else:
            tot = sum(max(c.score, 0.0) for c in verified)
            for c in verified:
                c.confidence = float(min(1.0, max(0.0, c.score / tot))) if tot > 0 else 0.0
        best.meta["stage"] = stage
        cands = [best] + [c for c in verified if c is not best][: self.k - 1]
        dec_ms += (time.perf_counter() - t0) * 1000.0
        self.last_stats = {"executor_calls": ev.calls, "proposals": len(proposals), "hints": H is not None,
                           "fit_cache_hits": self._fit_cache.hits, "fit_cache_misses": self._fit_cache.misses}
        best.meta["executor_calls"] = ev.calls
        return Decision(best, cands, regions, features, {"observe": obs_ms, "decide": dec_ms},
                        label=action_label(best.action))

    def _fillet_candidates(self, obs, ev: GainEvaluator, banned, H: HintIndex | None = None):
        out = []
        filleted = {int(a.params["step"]) for a in obs.program if a.op == "fillet"}
        radii = [m * obs.pitch for m in self.fillet_radii]
        hint_r = {}
        if H is not None:  # partial convex cylinders (rounded corners) give exact radii per axis
            for c in H.cylinders:
                if not c["concave"] and c.get("area_frac", 1.0) < self.hint_min_frac:
                    hint_r.setdefault(int(c["axis"]), set()).add(round(float(c["r"]), 4))
        for i, a in enumerate(obs.program):
            if a.op != "extrude" or a.params["profile"]["type"] not in ("rect", "polygon") or i in filleted:
                continue
            na = PLANE_AXES[a.params["plane"]][2]
            rs = list(radii) + sorted(hint_r.get(na, ()))
            for r in rs:
                act = _round_action(Action("fillet", {"step": i, "r": r}))
                if _key(act) in banned:
                    continue
                g = ev.gain(act)
                out.append(Candidate(act, g, 0.0, {"verified_gain": float(g), "target_step": i}))
        return out
