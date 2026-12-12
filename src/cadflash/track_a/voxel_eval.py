"""Voxel-side work of the Track A search: the gain evaluator and the slab scan.

Moved out of ``search_policy.py`` unchanged at the start of M4 (decision 0055) so that the voxel
work has one file and one owner (package S); ``search_policy`` imports every name from here, and
the old import paths keep working. ``GainEvaluator`` gives the exact voxel IoU after one action;
``scan_slabs`` groups the layers of the residuals into slabs. What each instrumented pass adds to
the work count is defined in ``workcount.py``.
"""
from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from ..core.dsl import Action
from . import labels
from . import workcount as _wc
from .executor import resolve_fillets
from .ops import PLANE_AXES
from .profiles import inside, profile_bounds

__all__ = ["GainEvaluator", "scan_slabs", "fill_holes_planar", "state_of", "child_observation", "change_box",
           "release_states"]

_PLANE_STRUCT = {}
# connected components come from .labels: numpy on small grids, so a cold command on a small
# part does not import scipy.ndimage (about 0.8 s)
_STRUCT2 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)  # generate_binary_structure(2, 1)


def _plane_struct(axis: int) -> np.ndarray:
    if axis not in _PLANE_STRUCT:
        s = np.zeros((3, 3, 3), bool)
        s2 = _STRUCT2
        sl = [slice(None)] * 3
        sl[axis] = 1
        s[tuple(sl)] = s2
        _PLANE_STRUCT[axis] = s
    return _PLANE_STRUCT[axis]


# ---------------------------------------------------------------- gain evaluation

def _grid_key(g: np.ndarray) -> tuple:
    _wc.add(g.size, "scan")  # packed and hashed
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
        st = state_of(obs, create=False)
        if st is not None:  # counts kept per state (M4): the box of the last action, not the grid
            n_cur, self.inter = st.counts()
            self.union = n_cur + _target_count(obs.target) - self.inter
        else:
            n_cur = int(np.count_nonzero(obs.current))
            self.inter = n_cur - int(np.count_nonzero(obs.extra))
            self.union = n_cur + int(np.count_nonzero(obs.target)) - self.inter
            _wc.add(3 * obs.current.size)  # three whole-grid counts
        self.base = self.inter / self.union if self.union else 1.0
        self.calls = 0
        self._moved: dict = {}
        self._focus: dict = {}  # normal axis -> (i0, i1, j0, j1, {kind: prefix (n+1, a, b)})
        self._masks: dict = {}
        self._polys: list = []  # recent sharp polygon masks: (plane, points array, i0, j0, mask)
        # M4 (package S, plan S item 4): a polygon mask derived from a recent one by a vertex move
        # is summed as the parent's sums plus the cells gained minus the cells lost inside the
        # moved window. Integer sums, so the counts are the same as a sum over the whole mask.
        self._parents: dict = {}  # id(mask) -> (mask, parent mask, parent i0, parent j0, window)
        self._psums: dict = {}  # (id(mask), na, k0, k1, kinds) -> (mask, i0, j0, sums)

    # the residuals, read when asked for (a rollout's observation computes them only then)
    missing = property(lambda self: self.obs.missing)
    extra = property(lambda self: self.obs.extra)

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
        _wc.add(2 * len(kinds) * Tb.size)  # per kind: the residual block and its prefix sums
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
                m2 = None
                sharp_poly = prof["type"] == "polygon" and not prof.get("corner_r")
                if sharp_poly:
                    m2 = self._poly_mask(p["plane"], prof, ua, va, i0, i1, j0, j1)
                if m2 is None:
                    m2 = inside(ex.centres[ua][i0:i1 + 1, None], ex.centres[va][None, j0:j1 + 1], prof)
                    _wc.add(m2.size)  # inside test of the profile's box
                if sharp_poly:
                    if len(self._polys) >= 8:
                        self._polys.pop(0)
                    self._polys.append((p["plane"], np.asarray(prof["points"], dtype=np.float64), i0, j0, m2))
                if not m2.any():
                    m2 = None
            if action.op == "extrude":
                if len(self._masks) > 256:
                    self._masks.clear()
                self._masks[id(prof)] = (prof, p["plane"], (i0, j0, m2))
        if m2 is None:
            return None
        return na, k0, k1, i0, j0, m2

    def _poly_mask(self, plane, prof, ua, va, i0, i1, j0, j1):
        """Mask of a sharp polygon from a recent one that differs in one or two vertices (a
        refinement move): only the window around the moved vertices and their neighbours is
        tested again, with the same ``inside`` test, so the mask is identical to a full one. The
        symmetric difference of the two polygons lies in that window."""
        pts = np.asarray(prof["points"], dtype=np.float64)
        n = len(pts)
        for pl, q, pi0, pj0, pm in reversed(self._polys):
            if pl != plane or len(q) != n:
                continue
            moved = np.flatnonzero(np.any(q != pts, axis=1))
            if not 1 <= len(moved) <= 2:
                continue
            idx = np.unique(np.concatenate([moved - 1, moved, moved + 1]) % n)
            w = np.concatenate([q[idx], pts[idx]])
            ex = self.ex
            wi0, wi1 = ex._irange(ua, float(w[:, 0].min()), float(w[:, 0].max()))
            wj0, wj1 = ex._irange(va, float(w[:, 1].min()), float(w[:, 1].max()))
            wi0, wi1 = max(i0, wi0 - 1), min(i1, wi1 + 1)
            wj0, wj1 = max(j0, wj0 - 1), min(j1, wj1 + 1)
            m2 = np.zeros((i1 - i0 + 1, j1 - j0 + 1), bool)
            r0, r1 = max(i0, pi0), min(i1, pi0 + pm.shape[0] - 1)
            c0, c1 = max(j0, pj0), min(j1, pj0 + pm.shape[1] - 1)
            if r1 >= r0 and c1 >= c0:
                m2[r0 - i0:r1 - i0 + 1, c0 - j0:c1 - j0 + 1] = pm[r0 - pi0:r1 - pi0 + 1, c0 - pj0:c1 - pj0 + 1]
            _wc.add(max(0, wi1 - wi0 + 1) * max(0, wj1 - wj0 + 1))  # inside test of the moved window
            if wi1 >= wi0 and wj1 >= wj0:
                m2[wi0 - i0:wi1 - i0 + 1, wj0 - j0:wj1 - j0 + 1] = inside(
                    ex.centres[ua][wi0:wi1 + 1, None], ex.centres[va][None, wj0:wj1 + 1], prof)
            if len(self._parents) > 64:
                self._parents.clear()
            self._parents[id(m2)] = (m2, pm, pi0, pj0, (wi0, wi1, wj0, wj1))
            return m2
        return None

    def _sums(self, na, kinds, k0, k1, i0, j0, m2) -> list[int]:
        rec = self._parents.get(id(m2))
        if rec is not None and rec[0] is m2:
            out = self._delta_sums(rec, na, kinds, k0, k1, i0, j0)
            if out is not None:
                self._keep_sums(m2, na, kinds, k0, k1, i0, j0, out)
                return out
        out = self._sums_(na, kinds, k0, k1, i0, j0, m2)
        if any(e[4] is m2 for e in self._polys):
            self._keep_sums(m2, na, kinds, k0, k1, i0, j0, out)
        return out

    def _keep_sums(self, m2, na, kinds, k0, k1, i0, j0, out) -> None:
        if len(self._psums) > 256:
            self._psums.clear()
        self._psums[(id(m2), na, k0, k1, kinds)] = (m2, i0, j0, tuple(out))

    def _covered(self, na, kinds, i0, i1, j0, j1) -> bool:
        f = self._focus.get(na)
        return (f is not None and f[0] <= i0 and i1 <= f[1] and f[2] <= j0 and j1 <= f[3]
                and all(k in f[4] for k in kinds))

    def _delta_sums(self, rec, na, kinds, k0, k1, i0, j0):
        """Sums of a mask derived from its parent by a vertex move (see ``_poly_mask``): the
        parent's sums plus the cells gained and minus the cells lost inside the moved window.
        None when the parent's sums are not kept or the whole mask is cheaper."""
        m2, pm, pi0, pj0, (wi0, wi1, wj0, wj1) = rec
        ps = self._psums.get((id(pm), na, k0, k1, kinds))
        if ps is None or ps[0] is not pm or ps[1] != pi0 or ps[2] != pj0:
            return None
        a, b = m2.shape
        i1, j1 = i0 + a - 1, j0 + b - 1
        # the parent's cells outside the window are the mask's cells outside it only when none of
        # them lies outside the mask's box (the window is clipped to that box)
        inner = pi0 >= i0 and pi0 + pm.shape[0] - 1 <= i1 and pj0 >= j0 and pj0 + pm.shape[1] - 1 <= j1
        ha, hb = max(0, wi1 - wi0 + 1), max(0, wj1 - wj0 + 1)
        nk = len(kinds)
        full = nk * a * b * (1 if self._covered(na, kinds, i0, i1, j0, j1) else k1 - k0 + 1)
        delta = (0 if inner else pm.size) + 3 * ha * hb + 2 * nk * ha * hb * (
            1 if self._covered(na, kinds, wi0, wi1, wj0, wj1) else k1 - k0 + 1)
        if delta >= full:
            return None
        if not inner:
            _wc.add(pm.size)  # the parent's cells inside the mask's box against all of them
            r0, r1 = max(i0, pi0), min(i1, pi0 + pm.shape[0] - 1)
            c0, c1 = max(j0, pj0), min(j1, pj0 + pm.shape[1] - 1)
            n_in = int(np.count_nonzero(pm[r0 - pi0:r1 - pi0 + 1, c0 - pj0:c1 - pj0 + 1])) if (
                r1 >= r0 and c1 >= c0) else 0
            if n_in != int(np.count_nonzero(pm)):
                return None
        if ha == 0 or hb == 0:
            return list(ps[3])
        _wc.add(3 * ha * hb)  # the moved window: the parent's cells, the cells gained and lost
        nw = m2[wi0 - i0:wi1 - i0 + 1, wj0 - j0:wj1 - j0 + 1]
        ow = np.zeros((ha, hb), bool)
        r0, r1 = max(wi0, pi0), min(wi1, pi0 + pm.shape[0] - 1)
        c0, c1 = max(wj0, pj0), min(wj1, pj0 + pm.shape[1] - 1)
        if r1 >= r0 and c1 >= c0:
            ow[r0 - wi0:r1 - wi0 + 1, c0 - wj0:c1 - wj0 + 1] = pm[r0 - pi0:r1 - pi0 + 1, c0 - pj0:c1 - pj0 + 1]
        gained = nw & ~ow
        lost = ow & ~nw
        out = list(ps[3])
        if gained.any():
            out = [x + y for x, y in zip(out, self._sums_(na, kinds, k0, k1, wi0, wj0, gained))]
        if lost.any():
            out = [x - y for x, y in zip(out, self._sums_(na, kinds, k0, k1, wi0, wj0, lost))]
        return out

    def _sums_(self, na, kinds, k0, k1, i0, j0, m2) -> list[int]:
        a, b = m2.shape
        f = self._focus.get(na)
        if (f is not None and f[0] <= i0 and i0 + a - 1 <= f[1] and f[2] <= j0 and j0 + b - 1 <= f[3]
                and all(k in f[4] for k in kinds)):
            pre = f[4]
            _wc.add(len(kinds) * a * b)  # one masked layer difference per kind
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
        _wc.add(len(kinds) * (k1 - k0 + 1) * a * b)  # the box, once per kind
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
        _wc.tick("gain_evaluations")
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
        _wc.add((len(prog) + 4) * g.size)  # window replay and four counts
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
    _wc.add(2 * grid.size, "scan")  # labelling and the fill lookup
    lab, n = labels.label(bg, axes=[a for a in range(3) if a != axis])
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


def _fill_cached(grid: np.ndarray, axis: int, key, cache: dict | None) -> np.ndarray:
    """``fill_holes_planar(grid, axis)``, recomputed only on the layers that changed since the
    last call with the same ``key`` and shape (layers are filled independently, so the result is
    the same as a full fill)."""
    if cache is None:
        return fill_holes_planar(grid, axis)
    hit = cache.get(key)
    if hit is not None and hit[0].shape == grid.shape:
        prev, filled = hit
        _wc.add(grid.size, "scan")  # comparison with the cached grid
        others = tuple(a for a in range(3) if a != axis)
        changed = np.flatnonzero(np.any(prev != grid, axis=others))
        if len(changed) == 0:
            return filled
        if len(changed) < 0.5 * grid.shape[axis]:
            out = filled.copy()
            sub = fill_holes_planar(np.take(grid, changed, axis=axis), axis)
            idx = [slice(None)] * 3
            idx[axis] = changed
            out[tuple(idx)] = sub
            cache[key] = (grid.copy(), out)
            return out
    out = fill_holes_planar(grid, axis)
    cache[key] = (grid.copy(), out)
    return out


def _scan_source(full: np.ndarray, source: str, min_area: int, thr: float, ext_cov: float,
                 ext_spill: float = 0.05, max_slabs: int = 16, fill_cache: dict | None = None):
    """The ``max_slabs`` largest slabs of one residual (unsorted)."""
    slabs = []
    _wc.add(full.size, "scan")
    if np.count_nonzero(full) < min_area:
        return slabs
    nzx = [np.flatnonzero(np.any(full, axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
    lo = [int(v[0]) for v in nzx]
    hi = [int(v[-1]) + 1 for v in nzx]
    grid = full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    _wc.add(3 * full.size, "scan")  # extent along the three axes
    ranges = []
    for axis in (2, 1, 0):
        others = [a for a in range(3) if a != axis]
        variants = [("raw", grid)]
        if source == "missing":
            filled = _fill_cached(grid, axis, ("fill", source, axis, tuple(lo), tuple(hi)), fill_cache)
            if np.count_nonzero(filled) != np.count_nonzero(grid):
                variants.append(("filled", filled))
        # layer-major contiguous copies: every later reduction runs over contiguous memory
        Graw = np.ascontiguousarray(np.moveaxis(grid, axis, 0))
        Gfill = np.ascontiguousarray(np.moveaxis(variants[1][1], axis, 0)) if len(variants) > 1 else None
        area_raw = np.count_nonzero(Graw.reshape(Graw.shape[0], -1), axis=1)
        # per variant: layer-major copy, layer areas, layer similarity; two more counts when filled
        _wc.add((3 if Gfill is None else 8) * grid.size, "scan")
        for variant, G in (("raw", Graw),) + ((("filled", Gfill),) if Gfill is not None else ()):
            area = area_raw if G is Graw else np.count_nonzero(G.reshape(G.shape[0], -1), axis=1)
            for k0, k1 in _group_layers(G, min_area, thr, area):
                # the slab's volume is the residual it holds: enclosed holes of a filled section
                # are not residual
                ranges.append((int(area_raw[k0:k1 + 1].sum()), axis, variant, k0, k1, G, area, Graw, Gfill, others))
    # cross-sections only for the largest slabs (scan_slabs keeps max_slabs of them anyway)
    ranges.sort(key=lambda r: -r[0])
    for volume, axis, variant, k0, k1, G, area, Graw, Gfill, others in ranges[:max_slabs]:
        nl = k1 - k0 + 1
        if nl == 1:
            rep_c = G[k0]
        else:  # majority of the slab's layers (same as mean >= 0.5)
            rep_c = G[k0:k1 + 1].sum(0, dtype=np.int16) * 2 >= nl
        rep_area = int(np.count_nonzero(rep_c))
        _wc.add((nl + 1) * rep_c.size * (1 if Gfill is None else 2), "scan")  # majority section, fill counts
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
                _wc.add(2 * Gk.size, "scan")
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
               cache: dict | None = None, incremental: bool = False):
    """Return a list of slab dicts (region + representative cross-section), largest first.
    ``cache`` (optional dict) memoises the per-residual scan by content. ``incremental`` (M4):
    when the observation qualifies (``state_of``), the scan is derived from the state it came
    from and reads only the box of the action between the two; the slabs are the same."""
    if incremental and min_area >= 1:
        st = state_of(obs)
        if st is not None:
            out = []
            for source in ("missing", "extra"):
                out.extend(_slabs_of_state(st, source, min_area, thr, ext_cov, max_slabs=max_slabs))
            out = sorted(out, key=lambda s: -s["volume"])
            return out[:max_slabs]
    slabs = []
    for source, full in (("missing", obs.missing), ("extra", obs.extra)):
        if cache is not None:
            key = (source, min_area, thr, ext_cov, max_slabs) + _grid_key(full)
            hit = cache.get(key)
            if hit is None:
                fills = cache.setdefault("fills", {})
                hit = _scan_source(full, source, min_area, thr, ext_cov, max_slabs=max_slabs, fill_cache=fills)
                if len(fills) > 12:
                    fills.clear()
                if len(cache) > 64:
                    cache.clear()
                cache[key] = hit
            slabs.extend(hit)
        else:
            slabs.extend(_scan_source(full, source, min_area, thr, ext_cov, max_slabs=max_slabs))
    slabs = sorted(slabs, key=lambda s: -s["volume"])
    return slabs[:max_slabs]


# ---------------------------------------------------------------- states (M4, package S)
#
# A *state* is one grid of the program (an observation's ``current``) with what the search reads
# from it: the voxel counts, the layer areas and layer intersections of the two residuals along
# the three axes, the hole-filled layers of the missing residual, and the projections of the
# through scan. A state is derived from the state of the program one action shorter: the two
# grids differ only inside the box of that action, so only that box is read, and the slabs, the
# counts and the projections are the same as from a full read (tests/track_a/test_speed_m4.py).
#
# Which observations qualify: ``target`` and ``current`` are read-only boolean grids, and the
# observation has an executor and a program whose grid ``current`` is (the environment's and the
# rollouts' observations; their residuals are ``target & ~current`` and ``current & ~target``).
# The registry holds a few states per kind and is keyed by the identity of ``current`` (it holds
# the array, so the identity stays unique). Every voxel read is counted (decision 0057 item 5).

_MAX_ANCHORS = 3  # states of observations of the environment
_MAX_ROLLS = 6  # states of the hypothetical observations of rollouts
_anchors: OrderedDict = OrderedDict()
_rolls: OrderedDict = OrderedDict()
_targets: OrderedDict = OrderedDict()  # id(target) -> (target, voxel count)


def release_states() -> None:
    """Drop every kept state (they are also dropped as newer ones arrive)."""
    _anchors.clear()
    _rolls.clear()
    _targets.clear()


def _target_count(target: np.ndarray) -> int:
    hit = _targets.get(id(target))
    if hit is not None and hit[0] is target:
        return hit[1]
    n = int(np.count_nonzero(target))
    _wc.add(target.size)  # one count of the target, kept while the target is read-only
    if not target.flags.writeable:
        _targets[id(target)] = (target, n)
        while len(_targets) > 4:
            _targets.popitem(last=False)
    return n


def _eligible(obs) -> bool:
    t = getattr(obs, "target", None)
    c = getattr(obs, "current", None)
    return (isinstance(t, np.ndarray) and isinstance(c, np.ndarray) and t.dtype == np.bool_
            and c.dtype == np.bool_ and t.ndim == 3 and t.shape == c.shape
            and not t.flags.writeable and not c.flags.writeable
            and getattr(obs, "executor", None) is not None and isinstance(getattr(obs, "program", None), list))


def _keys(program) -> tuple:
    return tuple(a.key() for a in program)


def change_box(executor, program) -> tuple | None:
    """Slices (x, y, z) of the box outside which the grid of ``program`` equals the grid of
    ``program[:-1]``: the box of the last action's solid (for a fillet, the box of the extrude
    it rounds). ``()`` when the action changes nothing, None when that is not known."""
    if not program:
        return None
    a = program[-1]
    op = getattr(a, "op", None)
    if op == "stop":
        return ()
    try:
        if op == "fillet":
            eff = resolve_fillets(list(program))
            a = eff[int(a.params["step"])]
            if a is None or a.op != "extrude":
                return None
            op = "extrude"
        if op not in ("extrude", "hole"):
            return None
        p = a.params
        ua, va, na = PLANE_AXES[p["plane"]]
        if op == "extrude":
            prof = p["profile"]
            z0, z1 = float(p["z0"]), float(p["z1"])
        else:
            prof = {"type": "circle", "cx": p["cx"], "cy": p["cy"], "r": p["r"]}
            z0 = -math.inf if p.get("z0") is None else float(p["z0"])
            z1 = math.inf if p.get("z1") is None else float(p["z1"])
        umin, vmin, umax, vmax = profile_bounds(prof)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    i0, i1 = executor._irange(ua, umin, umax)
    j0, j1 = executor._irange(va, vmin, vmax)
    k0, k1 = executor._irange(na, z0, z1)
    if i1 < i0 or j1 < j0 or k1 < k0:
        return ()
    sl = [None, None, None]
    sl[ua], sl[va], sl[na] = slice(i0, i1 + 1), slice(j0, j1 + 1), slice(k0, k1 + 1)
    return tuple(sl)


class _Inc:
    """Per-axis layer data of one residual of one state."""

    __slots__ = ("area", "inter", "total", "lo", "hi", "fill", "farea", "finter", "ftotal", "memo")

    def __init__(self, area, inter, fill=None, farea=None, finter=None):
        self.area = area  # per axis: voxels per layer (int64, full length)
        self.inter = inter  # per axis: voxels shared by layers k and k + 1
        self.total = int(area[0].sum())
        lo, hi = [0, 0, 0], [0, 0, 0]
        if self.total:
            for ax in range(3):
                nz = np.flatnonzero(area[ax])
                lo[ax], hi[ax] = int(nz[0]), int(nz[-1]) + 1
        self.lo, self.hi = lo, hi  # the residual's bounding box (the crop of the phase 0 scan)
        self.fill = fill  # missing only: per axis a list of filled layers (full plane), None = no hole
        self.farea = farea
        self.finter = finter
        self.ftotal = None if farea is None else [int(f.sum()) for f in farea]
        self.memo: dict = {}


class _State:
    """One grid of the program and what the search reads from it (see above)."""

    def __init__(self, target, current, executor, prog: tuple, res: dict | None = None, parent=None, box=None):
        self.target = target
        self.current = current
        self.executor = executor
        self.prog = prog
        self.res = dict(res or {})  # source -> residual grid, when the observation has it
        self.parent = parent if box is not None else None  # state one action shorter (or equal)
        self.box = box if parent is not None else None
        self._counts = None
        self._inc: dict = {}
        self._proj = None

    # -- reading the residuals
    def res_box(self, source: str, sl):
        """``(residual[sl], extra cells read)``: a view when the residual exists, else computed
        from the two grids (one more pass)."""
        a = self.res.get(source)
        if a is not None:
            return a[sl], 0
        T, C = self.target[sl], self.current[sl]
        r = T & ~C if source == "missing" else C & ~T
        return r, r.size

    def res_full(self, source: str):
        a = self.res.get(source)
        if a is None:
            a, x = self.res_box(source, (slice(None),) * 3)
            _wc.add(x, "scan")
            self.res[source] = a
        return a

    def _derived(self) -> bool:
        return self.parent is not None and self.box is not None

    def _release(self) -> None:
        if (self.parent is not None and self._counts is not None and self._proj is not None
                and "missing" in self._inc and "extra" in self._inc):
            self.parent = None

    # -- voxel counts: (voxels of the grid, voxels shared with the target)
    def counts(self) -> tuple[int, int]:
        if self._counts is None:
            if self._derived():
                n, i = self.parent.counts()
                if self.box:
                    T = self.target[self.box]
                    old, new = self.parent.current[self.box], self.current[self.box]
                    _wc.add(6 * T.size)  # two counts of the box and two intersections with the target
                    n += int(np.count_nonzero(new)) - int(np.count_nonzero(old))
                    i += int(np.count_nonzero(new & T)) - int(np.count_nonzero(old & T))
                self._counts = (n, i)
            else:
                C = self.current
                _wc.add(3 * C.size)  # a count and an intersection with the target
                self._counts = (int(np.count_nonzero(C)), int(np.count_nonzero(C & self.target)))
            self._release()
        return self._counts

    # -- per-axis layer data of a residual
    def inc(self, source: str) -> _Inc:
        d = self._inc.get(source)
        if d is None:
            if self._derived():
                pd = self.parent.inc(source)
                d = _inc_update(pd, self.parent, self, source) if self.box else pd
            else:
                d = _inc_full(self, source)
            self._inc[source] = d
            self._release()
        return d

    # -- projections of the through scan: per axis (extra voxels, current voxels) per column
    def proj(self) -> dict:
        if self._proj is None:
            if self._derived():
                pp = self.parent.proj()
                if not self.box:
                    self._proj = pp
                else:
                    B = self.box
                    oE, x1 = self.parent.res_box("extra", B)
                    nE, x2 = self.res_box("extra", B)
                    oC, nC = self.parent.current[B], self.current[B]
                    out = {}
                    planes = 0
                    for ax in range(3):
                        E, Cc = pp[ax]
                        E, Cc = E.copy(), Cc.copy()
                        planes += E.size + Cc.size
                        rect = tuple(b for i, b in enumerate(B) if i != ax)
                        E[rect] += np.count_nonzero(nE, axis=ax) - np.count_nonzero(oE, axis=ax)
                        Cc[rect] += np.count_nonzero(nC, axis=ax) - np.count_nonzero(oC, axis=ax)
                        out[ax] = (E, Cc)
                    # per axis: four column counts of the box; the two projections copied
                    _wc.add(12 * nE.size + x1 + x2 + planes, "scan")
                    self._proj = out
            else:
                ex = self.res_full("extra")
                cur = self.current
                self._proj = {ax: (np.count_nonzero(ex, axis=ax), np.count_nonzero(cur, axis=ax)) for ax in range(3)}
                _wc.add(6 * ex.size, "scan")  # two projections per axis (as phase 0)
            self._release()
        return self._proj


def _put(reg: OrderedDict, st: _State, n: int) -> None:
    reg[id(st.current)] = st
    reg.move_to_end(id(st.current))
    while len(reg) > n:
        reg.popitem(last=False)


def _find(c):
    for reg in (_anchors, _rolls):
        st = reg.get(id(c))
        if st is not None and st.current is c:
            reg.move_to_end(id(c))
            return st
    return None


def _by_prog(target, executor, prog: tuple):
    for reg in (_rolls, _anchors):
        for st in reversed(list(reg.values())):
            if st.target is target and st.executor is executor and st.prog == prog:
                return st
    return None


def state_of(obs, create: bool = True):
    """The state of ``obs`` (registered when ``create``), or None when it does not qualify."""
    if not _eligible(obs):
        return None
    st = _find(obs.current)
    if st is not None:
        return st if st.target is obs.target and st.executor is obs.executor else None
    if not create:
        return None
    prog = _keys(obs.program)
    res = {} if getattr(type(obs), "lazy_residuals", False) else {"missing": obs.missing, "extra": obs.extra}
    same = _by_prog(obs.target, obs.executor, prog)
    if same is not None:  # another grid of the same program: the same voxels
        st = _State(obs.target, obs.current, obs.executor, prog, res, parent=same, box=())
    else:
        par = _by_prog(obs.target, obs.executor, prog[:-1]) if prog else None
        box = change_box(obs.executor, obs.program) if par is not None else None
        st = _State(obs.target, obs.current, obs.executor, prog, res, parent=par, box=box)
    _put(_anchors, st, _MAX_ANCHORS)
    return st


_LAZY_CLS = None


def _lazy_observation_class():
    """``env.Observation`` whose residuals are computed when first read (and counted then)."""
    global _LAZY_CLS
    if _LAZY_CLS is None:
        from .env import Observation

        def residual(name):
            def get(self):
                v = self.__dict__.get("_" + name)
                if v is None:
                    T, C = self.target, self.current
                    v = T & ~C if name == "missing" else C & ~T
                    v.flags.writeable = False
                    _wc.add(v.size)  # the residual of a hypothetical state
                    self.__dict__["_" + name] = v
                return v

            def put(self, v):
                self.__dict__["_" + name] = v

            return property(get, put)

        class RolloutObservation(Observation):
            lazy_residuals = True
            missing = residual("missing")
            extra = residual("extra")

        _LAZY_CLS = RolloutObservation
    return _LAZY_CLS


def child_observation(obs, program: list, grid: np.ndarray):
    """The observation of ``program`` (``obs.program`` plus one action) whose grid is ``grid``,
    derived from the state of ``obs``: counts from the action's box, residuals computed only when
    read. None when ``obs`` does not qualify (the caller then builds it in full)."""
    P = state_of(obs)
    if P is None or len(program) != len(obs.program) + 1 or any(a is not b for a, b in zip(program, obs.program)):
        return None
    box = change_box(obs.executor, program)
    if box is None or grid.shape != obs.target.shape or grid.dtype != np.bool_:
        return None
    grid.flags.writeable = False
    st = _State(obs.target, grid, obs.executor, P.prog + (program[-1].key(),), parent=P, box=box)
    _put(_rolls, st, _MAX_ROLLS)
    n_cur, inter = st.counts()
    union = n_cur + _target_count(obs.target) - inter
    return _lazy_observation_class()(
        target=obs.target, current=grid, missing=None, extra=None, program=list(program), step=obs.step + 1,
        banned=set(obs.banned), origin=obs.origin, pitch=obs.pitch, executor=obs.executor,
        iou=inter / union if union else 1.0, union_voxels=union,
        extra_info=dict(getattr(obs, "extra_info", None) or {}),
    )


def _inc_full(st: _State, source: str) -> _Inc:
    R = st.res_full(source)
    shape = R.shape
    area = [np.count_nonzero(R, axis=tuple(a for a in range(3) if a != ax)).astype(np.int64) for ax in range(3)]
    _wc.add(3 * R.size, "scan")  # layer areas along the three axes (they give the extent too)
    inter = [np.zeros(max(0, n - 1), np.int64) for n in shape]
    tmp = _Inc(area, inter)
    lo, hi = tmp.lo, tmp.hi
    crop = R[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if tmp.total:
        for ax in range(3):
            G = np.moveaxis(crop, ax, 0)
            if G.shape[0] > 1:
                inter[ax][lo[ax]:hi[ax] - 1] = np.count_nonzero(G[:-1] & G[1:], axis=(1, 2))
        _wc.add(3 * crop.size, "scan")  # layer similarity along the three axes
    if source != "missing":
        return _Inc(area, inter)
    fill, farea, finter = [], [], []
    for ax in range(3):
        others = [a for a in range(3) if a != ax]
        lays = [None] * shape[ax]
        fa, fi = area[ax].copy(), inter[ax].copy()
        if tmp.total:
            F = fill_holes_planar(crop, ax)
            Fm = np.moveaxis(F, ax, 0)
            fac = np.count_nonzero(Fm, axis=(1, 2))
            fa[lo[ax]:hi[ax]] = fac
            if Fm.shape[0] > 1:
                fi[lo[ax]:hi[ax] - 1] = np.count_nonzero(Fm[:-1] & Fm[1:], axis=(1, 2))
            rect = (slice(lo[others[0]], hi[others[0]]), slice(lo[others[1]], hi[others[1]]))
            plane = (shape[others[0]], shape[others[1]])
            stored = 0
            for kc in np.flatnonzero(fac != area[ax][lo[ax]:hi[ax]]):
                L = np.zeros(plane, bool)
                L[rect] = Fm[kc]
                lays[lo[ax] + int(kc)] = L
                stored += Fm[kc].size
            _wc.add(2 * crop.size + stored, "scan")  # filled areas and similarity; layers with holes kept
        fill.append(lays)
        farea.append(fa)
        finter.append(fi)
    return _Inc(area, inter, fill, farea, finter)


def _inc_update(pd: _Inc, P: _State, st: _State, source: str) -> _Inc:
    """``pd`` (of the parent ``P``) updated to ``st``, whose residual differs only in ``st.box``."""
    B = st.box
    shape = st.target.shape
    E = tuple(slice(max(0, b.start - 1), min(n, b.stop + 1)) for b, n in zip(B, shape))
    old, x1 = P.res_box(source, E)
    new, x2 = st.res_box(source, E)
    area = [a.copy() for a in pd.area]
    inter = [a.copy() for a in pd.inter]
    for ax in range(3):
        others = tuple(a for a in range(3) if a != ax)
        area[ax][E[ax]] += np.count_nonzero(new, axis=others) - np.count_nonzero(old, axis=others)
        if new.shape[ax] > 1:
            nm, om = np.moveaxis(new, ax, 0), np.moveaxis(old, ax, 0)
            inter[ax][E[ax].start:E[ax].stop - 1] += (np.count_nonzero(nm[:-1] & nm[1:], axis=(1, 2))
                                                      - np.count_nonzero(om[:-1] & om[1:], axis=(1, 2)))
    # per axis: areas and similarity of the old and the new box (the box grown by one layer)
    _wc.add(12 * new.size + x1 + x2, "scan")
    if pd.fill is None:
        return _Inc(area, inter)
    tmp = _Inc(area, inter)
    lo, hi = tmp.lo, tmp.hi
    fill, farea, finter = [], [], []
    for ax in range(3):
        others = [a for a in range(3) if a != ax]
        n = shape[ax]
        lays = list(pd.fill[ax])
        fa, fi = pd.farea[ax].copy(), pd.finter[ax].copy()
        K0, K1 = B[ax].start, B[ax].stop  # the layers that changed
        for k in range(K0, K1):
            lays[k] = None
            fa[k] = area[ax][k]
        if not tmp.total:
            fi[:] = 0
            fill.append(lays)
            farea.append(fa)
            finter.append(fi)
            continue
        rect = (slice(lo[others[0]], hi[others[0]]), slice(lo[others[1]], hi[others[1]]))
        plane = (shape[others[0]], shape[others[1]])
        live = [k for k in range(K0, K1) if area[ax][k] > 0]
        if live:
            a0, a1 = live[0], live[-1] + 1
            sl = [None, None, None]
            sl[ax], sl[others[0]], sl[others[1]] = slice(a0, a1), rect[0], rect[1]
            sub, x = st.res_box(source, tuple(sl))
            F = np.moveaxis(fill_holes_planar(sub, ax), ax, 0)
            fac = np.count_nonzero(F, axis=(1, 2))
            stored = 0
            for j, k in enumerate(range(a0, a1)):
                fa[k] = fac[j]
                if fac[j] != area[ax][k]:
                    L = np.zeros(plane, bool)
                    L[rect] = F[j]
                    lays[k] = L
                    stored += F[j].size
            _wc.add(sub.size + x + stored, "scan")  # filled areas; layers with holes kept
        b0, b1 = max(K0 - 1, 0), min(K1, n - 1)  # pairs (k, k + 1) that touch a changed layer
        if b1 > b0:
            sl = [None, None, None]
            sl[ax], sl[others[0]], sl[others[1]] = slice(b0, b1 + 1), rect[0], rect[1]
            blk, x = st.res_box(source, tuple(sl))
            blk = np.array(np.moveaxis(blk, ax, 0))
            for j, k in enumerate(range(b0, b1 + 1)):
                if lays[k] is not None:
                    blk[j] = lays[k][rect]
            fi[b0:b1] = np.count_nonzero(blk[:-1] & blk[1:], axis=(1, 2))
            _wc.add(3 * blk.size + x, "scan")  # the filled layers copied; their similarity
        fill.append(lays)
        farea.append(fa)
        finter.append(fi)
    return _Inc(area, inter, fill, farea, finter)


def _group_counts(area: np.ndarray, inter: np.ndarray, min_area: int, thr: float):
    """``_group_layers`` from the layer areas and the voxels shared by neighbouring layers."""
    if len(area) > 1:
        union = area[:-1] + area[1:] - inter
        sim = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    else:
        sim = np.zeros(0)
    slabs = []
    k, n = 0, len(area)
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


def _slabs_of_state(st: _State, source: str, min_area: int, thr: float, ext_cov: float, ext_spill: float = 0.05,
                    max_slabs: int = 16):
    """``_scan_source`` of the state's residual: the same slabs, from the per-axis layer data."""
    inc = st.inc(source)
    key = ("slabs", min_area, thr, ext_cov, ext_spill, max_slabs)
    hit = inc.memo.get(key)
    if hit is not None:
        return hit
    slabs = []
    if inc.total < min_area:
        inc.memo[key] = slabs
        return slabs
    lo, hi = inc.lo, inc.hi
    ranges = []
    for axis in (2, 1, 0):
        others = [a for a in range(3) if a != axis]
        has_fill = inc.fill is not None and inc.ftotal[axis] != inc.total
        area_raw = inc.area[axis][lo[axis]:hi[axis]]
        variants = [("raw", area_raw, inc.inter[axis][lo[axis]:hi[axis] - 1])]
        if has_fill:
            variants.append(("filled", inc.farea[axis][lo[axis]:hi[axis]], inc.finter[axis][lo[axis]:hi[axis] - 1]))
        for variant, area, inter in variants:
            for k0, k1 in _group_counts(area, inter, min_area, thr):
                ranges.append((int(area_raw[k0:k1 + 1].sum()), axis, variant, k0, k1, area, has_fill, others))
    ranges.sort(key=lambda r: -r[0])
    for volume, axis, variant, k0, k1, area, has_fill, others in ranges[:max_slabs]:
        skey = ("slab", axis, variant, k0, k1, min_area, ext_cov, ext_spill)
        if skey not in inc.memo:
            inc.memo[skey] = _slab_of(st, inc, source, volume, axis, variant, k0, k1, area, has_fill, others,
                                      min_area, ext_cov, ext_spill)
        s = inc.memo[skey]
        if s is not None:
            slabs.append(s)
    inc.memo[key] = slabs
    return slabs


def _slab_of(st, inc, source, volume, axis, variant, k0, k1, area, has_fill, others, min_area, ext_cov, ext_spill):
    """One slab of ``_scan_source`` (indices ``k0``, ``k1`` relative to the residual's box)."""
    lo, hi = inc.lo, inc.hi
    o0, o1 = others
    rect = (slice(lo[o0], hi[o0]), slice(lo[o1], hi[o1]))
    nl = k1 - k0 + 1
    sl = [None, None, None]
    sl[axis], sl[o0], sl[o1] = slice(lo[axis] + k0, lo[axis] + k1 + 1), rect[0], rect[1]
    r, read = st.res_box(source, tuple(sl))
    Graw = np.moveaxis(r, axis, 0)
    Gfill = None
    if has_fill:
        Gfill = np.array(Graw)
        read += Gfill.size  # the slab's layers copied, the filled ones put in
        for j in range(nl):
            L = inc.fill[axis][lo[axis] + k0 + j]
            if L is not None:
                Gfill[j] = L[rect]
    G = Graw if variant == "raw" else Gfill
    if nl == 1:
        rep_c = G[0]
    else:  # majority of the slab's layers (same as mean >= 0.5)
        rep_c = G.sum(0, dtype=np.int16) * 2 >= nl
    rep_area = int(np.count_nonzero(rep_c))
    _wc.add((nl + 1) * rep_c.size * (1 if Gfill is None else 2) + read, "scan")  # majority section, fill counts
    if rep_area < min_area:
        return None
    rep = np.zeros((st.target.shape[o0], st.target.shape[o1]), bool)
    rep[rect] = rep_c
    ra = np.flatnonzero(rep_c.any(1))
    rb = np.flatnonzero(rep_c.any(0))
    a0, a1, b0, b1 = ra[0], ra[-1], rb[0], rb[-1]
    fill = None
    if Gfill is not None:  # per pixel: how many of the slab's layers have an enclosed hole there
        fc = (Gfill & ~Graw).sum(0, dtype=np.int32)
        fill = np.zeros(rep.shape, np.int32)
        fill[rect] = fc
    k0e, k1e = k0, k1
    nlay = hi[axis] - lo[axis]
    if rep_area:
        ca, cb = hi[o0] - lo[o0], hi[o1] - lo[o1]
        bx = (slice(max(0, a0 - 1), min(ca, a1 + 2)), slice(max(0, b0 - 1), min(cb, b1 + 2)))
        rep_b = rep_c[bx]
        lsl = [None, None, None]
        lsl[o0] = slice(lo[o0] + bx[0].start, lo[o0] + bx[0].stop)
        lsl[o1] = slice(lo[o1] + bx[1].start, lo[o1] + bx[1].stop)

        def ok(k):
            if area[k] < ext_cov * rep_area:  # cannot cover enough of the cross-section
                return False
            x = 0
            L = inc.fill[axis][lo[axis] + k] if variant == "filled" else None
            if L is not None:
                Gk = L[lsl[o0], lsl[o1]]
            else:
                lsl[axis] = slice(lo[axis] + k, lo[axis] + k + 1)
                g, x = st.res_box(source, tuple(lsl))
                Gk = np.moveaxis(g, axis, 0)[0]
            _wc.add(2 * Gk.size + x, "scan")
            inter = int(np.count_nonzero(Gk & rep_b))
            return inter >= ext_cov * rep_area and int(np.count_nonzero(Gk)) - inter <= ext_spill * rep_area

        while k0e > 0 and ok(k0e - 1):
            k0e -= 1
        while k1e + 1 < nlay and ok(k1e + 1):
            k1e += 1
    return {
        "axis": axis, "k0": int(k0) + lo[axis], "k1": int(k1) + lo[axis], "source": source,
        "variant": variant, "rep": rep, "fill": fill,
        "bbox2": (int(a0) + lo[o0], int(b0) + lo[o1], int(a1) + lo[o0], int(b1) + lo[o1]),
        "volume": volume, "k0e": int(k0e) + lo[axis], "k1e": int(k1e) + lo[axis], "rep_area": rep_area,
    }
