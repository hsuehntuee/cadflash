"""GreedyResidualPolicy: the non-learned Track A search (SPEC section 3.2; M1, extended in M2).

Per decision:
1. scan: for each axis and for the ``missing`` and ``extra`` residuals, group consecutive
   layers whose cross-sections match (2D IoU >= 0.95) into slabs. For ``missing`` the same is
   also done on hole-filled cross-sections, so a plate with holes is seen as one outline. Each
   slab also gets an *extended* range: the neighbouring layers that still cover >= 85% of its
   cross-section and add < 5% outside it. Slab volumes and proposal priors count residual voxels
   only (the enclosed holes of a filled cross-section are not residual), so a thin filled ring at
   a fine resolution cannot crowd out the real features. Scans are cached per residual (content
   hash), components and fits per cross-section, and components are fitted lazily in order of an
   upper bound of their prior.
2. detect: label the components of each slab's majority cross-section and fit a circle, an
   axis-aligned rect (also with rounded corners), a PCA-rotated rect, a convex polygon and a
   concave contour polygon (``track_a.fitting``). Fit score = 2D IoU of the rasterised fit.
3. propose: missing -> extrude add; extra -> extrude cut, or a through hole when the fit is a
   circle and the target has nothing in the circle's footprint outside the slab. With mesh hints
   (decision 0008; ``hints=`` or ``obs.extra_info["mesh_hints"]``) every proposal also gets a
   snapped twin (slab ends and edges moved to the nearest hint plane, polygon edges to hint lines
   with their vertices re-intersected, circles and corner radii to hint cylinders), and the hints
   propose on their own: one hole per hint cylinder over its full extent first (a hole through a
   crossing hole is one hole), per-band cuts, convex bosses, and thin plates, ribs and slots
   between two opposite-facing hint planes closer than about two voxels (``walls``).
   No candidate has a dimension below ``min_feature`` (decision 0026).
4. verify: candidates are measured by their exact voxel IoU gain (``GainEvaluator``) in order of
   prior, a chunk at a time; verification stops after the first chunk that holds an acceptable
   candidate, otherwise the rest are verified (and, if needed, the components the prior bound
   skipped). A ``ranker`` (contract K7) only orders the measurements inside a chunk. Ordering rule: among candidates whose gain is at least
   0.4 x the best gain, prefer adds before cuts, then clean ones, then the gain discounted by the
   share of wrong voxels; near-ties go to the simpler action.
5. refine: coordinate descent on the chosen action's numbers in steps of 1, 1/2 and 1/4 pitch.
6. exact judge: when the target mesh is known (``obs.extra_info["mesh"]``, or the mesh the hints
   were read from, ``mesh_hints.hint_source``) and manifold3d is installed, the best few
   candidates and every hint candidate are re-scored by their exact volume IoU gain against the
   mesh, each in its refined form and landed on the hints (``_Judge``: incremental booleans on
   the solid of the current program). The exact gain decides the choice and the stop, so walls
   thinner than a voxel and values between two voxel layers are judged on the real surface. A
   choice must still not lower the voxel IoU (the loop's own check).
7. lookahead: a filled add whose cross-section encloses a cavity (an open box) is compared with
   the greedy choice by a two-step rollout (block then pocket, versus floor then walls). With
   ``beam > 1`` the M1 lookahead over the ``beam`` best candidates applies (decision 0017).
8. fillet: when no add/cut is acceptable, corner radii from hint cylinders (convex or concave
   partial ones, tangent to two hint planes) and a few multiples of the reference length.
9. stop when the best gain is below ``max(eps, min_feature^3 / part volume)`` (decision 0026),
   multiplied by ``1 + (n - length_free) / length_free`` once the program has ``n > length_free``
   (12) operations: a long program must keep earning, it does not chase residue to ``max_steps``.
   ``short_eps`` (M3 default 0.001; None = off): while the exact IoU of the program is below
   ``success_iou`` (0.97) but within ``short_window`` of it, ``eps`` is lowered to ``short_eps``,
   so smaller verified features still count until the part is explained to the success level
   (exact judge only; docs/results/m2-B-search.md and m3-B-search.md).

M3 additions:

- **Sections** (``sections``): when the target mesh is judged exactly, a slab component whose best
  rect/circle fit is below 0.97 also gets a profile from the mesh's exact plane section through
  the middle of the slab (``mesh_hints.section_loops``, simplified by ``fitting.simplify_loop``):
  the loop around material (add) or around a hole (cut) that covers ``section_cover`` of the
  component and whose change to the middle layer lies ``section_prec`` inside the slab's
  residual. Its numbers are the mesh's own; only its slab ends are landed on the hints. This is
  how a slanted or curved wall on a second plane (a ramp or a profile seen from the side) is
  explained without a voxel contour.
- **No extra bodies** (``single_body``): an exactly judged winner that leaves the part with more
  bodies than before, where the target has no separate body for each (an add floating apart from
  the part, a cut that splits off a piece), is passed over for the next candidate. Bodies closer
  than a rounding tolerance count as one; separate bodies are fine where the target has them
  (decision 0038).
- **Faces on faces** (``face_land``): a candidate face within ``min_feature`` of a face of the
  program lands on it unless that costs more than a near tie of its exact gain.
- **Deadline** (contract K16): ``deadline`` is an absolute ``time.perf_counter()`` value, checked
  when a decision starts and before every exact judgement; past it the decision is ``stop`` with
  ``budget_exhausted: True`` in its info and meta.
- **K7**: a ranker orders measurements inside a verification chunk only; the verified set and the
  order used to resolve it depend on the priors alone, so the chosen program does not depend on
  the ranker.
- **Fewer, cheaper judgements, same answers**: a judgement is reused on a later state when no
  action added since touches the candidate's box (``_Judge._reuse``); the target and the current
  solid are cropped to a candidate's box once per box; polygon masks of refinement moves are
  recomputed only around the moved vertices, their simplicity tested only for the moved edges;
  the hole filling of the scan is recomputed only on the layers that changed. ``short_eps``
  (0.001) is on by default within ``short_window`` (0.025) below ``success_iou``, and the cavity
  lookahead runs while the program has fewer than ``lookahead_ops`` (4) operations.

Resolution independence: tolerances, fillet radii, contour simplification and minimum areas are
expressed through the reference length ``ref = largest part side / 64`` (mm) and the part's
``min_feature`` (mm), not through voxel counts, so a part gives essentially the same program at
64^3 and at 128^3.

After each decision ``policy.last_info`` (also ``decision.info``) holds ``"unexplained"``
(contract K6, computed on first access: the residual after the decision's action, as volume
fractions of the target and up to 8 boxes in mm in the aligned frame), ``"min_feature"``,
``"threshold"``, ``"exact"`` (whether the exact judge was used) and ``"ref_mm"``. A stop decision
also carries ``meta["unexplained"]``. ``unexplained_regions`` computes the same from any grids.
Parameter snapping to a 1.0/0.5/0.1 mm grid happens in ``MeshToCadEnv.finish``.
"""
from __future__ import annotations

import heapq
import json
import math
import time

import numpy as np

from ..core.dsl import Action, jsonable
from . import labels
from ..core.policy import Candidate, Decision
from .executor import resolve_fillets
from .fitting import FitCache, fit_circle, to_mm
from .ops import NORMAL_TO_PLANE, PLANE_AXES, REGISTRY, action_label
from .profiles import inside, profile_bounds

__all__ = ["GreedyResidualPolicy", "GainEvaluator", "scan_slabs", "fill_holes_planar", "HintIndex",
           "snap_action", "LOOKAHEAD_LAMBDA", "unexplained_regions", "action_dims", "default_min_feature"]

LOOKAHEAD_LAMBDA = 0.002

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
        self._polys: list = []  # recent sharp polygon masks: (plane, points array, i0, j0, mask)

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
                m2 = None
                sharp_poly = prof["type"] == "polygon" and not prof.get("corner_r")
                if sharp_poly:
                    m2 = self._poly_mask(p["plane"], prof, ua, va, i0, i1, j0, j1)
                if m2 is None:
                    m2 = inside(ex.centres[ua][i0:i1 + 1, None], ex.centres[va][None, j0:j1 + 1], prof)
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
            if wi1 >= wi0 and wj1 >= wj0:
                m2[wi0 - i0:wi1 - i0 + 1, wj0 - j0:wj1 - j0 + 1] = inside(
                    ex.centres[ua][wi0:wi1 + 1, None], ex.centres[va][None, wj0:wj1 + 1], prof)
            return m2
        return None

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
            filled = _fill_cached(grid, axis, ("fill", source, axis, tuple(lo), tuple(hi)), fill_cache)
            if np.count_nonzero(filled) != np.count_nonzero(grid):
                variants.append(("filled", filled))
        # layer-major contiguous copies: every later reduction runs over contiguous memory
        Graw = np.ascontiguousarray(np.moveaxis(grid, axis, 0))
        Gfill = np.ascontiguousarray(np.moveaxis(variants[1][1], axis, 0)) if len(variants) > 1 else None
        area_raw = np.count_nonzero(Graw.reshape(Graw.shape[0], -1), axis=1)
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
        self.lines = {a: [] for a in range(3)}
        for ln in hints.get("lines") or []:
            try:
                self.lines[int(ln["axis"])].append((float(ln["nu"]), float(ln["nv"]), float(ln["d"])))
            except (KeyError, TypeError, ValueError):
                continue
        self.walls = [dict(w) for w in (hints.get("walls") or []) if isinstance(w, dict)]
        b = hints.get("bounds")
        self.bounds = np.asarray(b, dtype=np.float64).reshape(2, 3) if b is not None else None
        # corner radii per axis: partial cylinders (fillets) tangent to a hint plane on both
        # in-plane axes (or any partial cylinder when no plane is near), convex and concave
        self.corner_r = {a: [] for a in range(3)}
        for c in self.cylinders:
            if c.get("area_frac", 1.0) >= 0.6:
                continue
            ax = int(c["axis"])
            ua, va, _ = PLANE_AXES[NORMAL_TO_PLANE[ax]]
            r = float(c["r"])
            tol = max(2e-3, 0.02 * r)
            tu = any(self.on_plane(ua, c["cu"] + s_ * r, tol) for s_ in (-1, 1))
            tv = any(self.on_plane(va, c["cv"] + s_ * r, tol) for s_ in (-1, 1))
            self.corner_r[ax].append((r, bool(c["concave"]), bool(tu and tv)))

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

    def match_corner_r(self, axis: int, r: float, tol: float, concave=None):
        """The hint corner radius nearest to ``r`` within ``tol`` (tangent ones first), or None."""
        best, bd = None, math.inf
        for rr, cc, tangent in self.corner_r.get(axis, ()):
            if concave is not None and cc != concave:
                continue
            d = abs(rr - r) - (1e-6 if tangent else 0.0)
            if abs(rr - r) <= tol and d < bd:
                best, bd = rr, d
        return best

    def match_line(self, axis: int, nu: float, nv: float, mu: float, mv: float, tol: float, cos_tol: float):
        """Hint line of ``axis`` about parallel to an edge with unit normal ``(nu, nv)`` (either
        orientation) and passing within ``tol`` of the edge's midpoint ``(mu, mv)``, returned in
        the edge's orientation as ``(nu, nv, d)``, or None."""
        best, bd = None, math.inf
        for hu, hv, hd in self.lines.get(axis, ()):
            dot = hu * nu + hv * nv
            if dot < 0:
                hu, hv, hd, dot = -hu, -hv, -hd, -dot
            if dot < cos_tol:
                continue
            d = abs(hu * mu + hv * mv - hd)
            if d <= tol and d < bd:
                best, bd = (hu, hv, hd), d
        return best


_INDEX_CACHE: dict = {}


def _program_planes(program) -> dict:
    """Offsets of the axis-normal faces of a program, per axis: slab ends, the edges of unrotated
    rects and the axis-parallel edges of polygons."""
    out = {0: set(), 1: set(), 2: set()}
    for a in program:
        if a.op != "extrude":
            continue
        p = a.params
        ua, va, na = PLANE_AXES[p["plane"]]
        out[na].update((float(p["z0"]), float(p["z1"])))
        prof = p["profile"]
        if prof["type"] == "rect" and not prof.get("rot"):
            out[ua].update((float(prof["cx"]) - float(prof["w"]) / 2, float(prof["cx"]) + float(prof["w"]) / 2))
            out[va].update((float(prof["cy"]) - float(prof["h"]) / 2, float(prof["cy"]) + float(prof["h"]) / 2))
        elif prof["type"] == "polygon":
            pts = prof["points"]
            for i in range(len(pts)):
                (u0, v0), (u1, v1) = pts[i - 1], pts[i]
                if u0 == u1:
                    out[ua].add(float(u0))
                if v0 == v1:
                    out[va].add(float(v0))
    return out


def _face_index(H: "HintIndex | None", program) -> "HintIndex | None":
    """``H`` with the program's own faces added to its planes (M3, faces on faces): a candidate
    face near an existing face can land on it."""
    if not program:
        return None
    extra = _program_planes(program)
    if not any(extra.values()):
        return None
    planes = {a: sorted(set((H.planes[a].tolist() if H is not None else [])) | extra[a]) for a in range(3)}
    return HintIndex({"planes": planes, "cylinders": [], "lines": []})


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


def _snap_polygon(pts: list, H: HintIndex, ua: int, va: int, na: int, tol: float) -> list | None:
    """Snap every polygon edge to a hint: axis-parallel edges to a hint plane, other edges to a
    hint line (flat face parallel to the normal axis) of about the same direction; vertices are
    the intersections of consecutive edge lines (an edge without a hint keeps its own line)."""
    n = len(pts)
    P = [(float(u), float(v)) for u, v in pts]
    lines = []
    moved = False
    for i in range(n):
        (u0, v0), (u1, v1) = P[i], P[(i + 1) % n]
        du, dv = u1 - u0, v1 - v0
        L = math.hypot(du, dv)
        if L <= 1e-12:
            return None
        # a short edge fitted from voxels has an uncertain direction: tolerance tol / length
        cos_tol = math.cos(min(math.radians(30.0), max(math.radians(4.0), math.atan2(tol, L))))
        nu, nv = dv / L, -du / L  # outward normal of a CCW polygon
        c = nu * u0 + nv * v0
        vert = abs(du) <= 1e-9 * max(1.0, L)
        horiz = abs(dv) <= 1e-9 * max(1.0, L)
        if vert and H.snap(ua, u0, tol) != u0:  # vertical edge on a hint plane: u = const
            x = H.snap(ua, u0, tol)
            moved = True
            lines.append((1.0 if nu >= 0 else -1.0, 0.0, x if nu >= 0 else -x))
        elif horiz and H.snap(va, v0, tol) != v0:
            y = H.snap(va, v0, tol)
            moved = True
            lines.append((0.0, 1.0 if nv >= 0 else -1.0, y if nv >= 0 else -y))
        else:  # any other edge (or an axis-parallel one without a plane): a hint line
            m = H.match_line(na, nu, nv, 0.5 * (u0 + u1), 0.5 * (v0 + v1), tol, cos_tol)
            if m is not None:
                moved = True
                lines.append(m)
            else:
                lines.append((nu, nv, c))
    if not moved:
        return None
    out = []
    for i in range(n):
        a1, b1, c1 = lines[i - 1]
        a2, b2, c2 = lines[i]
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-6:
            out.append(list(P[i]))
            continue
        out.append([(c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det])
    return _clean_polygon(out)


def _snap_rounded_rect(prof: dict, H: HintIndex, na: int, tol: float) -> None:
    """Move the edges of a rounded rect (in place) so that its corner arcs sit on hint cylinders
    (partial ones: fillets, slot ends) of about the same radius; a fully rounded slot gets its
    length from the two end cylinders."""
    r = min(float(prof["corner_r"]), prof["w"] / 2, prof["h"] / 2)
    u0, u1 = prof["cx"] - prof["w"] / 2, prof["cx"] + prof["w"] / 2
    v0, v1 = prof["cy"] - prof["h"] / 2, prof["cy"] + prof["h"] / 2
    imp = {"u0": [], "u1": [], "v0": [], "v1": []}
    radii = []
    for su in (0, 1):
        for sv in (0, 1):
            cu = u0 + r if su == 0 else u1 - r
            cv = v0 + r if sv == 0 else v1 - r
            best, bd = None, math.inf
            for c in H.cylinders:
                if int(c["axis"]) != na or c.get("area_frac", 1.0) >= 0.6:
                    continue
                d = math.hypot(c["cu"] - cu, c["cv"] - cv)
                if d <= tol and abs(c["r"] - r) <= tol and d < bd:
                    best, bd = c, d
            if best is None:
                continue
            rr = float(best["r"])
            radii.append(rr)
            imp["u0" if su == 0 else "u1"].append(best["cu"] - rr if su == 0 else best["cu"] + rr)
            imp["v0" if sv == 0 else "v1"].append(best["cv"] - rr if sv == 0 else best["cv"] + rr)
    if not radii:
        return
    u0 = float(np.mean(imp["u0"])) if imp["u0"] else u0
    u1 = float(np.mean(imp["u1"])) if imp["u1"] else u1
    v0 = float(np.mean(imp["v0"])) if imp["v0"] else v0
    v1 = float(np.mean(imp["v1"])) if imp["v1"] else v1
    if u1 - u0 <= 0 or v1 - v0 <= 0:
        return
    prof.update(cx=(u0 + u1) / 2, cy=(v0 + v1) / 2, w=u1 - u0, h=v1 - v0,
                corner_r=min(float(np.mean(radii)), (u1 - u0) / 2, (v1 - v0) / 2))


def snap_action(a: Action, H: HintIndex, tol: float) -> Action | None:
    """Snapped twin of an extrude/hole (slab ends and axis-aligned edges to hint planes within
    ``tol``, other polygon edges to hint lines, circles to a matching hint cylinder, corner radii
    to hint corner radii), or None when nothing moves or it is invalid."""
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
            pts = _snap_polygon(prof["points"], H, ua, va, na, tol)
            if pts is None:
                pts = _clean_polygon([[H.snap(ua, u, tol), H.snap(va, v, tol)] for u, v in prof["points"]])
            if pts is None:
                return None
            prof["points"] = pts
        if t == "rect" and not prof.get("rot") and prof.get("corner_r"):
            _snap_rounded_rect(prof, H, na, tol)
        if t in ("rect", "polygon") and prof.get("corner_r"):
            rr = H.match_corner_r(na, float(prof["corner_r"]), tol, concave=p.get("mode") == "cut")
            if rr is not None:
                prof["corner_r"] = rr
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
            if prof.get("corner_r"):
                paths.append(("profile", "corner_r"))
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
            if path[1] == "corner_r" and (prof["corner_r"] <= 0 or prof["corner_r"] > min(prof["w"], prof["h"]) / 2):
                return None
        params["profile"] = prof
        return Action(a.op, params)
    params[head] = float(params[head]) + d
    if head == "r" and params["r"] <= 0:
        return None
    if head in ("z0", "z1") and params.get("z0") is not None and not float(params["z0"]) < float(params["z1"]):
        return None
    return Action(a.op, params)


def _orient2(ax, ay, bx, by, cx, cy) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _btw(a, b, x) -> bool:
    return (a <= x <= b) if a <= b else (b <= x <= a)


def _simple_after_move(pts, moved) -> bool:
    """``polygon_is_simple(pts)`` for a polygon that was simple before the vertices ``moved``
    were moved: only the tests that involve a moved vertex or an edge touching one can change, so
    only those are made (the same exact tests, O(n) instead of O(n^2))."""
    p = [(float(x), float(y)) for x, y in pts]
    n = len(p)
    if n < 3:
        return False
    moved = sorted({int(i) % n for i in moved})
    for i in moved:
        for j in range(n):
            if j != i and p[j] == p[i]:
                return False
    for k in sorted({(i + d) % n for i in moved for d in (-1, 0, 1)}):
        (ax, ay), (bx, by), (cx, cy) = p[k - 1], p[k], p[(k + 1) % n]
        if _orient2(ax, ay, bx, by, cx, cy) == 0 and (bx - ax) * (cx - bx) + (by - ay) * (cy - by) < 0:
            return False
    if n == 3:
        return True
    edges = sorted({(i + d) % n for i in moved for d in (-1, 0)})  # edge e joins vertex e and e + 1
    for i in edges:
        ax, ay = p[i]
        bx, by = p[(i + 1) % n]
        minx, maxx = (ax, bx) if ax < bx else (bx, ax)
        miny, maxy = (ay, by) if ay < by else (by, ay)
        for j in range(n):
            if j == i or j == (i + 1) % n or j == (i - 1) % n:
                continue
            cx, cy = p[j]
            dx, dy = p[(j + 1) % n]
            if max(cx, dx) < minx or min(cx, dx) > maxx or max(cy, dy) < miny or min(cy, dy) > maxy:
                continue
            o1 = _orient2(ax, ay, bx, by, cx, cy)
            o2 = _orient2(ax, ay, bx, by, dx, dy)
            o3 = _orient2(cx, cy, dx, dy, ax, ay)
            o4 = _orient2(cx, cy, dx, dy, bx, by)
            if ((o1 > 0 > o2) or (o1 < 0 < o2)) and ((o3 > 0 > o4) or (o3 < 0 < o4)):
                return False
            if ((o1 == 0 and _btw(ax, bx, cx) and _btw(ay, by, cy))
                    or (o2 == 0 and _btw(ax, bx, dx) and _btw(ay, by, dy))
                    or (o3 == 0 and _btw(cx, dx, ax) and _btw(cy, dy, ay))
                    or (o4 == 0 and _btw(cx, dx, bx) and _btw(cy, dy, by))):
                return False
    return True


def _quick_valid(a: Action, path) -> bool:
    """Validity after a bump of a valid action; only polygons need a check (local: the polygon
    was simple before the move)."""
    if a.op == "extrude":
        if path[0] == "pedge" or (path[0] == "profile" and path[1] == "points"):
            pts = a.params["profile"]["points"]
            area = 0.0
            for i in range(len(pts)):
                (x0, y0), (x1, y1) = pts[i - 1], pts[i]
                area += x0 * y1 - x1 * y0
            if area <= 0:
                return False
            moved = (path[1], path[1] + 1) if path[0] == "pedge" else (path[2],)
            return _simple_after_move(pts, moved)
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
        if path[1] == "corner_r":
            return H.match_corner_r(na, float(prof["corner_r"]), 2e-4) is not None
        return False
    if head in ("cx", "cy", "r"):  # hole
        return H.on_cylinder(na, p["cx"], p["cy"], p["r"])
    return False


def _polygon_min_width(pts) -> float:
    """Smallest width of the convex hull of a polygon (rotating calipers over the hull edges)."""
    from .fitting import convex_hull

    H = convex_hull(np.asarray(pts, dtype=np.float64))
    if len(H) < 3:
        return 0.0
    best = math.inf
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]
        d = b - a
        L = math.hypot(d[0], d[1])
        if L <= 0:
            continue
        w = np.abs((H[:, 0] - a[0]) * d[1] - (H[:, 1] - a[1]) * d[0]).max() / L
        best = min(best, float(w))
    return best if math.isfinite(best) else 0.0


def action_dims(a: Action) -> list[float]:
    """The dimensions of an action that ``min_feature`` applies to (decision 0025): extrude depth,
    profile width (rect sides, circle diameter, polygon hull width), hole diameter and depth,
    fillet radius. A corner radius is not listed: a corner radius below ``min_feature`` is dropped
    from the profile instead (``_drop_small_corner``)."""
    p = a.params
    if a.op == "fillet":
        return [float(p["r"])]
    if a.op == "hole":
        out = [2.0 * float(p["r"])]
        if p.get("z0") is not None and p.get("z1") is not None:
            out.append(float(p["z1"]) - float(p["z0"]))
        return out
    if a.op != "extrude":
        return []
    out = [float(p["z1"]) - float(p["z0"])]
    prof = p["profile"]
    t = prof["type"]
    if t == "rect":
        out += [float(prof["w"]), float(prof["h"])]
    elif t == "circle":
        out.append(2.0 * float(prof["r"]))
    elif t == "polygon":
        out.append(_polygon_min_width(prof["points"]))
    return out


def _too_small(a: Action, mf: float) -> bool:
    return mf > 0 and any(d < mf for d in action_dims(a))


def _too_small_fast(a: Action, mf: float) -> bool:
    """``_too_small`` for refinement moves: a polygon's hull width is only computed when its
    bounding box is narrow (one vertex moved by a fraction of a pitch cannot make a wide
    polygon thin)."""
    if mf <= 0:
        return False
    if a.op == "extrude" and a.params["profile"]["type"] == "polygon":
        p = a.params
        if float(p["z1"]) - float(p["z0"]) < mf:
            return True
        pts = np.asarray(p["profile"]["points"], dtype=np.float64)
        ext = pts.max(0) - pts.min(0)
        if float(ext.min()) >= 4.0 * mf:
            return False
    return _too_small(a, mf)


def _drop_small_corner(a: Action, mf: float) -> Action:
    """A corner radius below ``min_feature`` is a sliver fillet: return the action without it."""
    if a.op != "extrude" or mf <= 0:
        return a
    prof = a.params["profile"]
    if prof.get("corner_r") and float(prof["corner_r"]) < mf:
        q = dict(a.params)
        q["profile"] = {k: v for k, v in prof.items() if k != "corner_r"}
        return Action(a.op, q)
    return a


def _value(c: Candidate) -> float:
    """Gain discounted by the share of the action's changes that are wrong (voxels in enclosed
    holes of a filled cross-section are not counted as wrong): two candidates with the same gain
    differ in how much clean-up they leave for later steps."""
    return c.score * c.meta.get("net_precision", 1.0)


def _shape_kind(a: Action) -> str:
    if a.op != "extrude":
        return a.op
    prof = a.params["profile"]
    return prof["type"] + ("_round" if prof.get("corner_r") else "") + ("_rot" if prof.get("rot") else "")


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
        return (2.5 if prof.get("rot") else 2.0) + (0.3 if prof.get("corner_r") else 0.0)
    return 3.0 + 0.1 * len(prof["points"]) + (0.3 if prof.get("corner_r") else 0.0)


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


def _path_alternatives(a: Action, path, H: HintIndex, tol: float, n: int = 2) -> list:
    """Copies of ``a`` with the number at ``path`` moved onto one of the ``n`` nearest hint values
    within ``tol`` (a plane for plane-like numbers; the whole circle onto a hint cylinder for
    circle and hole numbers, offered once at the ``cx`` path; a hint corner radius)."""
    p = a.params
    ua, va, na = PLANE_AXES[p["plane"]]
    out = []
    pv = _path_value(a, path)
    if pv is not None:
        axis, x = pv
        planes = H.planes[axis]
        if len(planes):
            d = np.abs(planes - x)
            for i in np.argsort(d)[:n]:
                if 1e-9 < d[i] <= tol:
                    b = _bump(a, path, float(planes[i]) - x)
                    if b is not None and _quick_valid(b, path):
                        out.append(b)
        return out
    if path[-1] == "corner_r":
        rr = H.match_corner_r(na, float(p["profile"]["corner_r"]), tol, concave=p.get("mode") == "cut")
        if rr is not None and abs(rr - float(p["profile"]["corner_r"])) > 1e-9:
            b = _bump(a, path, rr - float(p["profile"]["corner_r"]))
            if b is not None:
                out.append(b)
        return out
    if path[-1] != "cx":
        return out
    if a.op == "hole":
        cx, cy, r, concave = float(p["cx"]), float(p["cy"]), float(p["r"]), True
    elif p["profile"]["type"] == "circle":
        pr = p["profile"]
        cx, cy, r, concave = float(pr["cx"]), float(pr["cy"]), float(pr["r"]), None
    else:
        return out
    c = H.match_circle(na, cx, cy, r, tol, concave=concave)
    if c is not None and (abs(c["cu"] - cx) + abs(c["cv"] - cy) + abs(c["r"] - r)) > 1e-9:
        q = dict(p)
        if a.op == "hole":
            q.update(cx=c["cu"], cy=c["cv"], r=c["r"])
        else:
            q["profile"] = dict(p["profile"], cx=c["cu"], cy=c["cv"], r=c["r"])
        out.append(Action(a.op, q))
    return out


def _hole_layers(obs, na: int, ua: int, va: int, cu: float, cv: float, r: float) -> float | None:
    """Middle (mm along ``na``) of the longest run of target layers where the voxel at the
    circle's centre is empty and at least 3/4 of a ring at 1.4 r around it is full: where a hole
    of radius ``r`` at ``(cu, cv)`` lies. None when there is no such layer."""
    T = obs.target
    o, p = obs.origin, float(obs.pitch)

    def idx(axis, x):
        return int(math.floor((x - o[axis]) / p))

    ang = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
    pts = [(idx(ua, cu), idx(va, cv))] + [(idx(ua, cu + 1.4 * r * math.cos(t)), idx(va, cv + 1.4 * r * math.sin(t)))
                                          for t in ang]
    cols = []
    for i, j in pts:
        if not (0 <= i < T.shape[ua] and 0 <= j < T.shape[va]):
            cols.append(None)
            continue
        sl = [0, 0, 0]
        sl[ua], sl[va], sl[na] = i, j, slice(None)
        cols.append(T[tuple(sl)])
    if cols[0] is None:
        return None
    ring = [c for c in cols[1:] if c is not None]
    if len(ring) < 6:
        return None
    full = np.mean(np.stack(ring), axis=0) >= 0.75
    ok = ~cols[0] & full
    if not ok.any():
        return None
    best, run, k_best = 0, 0, 0
    for k, v in enumerate(ok):
        run = run + 1 if v else 0
        if run > best:
            best, k_best = run, k
    k_mid = k_best - (best - 1) / 2.0
    return float(o[na] + (k_mid + 0.5) * p)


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


# ---------------------------------------------------------------- exact judge

class _Expired(Exception):
    """The policy's deadline (contract K16) passed during a decision."""


class _Judge:
    """Exact volume IoU gains against the target mesh (manifold3d), incremental: the solid of the
    current program is kept (cached by program), so a candidate extrude or hole costs two small
    booleans: the material it adds (``A - C``) or removes (``A & C``), and that piece intersected
    with the target. A fillet rebuilds the program. Volumes are in mm^3."""

    def __init__(self, mesh, segments: int = 64):
        from .mesh_kernel import mesh_to_manifold

        self.segments = int(segments)
        self.T = mesh_to_manifold(mesh)
        self.ok = self.T is not None
        self.VT = float(self.T.volume()) if self.ok else 0.0
        if self.ok:
            b = np.asarray(self.T.bounding_box(), dtype=np.float64)
            self._tlo, self._thi = b[:3], b[3:]
            self._grid = max(float(np.linalg.norm(self._thi - self._tlo)) / 24.0, 1e-6)
        self._crops: dict = {}  # snapped box -> target inside it
        self._local: dict = {}  # action key -> [(program key, box, dv, di)] (prefix-state reuse)
        self.reused = 0
        self._ccrops: dict = {}  # (program key, box) -> current solid inside it
        self._states: dict = {}
        self._pending: dict = {}
        self._memo: dict = {}
        self.calls = 0
        self.ms = 0.0
        self.deadline = None  # set by the policy for the length of one decision (contract K16)

    def _check(self) -> None:
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise _Expired()

    def _pkey(self, program) -> tuple:
        memo = getattr(self, "_pk_memo", None)
        if memo is not None and memo[0] is program and memo[1] == len(program):
            return memo[2]
        key = tuple(_key(_round_action(a)) for a in program)
        self._pk_memo = (program, len(program), key)
        return key

    def _state(self, program):
        """(solid, volume, volume of solid & target) of a program."""
        from .mesh_kernel import action_to_manifold, program_to_manifold

        key = self._pkey(program)
        hit = self._states.get(key)
        if hit is not None:
            return hit
        hit = self._pending.get(key)
        if hit is not None:  # an evaluated candidate became the program: its numbers are known
            self._states[key] = hit
            return hit
        self._check()
        if any(a.op == "fillet" for a in program):
            solid = program_to_manifold(program, self.segments)
        else:
            k = len(program)
            while k > 0 and key[:k] not in self._states:
                k -= 1
            if k:
                solid = self._states[key[:k]][0]
            else:
                import manifold3d as m3

                solid = m3.Manifold()
            for a in program[k:]:
                if a.op not in ("extrude", "hole"):
                    continue
                part = action_to_manifold(a, solid, self.segments)
                if part is None:
                    continue
                if a.op == "extrude" and a.params["mode"] == "add":
                    solid = solid + part
                elif not solid.is_empty():
                    solid = solid - part
        st = (solid, float(solid.volume()), float((solid ^ self.T).volume()) if not solid.is_empty() else 0.0)
        if len(self._states) > 64:
            self._states.clear()
        self._states[key] = st
        return st

    def new_decision(self) -> None:
        """Forget candidate states older than the last decision (bounded memory)."""
        if len(self._pending) > 128:
            self._pending.clear()

    def _box(self, A):
        """A box around solid ``A`` snapped outward to a coarse grid (so the variants of one
        candidate share it), or None when it is not much smaller than the target's box. The
        booleans of a judgement only involve what lies inside ``A``'s box, so the target and the
        current solid are cropped to it once and reused (same volumes, smaller booleans)."""
        if not self.ok or A.is_empty():
            return None
        b = np.asarray(A.bounding_box(), dtype=np.float64)
        g = self._grid
        lo = np.floor((b[:3] - 0.25 * g) / g) * g
        hi = np.ceil((b[3:] + 0.25 * g) / g) * g
        span_t = np.maximum(self._thi - self._tlo, 1e-9)
        clo, chi = np.maximum(lo, self._tlo - g), np.minimum(hi, self._thi + g)
        if np.prod(np.clip(chi - clo, 0.0, None) / (span_t + 2 * g)) > 0.3:
            return None
        return tuple(float(x) for x in np.round(np.concatenate([lo, hi]), 9))

    def _cropped(self, X, box, cache: dict, key):
        hit = cache.get(key)
        if hit is not None:
            return hit
        import manifold3d as m3

        lo, hi = np.asarray(box[:3]), np.asarray(box[3:])
        Y = X ^ m3.Manifold.cube(tuple(float(v) for v in hi - lo)).translate(tuple(float(v) for v in lo))
        if len(cache) > 48:
            cache.clear()
        cache[key] = Y
        return Y

    def _target_bodies(self) -> list:
        tb = getattr(self, "_tb", None)
        if tb is None:
            tb = [(b, np.asarray(b.bounding_box(), dtype=np.float64)) for b in self.T.decompose()
                  if b.volume() > 1e-9 * max(self.VT, 1e-9)]
            self._tb = tb
        return tb

    def _groups(self, solid, tol: float) -> list:
        """Bodies of a solid: its connected pieces, pieces closer than ``tol`` counted as one
        (faces that touch only up to rounding). Each group is a list of (piece, box)."""
        pieces = [(c, np.asarray(c.bounding_box(), dtype=np.float64)) for c in solid.decompose()
                  if c.volume() > 1e-9 * max(self.VT, 1e-9)]
        n = len(pieces)
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                i = parent[i]
            return i

        for i in range(n):
            for j in range(i + 1, n):
                bi, bj = pieces[i][1], pieces[j][1]
                if np.any(bi[:3] > bj[3:] + tol) or np.any(bj[:3] > bi[3:] + tol):
                    continue
                if root(i) != root(j) and pieces[i][0].min_gap(pieces[j][0], tol) < tol:
                    parent[root(j)] = root(i)
        out: dict = {}
        for i in range(n):
            out.setdefault(root(i), []).append(pieces[i])
        return list(out.values())

    def creates_body(self, program, action: Action, tol: float) -> bool:
        """True when appending ``action`` leaves the solid with more bodies than before and the
        target does not have a separate body for each of them (decision 0038: separate bodies are
        fine where the target has them). A body is a group of pieces closer than ``tol``; it
        belongs to the target bodies it overlaps."""
        if action.op not in ("extrude", "hole"):
            return False
        C, _, _ = self._state(program)
        key = self._pkey(program) + (_key(_round_action(action)),)
        hit = self._pending.get(key)
        if hit is not None:
            nxt = hit[0]
        else:
            from .mesh_kernel import action_to_manifold

            A = action_to_manifold(action, C, self.segments)
            if A is None:
                return False
            nxt = (C + A) if (action.op == "extrude" and action.params["mode"] == "add") else (C - A)
        if nxt.is_empty():
            return False
        bkey = ("bodies",) + self._pkey(program)
        n_before = self._memo.get(bkey)
        if n_before is None:
            n_before = len(self._groups(C, tol)) if not C.is_empty() else 0
            self._memo[bkey] = n_before
        groups = self._groups(nxt, tol)
        if len(groups) <= max(n_before, 1):
            return False
        tbs = self._target_bodies()
        owners = []
        for g in groups:
            own = set()
            for k, (tb, tbox) in enumerate(tbs):
                for piece, box in g:
                    if np.any(box[:3] > tbox[3:]) or np.any(tbox[:3] > box[3:]):
                        continue
                    if (piece ^ tb).volume() > 1e-6 * max(piece.volume(), 1e-12):
                        own.add(k)
                        break
            if not own:
                return True
            owners.append(own)
        for i in range(len(owners)):
            for j in range(i + 1, len(owners)):
                if owners[i] & owners[j]:
                    return True
        return False

    def iou(self, program) -> float:
        _, V, I = self._state(list(program))
        U = V + self.VT - I
        return I / U if U > 0 else 1.0

    @staticmethod
    def _abox(a: Action):
        """World box (lo, hi) of an extrude or hole (a through hole is unbounded along its axis);
        None for anything else."""
        if a.op not in ("extrude", "hole"):
            return None
        p = a.params
        ua, va, na = PLANE_AXES[p["plane"]]
        lo = np.full(3, -np.inf)
        hi = np.full(3, np.inf)
        if a.op == "extrude":
            umin, vmin, umax, vmax = profile_bounds(p["profile"])
            lo[na], hi[na] = float(p["z0"]), float(p["z1"])
        elif a.op == "hole":
            r = float(p["r"])
            umin, vmin, umax, vmax = float(p["cx"]) - r, float(p["cy"]) - r, float(p["cx"]) + r, float(p["cy"]) + r
            if p.get("z0") is not None and p.get("z1") is not None:
                lo[na], hi[na] = float(p["z0"]), float(p["z1"])
        lo[ua], hi[ua], lo[va], hi[va] = umin, umax, vmin, vmax
        return lo, hi

    def _reuse(self, program, pkey, akey, box):
        """(dv, di) of the same action judged on an earlier state of this program, when every
        action added since then lies outside the action's box: the booleans of a judgement only
        see the current solid inside that box, so the volumes are the same (contract: reuse
        prefix states; no exact boolean is made)."""
        for epkey, ebox, dv, di in self._local.get(akey, ()):
            n = len(epkey)
            if n > len(pkey) or pkey[:n] != epkey or np.any(ebox != box):
                continue
            ok = True
            for a in program[n:]:
                b = self._abox(a)
                if b is None or not (np.any(b[0] > box[3:]) or np.any(b[1] < box[:3])):
                    ok = False
                    break
            if ok:
                return dv, di
        return None

    def detail(self, program, action: Action):
        """(IoU after, precision, good mm^3, bad mm^3, IoU before) of appending ``action``."""
        from .mesh_kernel import action_to_manifold

        C, V, I = self._state(program)
        pkey = self._pkey(program)
        akey = _key(_round_action(action))
        mkey = (pkey, akey)
        hit = self._memo.get(mkey)
        if hit is not None:
            return hit
        U = V + self.VT - I
        base = I / U if U > 0 else 1.0
        t0 = time.perf_counter()
        try:
            if action.op == "fillet":
                self._check()
                self.calls += 1
                _, V2, I2 = self._state(list(program) + [action])
                dv, di = V2 - V, I2 - I
                good, bad = max(0.0, -dv + di), max(0.0, -di)  # a fillet removes material
            elif action.op in ("extrude", "hole"):
                A = action_to_manifold(action, C, self.segments)
                if A is None:
                    return base, 0.0, 0.0, 0.0, base
                add = action.op == "extrude" and action.params["mode"] == "add"
                if not add and C.is_empty():
                    return base, 0.0, 0.0, 0.0, base
                abox = np.asarray(A.bounding_box(), dtype=np.float64)
                abox = np.concatenate([abox[:3] - 1e-6 * self._grid, abox[3:] + 1e-6 * self._grid])
                got = self._reuse(program, pkey, akey, abox)
                if got is not None:
                    dv, di = got
                    self.reused += 1
                else:
                    self._check()
                    self.calls += 1
                    box = self._box(A)
                    Tb, Cb = self.T, C
                    if box is not None:
                        Tb = self._cropped(self.T, box, self._crops, box)
                        if not C.is_empty():
                            Cb = self._cropped(C, box, self._ccrops, (pkey, box))
                    if add:
                        D = A - Cb
                        dv = float(D.volume())
                        di = float((D ^ Tb).volume()) if dv > 0 else 0.0
                    else:
                        D = A ^ Cb
                        rv = float(D.volume())
                        ri = float((D ^ Tb).volume()) if rv > 0 else 0.0
                        dv, di = -rv, -ri
                    if len(self._local) > 4096:
                        self._local.clear()
                    ent = self._local.setdefault(akey, [])
                    ent.append((pkey, abox, dv, di))
                    del ent[:-3]
                if add:
                    good, bad = di, dv - di
                else:
                    good, bad = -dv + di, -di
            else:
                return base, 0.0, 0.0, 0.0, base
        finally:
            self.ms += (time.perf_counter() - t0) * 1000.0
        I2, V2 = I + di, V + dv
        if action.op in ("extrude", "hole") and len(self._pending) < 256:
            nxt = (C + A) if (action.op == "extrude" and action.params["mode"] == "add") else (C - A)
            self._pending[pkey + (akey,)] = (nxt, V2, I2)
        U2 = V2 + self.VT - I2
        iou = I2 / U2 if U2 > 0 else 1.0
        prec = good / (good + bad) if good + bad > 0 else 0.0
        out = (iou, prec, good, bad, base)
        if len(self._memo) > 512:
            self._memo.clear()
        self._memo[mkey] = out
        return out


_JUDGES: dict = {}


def _judge_for(mesh, max_faces: int) -> _Judge | None:
    if mesh is None:
        return None
    try:
        nf = len(mesh.faces)
    except (AttributeError, TypeError):
        return None
    if nf == 0 or nf > max_faces:
        return None
    hit = _JUDGES.get(id(mesh))
    if hit is not None and hit[0] is mesh:
        return hit[1] if hit[1].ok else None
    try:
        from .mesh_kernel import HAVE_MANIFOLD
        if not HAVE_MANIFOLD:
            return None
        j = _Judge(mesh)
    except Exception:  # the judge is optional: fall back to voxels
        return None
    if len(_JUDGES) > 8:
        _JUDGES.clear()
    _JUDGES[id(mesh)] = (mesh, j)
    return j if j.ok else None


# ---------------------------------------------------------------- unexplained (contract K6)

def unexplained_regions(target, current, origin, pitch: float, max_boxes: int = 8) -> dict:
    """What the program does not explain, from voxel grids (contract K6, voxel estimate):
    ``{"missing_frac", "extra_frac", "boxes": [{"kind", "min", "max", "volume_mm3"}]}``.
    Fractions are of the target's voxels; boxes are the largest connected residual regions (6-
    connected), in mm in the grid's (aligned) frame."""
    target = np.asarray(target, dtype=bool)
    current = np.asarray(current, dtype=bool)
    nt = max(int(np.count_nonzero(target)), 1)
    missing = target & ~current
    extra = current & ~target
    out = {"missing_frac": float(np.count_nonzero(missing)) / nt,
           "extra_frac": float(np.count_nonzero(extra)) / nt, "boxes": []}
    o = np.asarray(origin, dtype=np.float64)
    p = float(pitch)
    p3 = p ** 3
    boxes = []
    for kind, g in (("missing", missing), ("extra", extra)):
        if not g.any():
            continue
        nz = [np.flatnonzero(g.any(axis=tuple(b for b in range(3) if b != a))) for a in range(3)]
        lo = [int(v[0]) for v in nz]
        hi = [int(v[-1]) + 1 for v in nz]
        crop = g[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        lab, n = labels.label(crop)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        objs = labels.find_objects(lab, n)
        for ci in np.argsort(-sizes)[:max_boxes]:
            sl = objs[ci]
            mn = [float(o[a] + (lo[a] + sl[a].start) * p) for a in range(3)]
            mx = [float(o[a] + (lo[a] + sl[a].stop) * p) for a in range(3)]
            boxes.append({"kind": kind, "min": mn, "max": mx, "volume_mm3": float(sizes[ci]) * p3})
    boxes.sort(key=lambda b: -b["volume_mm3"])
    out["boxes"] = boxes[:max_boxes]
    return out


class _LazyInfo(dict):
    """``last_info``: a dict whose ``"unexplained"`` entry is computed on first access."""

    def __init__(self, data: dict, compute):
        super().__init__(data)
        self._compute = compute

    def _fill(self):
        if self._compute is not None:
            f, self._compute = self._compute, None
            try:
                dict.__setitem__(self, "unexplained", f())
            except Exception as e:  # never break the caller over a report
                dict.__setitem__(self, "unexplained", {"missing_frac": None, "extra_frac": None, "boxes": [],
                                                       "error": f"{type(e).__name__}: {e}"})

    def __getitem__(self, k):
        if k == "unexplained":
            self._fill()
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        if k == "unexplained":
            self._fill()
        return dict.get(self, k, default)

    def __contains__(self, k):
        return k == "unexplained" or dict.__contains__(self, k)

    def keys(self):
        self._fill()
        return dict.keys(self)

    def items(self):
        self._fill()
        return dict.items(self)

    def values(self):
        self._fill()
        return dict.values(self)

    def __iter__(self):
        self._fill()
        return dict.__iter__(self)

    def __len__(self):
        self._fill()
        return dict.__len__(self)

    def copy(self):
        self._fill()
        return dict(self)


# ---------------------------------------------------------------- policy

class _Ctx:
    """Per-decision scale and helpers (resolution independence)."""
    __slots__ = ("pitch", "ref", "scale", "mf", "thr", "vol", "diag", "H", "J", "min_area", "snap_tol",
                 "land_tol", "union", "vox_tol", "mesh")


def default_min_feature(bounds) -> float:
    """``max(0.4 mm, 0.4% of the bounding-box diagonal)`` (decision 0025; same rule as
    ``cleanliness.default_min_feature``)."""
    b = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
    return max(0.4, 0.004 * float(np.linalg.norm(b[1] - b[0])))


class GreedyResidualPolicy:
    """The search policy. M1 keywords keep their meaning; M2 adds ``min_feature`` (mm; None =
    ``default_min_feature`` of the target's bounds, 0 = off), ``ranker`` and ``verify_chunk``
    (contract K7), ``exact`` (``"auto"``: use the exact judge when the target mesh is known;
    ``False``: voxels only), ``exact_top`` (how many voxel candidates the judge re-scores) and
    ``cavity_lookahead`` (block + pocket versus floor + walls), ``length_free``, ``short_eps`` and
    ``success_iou`` (stop rule, module docstring item 9). M3 adds ``deadline`` (contract K16),
    ``sections``, ``section_tol``, ``section_cover``, ``section_prec``, ``single_body``,
    ``face_land``, ``short_window``, ``lookahead_ops``, ``land_vox_filter`` and ``circle_sections``
    (module docstring, M3 additions).
    ``verify_chunk`` is accepted and checked for compatibility; since M3 a ranker no longer
    changes which candidates are verified (K7)."""

    name = "search"

    def __init__(self, k: int = 8, eps: float = 0.002, min_area: int = 4, slab_iou: float = 0.95,
                 refine_passes: int = 3, fillet_radii=(1, 2, 3, 4, 6), beam: int = 1, max_features: int = 160,
                 pool_frac: float = 0.4, clean_prec: float = 0.9, depth: int = 2, hints=None,
                 ext_cov: float = 0.85, snap_tol: float = 1.0, hint_min_frac: float = 0.5,
                 lookahead_lambda: float = LOOKAHEAD_LAMBDA, contour: bool = True, tie_tol: float = 1e-4,
                 twin_slack: float = 0.1, refine_ratio: float = 1.5, max_slabs: int = 12,
                 keep_factor: float = 1.5, polygon_passes: int = 3, min_feature: float | None = None,
                 ranker=None, verify_chunk: int = 4, exact="auto", exact_top: int = 3,
                 exact_max_faces: int = 60_000, cavity_lookahead: bool = True, length_free: int = 12,
                 short_eps: float | None = 0.001, success_iou: float = 0.97, deadline: float | None = None,
                 sections: bool = True, section_tol: float = 0.004, section_cover: float = 0.8,
                 section_prec: float = 0.85, single_body: bool = True, face_land: bool = True,
                 short_window: float = 0.025, lookahead_ops: int = 4, land_vox_filter: bool = True,
                 circle_sections: bool = True):
        if int(beam) < 1:
            raise ValueError("beam must be >= 1")
        if int(depth) < 1:
            raise ValueError("depth must be >= 1")
        if int(verify_chunk) < 1:
            raise ValueError("verify_chunk must be >= 1")
        if min_feature is not None and float(min_feature) < 0:
            raise ValueError("min_feature must be >= 0")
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
        self.snap_tol = snap_tol  # in pitches (at least one reference length)
        self.hint_min_frac = hint_min_frac
        self.lookahead_lambda = lookahead_lambda
        self.contour = contour
        self.tie_tol = tie_tol
        self.refine_ratio = refine_ratio
        self.max_slabs = max_slabs
        self.polygon_passes = polygon_passes  # refinement passes for free polygon vertices
        self.keep_factor = keep_factor  # components are fitted until keep_factor * k proposals beat the rest
        self.twin_slack = twin_slack  # a snapped twin may lose this fraction of its raw twin's gain
        self.min_feature = None if min_feature is None else float(min_feature)
        self.ranker = ranker
        self.verify_chunk = int(verify_chunk)
        self.exact = exact
        self.exact_top = int(exact_top)
        self.exact_max_faces = int(exact_max_faces)
        self.cavity_lookahead = bool(cavity_lookahead)
        self.length_free = max(1, int(length_free))
        self.short_eps = None if short_eps is None else float(short_eps)
        self.success_iou = float(success_iou)
        self.deadline = None if deadline is None else float(deadline)
        self.sections = bool(sections)
        self.section_tol = float(section_tol)  # simplification tolerance, fraction of the loop's span
        self.section_cover = float(section_cover)
        self.section_prec = float(section_prec)
        self.single_body = bool(single_body)  # no body the target does not have (M3)
        self.face_land = bool(face_land)  # faces within min_feature of a program face land on it (M3)
        self.short_window = float(short_window)  # short_eps applies within this distance below success_iou
        self.lookahead_ops = int(lookahead_ops)  # the cavity lookahead runs while the program is shorter
        self.land_vox_filter = bool(land_vox_filter)  # _land_values judges no move that loses voxel IoU
        self.circle_sections = bool(circle_sections)  # _exact_circle starts from the mesh section's circle
        self.last_stats: dict = {}
        self.last_info: dict = {}
        self._n_chunks = 0
        self._fit_cache = FitCache()
        self._scan_cache: dict = {}
        self._comp_cache: dict = {}
        self._static: dict = {}
        self._sections: dict = {}
        self._simple: dict = {}

    # -------------------------------------------------------- hints and scale
    def _hints_for(self, obs) -> HintIndex | None:
        """Constructor hints win; ``hints=None`` reads ``obs.extra_info["mesh_hints"]``;
        ``hints=False`` switches hints off even when the observation carries them."""
        return _hint_index(self._hint_dict(obs))

    def _hint_dict(self, obs):
        h = self.hints
        if h is False:
            return None
        if h is None:
            h = (getattr(obs, "extra_info", None) or {}).get("mesh_hints")
        return h

    def _mesh_for(self, obs):
        info = getattr(obs, "extra_info", None) or {}
        for k in ("mesh", "target_mesh"):
            m = info.get(k)
            if m is not None and hasattr(m, "faces"):
                return m
        h = self._hint_dict(obs)
        if h:
            try:
                from .mesh_hints import hint_source
            except ImportError:
                return None
            return hint_source(h)
        return None

    def _context(self, obs) -> _Ctx:
        """Per-decision scale: reference length, min_feature, stop threshold, exact judge."""
        H = self._hints_for(obs)
        tgt = obs.target
        p = float(obs.pitch)
        key = (id(tgt), tgt.shape, p, id(self._hint_dict(obs)))
        st = self._static.get(key)
        if st is None or st[0] is not tgt:
            J = None
            mesh = None
            if self.exact not in (False, None, "off"):
                mesh = self._mesh_for(obs)
                J = _judge_for(mesh, self.exact_max_faces)
                if J is None:
                    mesh = None
            if H is not None and H.bounds is not None:
                b = H.bounds
            else:
                nz = [np.flatnonzero(tgt.any(axis=tuple(x for x in range(3) if x != a))) for a in range(3)]
                if all(len(v) for v in nz):
                    o = np.asarray(obs.origin, dtype=np.float64)
                    b = np.array([[o[a] + nz[a][0] * p for a in range(3)],
                                  [o[a] + (nz[a][-1] + 1) * p for a in range(3)]])
                else:
                    b = np.zeros((2, 3))
            n_t = int(np.count_nonzero(tgt))
            vol = J.VT if J is not None else n_t * p ** 3
            st = (tgt, b, vol, J, mesh)
            if len(self._static) > 8:
                self._static.clear()
            self._static[key] = st
        _, b, vol, J, mesh = st
        c = _Ctx()
        c.pitch = p
        side = float(np.max(b[1] - b[0])) if np.all(b[1] >= b[0]) else 0.0
        c.diag = float(np.linalg.norm(b[1] - b[0]))
        c.ref = max(p, side / 64.0)
        c.scale = c.ref / p
        c.mf = default_min_feature(b) if self.min_feature is None else self.min_feature
        c.vol = max(vol, 1e-9)
        # decision 0026's stop rule; past ``length_free`` operations every further one must earn
        # proportionally more (a long program of small corrections is not a clean answer)
        n = len(obs.program)
        eps = self.eps
        if (J is not None and self.short_eps is not None and n
                and self.success_iou - self.short_window <= J.iou(obs.program) < self.success_iou):
            # judged exactly and still short of the success bar: smaller verified features are
            # still worth an operation (the length factor below keeps the program bounded)
            eps = min(eps, self.short_eps)
        c.thr = max(eps, c.mf ** 3 / c.vol) * (1.0 + max(0, n - self.length_free) / self.length_free)
        c.H = H
        c.J = J
        c.mesh = mesh  # the target mesh, when it is judged exactly (section proposals)
        # minimum component area in pixels: 4 at 64^3, the same area in mm^2 up to twice that
        c.min_area = max(int(self.min_area), int(round(self.min_area * min(c.scale, 2.0) ** 2 / 2.0)))
        c.snap_tol = max(self.snap_tol * p, c.ref)
        c.land_tol = max(1.5 * p, c.ref)
        c.union = int(np.count_nonzero(obs.current | tgt))
        c.vox_tol = 0.5e-4
        return c

    # -------------------------------------------------------- scan + detect
    def _components(self, rep: np.ndarray):
        key = _grid_key(rep)
        hit = self._comp_cache.get(key)
        if hit is not None:
            return hit
        lab, n = labels.label(rep)  # 4-connected (_STRUCT2)
        comps = []
        if n:
            objs = labels.find_objects(lab, n)
            sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
            for ci in np.argsort(-sizes, kind="stable")[:12]:
                sl = objs[ci]
                comps.append((int(sizes[ci]), sl, lab[sl] == ci + 1))
        if len(self._comp_cache) > 512:
            self._comp_cache.clear()
        self._comp_cache[key] = comps
        return comps

    def scan(self, obs, ctx: _Ctx | None = None, wide: bool = False):
        """Scan + detect + propose. Components are fitted lazily in order of an upper bound of
        their prior (area x layers; a fit score is at most 1): once ``keep_factor * k`` proposals
        exist, a component whose bound is below the weakest of them cannot reach the verified
        top ``k`` and is not fitted (``wide=True`` fits everything up to ``max_features``)."""
        if ctx is None:
            ctx = self._context(obs)
        t0 = time.perf_counter()
        max_slabs = 2 * self.max_slabs if wide else self.max_slabs
        slabs = scan_slabs(obs, ctx.min_area, self.slab_iou, max_slabs=max_slabs, ext_cov=self.ext_cov,
                           cache=self._scan_cache)
        o, p = obs.origin, obs.pitch
        # a feature of volume V changes IoU by at most about V / union, so anything below
        # thr * union / 2 cannot pass the threshold: skip it before fitting
        min_vol = 0.5 * ctx.thr * ctx.union
        regions, features, proposals = [], [], []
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
        priors: list[float] = []  # min-heap of the best keep priors so far
        keep = self.max_features if wide else int(round(self.keep_factor * self.k))
        work = []
        for bound_s, si in order:
            if len(priors) >= keep and bound_s < priors[0]:
                break
            s = slabs[si]
            nlay = s["k1"] - s["k0"] + 1
            nmax = max(nlay, s["k1e"] - s["k0e"] + 1)
            work.clear()
            for size, sl, comp in self._components(s["rep"]):  # largest first
                if size < ctx.min_area or size * nlay < min_vol:
                    continue
                if size < 0.25 * comp.size:  # thin sliver (e.g. a voxel ring left by a circle): no primitive fits
                    continue
                work.append((size * nmax * 1.001, si, size, sl, comp))
            for bound, si, size, sl, comp in work:
                if len(priors) >= keep and bound < priors[0]:
                    break
                if len(features) >= self.max_features:
                    break
                self._propose(obs, s, si, size, sl, comp, features, proposals, priors, keep, ctx)
        self._through(obs, ctx, min_vol, features, proposals, priors, keep, len(slabs))
        return regions, features, proposals, (time.perf_counter() - t0) * 1000.0

    def _through(self, obs, ctx: _Ctx, min_vol: float, features, proposals, priors, keep, si0: int) -> None:
        """Through cuts seen in projection: columns along an axis where most of the current
        solid is extra (a hole or slot through the part). On a noisy target the layers of such a
        cut differ too much to form one slab; their projection does not. Proposals are made as
        for a slab over the current solid's extent in the cut's footprint (circle fits become
        through holes); priors count the extra voxels the footprint really holds."""
        extra, cur = obs.extra, obs.current
        if not extra.any():
            return
        key = ("through", ctx.min_area) + _grid_key(extra) + _grid_key(cur)
        pseudo = self._scan_cache.get(key)
        if pseudo is None:
            pseudo = []
            for axis in (2, 1, 0):
                E = np.count_nonzero(extra, axis=axis)
                Cc = np.count_nonzero(cur, axis=axis)
                mask = (Cc >= 2) & (E * 5 >= Cc * 4)
                if np.count_nonzero(mask) < ctx.min_area:
                    continue
                Cm = np.moveaxis(cur, axis, 0)
                for size, sl, comp in self._components(mask):
                    if size < ctx.min_area or size < 0.25 * comp.size:
                        continue
                    fp = np.zeros(mask.shape, bool)
                    fp[sl] = comp
                    ks = np.flatnonzero(Cm[:, fp].any(axis=1))
                    if not len(ks):
                        continue
                    k0, k1 = int(ks[0]), int(ks[-1])
                    vox = int(E[fp].sum())
                    if vox < min_vol:
                        continue
                    pseudo.append(({"axis": axis, "k0": k0, "k1": k1, "k0e": k0, "k1e": k1, "source": "extra",
                                    "variant": "through", "rep": fp, "fill": None, "volume": vox,
                                    "rep_area": size}, size, sl, comp, vox))
            if len(self._scan_cache) > 64:
                self._scan_cache.clear()
            self._scan_cache[key] = pseudo
        for i, (s, size, sl, comp, vox) in enumerate(pseudo):
            n0 = len(proposals)
            self._propose(obs, s, si0 + i, size, sl, comp, features, proposals, [], keep, ctx)
            f = vox / max(1, size * (s["k1"] - s["k0"] + 1))
            for j in range(n0, len(proposals)):
                pr, act, fid, rid, meta = proposals[j]
                proposals[j] = (pr * f, act, fid, rid, dict(meta, variant="through-" + meta["variant"]))

    def _propose(self, obs, s, si, size, sl, comp, features, proposals, priors, keep, ctx=None):
        """Fit one component and append its proposals (and their priors to the bound heap)."""
        o, p = obs.origin, obs.pitch
        scale = ctx.scale if ctx is not None else 1.0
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
        # residual voxels the component holds (enclosed holes of a filled section are not residual)
        res_vox = max(size * nlay - enclosed, 0.1 * size * nlay)
        res_vox_e = res_vox * nlay_e / nlay
        mode = "add" if s["source"] == "missing" else "cut"
        fits = self._fit_cache.fits(comp, off, self.contour, scale)
        if ctx is not None and ctx.mesh is not None and self.sections:
            simple = max((sc for kind, _, sc in fits if kind in ("circle", "rect", "rect_round", "rect_rot")), default=0.0)
            if simple < 0.97:
                for prof, rec in self._section_profiles(obs, ctx, s, sl, comp, mode):
                    fid = f"f{len(features)}"
                    features.append({"id": fid, "kind": "section", "region_id": rid, "params": prof,
                                     "score": float(rec)})
                    prior = rec * res_vox * 1.0005
                    new = [(prior, Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1,
                                                       "mode": mode}),
                            fid, rid, {"enclosed": enclosed, "variant": s["variant"] + "+section", "section": True})]
                    if ext:
                        ze0 = float(o[na] + s["k0e"] * p)
                        ze1 = float(o[na] + (s["k1e"] + 1) * p)
                        new.append((rec * res_vox_e * 0.9995,
                                    Action("extrude", {"plane": plane, "profile": prof, "z0": ze0, "z1": ze1,
                                                       "mode": mode}),
                                    fid, rid, {"enclosed": int(round(enclosed * nlay_e / nlay)),
                                               "variant": s["variant"] + "+ext+section", "section": True}))
                    for prop in new:
                        proposals.append(prop)
                        if len(priors) < keep:
                            heapq.heappush(priors, prop[0])
                        elif prop[0] > priors[0]:
                            heapq.heapreplace(priors, prop[0])
        for kind, prof_i, score in fits:
            if score < 0.5:
                continue
            fid = f"f{len(features)}"
            prof = to_mm(prof_i, o[ua], o[va], p)
            features.append({"id": fid, "kind": kind, "region_id": rid, "params": prof, "score": float(score)})
            prior = score * res_vox
            act = Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})
            new = [(prior, act, fid, rid, {"enclosed": enclosed, "variant": s["variant"]})]
            if ext:
                ze0 = float(o[na] + s["k0e"] * p)
                ze1 = float(o[na] + (s["k1e"] + 1) * p)
                act = Action("extrude", {"plane": plane, "profile": prof, "z0": ze0, "z1": ze1, "mode": mode})
                new.append((score * res_vox_e * 0.999, act, fid, rid,
                            {"enclosed": int(round(enclosed * nlay_e / nlay)), "variant": s["variant"] + "+ext"}))
            if mode == "cut" and kind == "circle":
                # a through hole is proposed when it would remove nothing of the target outside
                # the slab inside the component's footprint
                tgm = np.moveaxis(obs.target, axis, 0)
                fp = np.zeros(s["rep"].shape, bool)
                fp[sl] = comp
                outside = tgm[: s["k0"]][:, fp].any() or tgm[s["k1"] + 1:][:, fp].any()
                if not outside:  # a through hole reaches at least as far as the extended slab
                    hole = Action("hole", {"plane": plane, "cx": prof["cx"], "cy": prof["cy"], "r": prof["r"]})
                    hp = max(prior, score * res_vox_e) * 1.001
                    new.append((hp, hole, fid, rid, {"enclosed": 0, "variant": "hole"}))
            for prop in new:
                proposals.append(prop)
                if len(priors) < keep:
                    heapq.heappush(priors, prop[0])
                elif prop[0] > priors[0]:
                    heapq.heapreplace(priors, prop[0])

    def _section_loops(self, mesh, axis: int, offset: float) -> list:
        """Loops of the mesh's section at ``offset`` (cached): ``[(loop, sign, area mm^2, (umin,
        vmin, umax, vmax))]``, sign +1 around material and -1 around a hole; ``loop`` is the raw
        ``(n, 2)`` array, simplified on demand by :meth:`_simplified` (a noisy mesh's section has
        thousands of points per loop, and most loops are rejected by their box or area first)."""
        out = []
        for L, sign, box in self._raw_section(mesh, axis, offset):
            x, y = L[:, 0], L[:, 1]
            area = abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
            out.append((L, sign, area, box))
        return out

    def _coarse_cover(self, L, comp, o, p: float, ua: int, va: int, i0: int, j0: int, n_comp: int) -> bool:
        """Cheap precheck before a loop is simplified: the loop sampled at one point per pitch of
        arc length covers at least ``section_cover - 0.1`` of the component's pixels."""
        seg = np.hypot(*(np.roll(L, -1, axis=0) - L).T)
        arc = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        bins = np.floor(arc / p)
        C = L[np.r_[True, bins[1:] != bins[:-1]]]
        if len(C) < 3:
            return True
        cu = o[ua] + (np.arange(i0, i0 + comp.shape[0]) + 0.5) * p
        cv = o[va] + (np.arange(j0, j0 + comp.shape[1]) + 0.5) * p
        m = inside(cu[:, None], cv[None, :], {"type": "polygon", "points": C.tolist()})
        return np.count_nonzero(m & comp) >= (self.section_cover - 0.1) * n_comp

    def _simplified(self, L):
        """``L`` as a profile polygon (``fitting.simplify_loop``, tolerance ``section_tol`` of its
        span), memoised by the loop object; None when it cannot be one."""
        hit = self._simple.get(id(L))
        if hit is not None and hit[0] is L:
            return hit[1]
        from .fitting import simplify_loop

        span = float(max(np.ptp(L[:, 0]), np.ptp(L[:, 1])))
        pts = simplify_loop(L, max(1e-3, self.section_tol * span))
        if len(self._simple) > 512:
            self._simple.clear()
        self._simple[id(L)] = (L, pts)
        return pts

    def _section_profiles(self, obs, ctx: _Ctx, s, sl, comp, mode: str):
        """Profiles from the target mesh's exact section through the middle of a slab (M3): a loop
        around material (adds) or around a hole (cuts) that covers at least ``section_cover`` of
        the component, and whose own change to the middle layer (new material for an add, removed
        material for a cut) lies at least ``section_prec`` inside the slab's residual cross-section:
        a section through the middle of a slab is only proposed where it stands for the slab.
        Returns ``[(profile, coverage)]`` (at most one)."""
        axis = s["axis"]
        ua, va, na = PLANE_AXES[NORMAL_TO_PLANE[axis]]
        o, p = obs.origin, float(obs.pitch)
        zmid = float(o[na] + 0.5 * (s["k0"] + s["k1"] + 1) * p)
        loops = self._section_loops(ctx.mesh, axis, zmid)
        if not loops:
            return []
        rep = s["rep"]
        nu, nv = rep.shape
        i0, j0 = sl[0].start, sl[1].start
        ci0, ci1 = (float(o[ua] + (i0 - 1) * p), float(o[ua] + (i0 + comp.shape[0] + 1) * p))
        cj0, cj1 = (float(o[va] + (j0 - 1) * p), float(o[va] + (j0 + comp.shape[1] + 1) * p))
        n_comp = int(np.count_nonzero(comp))
        want = 1 if mode == "add" else -1
        cur = None
        best = None
        for L, sign, area, (bu0, bv0, bu1, bv1) in loops:
            if sign != want or bu1 < ci0 or bu0 > ci1 or bv1 < cj0 or bv0 > cj1:
                continue
            if mode == "cut" and area > 1.5 * n_comp * p * p:
                continue
            if area < 0.5 * self.section_cover * n_comp * p * p:
                continue  # too small to cover the component (room left for the voxel boundary)
            if not self._coarse_cover(L, comp, o, p, ua, va, i0, j0, n_comp):
                continue
            pts = self._simplified(L)
            if pts is None:
                continue
            a0 = max(0, int(math.floor((bu0 - o[ua]) / p)))
            a1 = min(nu, int(math.ceil((bu1 - o[ua]) / p)) + 1)
            b0 = max(0, int(math.floor((bv0 - o[va]) / p)))
            b1 = min(nv, int(math.ceil((bv1 - o[va]) / p)) + 1)
            if a1 <= a0 or b1 <= b0:
                continue
            cu = o[ua] + (np.arange(a0, a1) + 0.5) * p
            cv = o[va] + (np.arange(b0, b1) + 0.5) * p
            prof = {"type": "polygon", "points": pts}
            m = inside(cu[:, None], cv[None, :], prof)
            # coverage of the component (in the loop's window)
            w = np.zeros(m.shape, bool)
            x0, x1 = max(i0, a0), min(i0 + comp.shape[0], a1)
            y0, y1 = max(j0, b0), min(j0 + comp.shape[1], b1)
            if x1 > x0 and y1 > y0:
                w[x0 - a0:x1 - a0, y0 - b0:y1 - b0] = comp[x0 - i0:x1 - i0, y0 - j0:y1 - j0]
            rec = float(np.count_nonzero(m & w)) / max(n_comp, 1)
            if rec < self.section_cover or (best is not None and rec <= best[1]):
                continue
            if cur is None:
                kmid = (s["k0"] + s["k1"]) // 2
                cur = np.take(obs.current, kmid, axis=axis)
            c = cur[a0:a1, b0:b1]
            change = m & ~c if mode == "add" else m & c
            n_ch = int(np.count_nonzero(change))
            if n_ch == 0 or np.count_nonzero(change & rep[a0:a1, b0:b1]) < self.section_prec * n_ch:
                continue
            best = (prof, rec)
        return [best] if best is not None else []

    def _hint_proposals(self, H: HintIndex, obs, ctx: _Ctx | None = None):
        """Candidates straight from the hints: hint cylinders (exact centre and radius; a hole over
        the cylinder's full extent first, then each band on its own) and, with ``ctx``, thin
        plates, ribs and slots between two hint planes closer than about two voxels."""
        out = []
        p3 = obs.pitch ** 3
        for ci, c in enumerate(H.cylinders):
            if c["n1"] <= c["n0"]:
                continue
            plane = NORMAL_TO_PLANE[int(c["axis"])]
            prof = {"type": "circle", "cx": c["cu"], "cy": c["cv"], "r": c["r"]}
            fid = f"h{ci}"
            parts = c.get("parts") or [[c["n0"], c["n1"], c.get("area_frac", 1.0)]]
            if c.get("area_frac", 1.0) >= self.hint_min_frac:
                prior = math.pi * c["r"] ** 2 * (c["n1"] - c["n0"]) / p3
                if c["concave"]:
                    out.append((prior * 1.001,
                                Action("hole", {"plane": plane, "cx": c["cu"], "cy": c["cv"], "r": c["r"]}),
                                fid, "hints", {"enclosed": 0, "variant": "hint-hole", "cyl": ci}))
                    out.append((prior, Action("extrude", {"plane": plane, "profile": prof, "z0": c["n0"],
                                                          "z1": c["n1"], "mode": "cut"}),
                                fid, "hints", {"enclosed": 0, "variant": "hint-cut", "cyl": ci}))
                else:
                    out.append((prior, Action("extrude", {"plane": plane, "profile": prof, "z0": c["n0"],
                                                          "z1": c["n1"], "mode": "add"}),
                                fid, "hints", {"enclosed": 0, "variant": "hint-add", "cyl": ci}))
            if len(parts) > 1:
                mode = "cut" if c["concave"] else "add"
                for pi, (n0, n1, fr) in enumerate(parts):
                    if fr < self.hint_min_frac or n1 <= n0:
                        continue
                    prior = math.pi * c["r"] ** 2 * (n1 - n0) / p3 * 0.999
                    out.append((prior, Action("extrude", {"plane": plane, "profile": prof, "z0": n0, "z1": n1,
                                                          "mode": mode}),
                                f"{fid}p{pi}", "hints", {"enclosed": 0, "variant": f"hint-{mode}-part", "cyl": ci,
                                                         "part": pi}))
        if ctx is not None and H.walls:
            thin = 2.5 * ctx.pitch
            for wi, w in enumerate(H.walls):
                t = float(w["t"])
                if t > thin or t < ctx.mf:
                    continue
                ax = int(w["axis"])
                plane = NORMAL_TO_PLANE[ax]
                u0, v0, u1, v1 = (float(x) for x in w["box"])
                if u1 - u0 < ctx.mf or v1 - v0 < ctx.mf:
                    continue
                prof = {"type": "rect", "cx": (u0 + u1) / 2, "cy": (v0 + v1) / 2, "w": u1 - u0, "h": v1 - v0}
                mode = "add" if w["kind"] == "wall" else "cut"
                prior = float(w.get("area", (u1 - u0) * (v1 - v0))) * t / p3
                out.append((prior, Action("extrude", {"plane": plane, "profile": prof, "z0": float(w["lo"]),
                                                      "z1": float(w["hi"]), "mode": mode}),
                            f"w{wi}", "hints", {"enclosed": 0, "variant": f"hint-{w['kind']}", "wall": wi}))
        return out

    # -------------------------------------------------------- refine
    def _slack(self, g: float) -> float:
        """How much voxel gain an exact (hint) value may cost against a voxel-fitted one."""
        return max(self.tie_tol, min(self.twin_slack * abs(g), 0.5 * self.eps))

    def refine(self, ev: GainEvaluator, a: Action, g: float, pitch: float, H: HintIndex | None = None,
               ctx: _Ctx | None = None):
        mf = ctx.mf if ctx is not None else 0.0
        a, g = self._descend(ev, a, g, pitch, H, mf)
        if H is not None:  # land on the hints: the whole action at once, else one number at a time
            tol = ctx.snap_tol if ctx is not None else self.snap_tol * pitch
            b = snap_action(a, H, tol)
            if b is not None and not _too_small(b, mf):
                gb = ev.gain(b)
                if gb >= g - self._slack(g):
                    return self._descend(ev, b, gb, pitch, H, mf)
            moved = False
            for path in _numeric_paths(a):
                b = _snap_path(a, path, H, tol)
                if b is None or not _quick_valid(b, path) or _too_small(b, mf):
                    continue
                gb = ev.gain(b)
                if gb >= g - self.tie_tol:
                    a, g, moved = b, gb, True
            if moved:
                a, g = self._descend(ev, a, g, pitch, H, mf)
        return a, g

    def _descend(self, ev: GainEvaluator, a: Action, g: float, pitch: float, H: HintIndex | None,
                 mf: float = 0.0):
        """Coordinate descent with steps of 1, 1/2 and 1/4 pitch. A move must raise the IoU (by
        more than ``eps`` when it leaves a hint value) and, when it adds wrong voxels, add at
        least ``refine_ratio`` times as many right ones: early in an episode IoU alone would
        accept a layer that is one third wrong, which a later step then has to cut away. No move
        takes a dimension below ``mf``."""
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
                            if b is None or not _quick_valid(b, path) or _too_small_fast(b, mf):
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
    def _clean_raw(self, obs, proposals, seen, ctx: _Ctx):
        out = []
        for prior, act, fid, rid, meta in sorted(proposals, key=lambda x: -x[0]):
            act = _round_action(_drop_small_corner(act, ctx.mf))
            key = _key(act)
            if key in seen or key in obs.banned or not _valid(act) or _too_small(act, ctx.mf):
                continue
            seen.add(key)
            out.append((prior, act, fid, rid, meta))
        return out

    def _prepared(self, obs, proposals, H: HintIndex | None, ctx: _Ctx):
        """Deduplicated, valid, not banned, large enough; raw ones sorted by prior (descending).
        Returns (raw list, hint list, seen keys) of (prior, action, fid, rid, meta)."""
        seen: set = set()
        raw = self._clean_raw(obs, proposals, seen, ctx)
        hints = []
        if H is not None:
            applied = {_key(_round_action(a)) for a in obs.program}
            hp = [(prior, _round_action(act), fid, rid, meta) for prior, act, fid, rid, meta in
                  self._hint_proposals(H, obs, ctx)]
            done_cyl = {meta["cyl"] for _, act, _, _, meta in hp if "cyl" in meta and _key(act) in applied}
            for prior, act, fid, rid, meta in hp:
                key = _key(act)
                if ("cyl" in meta and meta["cyl"] in done_cyl) or key in seen or key in obs.banned or not _valid(act):
                    continue  # a cylinder already in the program has nothing left to give
                if _too_small(act, ctx.mf):
                    continue
                seen.add(key)
                hints.append((prior, act, fid, rid, dict(meta, hint=True)))
        return raw, hints, seen

    def _measure(self, ev: GainEvaluator, item):
        prior, act, fid, rid, meta = item
        new_iou, prec, good, bad = ev.detail_counts(act)
        g = new_iou - ev.base
        enclosed = meta.get("enclosed", 0)
        adj = good / (good + max(0, bad - enclosed)) if good + bad else 0.0
        m = {"feature_id": fid, "region_id": rid, "prior": float(prior), "verified_gain": float(g),
             "precision": float(prec), "clean": bool(adj >= self.clean_prec), "net_precision": float(adj),
             "changed": int(good + bad), "enclosed": int(enclosed)}
        for k in ("variant", "snapped", "hint", "cyl", "wall", "part", "section"):
            if k in meta:
                m[k] = meta[k]
        return Candidate(act, g, 0.0, m), meta.get("twin"), meta.get("cyl")

    def _verify(self, obs, ev: GainEvaluator, raw, hints, seen, H: HintIndex | None, ctx: _Ctx, ranker=None):
        """Verify candidates chunk by chunk (contract K7, M3 form). The first chunk is the ``k``
        best raw proposals by prior, their snapped twins and every hint proposal; later chunks
        hold ``k`` more raw proposals each, until a chunk holds a candidate whose gain is above
        the threshold. The verified set depends on the priors only. A ``ranker`` (called once per
        decision on every unverified candidate, each with ``meta["prior"]``) orders the
        measurements inside a chunk and nothing else: the measured items are put back into the
        order of the priors before they are resolved, so the chosen program cannot depend on the
        ranker (a ranker may change time only)."""
        banned = obs.banned
        tol = ctx.snap_tol
        items = []  # verified (Candidate, twin key, cyl), in the order of the priors

        def twins_of(chunk):
            out = []
            if H is None:
                return out
            for prior, act, fid, rid, meta in chunk:
                if meta.get("hint"):
                    continue
                b = snap_action(act, H, tol)
                if b is None:
                    continue
                b = _round_action(_drop_small_corner(b, ctx.mf))
                bk = _key(b)
                if bk not in seen and bk not in banned and _valid(b) and not _too_small(b, ctx.mf):
                    seen.add(bk)
                    out.append((prior, b, fid, rid, dict(meta, snapped=True, twin=_key(act))))
            return out

        rank = None
        if ranker is not None:
            allc = raw + hints
            cands = []
            for prior, act, fid, rid, meta in allc:
                m = {"prior": float(prior), "feature_id": fid, "region_id": rid}
                for k_ in ("variant", "hint", "cyl", "wall", "enclosed"):
                    if k_ in meta:
                        m[k_] = meta[k_]
                cands.append(Candidate(act, float(prior), 0.0, m))
            scores = [float(x) for x in ranker(obs, cands)] if cands else []
            if len(scores) != len(cands):
                raise ValueError(f"ranker returned {len(scores)} scores for {len(cands)} candidates")
            rank = {_key(c.action): sc for c, sc in zip(cands, scores)}

        def run(chunk):
            todo = chunk + twins_of(chunk)
            order = list(range(len(todo)))
            if rank is not None:  # measurement order only; a twin follows its raw candidate's score
                order.sort(key=lambda i: (-rank.get(_key(todo[i][1]), rank.get(todo[i][4].get("twin"), 0.0)), i))
            got = {}
            for i in order:
                got[i] = self._measure(ev, todo[i])
            items.extend(got[i] for i in range(len(todo)))

        def accepted() -> bool:
            return max((c.score for c, _, _ in items), default=-math.inf) > ctx.thr

        run(raw[: self.k] + hints)
        rest = raw[self.k:]
        n_chunks = 1
        while rest and not accepted():
            run(rest[: self.k])
            rest = rest[self.k:]
            n_chunks += 1
        self._n_chunks += n_chunks
        self._unverified = rest
        return self._resolve(items)

    def _resolve(self, items):
        verified = [c for c, _, _ in items]
        by_key = {_key(c.action): c for c in verified}
        twin_of = {id(c): tw for c, tw, _ in items}
        cyl_of = {id(c): cy for c, _, cy in items}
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
            if (cyl_of[id(c)] is not None and c.action.op == "extrude" and c.action.params["mode"] == "cut"
                    and "part" not in c.meta):
                h = holes.get(cyl_of[id(c)])
                if h is not None:
                    drop.add(id(c) if h.score >= c.score - 1e-9 else id(h))
        verified = [c for c in verified if id(c) not in drop]
        verified.sort(key=lambda c: -c.score)  # stable: equal gains keep the verification order
        return verified

    def _order(self, verified, thr: float | None = None, exact: bool = False):
        """'Designed' order: among candidates within a factor of the best gain, prefer adds before
        cuts, then clean ones, then the highest gain; gains within ``tie_tol`` of that count as a
        tie, broken toward the simpler action (hole < circle < rect < polygon, fewer points),
        then toward hint-based or snapped ones. Voxel gains of hint-based candidates get a wider
        tie window (tessellation noise); exact gains (``exact``) only 0.2% of the leader's."""
        thr = self.eps if thr is None else thr
        if verified and verified[0].score > thr:
            top = verified[0].score
            pool = [c for c in verified if c.score >= self.pool_frac * top and c.score > thr]
            pool.sort(key=lambda c: (_is_add(c.action), c.meta["clean"], _value(c)), reverse=True)
            lead = pool[0]

            # hint-based candidates carry the mesh's exact numbers: a few voxels of tessellation
            # difference (a 64-gon is not a circle) must not let a voxel-fitted polygon win
            def tied(c):
                if _is_add(c.action) != _is_add(lead.action) or c.meta["clean"] != lead.meta["clean"]:
                    return False
                if exact:
                    return c.score >= lead.score - max(self.tie_tol, 0.002 * abs(lead.score))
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

    # -------------------------------------------------------- exact choice
    def _land(self, ev: GainEvaluator, J: _Judge, obs, cand: Candidate, ctx: _Ctx, refine: bool):
        """The best exact variant of one candidate: itself, refined in voxels (``refine``), and
        each landed on the hints. A variant must change voxels and not lower the voxel IoU (the
        loop would revert it). Ties go to the variant on the hints, then to the simpler one."""
        a0 = cand.action
        variants = [(a0, False)]
        exact_numbers = bool(cand.meta.get("hint")) and "wall" not in cand.meta
        if exact_numbers or cand.meta.get("section"):
            # a hint cylinder carries the mesh's numbers: nothing to refine or land; a section
            # profile is the mesh's own outline: only its slab ends are landed on the hints
            refine = False
        if refine and a0.op in ("extrude", "hole"):
            a, _ = self.refine(ev, a0, cand.score, ctx.pitch, ctx.H, ctx)
            a = _round_action(a)
            if _valid(a) and _key(a) != _key(a0):
                variants.append((a, False))
        if ctx.H is not None and not exact_numbers:
            for a, _ in list(variants):
                for tol in ((ctx.land_tol, ctx.pitch) if refine else (ctx.land_tol,)):
                    b = snap_action(a, ctx.H, tol)
                    if b is not None:
                        b = _round_action(_drop_small_corner(b, ctx.mf))
                        if _valid(b) and not _too_small(b, ctx.mf):
                            variants.append((b, True))
        F = _face_index(ctx.H, obs.program) if self.face_land and not exact_numbers else None
        if F is not None:
            for a, _ in list(variants):
                b = snap_action(a, F, ctx.mf)
                if b is not None:
                    b = _round_action(_drop_small_corner(b, ctx.mf))
                    if _valid(b) and not _too_small(b, ctx.mf):
                        variants.append((b, "face"))
        best = None
        faces = []
        seen = set()
        for a, landed in variants:
            k = _key(a)
            if k in seen or k in obs.banned:
                continue
            seen.add(k)
            vi, _, vg, vb = ev.detail_counts(a)
            gv = vi - ev.base
            if vg + vb == 0 or gv < -ctx.vox_tol:
                continue
            ei, eprec, _, _, ebase = J.detail(obs.program, a)
            ge = ei - ebase
            hinted = bool(cand.meta.get("hint")) or bool(cand.meta.get("snapped")) or bool(landed)
            rank = (round(ge, 6), hinted, -_complexity(a))
            if landed == "face":
                faces.append((ge, a, gv, eprec))
                continue
            if best is None or rank > best[0]:
                best = (rank, a, ge, gv, eprec, hinted)
        if faces:
            # a face within min_feature of an existing face lands on it unless that costs more
            # than a near tie of the exact gain (no faces that almost coincide, decision 0025)
            ge, a, gv, eprec = max(faces, key=lambda f: f[0])
            if best is None or ge >= best[2] - max(1e-5, 5e-4 * abs(best[2])):
                best = ((round(ge, 6), True, -_complexity(a)), a, ge, gv, eprec, True)
        if best is None:
            return None
        _, a, ge, gv, eprec, hinted = best
        if refine and ctx.H is not None and a.op in ("extrude", "hole"):
            a2, ge2, gv2, ep2 = self._land_values(ev, J, obs, a, ge, ctx)
            if _key(a2) != _key(a):
                a, ge, gv, eprec, hinted = a2, ge2, gv2, ep2, True
        if not hinted and not exact_numbers:
            a2, ge2, gv2, ep2 = self._exact_circle(ev, J, obs, a, ge, ctx)
            if _key(a2) != _key(a):
                a, ge, gv, eprec = a2, ge2, gv2, ep2
        meta = dict(cand.meta, exact_gain=float(ge), verified_gain=float(gv), exact_precision=float(eprec))
        if not cand.meta.get("enclosed"):  # judged on the real surface (a filled add keeps its voxel flag)
            meta["clean"] = bool(eprec >= self.clean_prec)
            meta["net_precision"] = float(eprec)
        if _key(a) != _key(a0):
            meta["refined"] = True
            meta["gain_before_refine"] = float(cand.score)
        if hinted and not cand.meta.get("hint"):
            meta["snapped"] = True
        return Candidate(a, float(ge), 0.0, meta)

    def _exact_circle(self, ev: GainEvaluator, J: _Judge, obs, a: Action, ge: float, ctx: _Ctx):
        """A circle without a hint (a hole or a round extrude fitted from voxels, e.g. on a noisy
        mesh) gets its centre and radius from a short exact line search in steps of 1/2 and 1/4
        pitch: a voxel fit of a small circle is biased by a fraction of a pitch, which is a few
        per cent of its area. Returns (action, exact gain, voxel gain, exact precision)."""
        if a.op == "hole":
            paths = [("r",), ("cx",), ("cy",)]
        elif a.op == "extrude" and a.params["profile"]["type"] == "circle":
            paths = [("profile", "r"), ("profile", "cx"), ("profile", "cy")]
        else:
            return a, ge, ev.detail_counts(a)[0] - ev.base, 1.0
        eprec = J.detail(obs.program, a)[1]
        steps = (0.5 * ctx.pitch, 0.25 * ctx.pitch)
        s = self._section_circle(J, obs, a, ctx)
        if s is not None and ev.detail_counts(s)[0] - ev.base >= -ctx.vox_tol:
            ei, ep, _, _, eb = J.detail(obs.program, s)
            if ei - eb > ge - 1e-9:
                # the circle of the mesh's own section is within a fraction of a pitch of the best
                # one: the search starts there with the fine step only (a section of a noisy mesh
                # is one sample of the wall, so it is not taken as final)
                a, ge, eprec = s, ei - eb, ep
                steps = (0.25 * ctx.pitch,)
        for step in steps:
            improved = True
            n = 0
            while improved and n < 12:
                improved = False
                for path in paths:
                    for d in (step, -step):
                        b = _bump(a, path, d)
                        if b is None:
                            continue
                        b = _round_action(b)
                        if not _valid(b) or _too_small(b, ctx.mf) or _key(b) in obs.banned:
                            continue
                        ei, ep, _, _, eb = J.detail(obs.program, b)
                        n += 1
                        if ei - eb > ge + 1e-6:
                            a, ge, eprec, improved = b, ei - eb, ep, True
                            break
        vi = ev.detail_counts(a)[0]
        return a, ge, vi - ev.base, eprec

    def _section_circle(self, J: _Judge, obs, a: Action, ctx: _Ctx) -> Action | None:
        """``a`` (a hole or a circle extrude) with the circle of the target mesh's exact section
        through the middle of its extent along the axis: the section loop around a hole (cut,
        hole) or around material (add) whose centre lies within half the radius (at least two
        pitches) of ``a``'s and whose least-squares circle fits it to 2% of the radius plus a
        tenth of a pitch. None when there is no such loop (M3, ``circle_sections``)."""
        if not self.circle_sections or ctx.mesh is None or not J.ok:
            return None
        p = a.params
        ua, va, na = PLANE_AXES[p["plane"]]
        if a.op == "hole":
            cx, cy, r = float(p["cx"]), float(p["cy"]), float(p["r"])
            want = -1
        else:
            pr = p["profile"]
            cx, cy, r = float(pr["cx"]), float(pr["cy"]), float(pr["r"])
            want = 1 if p["mode"] == "add" else -1
        lo, hi = float(J._tlo[na]), float(J._thi[na])
        if p.get("z0") is not None and p.get("z1") is not None:
            lo, hi = max(lo, float(p["z0"])), min(hi, float(p["z1"]))
        if hi - lo <= 0:
            return None
        offsets = [0.5 * (lo + hi)]
        if a.op == "hole" and (p.get("z0") is None or p.get("z1") is None):
            # a through hole may lie in one part of the target's extent: section where the
            # target's voxels have a hole there (centre empty, a ring around it full)
            z = _hole_layers(obs, na, ua, va, cx, cy, r)
            offsets = [z] if z is not None else []
        best = None
        for z in offsets:
            best = self._fit_section_circle(ctx, na, z, want, cx, cy, r)
            if best is not None:
                break
        if best is None:
            return None
        fu, fv, fr, _ = best
        q = dict(p)
        if a.op == "hole":
            q.update(cx=fu, cy=fv, r=fr)
        else:
            q["profile"] = dict(p["profile"], cx=fu, cy=fv, r=fr)
        b = _round_action(Action(a.op, q))
        if _key(b) == _key(a) or not _valid(b) or _too_small(b, ctx.mf) or _key(b) in obs.banned:
            return None
        return b

    def _fit_section_circle(self, ctx: _Ctx, na: int, offset: float, want: int, cx: float, cy: float, r: float):
        best = None
        for L, sign, (u0, v0, u1, v1) in self._raw_section(ctx.mesh, na, offset):
            if sign != want or len(L) < 6:
                continue
            if math.hypot(0.5 * (u0 + u1) - cx, 0.5 * (v0 + v1) - cy) > max(0.5 * r, 2.0 * ctx.pitch):
                continue
            if not 0.6 * r <= 0.25 * ((u1 - u0) + (v1 - v0)) <= 1.6 * r:
                continue
            f = fit_circle(L)
            if f is None or f[3] > 0.02 * f[2] + 0.1 * ctx.pitch:
                continue
            d = math.hypot(f[0] - cx, f[1] - cy) + abs(f[2] - r)
            if best is None or d < best[0]:
                best = (d, f)
        return None if best is None else best[1]

    def _raw_section(self, mesh, axis: int, offset: float) -> list:
        """Unsimplified section loops of the mesh (cached): ``[(points, sign, (umin, vmin, umax,
        vmax))]``; sign +1 around material, -1 around a hole."""
        key = ("raw", id(mesh), int(axis), round(float(offset), 4))
        hit = self._sections.get(key)
        if hit is not None and hit[0] is mesh:
            return hit[1]
        out = []
        try:
            from .mesh_hints import section_loops
        except ImportError:
            section_loops = None
        if section_loops is not None:
            for L in section_loops(mesh, axis, offset):
                x, y = L[:, 0], L[:, 1]
                area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
                if area != 0:
                    out.append((L, 1 if area > 0 else -1,
                                (float(x.min()), float(y.min()), float(x.max()), float(y.max()))))
        if len(self._sections) > 256:
            self._sections.clear()
        self._sections[key] = (mesh, out)
        return out

    def _land_values(self, ev: GainEvaluator, J: _Judge, obs, a: Action, ge: float, ctx: _Ctx):
        """Coordinate-wise landing judged exactly: move one number at a time onto a nearby hint
        (``_path_alternatives`` within 1.5 x the landing tolerance) when that raises the exact
        gain; two passes. Returns (action, exact gain, voxel gain, exact precision).

        M3 (``land_vox_filter``): a move that lowers the voxel IoU below the current action's is
        not judged. This is a measured filter, not a bound: on five dev files none of 152 such
        moves raised the exact gain, and they were most of this step's exact judgements
        (docs/results/m3-B-search.md)."""
        tol = 1.5 * ctx.land_tol
        vi, _, _, _ = ev.detail_counts(a)
        gv = vi - ev.base
        eprec = 1.0
        for _ in range(2):
            improved = False
            for path in _numeric_paths(a):
                for b in _path_alternatives(a, path, ctx.H, tol):
                    b = _round_action(b)
                    if not _valid(b) or _too_small(b, ctx.mf) or _key(b) in obs.banned:
                        continue
                    bi, _, bg, bb = ev.detail_counts(b)
                    if bg + bb == 0 or bi - ev.base < -ctx.vox_tol:
                        continue
                    if self.land_vox_filter and bi < vi - 1e-12:
                        continue
                    ei, ep, _, _, eb = J.detail(obs.program, b)
                    if ei - eb > ge + 1e-6:
                        a, ge, gv, eprec, improved = b, ei - eb, bi - ev.base, ep, True
                        vi = bi
                        break
            if not improved:
                break
        return a, ge, gv, eprec

    def _exact_choice(self, obs, ev: GainEvaluator, ordered, ctx: _Ctx):
        """Re-score the best few voxel candidates and the hint candidates by their exact gain
        (each in its best landed variant) and order them by the designed order on exact gains."""
        J = ctx.J
        pool = []
        keys = set()
        kinds = set()
        for c in ordered:
            if len(pool) >= self.exact_top:
                break
            if c.score > 0.5 * ctx.thr and not c.meta.get("hint"):
                pool.append(c)
                keys.add(_key(c.action))
                kinds.add(_shape_kind(c.action))
        if pool:  # near ties of another shape (a slot as a rounded rect, not a polygon)
            top = pool[0].score
            extra = 0
            for c in ordered:
                if extra >= 2 or c.score < 0.9 * top:
                    continue
                k = _shape_kind(c.action)
                if c.meta.get("hint") or _key(c.action) in keys or k in kinds:
                    continue
                pool.append(c)
                keys.add(_key(c.action))
                kinds.add(k)
                extra += 1
        hint_c = [c for c in ordered if c.meta.get("hint") and _key(c.action) not in keys
                  and c.meta.get("changed", 1) > 0 and c.score >= -ctx.vox_tol]
        hint_c.sort(key=lambda c: -c.score)
        pool += hint_c[:3]
        out = []
        lead = None
        for i, c in enumerate(pool):
            if lead is not None and "wall" not in c.meta:
                # the others are re-scored only when the voxels misjudged the leader, or on a
                # near tie between candidates that are not both exact hint features; a thin
                # hint feature (wall, slot) is always re-scored
                le, lv, lh = lead
                misjudged = abs(le - lv) > 0.15 * abs(lv)
                near_tie = c.score >= 0.9 * lv and not (lh and c.meta.get("hint"))
                if c.score < 0.6 * le or not (misjudged or near_tie):
                    continue
            e = self._land(ev, J, obs, c, ctx, refine=(i == 0))
            if e is not None:
                out.append(e)
                if lead is None:
                    lead = (e.score, e.meta.get("verified_gain", c.score), bool(c.meta.get("hint")))
        out.sort(key=lambda c: -c.score)
        return self._order(out, ctx.thr, exact=True)

    # -------------------------------------------------------- decide
    def _greedy(self, obs, H, ctx: _Ctx | None = None, inner: bool = False, inner_exact: bool = False):
        """One greedy decision: (best candidate or None, verified list, stage, ev, scan output).
        ``inner``: a rollout step (no ranker, no lookahead); it judges in voxels unless
        ``inner_exact`` (the end state is judged exactly by the caller either way)."""
        if ctx is None:
            ctx = self._context(obs)
        if inner and not inner_exact:
            ctx.J = None
        regions, features, proposals, obs_ms = self.scan(obs, ctx)
        t0 = time.perf_counter()
        ev = GainEvaluator(obs)
        raw, hints, seen = self._prepared(obs, proposals, H, ctx)
        verified = self._verify(obs, ev, raw, hints, seen, H, ctx, None if inner else self.ranker)
        if not verified or verified[0].score <= ctx.thr:
            # nothing acceptable among the components the prior bound kept: look at all of them
            t1 = time.perf_counter()
            regions2, features2, proposals2, ms2 = self.scan(obs, ctx, wide=True)
            obs_ms += ms2
            t0 += (time.perf_counter() - t1)
            raw2 = self._clean_raw(obs, proposals2, seen, ctx)
            if raw2:
                more = self._verify(obs, ev, raw2, [], seen, H, ctx, None)
                verified = sorted(verified + more, key=lambda c: -c.score)
                features = features + features2
        verified = self._order(verified, ctx.thr)
        best = verified[0] if verified else None
        stage = "add/cut"
        if ctx.J is not None and verified:
            ex = self._exact_choice(obs, ev, verified, ctx)
            best = self._first_clean(obs, ex, ctx)
            if best is None and not inner:
                # the voxels accepted candidates the exact judge rejects (noise slivers): verify
                # what verification skipped (the rest and every component) and judge those
                best, verified, ex = self._exact_fallback(obs, ev, verified, seen, H, ctx)
            if best is not None:
                exk = {_key(e.action) for e in ex}
                verified = ex + [c for c in verified if _key(c.action) not in exk]
        elif best is not None and best.score > ctx.thr:
            a, g = self.refine(ev, best.action, best.score, obs.pitch, H, ctx)
            a = _round_action(a)
            if _key(a) not in obs.banned and _key(a) != _key(best.action) and _valid(a):
                best = Candidate(a, g, 0.0, dict(best.meta, refined=True, verified_gain=float(g),
                                                 gain_before_refine=float(best.score)))
                verified[0] = best
        else:
            best = None
        if best is not None and not inner and self.cavity_lookahead and len(obs.program) < self.lookahead_ops:
            best, verified = self._cavity_lookahead(obs, ev, best, verified, H, ctx)
        if best is None:
            stage = "fillet"
            fil = self._fillet_candidates(obs, ev, obs.banned, H, ctx)
            verified = fil + verified
            best = fil[0] if fil and fil[0].score > ctx.thr else None
        dec_ms = (time.perf_counter() - t0) * 1000.0
        return best, verified, stage, ev, (regions, features, proposals, obs_ms, dec_ms)

    def _first_clean(self, obs, ex, ctx: _Ctx):
        """The first exactly judged candidate above the threshold that gives the part no body the
        target does not have (an add floating apart from the part, a cut that splits off a
        piece), moved to the front of ``ex``; None when there is none."""
        tol = max(1e-3, 1e-4 * ctx.diag)
        for i, c in enumerate(ex):
            if c.score <= ctx.thr:
                break
            if self.single_body and ctx.J.creates_body(obs.program, c.action, tol):
                c.meta["new_body"] = True
                continue
            if i:
                ex.insert(0, ex.pop(i))
            return c
        return None

    def _exact_fallback(self, obs, ev: GainEvaluator, verified, seen, H, ctx: _Ctx):
        """Second exact round when every judged candidate failed: verify the raw proposals left
        unverified and those of a wide scan, then judge the new ones (best few by voxel gain).
        Returns (best or None, verified list, exact-ordered list)."""
        rest = list(getattr(self, "_unverified", None) or [])
        _, _, proposals2, _ = self.scan(obs, ctx, wide=True)
        rest += self._clean_raw(obs, proposals2, seen, ctx)
        if not rest:
            return None, verified, []
        more = self._verify(obs, ev, rest, [], seen, H, ctx, None)
        judged = {_key(c.action) for c in verified}
        more = [c for c in more if _key(c.action) not in judged and c.score > 0.5 * ctx.thr]
        if not more:
            return None, verified, []
        ex = self._exact_choice(obs, ev, self._order(more, ctx.thr), ctx)
        best = self._first_clean(obs, ex, ctx)
        return best, sorted(verified + more, key=lambda c: -c.score), ex

    def _cavity_lookahead(self, obs, ev, best: Candidate, verified, H, ctx: _Ctx):
        """An add whose filled cross-section encloses a cavity (an open box, a frame) loses to its
        floor in one step but wins in two (block, then the pocket). Compare the two by a two-step
        rollout (exact IoU of the end state when the judge is on) and keep the better sequence."""
        cands = [c for c in verified if _is_add(c.action) and c.meta.get("enclosed", 0) > 0
                 and _key(c.action) != _key(best.action)
                 and c.meta.get("changed", 0) > 0 and c.meta.get("verified_gain", c.score) > ctx.thr
                 and c.meta["enclosed"] >= 0.15 * c.meta["changed"]]
        cands.sort(key=lambda c: -c.meta.get("verified_gain", c.score) * c.meta.get("net_precision", 1.0))
        firsts = []
        if cands and ctx.J is not None and self.single_body and obs.program:
            tol = max(1e-3, 1e-4 * ctx.diag)
            cands = [c for c in cands[:3] if not ctx.J.creates_body(obs.program, c.action, tol)]
        if cands:
            F = cands[0]
            g0 = F.meta.get("verified_gain", F.score)
            a, g = self.refine(ev, F.action, g0, obs.pitch, H, ctx)
            a = _round_action(a)
            if not _valid(a) or _key(a) in obs.banned:
                a, g = F.action, g0
            firsts.append(Candidate(a, g, 0.0, dict(F.meta, refined=True, cavity=True, verified_gain=float(g))))
        if not obs.program and ev.base + best.meta.get("verified_gain", best.score) < 0.6:
            # the part's bounding block (then the pockets), when the greedy first step explains
            # little of the part (a box, a frame)
            blk = self._bbox_block(obs, ctx)
            if blk is not None and _key(blk) not in {_key(c.action) for c in firsts} and _key(blk) != _key(best.action):
                vi, _, vg, vb = ev.detail_counts(blk)
                if vg + vb > 0 and vi - ev.base > ctx.thr:
                    firsts.append(Candidate(blk, vi - ev.base, 0.0, {"variant": "block", "cavity": True,
                                                                     "verified_gain": float(vi - ev.base),
                                                                     "clean": False, "net_precision": 1.0,
                                                                     "hint": ctx.H is not None}))
        if not firsts:
            return best, verified
        res = []
        for c in [best] + firsts:
            iou, n, prog = self._rollout(obs, c, H, ctx)
            if ctx.J is not None:
                iou = ctx.J.iou(prog)
            res.append(iou - self.lookahead_lambda * n)
        i = int(np.argmax(res))
        if i == 0 or res[i] <= res[0] + self.tie_tol:
            return best, verified
        F = firsts[i - 1]
        F.meta["lookahead"] = [{"label": action_label(c.action), "objective": float(r)}
                               for c, r in zip([best] + firsts, res)]
        if ctx.J is not None:
            ei, _, _, _, eb = ctx.J.detail(obs.program, F.action)
            F.meta["exact_gain"] = float(ei - eb)
            F.score = float(ei - eb)
        return F, [F] + [c for c in verified if c is not best and _key(c.action) != _key(F.action)] + [best]

    def _bbox_block(self, obs, ctx: _Ctx) -> Action | None:
        """An XY block over the part's extent: the outermost hint planes when the hints have
        them on both sides of every axis, else the target's voxel bounding box."""
        H = ctx.H
        lo, hi = [], []
        for a in range(3):
            pl = H.planes[a] if H is not None else np.zeros(0)
            if H is not None and H.bounds is not None and len(pl) >= 2 \
                    and abs(pl[0] - H.bounds[0][a]) <= ctx.ref and abs(pl[-1] - H.bounds[1][a]) <= ctx.ref:
                lo.append(float(pl[0]))
                hi.append(float(pl[-1]))
            else:
                nz = np.flatnonzero(obs.target.any(axis=tuple(x for x in range(3) if x != a)))
                if not len(nz):
                    return None
                lo.append(float(obs.origin[a] + nz[0] * obs.pitch))
                hi.append(float(obs.origin[a] + (nz[-1] + 1) * obs.pitch))
        if any(h - l < ctx.mf for l, h in zip(lo, hi)):
            return None
        prof = {"type": "rect", "cx": (lo[0] + hi[0]) / 2, "cy": (lo[1] + hi[1]) / 2, "w": hi[0] - lo[0],
                "h": hi[1] - lo[1]}
        a = _round_action(Action("extrude", {"plane": "XY", "profile": prof, "z0": lo[2], "z1": hi[2], "mode": "add"}))
        return a if _valid(a) and _key(a) not in obs.banned else None

    def _apply(self, obs, action: Action):
        if action.op == "fillet":
            return obs.executor.execute(list(obs.program) + [action])
        return obs.executor.apply(obs.current, action)

    def _rollout(self, obs, first: Candidate, H, ctx: _Ctx | None = None,
                 exact: bool = False) -> tuple[float, int, list]:
        """Apply ``first`` then follow the greedy policy for ``depth - 1`` more steps (judged
        exactly when ``exact`` and the judge is on); return the sequence's (voxel IoU, length,
        program)."""
        n_chunks = self._n_chunks
        try:
            return self._rollout_(obs, first, H, exact)
        finally:
            self._n_chunks = n_chunks

    def _rollout_(self, obs, first: Candidate, H, exact: bool = False):
        grid = self._apply(obs, first.action)
        prog = list(obs.program) + [first.action]
        length = 1
        o = _make_obs(obs, prog, grid)
        for _ in range(self.depth - 1):
            best, _, _, _, _ = self._greedy(o, H, None, inner=True, inner_exact=exact)
            if best is None:
                break
            grid = self._apply(o, best.action)
            prog.append(best.action)
            length += 1
            o = _make_obs(o, prog, grid)
        return o.iou, length, prog

    def _expired(self) -> bool:
        return self.deadline is not None and time.perf_counter() > self.deadline

    def decide(self, obs) -> Decision:
        """One decision. With a ``deadline`` (contract K16: an absolute ``time.perf_counter()``
        value) the time is checked when the decision starts and before every exact judgement;
        once it has passed, the policy stops: the decision is ``stop`` and its info (and the stop's
        meta) carry ``budget_exhausted: True``."""
        if self._expired():
            return self._budget_stop(obs)
        ctx = self._context(obs)
        J = ctx.J
        if J is not None:
            J.deadline = self.deadline
        try:
            return self._decide(obs, ctx)
        except _Expired:
            return self._budget_stop(obs, ctx)
        finally:
            if J is not None:
                J.deadline = None

    def _budget_stop(self, obs, ctx: _Ctx | None = None) -> Decision:
        if ctx is None:
            ctx = self._context(obs)
        meta = {"reason": "time budget exhausted", "budget_exhausted": True, "eps": self.eps,
                "threshold": float(ctx.thr), "min_feature": float(ctx.mf), "stage": "stop"}
        best = Candidate(Action("stop", {}), 0.0, 1.0, meta)
        tgt, cur, origin, pitch = obs.target, obs.current, obs.origin, obs.pitch
        info = _LazyInfo({"min_feature": float(ctx.mf), "threshold": float(ctx.thr), "exact": ctx.J is not None,
                          "ref_mm": float(ctx.ref), "stage": "stop", "budget_exhausted": True},
                         lambda: unexplained_regions(tgt, cur, origin, pitch))
        meta["unexplained"] = info["unexplained"]
        self.last_info = info
        self.last_stats = {"executor_calls": 0, "proposals": 0, "hints": ctx.H is not None, "exact": ctx.J is not None,
                           "exact_calls": 0, "verify_chunks": 0, "budget_exhausted": True}
        dec = Decision(best, [best], [], [], {"observe": 0.0, "decide": 0.0}, label=action_label(best.action))
        dec.info = info
        return dec

    def _decide(self, obs, ctx: _Ctx) -> Decision:
        H = ctx.H
        J = ctx.J
        j_calls0 = J.calls if J is not None else 0
        if J is not None:
            J.new_decision()
        self._n_chunks = 0
        best, verified, stage, ev, (regions, features, proposals, obs_ms, dec_ms) = self._greedy(obs, H, ctx)
        t0 = time.perf_counter()
        if self.beam > 1 and best is not None and stage == "add/cut" and not best.meta.get("cavity"):
            firsts = [best]
            for c in verified[1:]:
                if len(firsts) >= self.beam:
                    break
                if c.score > ctx.thr and _key(c.action) != _key(best.action):
                    if J is not None:
                        # judged like the greedy choice: refined, landed on the hints, exact gain
                        e = c if c.meta.get("exact_gain") is not None else self._land(ev, J, obs, c, ctx, refine=True)
                        if e is None or e.score <= ctx.thr or _key(e.action) in obs.banned \
                                or any(_key(e.action) == _key(f.action) for f in firsts):
                            continue
                        firsts.append(e)
                        continue
                    a, g = self.refine(ev, c.action, c.meta.get("verified_gain", c.score), obs.pitch, H, ctx)
                    a = _round_action(a)
                    if not _valid(a):
                        a, g = c.action, c.score
                    if _key(a) in obs.banned or any(_key(a) == _key(f.action) for f in firsts):
                        continue
                    if ev.detail_counts(a)[0] - ev.base < -ctx.vox_tol:
                        continue
                    firsts.append(Candidate(a, g, 0.0, dict(c.meta, refined=True, verified_gain=float(g))))
            scored = []
            for i, c in enumerate(firsts):
                iou_seq, n, prog = self._rollout(obs, c, H, ctx, exact=True)
                if J is not None:
                    iou_seq = J.iou(prog)
                scored.append((iou_seq - self.lookahead_lambda * n, -i, c, iou_seq, n))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            win = scored[0][2]
            # the greedy choice keeps its place on a near-tie when it carries the mesh's exact
            # numbers (hint or snapped): a voxel-fitted polygon may score a few voxels better
            # against a tessellated circle without being the better program
            g_obj = next(x[0] for x in scored if x[2] is best)
            if (best.meta.get("hint") or best.meta.get("snapped")) and g_obj >= scored[0][0] - 2 * self.eps:
                win = best
            if J is not None and win is not best and g_obj >= scored[0][0] - (best.score - win.score):
                # judged exactly, an alternative must pay back in the rollout what its first step
                # gives up: a two-step horizon otherwise prefers a rough first step whose second
                # step happens to be large (decision 0026: no clean-up left for later steps)
                win = best
            lookahead = [{"label": action_label(s[2].action), "objective": float(s[0]), "iou": float(s[3]),
                          "length": int(s[4])} for s in scored]
            if win is not best:
                verified = [win] + [c for c in verified if c is not win and c is not best] + [best]
                best = win
            best.meta["lookahead"] = lookahead
        final_action = None
        if best is None:
            stage = "stop"
            best = Candidate(Action("stop", {}), 0.0, 1.0, {"reason": "no candidate gains more than the threshold",
                                                             "eps": self.eps, "threshold": float(ctx.thr),
                                                             "min_feature": float(ctx.mf)})
            verified.insert(0, best)
        else:
            final_action = best.action
            tot = sum(max(c.score, 0.0) for c in verified)
            for c in verified:
                c.confidence = float(min(1.0, max(0.0, c.score / tot))) if tot > 0 else 0.0
        best.meta["stage"] = stage
        cands = [best] + [c for c in verified if c is not best][: self.k - 1]
        dec_ms += (time.perf_counter() - t0) * 1000.0
        self.last_stats = {"executor_calls": ev.calls, "proposals": len(proposals), "hints": H is not None,
                           "fit_cache_hits": self._fit_cache.hits, "fit_cache_misses": self._fit_cache.misses,
                           "exact": J is not None, "exact_calls": (J.calls - j_calls0) if J is not None else 0,
                           "verify_chunks": self._n_chunks}
        best.meta["executor_calls"] = ev.calls
        best.meta["exact_calls"] = self.last_stats["exact_calls"]  # exact judgements made (trace: work counts)

        tgt, cur, origin, pitch = obs.target, obs.current, obs.origin, obs.pitch
        executor = obs.executor
        program = list(obs.program)

        def compute():
            g = cur
            if final_action is not None and executor is not None:
                try:
                    g = executor.execute(program + [final_action]) if final_action.op == "fillet" \
                        else executor.apply(cur, final_action)
                except ValueError:
                    g = cur
            return unexplained_regions(tgt, g, origin, pitch)

        info = _LazyInfo({"min_feature": float(ctx.mf), "threshold": float(ctx.thr), "exact": J is not None,
                          "ref_mm": float(ctx.ref), "stage": stage, "budget_exhausted": False}, compute)
        if stage == "stop":
            best.meta["unexplained"] = info["unexplained"]
        self.last_info = info
        dec = Decision(best, cands, regions, features, {"observe": obs_ms, "decide": dec_ms},
                       label=action_label(best.action))
        dec.info = info
        return dec

    def _fillet_candidates(self, obs, ev: GainEvaluator, banned, H: HintIndex | None = None,
                           ctx: _Ctx | None = None):
        """Fillets on rect/polygon extrudes without one: radii from the hints (corner radii of
        that axis, convex for adds and concave for cuts; tangent ones count either way) and
        ``fillet_radii`` x the reference length. Verified in voxels; with the exact judge the
        best few (and every hint radius) are re-scored exactly. Sorted by gain."""
        if ctx is None:
            ctx = self._context(obs)
        out = []
        filleted = {int(a.params["step"]) for a in obs.program if a.op == "fillet"}
        radii = [m * ctx.ref for m in self.fillet_radii]
        for i, a in enumerate(obs.program):
            if a.op != "extrude" or a.params["profile"]["type"] not in ("rect", "polygon") or i in filleted:
                continue
            if a.params["profile"].get("corner_r"):
                continue
            na = PLANE_AXES[a.params["plane"]][2]
            cut = a.params["mode"] == "cut"
            hint_r = set()
            if H is not None:
                for r, concave, tangent in H.corner_r.get(na, ()):
                    if concave == cut or tangent:
                        hint_r.add(round(float(r), 4))
            # with hints a rounded corner shows as a partial cylinder: only its radius is tried
            rs = sorted(hint_r) if H is not None else sorted(set(round(r, 4) for r in radii))
            for r in rs:
                if r < ctx.mf:
                    continue
                act = _round_action(Action("fillet", {"step": i, "r": r}))
                if _key(act) in banned:
                    continue
                vi, _, _, _ = ev.detail_counts(act)
                g = vi - ev.base
                out.append(Candidate(act, g, 0.0, {"verified_gain": float(g), "target_step": i,
                                                   "hint": r in hint_r}))
        out.sort(key=lambda c: -c.score)
        J = ctx.J
        if J is not None and out:
            pick = out[:3] + [c for c in out[3:] if c.meta.get("hint")][:6]
            ex = []
            for c in pick:
                if c.score < -ctx.vox_tol or c.score == 0.0:
                    continue  # lowers the voxel IoU or changes no voxel: the loop would revert it
                ei, _, _, _, eb = J.detail(obs.program, c.action)
                ex.append(Candidate(c.action, float(ei - eb), 0.0, dict(c.meta, exact_gain=float(ei - eb))))
            ex.sort(key=lambda c: (-c.score, not c.meta.get("hint")))
            return ex
        return out
