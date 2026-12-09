"""Connected components without importing scipy for small inputs.

``import scipy.ndimage`` or ``import scipy.sparse.csgraph`` costs about 0.8 s on the reference
laptop, more than the rest of a cold ``cadflash convert`` of a small part. These functions give
the same results as ``scipy.sparse.csgraph.connected_components`` (undirected) and as
``scipy.ndimage.label`` / ``find_objects`` with a cross ("face-connected") structure, label for
label: components are numbered in the order of their first node (graph) or first voxel in C order
(grid). Small inputs use numpy (union-find with pointer jumping over runs of voxels); large grids,
or any grid once scipy.ndimage is already imported, go to scipy, which is faster there.
"""

from __future__ import annotations

import sys

import numpy as np

# grids up to this many voxels are labelled with numpy unless scipy.ndimage is already loaded
NUMPY_MAX_VOXELS = 1 << 18  # 64^3


def _roots(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Root (smallest member) of every node 0..n-1 for the undirected edges (a, b)."""
    parent = np.arange(n, dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    while len(a):
        ra, rb = parent[a], parent[b]
        keep = ra != rb
        if not keep.any():
            break
        a, b, ra, rb = a[keep], b[keep], ra[keep], rb[keep]
        # hook the larger root onto the smaller one (parent[x] <= x always holds: no cycles)
        np.minimum.at(parent, np.maximum(ra, rb), np.minimum(ra, rb))
        while True:  # pointer jumping until every node points at its root
            p2 = parent[parent]
            if np.array_equal(p2, parent):
                break
            parent = p2
    return parent


def graph_components(n: int, a, b) -> tuple[int, np.ndarray]:
    """Same as ``scipy.sparse.csgraph.connected_components`` of the undirected graph with ``n``
    nodes and edges ``(a[k], b[k])``: ``(count, labels)``, labels in order of the first node."""
    if n == 0:
        return 0, np.zeros(0, np.int32)
    root = _roots(n, a, b)
    is_root = root == np.arange(n)
    newid = np.cumsum(is_root) - 1
    return int(is_root.sum()), newid[root].astype(np.int32)


def _ndimage():
    return sys.modules.get("scipy.ndimage")


def _use_scipy(size: int) -> bool:
    return _ndimage() is not None or size > NUMPY_MAX_VOXELS


def label(mask: np.ndarray, axes=None) -> tuple[np.ndarray, int]:
    """Same as ``scipy.ndimage.label(mask, structure)`` where the structure connects a voxel to
    its face neighbours along ``axes`` (default: all axes, scipy's default structure). Returns
    ``(labels int32, count)``."""
    m = np.asarray(mask, dtype=bool)
    nd = m.ndim
    axes = tuple(range(nd)) if axes is None else tuple(sorted(int(x) % nd for x in axes))
    if _use_scipy(m.size):
        from scipy import ndimage

        s = np.zeros((3,) * nd, bool)
        c = (1,) * nd
        s[c] = True
        for ax in axes:
            for d in (0, 2):
                idx = list(c)
                idx[ax] = d
                s[tuple(idx)] = True
        lab, n = ndimage.label(m, structure=s)
        return lab, int(n)
    out = np.zeros(m.shape, np.int32)
    if not m.any():
        return out, 0
    if not axes:  # no connections: every voxel is its own component
        flat = np.flatnonzero(m)
        out.ravel()[flat] = np.arange(1, len(flat) + 1, dtype=np.int32)
        return out, len(flat)
    ra = axes[-1]  # runs along the last connected axis
    mt = np.ascontiguousarray(np.moveaxis(m, ra, -1))
    start = mt.copy()
    start[..., 1:] &= ~mt[..., :-1]
    rid = np.cumsum(start.ravel(), dtype=np.int64).reshape(mt.shape)  # run index, 1-based
    nrun = int(rid.ravel()[-1]) if rid.size else 0
    # position of every other connected axis after moving ``ra`` last
    pos = [ax if ax < ra else ax - 1 for ax in axes[:-1]]
    ea, eb = [], []
    for p in pos:
        hi = [slice(None)] * nd
        lo = [slice(None)] * nd
        hi[p] = slice(1, None)
        lo[p] = slice(None, -1)
        both = mt[tuple(hi)] & mt[tuple(lo)]
        if both.any():
            ea.append(rid[tuple(hi)][both])
            eb.append(rid[tuple(lo)][both])
    if ea:
        a = np.concatenate(ea)
        b = np.concatenate(eb)
        key = np.unique(np.minimum(a, b) * (nrun + 1) + np.maximum(a, b))
        a, b = key // (nrun + 1), key % (nrun + 1)
    else:
        a = b = np.zeros(0, np.int64)
    root = _roots(nrun + 1, a, b)  # node 0 is the background
    lab_t = np.where(mt, root[rid], 0)
    lab = np.moveaxis(lab_t, -1, ra)
    # number the components in order of their first voxel in C order (as scipy does)
    flat = lab.ravel()  # copy if not contiguous: C order of the original layout
    idx = np.flatnonzero(flat)
    r = flat[idx]
    first = np.full(nrun + 1, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(first, r, idx)
    roots = np.flatnonzero(first < np.iinfo(np.int64).max)
    order = roots[np.argsort(first[roots], kind="stable")]
    newid = np.zeros(nrun + 1, np.int32)
    newid[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    out.ravel()[idx] = newid[r]
    return out, len(order)


def find_objects(lab: np.ndarray, n: int | None = None) -> list:
    """Same as ``scipy.ndimage.find_objects(lab)``: a tuple of slices per label 1..max (None for a
    label that does not occur)."""
    lab = np.asarray(lab)
    if _use_scipy(lab.size):
        from scipy import ndimage

        return ndimage.find_objects(lab)
    n = int(lab.max()) if n is None and lab.size else int(n or 0)
    if n <= 0:
        return []
    nzi = np.nonzero(lab)
    v = lab[nzi].astype(np.int64)
    out_lo, out_hi = [], []
    for c in nzi:
        lo = np.full(n + 1, np.iinfo(np.int64).max, np.int64)
        hi = np.full(n + 1, -1, np.int64)
        np.minimum.at(lo, v, c)
        np.maximum.at(hi, v, c)
        out_lo.append(lo)
        out_hi.append(hi)
    res = []
    for k in range(1, n + 1):
        if out_hi[0][k] < 0:
            res.append(None)
        else:
            res.append(tuple(slice(int(out_lo[d][k]), int(out_hi[d][k]) + 1) for d in range(lab.ndim)))
    return res
