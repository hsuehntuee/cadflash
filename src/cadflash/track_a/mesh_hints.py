"""Mesh hints for the Track A search (decision 0008): planes, walls, lines and cylinders.

``extract_hints(mesh)`` reads a triangle mesh once and returns::

    {"planes": {0: [offsets mm, ascending], 1: [...], 2: [...]},   # axis index -> plane offsets
     "plane_area": {0: [...], 1: [...], 2: [...]},                  # same order, mm^2
     "cylinders": [{"axis": 0|1|2, "cu": float, "cv": float, "r": float, "n0": float, "n1": float,
                    "concave": bool, "area_frac": float, "parts": [[n0, n1, frac], ...]}],
     "lines": [{"axis", "nu", "nv", "d", "area", "n0", "n1"}],     # flat faces parallel to an axis
     "walls": [{"axis", "lo", "hi", "t", "kind": "wall"|"gap", "box": [u0, v0, u1, v1], "area"}],
     "bounds": [[x0, y0, z0], [x1, y1, z1]],
     "noise": {"normal_deg": float, "offset_mm": float}}

Everything is plain Python (lists, floats, bools), so the dict can be written as JSON.

**Noise.** The normal noise is estimated once: the area-weighted median angle between a face
normal and its nearest axis, over faces within 20 degrees of an axis (0 on an exact CAD mesh;
a few degrees on a scanned or noisy one). The plane and cylinder angle tolerances widen with
it (``plane_deg``, ``cyl_deg`` are the floors), the offset tolerance with the matching offset
noise, and on a noisy mesh a plane group must also be tight (offset spread within the noise).

**Planes.** Faces whose normal is within the plane tolerance of +-axis, grouped by their offset
along the axis (gap tolerance 1e-3 of the bounding-box diagonal, or the offset noise), offset =
area-weighted mean (least squares), groups below ``min_plane_area_frac`` of the total surface
area are dropped.

**Walls** (``thinnest_wall``). Two plane groups of one axis, at ``lo < hi`` and at most
``wall_max_frac`` of the largest part side apart, are a *wall* when the lower one has faces
facing -axis and the upper one faces facing +axis (material between them) and a *gap* in the
opposite case, provided those faces overlap when projected on the plane (tested on a 32 x 32
raster of the part's extent). ``box`` is the overlap in plane coordinates (``PLANE_AXES`` order
of the plane normal to ``axis``), ``area`` its area in mm^2.

**Cylinders.** Faces whose normal is perpendicular to an axis (within the cylinder tolerance) and
that are not in a plane group, connected across edges whose normals turn by less than
``max_turn_deg``. Each band is fitted with an area-weighted algebraic (Kasa) circle on its
vertices projected to the plane of that axis, all bands at once; a band is kept when the RMS
radial residual is under ``rms_frac`` of r (or 3x the offset noise), its normals are radial, and
they span at least ``min_span_deg``. (cu, cv) are plane coordinates as in ``track_a.ops``;
n0..n1 is the extent along the axis; ``concave`` is True when the normals point toward the axis
(a hole); ``area_frac`` is band area / (2 pi r (n1 - n0)), so partial arcs such as fillets have a
low value. Bands of one cylinder (same axis, centre, radius and concavity) are merged even when
they do not touch -- a hole through a crossing hole is cut in two by it -- and ``parts`` lists
the merged bands with their own covered fraction.

**Lines.** Bands of the same connectivity whose normals do not turn (a flat face parallel to the
axis but at an angle, such as the sides of a hexagon): ``nu * u + nv * v = d`` in plane
coordinates, with the outward unit normal ``(nu, nv)``.

``hint_source(hints)`` returns the mesh a hints dict was extracted from (in that mesh's frame),
so a consumer that only holds the hints (the search, through the observation) can judge
candidates against the exact surface.

Pure numpy/scipy (trimesh only for the input object).
"""
from __future__ import annotations

import math

import numpy as np

from .labels import graph_components
from .ops import NORMAL_TO_PLANE, PLANE_AXES

__all__ = ["extract_hints", "empty_hints", "thinnest_wall", "hint_source", "estimate_noise", "section_loops"]

RASTER = 32  # cells per side of the overlap raster used for walls


def empty_hints() -> dict:
    return {"planes": {0: [], 1: [], 2: []}, "plane_area": {0: [], 1: [], 2: []}, "cylinders": []}


# ---------------------------------------------------------------- the mesh behind a hints dict

_SOURCES: dict = {}


def _remember(hints: dict, mesh) -> None:
    if len(_SOURCES) >= 16:
        _SOURCES.pop(next(iter(_SOURCES)))
    _SOURCES[id(hints)] = (hints, mesh)


def hint_source(hints):
    """The mesh ``extract_hints`` read to make ``hints`` (same object, same frame), or None."""
    if not isinstance(hints, dict):
        return None
    hit = _SOURCES.get(id(hints))
    if hit is None or hit[0] is not hints:
        return None
    return hit[1]


# ---------------------------------------------------------------- sections (M3)

def section_loops(mesh, axis: int, offset: float) -> list:
    """Closed loops where the plane ``x[axis] = offset`` cuts the mesh, in the plane coordinates
    ``(u, v)`` of ``track_a.ops.PLANE_AXES`` for the plane normal to ``axis``. Each loop is an
    ``(n, 2)`` array oriented by the mesh's outward normals: counter-clockwise (positive area)
    around material, clockwise around a hole. Loops that do not close (an open or non-manifold
    mesh) are dropped. A vertex lying on the plane is treated as lying just above it, so every
    crossing triangle gives exactly one segment."""
    ua, va, _ = PLANE_AXES[NORMAL_TO_PLANE[int(axis)]]
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if len(F) == 0:
        return []
    above = V[:, int(axis)] >= float(offset)
    A = above[F]
    cross = A.any(1) & ~A.all(1)
    if not cross.any():
        return []
    Fc = F[cross]
    Ac = A[cross]
    T = V[Fc]
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    # the two edges of each crossing triangle whose ends lie on different sides, as vertex pairs
    e0 = np.stack([Fc[:, 0], Fc[:, 1]], 1), np.stack([Fc[:, 1], Fc[:, 2]], 1), np.stack([Fc[:, 2], Fc[:, 0]], 1)
    s0 = Ac[:, 0] != Ac[:, 1], Ac[:, 1] != Ac[:, 2], Ac[:, 2] != Ac[:, 0]
    ends = []
    for k in range(3):
        ends.append(np.where(s0[k][:, None], e0[k], -1))
    # first and second crossing edge per triangle
    first = np.where((ends[0][:, :1] >= 0), ends[0], ends[1])
    second = np.where((ends[2][:, :1] >= 0), ends[2], ends[1])
    def point(e):
        a, b = V[e[:, 0]], V[e[:, 1]]
        ta = a[:, axis] - offset
        tb = b[:, axis] - offset
        t = ta / (ta - tb)
        q = a + (b - a) * t[:, None]
        return np.stack([q[:, ua], q[:, va]], 1)
    P0, P1 = point(first), point(second)
    # orient each segment: material on its left (direction = in-plane normal turned by +90 degrees)
    d = P1 - P0
    flip = (d[:, 0] * -nrm[:, va] + d[:, 1] * nrm[:, ua]) < 0
    k0 = np.minimum(first[:, 0], first[:, 1]) * len(V) + np.maximum(first[:, 0], first[:, 1])
    k1 = np.minimum(second[:, 0], second[:, 1]) * len(V) + np.maximum(second[:, 0], second[:, 1])
    start = np.where(flip, k1, k0)
    stop = np.where(flip, k0, k1)
    pstart = np.where(flip[:, None], P1, P0)
    nxt = {}
    for i, (a, b) in enumerate(zip(start.tolist(), stop.tolist())):
        if a in nxt:  # an edge crossed by more than two triangles: not a manifold here
            return []
        nxt[a] = (b, i)
    loops = []
    used = set()
    for a0 in list(nxt):
        if a0 in used:
            continue
        pts = []
        a = a0
        ok = False
        while a not in used:
            used.add(a)
            hit = nxt.get(a)
            if hit is None:
                break
            b, i = hit
            pts.append(pstart[i])
            a = b
            if a == a0:
                ok = True
                break
        if ok and len(pts) >= 3:
            loops.append(np.asarray(pts))
    return loops


# ---------------------------------------------------------------- helpers

def _face_adjacency(faces: np.ndarray) -> np.ndarray:
    """(m, 2) pairs of faces sharing an edge (manifold edges only; vectorised)."""
    if len(faces) == 0:
        return np.zeros((0, 2), np.int64)
    a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    fid = np.tile(np.arange(len(faces)), 3)
    nv = int(faces.max()) + 1
    key = np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    k = key[order]
    same = np.flatnonzero(k[1:] == k[:-1])
    return np.stack([fid[order[same]], fid[order[same + 1]]], axis=1)


def _group_sorted(off: np.ndarray, tol: float) -> np.ndarray:
    """Labels (in the input order) of groups of values whose sorted gaps are <= tol."""
    if len(off) == 0:
        return np.zeros(0, np.int64)
    order = np.argsort(off, kind="stable")
    brk = np.concatenate([[0], (np.diff(off[order]) > tol).astype(np.int64)])
    lab = np.empty(len(off), np.int64)
    lab[order] = np.cumsum(brk)
    return lab


def _weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def estimate_noise(normals: np.ndarray, area: np.ndarray) -> float:
    """Area-weighted median angle (degrees) between a face normal and its nearest axis, over the
    faces within 20 degrees of an axis: about 0 on an exact CAD mesh."""
    if len(normals) == 0:
        return 0.0
    c = np.clip(np.abs(normals).max(1), -1.0, 1.0)
    dev = np.degrees(np.arccos(c))
    m = dev < 20.0
    if not m.any():
        return 0.0
    return _weighted_median(dev[m], area[m])


def _raster(P: np.ndarray, lo: np.ndarray, cell: np.ndarray, n: int = RASTER, cen=None) -> np.ndarray:
    """(n, n) bool coverage of the 2D triangles ``P`` (k, 3, 2): cells whose centre is inside a
    triangle (scanline per cell row, so the cost is rows x triangles, not bounding-box cells),
    plus the cell of every triangle's centroid (so no small triangle is lost). ``cen`` (m, 2):
    centroids of further triangles smaller than a cell, which only mark their own cell."""
    out = np.zeros((n, n), bool)
    if cen is not None and len(cen):
        c = np.clip(np.floor((cen - lo) / cell).astype(np.int64), 0, n - 1)
        out[c[:, 0], c[:, 1]] = True
    if len(P) == 0:
        return out
    c = np.clip(np.floor((P.mean(1) - lo) / cell).astype(np.int64), 0, n - 1)
    out[c[:, 0], c[:, 1]] = True
    Q = (P - lo) / cell - 0.5  # cell-centre index space: centre of cell i is at i
    i0 = np.clip(np.ceil(Q[:, :, 0].min(1)).astype(np.int64), 0, n - 1)
    i1 = np.clip(np.floor(Q[:, :, 0].max(1)).astype(np.int64), 0, n - 1)
    cnt = np.maximum(i1 - i0 + 1, 0)
    total = int(cnt.sum())
    if total:
        tri = np.repeat(np.arange(len(Q)), cnt)
        row = i0[tri] + np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        x = row.astype(np.float64)
        vmin = np.full(total, np.inf)
        vmax = np.full(total, -np.inf)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ua, va = Q[tri, a, 0], Q[tri, a, 1]
            ub, vb = Q[tri, b, 0], Q[tri, b, 1]
            hit = (np.minimum(ua, ub) <= x) & (x <= np.maximum(ua, ub))
            du = ub - ua
            t = np.where(np.abs(du) > 1e-12, (x - ua) / np.where(np.abs(du) > 1e-12, du, 1.0), 0.0)
            v = va + t * (vb - va)
            flat = np.abs(du) <= 1e-12
            vlo = np.where(flat, np.minimum(va, vb), v)
            vhi = np.where(flat, np.maximum(va, vb), v)
            vmin = np.where(hit, np.minimum(vmin, vlo), vmin)
            vmax = np.where(hit, np.maximum(vmax, vhi), vmax)
        j0 = np.clip(np.ceil(vmin), 0, n).astype(np.int64)
        j1 = np.clip(np.floor(vmax), -1, n - 1).astype(np.int64)
        good = np.isfinite(vmin) & (j1 >= j0)
        D = np.zeros((n, n + 1), np.int32)
        np.add.at(D, (row[good], j0[good]), 1)
        np.add.at(D, (row[good], j1[good] + 1), -1)
        out |= np.cumsum(D, axis=1)[:, :n] > 0
    return out


def _kasa_batch(lab: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray, n: int):
    """Area-weighted algebraic circle fits of ``n`` point groups at once.
    Returns (cu, cv, r, rms, ok) arrays."""
    sw = np.bincount(lab, w, n)
    sw_ = np.maximum(sw, 1e-300)
    mx = np.bincount(lab, w * x, n) / sw_
    my = np.bincount(lab, w * y, n) / sw_
    X = x - mx[lab]
    Y = y - my[lab]
    Z = X * X + Y * Y
    S = lambda v: np.bincount(lab, w * v, n)  # noqa: E731
    sxx, sxy, syy = S(X * X), S(X * Y), S(Y * Y)
    sx, sy = S(X), S(Y)
    sxz, syz, sz = S(X * Z), S(Y * Z), S(Z)
    A = np.empty((n, 3, 3))
    A[:, 0] = np.stack([sxx, sxy, sx], 1)
    A[:, 1] = np.stack([sxy, syy, sy], 1)
    A[:, 2] = np.stack([sx, sy, sw], 1)
    B = -np.stack([sxz, syz, sz], 1)
    det = np.linalg.det(A)
    ok = np.abs(det) > 1e-12 * np.maximum(1.0, np.abs(A).max(axis=(1, 2)) ** 3)
    A[~ok] = np.eye(3)
    sol = np.linalg.solve(A, B[:, :, None])[:, :, 0]
    a0, b0, c0 = -sol[:, 0] / 2, -sol[:, 1] / 2, sol[:, 2]
    r2 = a0 * a0 + b0 * b0 - c0
    ok &= np.isfinite(r2) & (r2 > 0)
    r = np.sqrt(np.where(ok, r2, 1.0))
    d = np.hypot(X - a0[lab], Y - b0[lab]) - r[lab]
    rms = np.sqrt(np.bincount(lab, w * d * d, n) / sw_)
    return mx + a0, my + b0, r, rms, ok


# ---------------------------------------------------------------- main

def extract_hints(mesh, plane_deg: float = 1.0, cyl_deg: float = 2.0, plane_tol_frac: float = 1e-3,
                  min_plane_area_frac: float = 1e-4, max_turn_deg: float = 40.0, rms_frac: float = 0.01,
                  min_span_deg: float = 5.0, min_faces: int = 3, wall_max_frac: float = 0.08) -> dict:
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    out = empty_hints()
    if len(F) == 0:
        return out
    out.update({"lines": [], "walls": [], "noise": {"normal_deg": 0.0, "offset_mm": 0.0}})
    T = V[F]  # (F, 3, 3)
    e1 = T[:, 1] - T[:, 0]
    e2 = T[:, 2] - T[:, 0]
    cr = np.empty_like(e1)  # cross(e1, e2) by columns (np.cross is slower on (n, 3))
    cr[:, 0] = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    cr[:, 1] = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    cr[:, 2] = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    a2 = np.sqrt(np.einsum("ij,ij->i", cr, cr))
    ok = a2 > 0
    N = cr / np.where(ok, a2, 1.0)[:, None]
    area = 0.5 * a2
    total = float(area.sum())
    C = T.mean(1)
    lo, hi = V.min(0), V.max(0)
    out["bounds"] = [lo.tolist(), hi.tolist()]
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    side = float((hi - lo).max()) or 1.0

    # ---------------------------------------------------------- noise
    # an exact CAD mesh has many coplanar neighbours (a flat face is several triangles); a noisy
    # or scanned one has almost none. Only then is the normal noise estimated.
    adj_all = _face_adjacency(F)
    adj_dot = np.einsum("ij,ij->i", N[adj_all[:, 0]], N[adj_all[:, 1]]) if len(adj_all) else np.zeros(0)
    flat_frac = float(np.mean(adj_dot >= math.cos(math.radians(0.05)))) if len(adj_dot) else 1.0
    noise = estimate_noise(N[ok], area[ok]) if flat_frac < 0.15 else 0.0
    noisy = noise > 0.3
    # offset noise: a face tilted by the noise angle moves its centroid by about tan * edge / 2
    edge = float(np.median(np.sqrt(np.einsum("ij,ij->i", e1, e1)))) if len(e1) else 0.0
    off_noise = 0.5 * math.tan(math.radians(noise)) * edge if noisy else 0.0
    if noisy:
        # classify on smoothed normals: each face averaged with its neighbours that turn by less
        # than 35 degrees (a real edge is not smoothed across), three times
        sm = adj_all[adj_dot >= math.cos(math.radians(35.0))]
        from scipy.sparse import coo_matrix  # noisy meshes only (scipy.sparse adds to cold start)
        W = coo_matrix((np.ones(2 * len(sm)), (np.concatenate([sm[:, 0], sm[:, 1]]),
                                                np.concatenate([sm[:, 1], sm[:, 0]]))),
                       shape=(len(F), len(F))).tocsr()
        Ns = N * area[:, None]
        for _ in range(3):
            Ns = Ns + W @ Ns
            Ns = Ns / np.maximum(np.linalg.norm(Ns, axis=1, keepdims=True), 1e-300)
        N = np.where(ok[:, None], Ns, N)
        adj_dot = np.einsum("ij,ij->i", N[adj_all[:, 0]], N[adj_all[:, 1]])
        noise = max(0.3, estimate_noise(N[ok], area[ok]))
    pdeg = max(plane_deg, min(12.0, 2.5 * noise))
    cdeg = max(cyl_deg, min(12.0, 2.5 * noise))
    tol = max(plane_tol_frac * diag, 3.0 * off_noise)
    out["noise"] = {"normal_deg": round(float(noise), 4), "offset_mm": round(float(off_noise), 5)}

    cos_p = math.cos(math.radians(pdeg))
    absN = np.abs(N)
    axis_aligned = (absN >= cos_p) & ok[:, None]  # (F, 3)
    planar = np.zeros(len(F), bool)

    # ---------------------------------------------------------- planes
    groups = {}  # axis -> list of (offset, area, face ids)
    for ax in range(3):
        m = np.flatnonzero(axis_aligned[:, ax])
        if len(m) == 0:
            groups[ax] = []
            continue
        off = C[m, ax]
        lab = _group_sorted(off, tol)
        ng = int(lab.max()) + 1
        w = area[m]
        ga = np.bincount(lab, w, ng)
        go = np.bincount(lab, w * off, ng) / np.maximum(ga, 1e-300)
        keep = ga >= min_plane_area_frac * total
        if noisy:
            spread = np.sqrt(np.bincount(lab, w * (off - go[lab]) ** 2, ng) / np.maximum(ga, 1e-300))
            cnt = np.bincount(lab, minlength=ng)
            keep &= (cnt >= max(min_faces, 8)) & (spread <= max(tol, 3.0 * off_noise))
        order = np.argsort(lab, kind="stable")
        bnd = np.concatenate([[0], np.cumsum(np.bincount(lab, minlength=ng))])
        kept = []
        ua, va, _ = PLANE_AXES[NORMAL_TO_PLANE[ax]]
        for g in np.flatnonzero(keep)[np.argsort(go[keep], kind="stable")]:
            fids = m[order[bnd[g]:bnd[g + 1]]]
            if noisy and _curved(C[fids], area[fids], ax, ua, va):
                continue
            planar[fids] = True
            kept.append((float(go[g]), float(ga[g]), fids))
        groups[ax] = kept
        out["planes"][ax] = [o for o, _, _ in kept]
        out["plane_area"][ax] = [a for _, a, _ in kept]
    if not noisy:  # exact mesh: any axis-aligned face is planar (as in M1)
        planar |= axis_aligned.any(1)
    else:
        # the vertex noise, measured where it shows: the spread of the vertices of the plane
        # groups about their (least-squares) offset
        sd, wt = [], []
        for ax in range(3):
            for o, a, fids in groups[ax]:
                d = V[F[fids], ax] - o
                sd.append(math.sqrt(float(np.mean(d * d))))
                wt.append(a)
        if sd:
            off_noise = max(off_noise, _weighted_median(np.asarray(sd), np.asarray(wt)))
        out["noise"]["offset_mm"] = round(float(off_noise), 5)
        # a noisy face tilted beyond the plane tolerance still lies on its plane: faces within a
        # wide angle of an axis whose centroid is on a kept plane of that axis are planar (they
        # are not cylinder candidates; that also keeps the cylinder search small)
        cos_w = math.cos(math.radians(15.0))
        near = 3.0 * off_noise + tol
        for ax in range(3):
            offs = np.asarray(out["planes"][ax], dtype=np.float64)
            if not len(offs):
                continue
            m = np.flatnonzero(ok & ~planar & (absN[:, ax] >= cos_w))
            if not len(m):
                continue
            i = np.clip(np.searchsorted(offs, C[m, ax]), 1, len(offs)) if len(offs) > 1 else np.zeros(len(m), int)
            d = np.abs(C[m, ax] - offs[i]) if len(offs) == 1 else np.minimum(
                np.abs(C[m, ax] - offs[i - 1]), np.abs(C[m, ax] - offs[np.minimum(i, len(offs) - 1)]))
            planar[m[d <= near]] = True

    # ---------------------------------------------------------- walls and gaps
    out["walls"] = _walls(groups, T, N, C, lo, hi, side, wall_max_frac, tol)

    # ---------------------------------------------------------- cylinders and lines
    sin_c = math.sin(math.radians(cdeg))
    if noisy and off_noise > 0:
        # small faces tilt more for the same vertex noise: a per-face tolerance from the noise and
        # the face size (after smoothing, about half of the raw tilt)
        hf = np.sqrt(2.0 * np.maximum(area, 1e-300))
        sin_c = np.sin(np.clip(np.arctan(1.5 * off_noise / hf), math.radians(cdeg), math.radians(15.0)))
    cos_turn = math.cos(math.radians(max_turn_deg))
    cands = [ok & (absN[:, ax] <= sin_c) & ~planar for ax in range(3)]
    any_c = cands[0] | cands[1] | cands[2]
    raw, lines = [], []
    if np.count_nonzero(any_c) >= min_faces:
        adj = adj_all[(adj_dot >= cos_turn) & any_c[adj_all[:, 0]] & any_c[adj_all[:, 1]]]
        for ax in range(3):
            r_, l_ = _bands(ax, cands[ax], adj, F, V, N, area, C, diag, min_faces, rms_frac, min_span_deg,
                            off_noise, noise, total, min_plane_area_frac)
            raw += r_
            lines += l_
    out["lines"] = lines
    out["cylinders"] = _merge_cylinders(raw, tol)
    _remember(out, mesh)
    return out


def _curved(Cg: np.ndarray, wg: np.ndarray, ax: int, ua: int, va: int) -> bool:
    """True when a (noisy) plane group is really a curved cap: its offsets follow a paraboloid
    ``a + b u + c v + d (u^2 + v^2)`` whose depth over the group is well above the residual."""
    if len(Cg) < 8:
        return False
    u = Cg[:, ua] - np.average(Cg[:, ua], weights=wg)
    v = Cg[:, va] - np.average(Cg[:, va], weights=wg)
    q = u * u + v * v
    A = np.stack([np.ones_like(u), u, v, q], 1) * np.sqrt(wg)[:, None]
    y = Cg[:, ax] * np.sqrt(wg)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ sol
    sig = math.sqrt(float(res @ res) / float(wg.sum()))
    depth = abs(float(sol[3])) * float(np.average(q, weights=wg))
    return depth > 3.0 * sig + 1e-12


def _walls(groups, T, N, C, lo, hi, side, wall_max_frac, tol) -> list:
    walls = []
    dmax = wall_max_frac * side
    for ax in range(3):
        g = groups.get(ax) or []
        if len(g) < 2:
            continue
        ua, va, _ = PLANE_AXES[NORMAL_TO_PLANE[ax]]
        lo2 = np.array([lo[ua], lo[va]])
        cell = np.maximum(np.array([hi[ua] - lo[ua], hi[va] - lo[va]]) / RASTER, 1e-9)
        cache = {}

        def cover(i, sgn):
            key = (i, sgn)
            if key not in cache:
                fids = g[i][2]
                fids = fids[np.sign(N[fids, ax]) == sgn]
                if not len(fids):
                    cache[key] = None
                else:
                    # faces of a plane are its triangles in (u, v): only those larger than a
                    # cell are scanned, the others mark their centroid's cell
                    Tf = T[fids]
                    eu = Tf[:, :, ua].max(1) - Tf[:, :, ua].min(1)
                    ev = Tf[:, :, va].max(1) - Tf[:, :, va].min(1)
                    big = (eu >= cell[0]) | (ev >= cell[1])
                    cache[key] = _raster(Tf[big][:, :, [ua, va]], lo2, cell,
                                         cen=C[fids[~big]][:, [ua, va]])

            return cache[key]

        pairs = []
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                d = g[j][0] - g[i][0]
                if d > dmax:
                    break
                if d > tol:
                    pairs.append((d, i, j))
        pairs.sort()
        for d, i, j in pairs[:64]:
            for kind, si, sj in (("wall", -1, 1), ("gap", 1, -1)):
                a, b = cover(i, si), cover(j, sj)
                if a is None or b is None:
                    continue
                both = a & b
                n = int(np.count_nonzero(both))
                if n == 0:
                    continue
                ri = np.flatnonzero(both.any(1))
                rj = np.flatnonzero(both.any(0))
                box = [float(lo2[0] + ri[0] * cell[0]), float(lo2[1] + rj[0] * cell[1]),
                       float(lo2[0] + (ri[-1] + 1) * cell[0]), float(lo2[1] + (rj[-1] + 1) * cell[1])]
                walls.append({"axis": int(ax), "lo": float(g[i][0]), "hi": float(g[j][0]), "t": float(d),
                              "kind": kind, "box": box, "area": float(n * cell[0] * cell[1])})
    walls.sort(key=lambda w: (w["t"], -w["area"]))
    return walls[:48]


def _bands(ax, cand, adj, F, V, N, area, C, diag, min_faces, rms_frac, min_span_deg, off_noise, noise, total,
           min_plane_area_frac):
    """Cylinder bands and flat lines of one axis (vectorised over the connected components)."""
    if np.count_nonzero(cand) < min_faces:
        return [], []
    e = adj[cand[adj[:, 0]] & cand[adj[:, 1]]]
    ids = np.flatnonzero(cand)
    local = np.full(len(F), -1, np.int64)
    local[ids] = np.arange(len(ids))
    ncomp, lab = graph_components(len(ids), local[e[:, 0]], local[e[:, 1]])
    counts = np.bincount(lab, minlength=ncomp)
    # a flat side may be a single quad (two triangles): kept when its area counts (as a line)
    carea = np.bincount(lab, area[ids], ncomp)
    good = (counts >= min_faces) | ((counts >= 1) & (carea >= max(min_plane_area_frac, 1e-3) * total))
    if not good.any():
        return [], []
    # relabel the components that are large enough to 0..n-1
    remap = np.full(ncomp, -1, np.int64)
    remap[good] = np.arange(int(good.sum()))
    sel = remap[lab] >= 0
    fids = ids[sel]
    L = remap[lab[sel]]
    n = int(good.sum())
    ua, va, _ = PLANE_AXES[NORMAL_TO_PLANE[ax]]
    w = area[fids]
    garea = np.bincount(L, w, n)
    nuv = N[fids][:, [ua, va]]
    nuv = nuv / np.maximum(np.linalg.norm(nuv, axis=1, keepdims=True), 1e-12)
    # mean normal direction and its dispersion: a flat face (line) does not turn
    mnu = np.bincount(L, w * nuv[:, 0], n)
    mnv = np.bincount(L, w * nuv[:, 1], n)
    mlen = np.hypot(mnu, mnv)
    mnu, mnv = mnu / np.maximum(mlen, 1e-300), mnv / np.maximum(mlen, 1e-300)
    dots_m = np.clip(nuv[:, 0] * mnu[L] + nuv[:, 1] * mnv[L], -1, 1)
    disp = np.degrees(np.bincount(L, w * np.arccos(dots_m), n) / np.maximum(garea, 1e-300))
    flat = disp <= max(0.5, 1.5 * noise)
    # extent along the axis
    fv = F[fids]
    vn = V[fv, ax]  # (k, 3)
    order = np.argsort(L, kind="stable")
    bnd = np.concatenate([[0], np.cumsum(np.bincount(L, minlength=n))])
    starts = bnd[:-1]
    n0 = np.minimum.reduceat(vn.min(1)[order], starts)
    n1 = np.maximum.reduceat(vn.max(1)[order], starts)
    lines = []
    for c in np.flatnonzero(flat & (garea >= min_plane_area_frac * total)):
        cu_ = C[fids][L == c][:, [ua, va]]
        wc = w[L == c]
        d = float(np.sum(wc * (cu_[:, 0] * mnu[c] + cu_[:, 1] * mnv[c])) / np.sum(wc))
        lines.append({"axis": int(ax), "nu": float(mnu[c]), "nv": float(mnv[c]), "d": d, "area": float(garea[c]),
                      "n0": float(n0[c]), "n1": float(n1[c])})
    # circle fits on the vertices (each weighted by a third of its face's area)
    x = V[fv, ua].reshape(-1)
    y = V[fv, va].reshape(-1)
    Lv = np.repeat(L, 3)
    wv = np.repeat(w / 3.0, 3)
    cu, cv, r, rms, okfit = _kasa_batch(Lv, x, y, wv, n)
    if off_noise <= 0:
        # exact mesh: the vertices of a tessellated circle lie on it, while the vertices where it
        # meets another feature (a crossing hole) lie on chords inside it and bias a fit over all
        # of them low. Refit on the outermost vertices of each band.
        dist = np.hypot(x - cu[Lv], y - cv[Lv])
        dmax = np.full(n, -np.inf)
        np.maximum.at(dmax, Lv, dist)
        on = dist >= dmax[Lv] - np.maximum(1e-6, 2e-4 * np.abs(r[Lv]))
        n_on = np.bincount(Lv[on], minlength=n)
        if on.any():
            cu2, cv2, r2, _, ok2 = _kasa_batch(Lv[on], x[on], y[on], wv[on], n)
            use = ok2 & okfit & (n_on >= 6) & (np.abs(r2 - r) <= 0.02 * r)
            cu, cv, r = np.where(use, cu2, cu), np.where(use, cv2, cv), np.where(use, r2, r)
    okfit &= ~flat & (r > 0) & (r <= diag) & (rms <= np.maximum(rms_frac * r, 3.0 * off_noise))
    okfit &= np.bincount(L, minlength=n) >= min_faces
    if off_noise > 0:  # a few noisy faces fit a tiny circle: not a feature
        cntf = np.bincount(L, minlength=n)
        okfit &= (r >= max(4.0 * off_noise, 2e-3 * diag)) & (cntf >= 4 * min_faces)
    # normals radial and all on one side
    cen = C[fids][:, [ua, va]]
    rad = cen - np.stack([cu[L], cv[L]], 1)
    rad = rad / np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-12)
    dots = np.einsum("ij,ij->i", nuv, rad)
    cos20 = math.cos(math.radians(20.0 + 2.0 * noise))
    bad = np.bincount(L, (np.abs(dots) < cos20).astype(np.float64), n)
    pos = np.bincount(L, (dots > 0).astype(np.float64), n)
    cnt = np.bincount(L, minlength=n).astype(np.float64)
    tolerated = np.floor(0.02 * cnt) if noise > 0.3 else 0.0
    okfit &= (bad <= tolerated) & ((pos <= tolerated) | (pos >= cnt - tolerated))
    # angular span of the normals: 2 pi minus the largest gap between sorted angles
    ang = np.arctan2(nuv[:, 1], nuv[:, 0])
    o2 = np.lexsort((ang, L))
    sa = ang[o2]
    gaps = np.diff(sa)
    gaps = np.concatenate([gaps, [0.0]])
    last = bnd[1:] - 1
    gaps[last] = sa[starts] + 2 * math.pi - sa[last]
    maxgap = np.maximum.reduceat(gaps, starts)
    span = 2 * math.pi - maxgap
    okfit &= np.degrees(span) >= min_span_deg
    raw = []
    for c in np.flatnonzero(okfit):
        raw.append({"axis": int(ax), "cu": float(cu[c]), "cv": float(cv[c]), "r": float(r[c]), "n0": float(n0[c]),
                    "n1": float(n1[c]), "concave": bool(pos[c] < cnt[c] / 2), "area": float(garea[c])})
    return raw, lines


def _merge_cylinders(raw: list, tol: float) -> list:
    """Merge bands of one cylinder (same axis, concavity, centre and radius), touching or not."""
    raw = sorted(raw, key=lambda c: (c["axis"], c["concave"], c["n0"]))
    merged: list[dict] = []
    for c in raw:
        for m in merged:
            ctol = max(tol, 0.01 * m["r"])
            if (m["axis"] == c["axis"] and m["concave"] == c["concave"] and abs(m["cu"] - c["cu"]) <= ctol
                    and abs(m["cv"] - c["cv"]) <= ctol and abs(m["r"] - c["r"]) <= ctol):
                w0, w1 = m["area"], c["area"]
                for k in ("cu", "cv", "r"):
                    m[k] = (m[k] * w0 + c[k] * w1) / (w0 + w1)
                m["n0"], m["n1"] = min(m["n0"], c["n0"]), max(m["n1"], c["n1"])
                m["area"] = w0 + w1
                m["parts"].append([c["n0"], c["n1"], c["area"]])
                break
        else:
            m = dict(c)
            m["parts"] = [[c["n0"], c["n1"], c["area"]]]
            merged.append(m)
    out = []
    for m in merged:
        h = m["n1"] - m["n0"]
        circ = 2 * math.pi * m["r"]
        frac = m["area"] / (circ * h) if h > 0 else 0.0
        # parts that touch are one part
        parts = sorted(m["parts"])
        joined = []
        for p0, p1, a in parts:
            if joined and p0 <= joined[-1][1] + tol:
                joined[-1][1] = max(joined[-1][1], p1)
                joined[-1][2] += a
            else:
                joined.append([p0, p1, a])
        parts = [[float(p0), float(p1), float(min(1.0, a / (circ * (p1 - p0)))) if p1 > p0 else 0.0]
                 for p0, p1, a in joined]
        out.append({"axis": int(m["axis"]), "cu": float(m["cu"]), "cv": float(m["cv"]), "r": float(m["r"]),
                    "n0": float(m["n0"]), "n1": float(m["n1"]), "concave": bool(m["concave"]),
                    "area_frac": float(min(1.0, max(frac, 1e-9))), "parts": parts})
    return out


def thinnest_wall(hints, bounds=None) -> float | None:
    """Smallest distance in mm between two parallel, opposite-facing hint planes whose faces
    overlap (a wall or a gap), or None (contract K13). Distances below 1e-3 of the bounding-box
    diagonal (``bounds``, else the hints' own) are numerical duplicates and are ignored."""
    if not isinstance(hints, dict):
        return None
    walls = hints.get("walls") or []
    b = bounds if bounds is not None else hints.get("bounds")
    floor = 0.0
    if b is not None:
        b = np.asarray(b, dtype=np.float64).reshape(2, 3)
        floor = 1e-3 * float(np.linalg.norm(b[1] - b[0]))
    ts = [float(w["t"]) for w in walls if float(w["t"]) > floor]
    return min(ts) if ts else None
