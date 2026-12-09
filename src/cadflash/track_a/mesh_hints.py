"""Mesh hints for the Track A search (decision 0008): axis-aligned planes and cylinders.

``extract_hints(mesh)`` reads a triangle mesh once and returns::

    {"planes": {0: [offsets mm, ascending], 1: [...], 2: [...]},   # axis index -> plane offsets
     "plane_area": {0: [...], 1: [...], 2: [...]},                  # same order, mm^2
     "cylinders": [{"axis": 0|1|2, "cu": float, "cv": float, "r": float, "n0": float, "n1": float,
                    "concave": bool, "area_frac": float}]}

Planes: faces whose normal is within ``plane_deg`` (1 degree) of +-axis, grouped by their offset
along the axis (gap tolerance 1e-3 of the bounding-box diagonal), offset = area-weighted mean,
groups below ``min_plane_area_frac`` of the total surface area are dropped.

Cylinders: faces whose normal is perpendicular to an axis within ``cyl_deg`` (2 degrees) and not
itself axis-aligned (those are planes), connected across edges whose normals turn by less than
``max_turn_deg``. Each band is fitted with an algebraic (Kasa) circle on its vertices projected to
the plane of that axis; a band is kept when the RMS radial residual is under ``rms_frac`` (1%) of
r, its normals are radial, and its normals span at least ``min_span_deg``. (cu, cv) are plane
coordinates as in ``track_a.ops.PLANE_AXES`` / ``NORMAL_TO_PLANE`` (XY: (x, y), XZ: (x, z),
YZ: (y, z)); n0..n1 is the extent along the axis; ``concave`` is True when the normals point
toward the axis (a hole); ``area_frac`` is band area / (2 pi r (n1 - n0)), so partial arcs such
as fillets have a low value. Bands of one cylinder split by other features are merged when they
share axis, centre, radius and concavity and their extents touch.

Pure numpy/scipy (trimesh only for the input object). Angled planes and non-axis cylinders are
ignored (decision 0008).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .ops import NORMAL_TO_PLANE, PLANE_AXES

__all__ = ["extract_hints", "empty_hints"]


def empty_hints() -> dict:
    return {"planes": {0: [], 1: [], 2: []}, "plane_area": {0: [], 1: [], 2: []}, "cylinders": []}


def _face_adjacency(faces: np.ndarray) -> np.ndarray:
    """(m, 2) pairs of faces sharing an edge (manifold edges only; vectorised)."""
    a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    fid = np.tile(np.arange(len(faces)), 3)
    nv = int(faces.max()) + 1 if len(faces) else 1
    key = np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b)
    order = np.argsort(key)
    k = key[order]
    same = np.flatnonzero(k[1:] == k[:-1])
    return np.stack([fid[order[same]], fid[order[same + 1]]], axis=1)


def _group_offsets(off: np.ndarray, area: np.ndarray, tol: float):
    order = np.argsort(off)
    o, a = off[order], area[order]
    if len(o) == 0:
        return [], []
    brk = np.flatnonzero(np.diff(o) > tol) + 1
    starts = np.concatenate([[0], brk])
    sums = np.add.reduceat(a, starts)
    wsum = np.add.reduceat(a * o, starts)
    return (wsum / np.maximum(sums, 1e-300)).tolist(), sums.tolist()


def _fit_circle(P: np.ndarray):
    """Algebraic circle fit: returns (cu, cv, r, rms residual)."""
    c = P.mean(0)
    Q = P - c
    A = np.column_stack([2 * Q[:, 0], 2 * Q[:, 1], np.ones(len(Q))])
    b = (Q * Q).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    a0, b0, c0 = sol
    r2 = c0 + a0 * a0 + b0 * b0
    if not np.isfinite(r2) or r2 <= 0:
        return None
    r = math.sqrt(r2)
    d = np.hypot(Q[:, 0] - a0, Q[:, 1] - b0) - r
    return float(c[0] + a0), float(c[1] + b0), r, float(np.sqrt(np.mean(d * d)))


def extract_hints(mesh, plane_deg: float = 1.0, cyl_deg: float = 2.0, plane_tol_frac: float = 1e-3,
                  min_plane_area_frac: float = 1e-4, max_turn_deg: float = 40.0, rms_frac: float = 0.01,
                  min_span_deg: float = 5.0, min_faces: int = 3) -> dict:
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    out = empty_hints()
    if len(F) == 0:
        return out
    p0 = V[F[:, 0]]
    e1 = V[F[:, 1]] - p0
    e2 = V[F[:, 2]] - p0
    cr = np.empty_like(e1)  # cross(e1, e2) by columns (np.cross is slower on (n, 3))
    cr[:, 0] = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    cr[:, 1] = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    cr[:, 2] = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    a2 = np.sqrt(np.einsum("ij,ij->i", cr, cr))
    ok = a2 > 0
    N = cr / np.where(ok, a2, 1.0)[:, None]
    area = 0.5 * a2
    total = float(area.sum())
    lo, hi = V.min(0), V.max(0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    tol = plane_tol_frac * diag
    cos_p = math.cos(math.radians(plane_deg))
    absN = np.abs(N)
    axis_aligned = (absN >= cos_p) & ok[:, None]  # (F, 3)

    # ---------------------------------------------------------- planes
    for ax in range(3):
        m = np.flatnonzero(axis_aligned[:, ax])
        off = (V[F[m, 0], ax] + V[F[m, 1], ax] + V[F[m, 2], ax]) / 3.0  # centroid offset along the axis
        offs, areas = _group_offsets(off, area[m], tol)
        keep = [(o, a) for o, a in zip(offs, areas) if a >= min_plane_area_frac * total]
        out["planes"][ax] = [float(o) for o, _ in keep]
        out["plane_area"][ax] = [float(a) for _, a in keep]

    # ---------------------------------------------------------- cylinders
    sin_c = math.sin(math.radians(cyl_deg))
    planar = axis_aligned.any(1)
    cos_turn = math.cos(math.radians(max_turn_deg))
    cands = [ok & (absN[:, ax] <= sin_c) & ~planar for ax in range(3)]
    any_c = cands[0] | cands[1] | cands[2]
    raw = []
    if np.count_nonzero(any_c) >= min_faces:
        # adjacency among candidate faces only (usually a small part of the mesh)
        sub = np.flatnonzero(any_c)
        adj = sub[_face_adjacency(F[sub])]
        adj_dot = np.einsum("ij,ij->i", N[adj[:, 0]], N[adj[:, 1]])
        adj = adj[adj_dot >= cos_turn]
    for ax in range(3):
        cand = cands[ax]
        if np.count_nonzero(cand) < min_faces:
            continue
        e = adj[cand[adj[:, 0]] & cand[adj[:, 1]]]
        ids = np.flatnonzero(cand)
        local = np.full(len(F), -1, np.int64)
        local[ids] = np.arange(len(ids))
        g = coo_matrix((np.ones(len(e)), (local[e[:, 0]], local[e[:, 1]])), shape=(len(ids), len(ids)))
        ncomp, lab = connected_components(g, directed=False)
        counts = np.bincount(lab, minlength=ncomp)
        ua, va, _ = PLANE_AXES[NORMAL_TO_PLANE[ax]]
        order = np.argsort(lab, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(counts)])
        for c in np.flatnonzero(counts >= min_faces):
            fids = ids[order[bounds[c]:bounds[c + 1]]]
            vid = np.unique(F[fids])
            P = V[vid][:, [ua, va]]
            fit = _fit_circle(P)
            if fit is None:
                continue
            cu, cv, r, rms = fit
            if r <= 0 or rms > rms_frac * r or r > diag:
                continue
            nuv = N[fids][:, [ua, va]]
            nuv = nuv / np.maximum(np.linalg.norm(nuv, axis=1, keepdims=True), 1e-12)
            cen = V[F[fids]].mean(1)
            rad = cen[:, [ua, va]] - (cu, cv)
            rad = rad / np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-12)
            dots = np.einsum("ij,ij->i", nuv, rad)
            if np.min(np.abs(dots)) < math.cos(math.radians(20.0)):
                continue  # normals are not radial: not a cylinder
            if np.any(np.sign(dots) != np.sign(dots[0])):
                continue
            ang = np.sort(np.arctan2(nuv[:, 1], nuv[:, 0]))
            gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * math.pi]]))
            span = 2 * math.pi - float(gaps.max())
            if math.degrees(span) < min_span_deg:
                continue
            n0, n1 = float(V[vid, ax].min()), float(V[vid, ax].max())
            raw.append({"axis": ax, "cu": cu, "cv": cv, "r": r, "n0": n0, "n1": n1, "concave": bool(dots[0] < 0),
                        "area": float(area[fids].sum())})

    # merge bands of the same cylinder (split by other features) when their extents touch
    raw.sort(key=lambda c: (c["axis"], c["concave"], round(c["cu"] / tol), round(c["cv"] / tol), c["n0"]))
    merged: list[dict] = []
    for c in raw:
        for m in merged:
            ctol = max(tol, 0.01 * m["r"])
            if (m["axis"] == c["axis"] and m["concave"] == c["concave"] and abs(m["cu"] - c["cu"]) <= ctol
                    and abs(m["cv"] - c["cv"]) <= ctol and abs(m["r"] - c["r"]) <= ctol
                    and c["n0"] <= m["n1"] + tol and m["n0"] <= c["n1"] + tol):
                w0, w1 = m["area"], c["area"]
                for k in ("cu", "cv", "r"):
                    m[k] = (m[k] * w0 + c[k] * w1) / (w0 + w1)
                m["n0"], m["n1"] = min(m["n0"], c["n0"]), max(m["n1"], c["n1"])
                m["area"] = w0 + w1
                break
        else:
            merged.append(dict(c))
    for m in merged:
        h = m["n1"] - m["n0"]
        frac = m["area"] / (2 * math.pi * m["r"] * h) if h > 0 else 0.0
        out["cylinders"].append({"axis": int(m["axis"]), "cu": float(m["cu"]), "cv": float(m["cv"]),
                                 "r": float(m["r"]), "n0": float(m["n0"]), "n1": float(m["n1"]),
                                 "concave": bool(m["concave"]), "area_frac": float(min(1.0, frac))})
    return out
