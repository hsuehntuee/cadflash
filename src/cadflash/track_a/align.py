"""Pose alignment of a prismatic mesh (decision 0009).

``align_mesh(mesh) -> (R, info)`` returns a proper rotation ``R`` (det +1, no translation) with the
convention ``p_aligned = R @ p_input``.

Method
1. Area-weighted clustering of face normals. Antipodal directions are merged (support counts
   ``|n . d|``), so a plate's top and bottom faces vote for the same axis.
2. The dominant direction ``d1``; then the dominant direction perpendicular to it ``d2``; the frame
   is completed by ``d1 x d2``.
3. Refinement: each direction is refined by an area-weighted mean shift; then faces near a frame
   axis are assigned to it and the frame is re-fitted by an area-weighted orthogonal Procrustes
   (Kabsch) solve, first in a coarse window, then in a fine one. The fine window is 1 degree on
   exact meshes and widens with the measured normal noise (weighted median angle around ``d1``),
   so noisy scans converge too. On exactly tessellated fixtures the error is about 1e-6 degrees
   (float32 STL precision).
4. Among the 24 proper axis relabelings the one closest to the identity is chosen, so a mesh that
   is already aligned stays untouched; when the remaining rotation is below ``identity_tol_deg``
   (0.5 degrees) ``R`` is exactly ``np.eye(3)``.
5. A second direction must be concentrated (most of its support inside the window, unlike the
   evenly spread facets of a turned surface). Without one (a disc, a turned part) the frame is the
   smallest rotation that puts ``d1`` on its nearest axis (``"normals-1axis"``). When fewer than
   ``min_planar_frac`` (30 %) of the area lies on the three frame axes, the minimum-volume oriented
   bounding box is used instead (``info["method"] == "obb"``, with a warning).

``info`` has ``method``, ``planar_area_frac``, ``angle_deg`` (rotation angle of ``R``), ``noise_deg``,
``ms`` and, when relevant, ``warning`` and ``second_dir_concentration``.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np

__all__ = ["align_mesh", "apply_rotation", "face_normals_areas", "rotation_angle_deg", "PROPER_RELABELINGS"]


def _proper_relabelings() -> np.ndarray:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            P = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, signs)):
                P[r, c] = s
            if np.linalg.det(P) > 0:
                out.append(P)
    return np.asarray(out)


PROPER_RELABELINGS = _proper_relabelings()  # (24, 3, 3)


def rotation_angle_deg(R) -> float:
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def apply_rotation(mesh, R):
    """New mesh with vertices ``R @ p`` (no translation), same faces. A proper rotation keeps winding.
    The identity returns ``mesh`` itself."""
    import trimesh

    R = np.asarray(R, dtype=np.float64)
    if np.array_equal(R, np.eye(3)):
        return mesh
    return trimesh.Trimesh(np.asarray(mesh.vertices, dtype=np.float64) @ R.T, np.asarray(mesh.faces), process=False)


def face_normals_areas(mesh):
    """Unit face normals and face areas computed directly from the arrays."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    if len(f) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    t = v[f]
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n2 = np.linalg.norm(c, axis=1)
    return c / np.maximum(n2, 1e-300)[:, None], 0.5 * n2


def _closest_to_identity(R: np.ndarray) -> np.ndarray:
    traces = np.einsum("kij,ji->k", PROPER_RELABELINGS, R)
    return PROPER_RELABELINGS[int(np.argmax(traces))] @ R


def _project_rotation(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    return U @ D @ Vt


def _group_normals(normals: np.ndarray, areas: np.ndarray, decimals: int = 4):
    """Merge faces with the same (sign-canonicalised, rounded) normal: (unit dirs, area sums)."""
    n = normals.copy()
    idx = np.argmax(np.abs(n), axis=1)
    flip = n[np.arange(len(n)), idx] < 0
    n[flip] *= -1.0
    s_ = 10 ** decimals
    k = np.round(n * s_).astype(np.int64) + s_  # 0 .. 2 s_
    base = 2 * s_ + 1
    _, inv = np.unique((k[:, 0] * base + k[:, 1]) * base + k[:, 2], return_inverse=True)
    inv = inv.reshape(-1)
    g = int(inv.max()) + 1 if len(inv) else 0
    w = np.bincount(inv, weights=areas, minlength=g)
    s = np.stack([np.bincount(inv, weights=n[:, c] * areas, minlength=g) for c in range(3)], axis=1)
    nrm = np.linalg.norm(s, axis=1)
    ok = nrm > 0
    return s[ok] / nrm[ok, None], w[ok]


def _dominant(dirs, w, cand_dirs, cos_tol):
    """Candidate with the largest area-weighted support ``sum w [|d . c| >= cos_tol]``."""
    if len(cand_dirs) == 0:
        return None, 0.0
    sup = (np.abs(cand_dirs @ dirs.T) >= cos_tol) @ w
    k = int(np.argmax(sup))
    return cand_dirs[k], float(sup[k])


def _refine_dir(d, dirs, w, cos_tol, iters: int = 25):
    """Area-weighted mean shift of ``d`` over the (antipodally merged) normals within the window."""
    for _ in range(iters):
        dots = dirs @ d
        sel = np.abs(dots) >= cos_tol
        if not sel.any():
            break
        m = (dirs[sel] * (np.sign(dots[sel]) * w[sel])[:, None]).sum(0)
        nm = np.linalg.norm(m)
        if nm == 0:
            break
        m = m / nm
        if np.dot(m, d) > 1.0 - 1e-15:
            return m
        d = m
    return d


def _min_rotation_to_axis(d: np.ndarray) -> np.ndarray:
    """Smallest proper rotation that maps unit vector ``d`` onto its nearest signed axis."""
    k = int(np.argmax(np.abs(d)))
    e = np.zeros(3)
    e[k] = math.copysign(1.0, d[k])
    v = np.cross(d, e)
    s = np.linalg.norm(v)
    c = float(np.dot(d, e))
    if s < 1e-15:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def _kabsch_refine(R, normals, areas, cos_tol, iters: int = 2):
    """Re-fit R so that faces near a frame axis map onto it (area-weighted Procrustes)."""
    for _ in range(iters):
        m = normals @ R.T  # normals in the aligned frame
        k = np.argmax(np.abs(m), axis=1)
        mk = m[np.arange(len(m)), k]
        sel = np.abs(mk) >= cos_tol
        if np.count_nonzero(sel) < 3:
            break
        tgt = np.zeros((int(sel.sum()), 3))
        tgt[np.arange(len(tgt)), k[sel]] = np.sign(mk[sel])
        # minimise sum w |R n - t|^2  ->  R = U V^T of  sum w t n^T
        H = (tgt * areas[sel, None]).T @ normals[sel]
        if np.linalg.matrix_rank(H, tol=1e-12 * max(np.abs(H).max(), 1e-300)) < 2:
            break
        R = _project_rotation(H)
    return R


def _planar_frac(R, normals, areas, cos_tol) -> float:
    tot = float(areas.sum())
    if tot <= 0:
        return 0.0
    m = np.abs(normals @ R.T).max(axis=1)
    return float(areas[m >= cos_tol].sum() / tot)


def _spread_deg(d, dirs, w, max_deg: float = 30.0) -> float:
    """Noise scale (degrees) of the normals around direction ``d``: the area-weighted median angle
    of the faces within ``max_deg``, divided by the Rayleigh median factor 1.1774."""
    ang = np.degrees(np.arccos(np.clip(np.abs(dirs @ d), -1.0, 1.0)))
    sel = ang <= max_deg
    if not sel.any():
        return 0.0
    a, ww = ang[sel], w[sel]
    o = np.argsort(a)
    cw = np.cumsum(ww[o])
    med = float(a[o][np.searchsorted(cw, 0.5 * cw[-1])])
    return med / 1.1774


def align_mesh(mesh, tol_deg: float = 3.0, refine_tol_deg: float = 1.0, identity_tol_deg: float = 0.5,
               min_planar_frac: float = 0.3, min_second_frac: float = 0.005, n_candidates: int = 96,
               max_window_deg: float = 20.0, min_concentration: float = 0.6, max_frac_window_deg: float = 6.0):
    """Return ``(R, info)`` with ``p_aligned = R @ p_input`` (see the module docstring)."""
    t0 = time.perf_counter()
    info: dict = {}
    normals, areas = face_normals_areas(mesh)
    good = np.isfinite(normals).all(axis=1) & (areas > 0) & (np.linalg.norm(normals, axis=1) > 0.5)
    normals, areas = normals[good], areas[good]
    total = float(areas.sum())
    cos_tol = math.cos(math.radians(tol_deg))
    dirs, w = normals, areas
    win_deg = tol_deg  # set once the noise level is known
    sigma = 0.0
    frac_cos = cos_tol

    def done(R, method, frac, **extra):
        R = _closest_to_identity(np.asarray(R, dtype=np.float64))
        ang = rotation_angle_deg(R)
        if ang < identity_tol_deg:
            R, ang = np.eye(3), 0.0
        if frac is None:
            frac = _planar_frac(R, dirs, w, frac_cos)
        info.update(method=method, planar_area_frac=round(frac, 6), angle_deg=ang,
                    noise_deg=round(sigma, 4),
                    ms=(time.perf_counter() - t0) * 1000.0, **extra)
        return R, info

    if total <= 0 or len(normals) == 0:
        return done(np.eye(3), "none", 0.0, warning="mesh has no faces with area; left as is")

    dirs, w = _group_normals(normals, areas)
    del normals
    order = np.argsort(-w)
    cand = dirs[order[:n_candidates]]
    d1, _ = _dominant(dirs, w, cand, cos_tol)
    d1 = _refine_dir(d1, dirs, w, cos_tol)
    # normal noise: robust spread of the faces around d1 (weighted median angle; 0 on exact meshes).
    # Refinement windows narrower than the noise would barely move the estimate, so widen them.
    sigma = _spread_deg(d1, dirs, w)
    win_deg = max(refine_tol_deg, min(2.5 * sigma, max_window_deg))
    cos_win = math.cos(math.radians(win_deg))
    cos_coarse = math.cos(math.radians(max(tol_deg, win_deg)))
    d1 = _refine_dir(d1, dirs, w, cos_win)

    # second direction: among groups perpendicular to d1
    sin_perp = math.sin(math.radians(max(tol_deg, win_deg)))
    perp = np.abs(dirs @ d1) <= sin_perp
    method = "normals"
    R = None
    if perp.any():
        pd, pw = dirs[perp], w[perp]
        pd = pd - np.outer(pd @ d1, d1)
        pd /= np.linalg.norm(pd, axis=1, keepdims=True)
        po = np.argsort(-pw)
        d2, sup2 = _dominant(pd, pw, pd[po[:n_candidates]], cos_coarse)
        # a real second face direction is concentrated: widening the window three times adds little.
        # The facets of a turned surface (or noise on one) are spread evenly and fail this test.
        wide = math.cos(math.radians(min(3.0 * max(tol_deg, win_deg), 45.0)))
        conc = sup2 / max(float((np.abs(pd @ d2) >= wide) @ pw), 1e-300) if d2 is not None else 0.0
        info["second_dir_concentration"] = round(conc, 4)
        if d2 is not None and sup2 >= min_second_frac * total and conc >= min_concentration:
            d2 = _refine_dir(_refine_dir(d2, pd, pw, cos_coarse), pd, pw, cos_win)
            d2 = d2 - np.dot(d2, d1) * d1
            d2 /= np.linalg.norm(d2)
            R = np.vstack([d1, d2, np.cross(d1, d2)])
            # on the grouped normals: identical sums, far fewer rows on CAD meshes
            R = _kabsch_refine(R, dirs, w, cos_coarse, iters=2)
            R = _kabsch_refine(R, dirs, w, cos_win, iters=4)
    if R is None:  # one dominant direction only: rotate it onto its axis, nothing else
        R = _min_rotation_to_axis(d1)
        method = "normals-1axis"

    # planar test: noise may widen the window a little, but curved surfaces (whose normal spread looks
    # like strong noise) must not count as planar
    frac_cos = math.cos(math.radians(max(tol_deg, min(win_deg, max_frac_window_deg))))
    frac = _planar_frac(_closest_to_identity(R), dirs, w, frac_cos)
    if frac < min_planar_frac:
        try:
            T = np.asarray(mesh.bounding_box_oriented.primitive.transform, dtype=np.float64)
            Robb = _project_rotation(T[:3, :3].T)
        except Exception as e:  # degenerate hull etc.
            return done(R, method, frac, warning=f"only {frac:.0%} of the area is on three perpendicular "
                                                 f"directions and the oriented box failed ({type(e).__name__})")
        return done(Robb, "obb", None,
                    warning=f"only {frac:.0%} of the area is on three perpendicular directions: "
                            "used the minimum-volume oriented bounding box (the part may not be prismatic)")
    return done(R, method, None)
