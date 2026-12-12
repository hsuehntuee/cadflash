"""Kinds of the residual volume of a Track A program against its target (contract K15).

``classify_residual(program, target_mesh, hints=None, max_regions=8)`` splits the exact
difference between the program's solid ``S`` and the target ``T`` (manifold3d booleans of
:mod:`cadflash.track_a.mesh_kernel`, used read-only) into connected regions and gives each one a
kind. ``missing`` regions are pieces of ``T - S`` (target material the program lacks), ``extra``
regions pieces of ``S - T``. Every region is
``{"kind", "sign", "volume_mm3", "frac", "min", "max"}``: ``frac`` is its volume over the
target's, ``min``/``max`` its bounding box. The list is sorted by volume, largest first, and has
at most ``max_regions`` entries; regions below ``1e-9`` of the target volume (numerical slivers
of coincident faces) are not listed. Bounding boxes and areas are taken over the triangles with
area (a boolean can leave zero-area triangles where faces coincide).

The rules are geometric only and are applied in this order (the first that holds wins):

1. ``extra_body``: an ``extra`` region that is a whole body (connected component) of ``S`` with
   no volume inside ``T`` (overlap below ``1e-9`` of the body's volume): material in a
   component the target does not have.
2. The region's boundary is read face by face. The program contributes only faces the
   operation set makes (sketch-plane caps and extrusion walls), so every face of another kind on
   the boundary is a target face. With the unit normal ``n`` of a face and the tolerance of
   ``bench/surface_shares.py`` (a component counts as zero when ``|n_i| < sin 4 deg``):
   ``axis`` faces have two zero components, ``wall`` faces exactly one, ``compound`` faces
   none. When compound faces are at least ``COMPOUND_MIN_SHARE`` (1%) of the boundary area,
   the region is a geometry the operation set cannot make:

   - ``cone``: at least ``CONE_MIN_SHARE`` (80%) of the compound area has one constant slope:
     for some principal axis, the angle between ``|n|`` and the axis falls into two adjacent
     1-degree bins (a 2-degree window). Chamfers, countersinks and cones.
   - ``curved``: any other compound boundary (spheres, tori, 3D fillets, free form).

   Otherwise every target face bounding the region is an ``axis`` or ``wall`` face (up to
   tessellation noise), and the region's thickness ``t = 2 * volume / surface area`` (exact for
   a thin slab, a third of the side for a cube) decides:

   - ``offset_skin`` (M4): ``t`` is below ``min_feature`` and the region is a skin along faces
     of the program that were placed a little off. A face of the program's solid is a
     connected set of coplanar triangles of ``S`` with one orientation; the region lies outside
     ``S`` for ``missing`` and inside it for ``extra``. A face is *covered* when at least
     ``SKIN_FACE_MIN`` (10%) of its area is under the region. The region is an offset skin when
     its boundary area on covered faces is at least ``SKIN_SIDE_SHARE`` (35%) of its boundary
     area (one side of a skin lies on the program), at least ``SKIN_OUTLINE`` (50%) of the
     covered faces' area (the region has the faces' outline: it is not a small detail on a
     large face) and the region's volume over that area is below ``min_feature``. Usually this
     is one face; a part whose outline is off on two sides gives one skin around the corner.
     Where a program face and a target face coincide up to rounding, a boolean can leave a
     sheet of no thickness (triangles of both orientations within ``SHEET_TOL`` of one plane);
     its area is not a skin and is taken off both the face's share and the boundary area;
   - ``small_features``: ``t`` is below ``min_feature`` and the region is not an offset skin
     (slivers, details below the smallest feature, skins along several faces);
   - ``thin_wall``: ``t`` is below ``THIN_WALL_FACTOR * min_feature`` and the region is a plate:
     the two largest sides of its bounding box are at least ``PLATE_RATIO * t``;
   - ``prismatic``: the rest: the M2 operation set could have made it.
3. ``unknown``: a region whose boundary cannot be read (no triangles or no area).

Consumers that do not know ``offset_skin`` (contract K15, M4) show it as ``small_features``:
:func:`legacy_kind` maps it.

``min_feature`` comes from ``hints`` (a mapping or an object with ``min_feature``) and defaults to
:func:`cadflash.track_a.cleanliness.default_min_feature` of the target's bounding box.

The function never raises: without manifold3d, with a target that is not a valid manifold or on
any kernel error it returns ``[]``.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "KINDS",
    "classify_residual",
    "kind_volumes",
    "face_classes",
    "TOL_DEG",
    "COMPOUND_MIN_SHARE",
    "CONE_MIN_SHARE",
    "THIN_WALL_FACTOR",
    "PLATE_RATIO",
    "SKIN_SIDE_SHARE",
    "SKIN_OUTLINE",
    "legacy_kind",
]

KINDS = ("prismatic", "cone", "curved", "small_features", "thin_wall", "extra_body", "unknown", "offset_skin")
TOL_DEG = 4.0
COMPOUND_MIN_SHARE = 0.01
CONE_MIN_SHARE = 0.8
THIN_WALL_FACTOR = 2.5
PLATE_RATIO = 8.0
FLOOR_FRAC = 1e-9
SKIN_SIDE_SHARE = 0.35
SKIN_OUTLINE = 0.5
SKIN_FACE_MIN = 0.1
SHEET_TOL = 1e-3  # mm: two sides of a residual closer than this are a sheet of no thickness
_LEGACY = {"offset_skin": "small_features"}


def legacy_kind(kind: str) -> str:
    """The kind a consumer of the M3 kinds shows: ``offset_skin`` is ``small_features``."""
    return _LEGACY.get(kind, kind)


class _ProgramFaces:
    """The faces of a program's solid: connected sets of coplanar triangles of one orientation
    (unit normal ``n``, offset ``d = n . x``), with their area and bounding box. Built once per
    classification; :meth:`skin` tells how much of a region's boundary lies on one face."""

    def __init__(self, solid, tol: float):
        from .labels import graph_components

        self.tol = float(tol)
        self.n = np.zeros((0, 3))
        self.d = np.zeros(0)
        self.area = np.zeros(0)
        self.lo = np.zeros((0, 3))
        self.hi = np.zeros((0, 3))
        if solid is None or solid.is_empty():
            return
        mm = solid.to_mesh64()
        v = np.asarray(mm.vert_properties, dtype=np.float64)[:, :3]
        f = np.asarray(mm.tri_verts, dtype=np.int64).reshape(-1, 3)
        if not len(f):
            return
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        cr = np.cross(b - a, c - a)
        dbl = np.linalg.norm(cr, axis=1)
        ok = dbl > 1e-12 * max(1.0, float(dbl.max()))
        f, cr, dbl = f[ok], cr[ok], dbl[ok]
        nrm = cr / dbl[:, None]
        cen = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
        off = np.einsum("ij,ij->i", nrm, cen)
        # planes: normals equal to 1e-6, offsets within ``tol`` (sorted, gap rule)
        nk = np.round(nrm * 1e6).astype(np.int64)
        order = np.lexsort((off, nk[:, 2], nk[:, 1], nk[:, 0]))
        nks, offs = nk[order], off[order]
        new = np.ones(len(order), bool)
        new[1:] = np.any(nks[1:] != nks[:-1], axis=1) | (np.diff(offs) > self.tol)
        plane = np.empty(len(order), np.int64)
        plane[order] = np.cumsum(new) - 1
        ns, ds, areas, los, his = [], [], [], [], []
        for g in range(int(plane.max()) + 1 if len(plane) else 0):
            sel = np.flatnonzero(plane == g)
            fs = f[sel]
            _, lab = graph_components(len(v), np.concatenate([fs[:, 0], fs[:, 1]]),
                                      np.concatenate([fs[:, 1], fs[:, 2]]))
            tl = lab[fs[:, 0]]
            for k in np.unique(tl):
                tri = sel[tl == k]
                pts = v[np.unique(f[tri])]
                w = dbl[tri]
                nn = (nrm[tri] * w[:, None]).sum(axis=0)
                nn /= max(float(np.linalg.norm(nn)), 1e-300)
                ns.append(nn)
                ds.append(float(np.average(off[tri], weights=w)))
                areas.append(0.5 * float(w.sum()))
                los.append(pts.min(axis=0))
                his.append(pts.max(axis=0))
        if ns:
            self.n, self.d, self.area = np.asarray(ns), np.asarray(ds), np.asarray(areas)
            self.lo, self.hi = np.asarray(los), np.asarray(his)

    def skin(self, normals: np.ndarray, areas: np.ndarray, centroids: np.ndarray, sign: str):
        """(area of the region's boundary on the program faces it covers, the area of those
        faces). A face counts as covered when at least ``SKIN_FACE_MIN`` of it is under the
        region (a corner or edge the region only grazes does not count); (0, 0) when the region
        covers no face. A region outside the solid (``missing``) touches a face with the opposite
        normal, one inside it (``extra``) with the same normal.

        Where a program face and a target face coincide up to rounding, a boolean can leave a
        sheet of no thickness: triangles of both orientations on one plane. Such area is not a
        skin: per face, the area facing the other way within ``SHEET_TOL`` of the plane is taken
        off, and the third value returned is the sheet area (both sides), which the caller takes
        off the region's boundary area."""
        if not len(self.area) or not len(areas):
            return 0.0, 0.0, 0.0
        want = -1.0 if sign == "missing" else 1.0
        stol = max(10.0 * self.tol, SHEET_TOL)
        tot = np.zeros(len(self.area))
        opp = np.zeros(len(self.area))
        for s in range(0, len(areas), 4096):  # bounded memory: triangles x faces in chunks
            nr, ar, cr = normals[s:s + 4096], areas[s:s + 4096], centroids[s:s + 4096]
            dot = nr @ self.n.T
            dist = np.abs(cr @ self.n.T - self.d[None, :])
            box = np.ones(dot.shape, bool)
            for ax in range(3):
                box &= (cr[:, ax:ax + 1] >= self.lo[None, :, ax] - stol) & \
                       (cr[:, ax:ax + 1] <= self.hi[None, :, ax] + stol)
            tot += ar @ ((dot * want > 1.0 - 1e-6) & (dist <= self.tol) & box).astype(np.float64)
            opp += ar @ ((dot * want < -(1.0 - 1e-6)) & (dist <= stol) & box).astype(np.float64)
        sheet = np.minimum(tot, opp)
        net = tot - sheet
        cov = net >= SKIN_FACE_MIN * self.area
        return float(net[cov].sum()), float(self.area[cov].sum()), float(2.0 * sheet.sum())


def face_classes(normals: np.ndarray) -> np.ndarray:
    """Per unit normal: 2 = ``axis``, 1 = ``wall``, 0 = ``compound`` (number of components
    that are zero within ``TOL_DEG``)."""
    zero = np.abs(np.asarray(normals, dtype=np.float64)) < math.sin(math.radians(TOL_DEG))
    return np.minimum(zero.sum(axis=1), 2)


def _cone_share(normals: np.ndarray, areas: np.ndarray) -> float:
    """Largest share of ``areas`` whose angle to one principal axis lies in a 2-degree window
    (two adjacent 1-degree bins)."""
    total = float(areas.sum())
    if total <= 0:
        return 0.0
    best = 0.0
    an = np.abs(normals)
    for ax in range(3):
        ang = np.degrees(np.arccos(np.clip(an[:, ax], 0.0, 1.0)))
        h, _ = np.histogram(ang, bins=np.arange(0.0, 91.0, 1.0), weights=areas)
        best = max(best, float((h[:-1] + h[1:]).max()) / total)
    return best


def _min_feature(hints, bounds) -> float:
    mf = None
    if hints is not None:
        mf = hints.get("min_feature") if isinstance(hints, dict) else getattr(hints, "min_feature", None)
    if isinstance(mf, (int, float)) and mf > 0:
        return float(mf)
    from .cleanliness import default_min_feature

    return default_min_feature(bounds)


def _pieces(solid, floor: float):
    """Connected pieces of a solid: ``[(volume, area, lo, hi, normals, areas, centroids)]`` (numpy; pieces
    of a manifold mesh share no vertices, so they are the components of the vertex graph)."""
    from .labels import graph_components

    mm = solid.to_mesh64()
    v = np.asarray(mm.vert_properties, dtype=np.float64)[:, :3]
    f = np.asarray(mm.tri_verts, dtype=np.int64).reshape(-1, 3)
    if not len(f):
        return []
    n, label = graph_components(len(v), np.concatenate([f[:, 0], f[:, 1]]), np.concatenate([f[:, 1], f[:, 2]]))
    tl = label[f[:, 0]]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vols = np.bincount(tl, weights=np.einsum("ij,ij->i", a, np.cross(b, c)), minlength=n) / 6.0
    cr = np.cross(b - a, c - a)
    dbl = np.linalg.norm(cr, axis=1)
    nrm = np.where(dbl[:, None] > 0, cr / np.maximum(dbl, 1e-300)[:, None], 0.0)
    area = 0.5 * dbl
    out = []
    real = area > 1e-12 * max(1.0, float(area.max()))
    for i in np.flatnonzero(vols > floor):
        sel = (tl == i) & real
        if not sel.any():
            sel = tl == i
        pts = v[np.unique(f[sel])]
        cen = (a[sel] + b[sel] + c[sel]) / 3.0
        out.append((float(vols[i]), float(area[sel].sum()), pts.min(axis=0), pts.max(axis=0), nrm[sel], area[sel],
                    cen))
    return out


def _kind(volume, surface, lo, hi, normals, areas, min_feature, skin=None) -> str:
    """The kind of one region (module docstring). ``skin``: a callable giving ``(area on the
    best program face, that face's area)`` for the region, or None (no ``offset_skin``)."""
    if surface <= 0 or not len(areas):
        return "unknown"
    comp = face_classes(normals) == 0
    if float(areas[comp].sum()) >= COMPOUND_MIN_SHARE * surface:
        return "cone" if _cone_share(normals[comp], areas[comp]) >= CONE_MIN_SHARE else "curved"
    t = 2.0 * volume / surface
    if t < min_feature:
        if skin is not None:
            on, face, sheet = skin()
            if (face > 0 and on >= SKIN_SIDE_SHARE * (surface - sheet) and on >= SKIN_OUTLINE * face
                    and volume / on < min_feature):
                return "offset_skin"
        return "small_features"
    if t < THIN_WALL_FACTOR * min_feature and float(np.sort(hi - lo)[1]) >= PLATE_RATIO * t:
        return "thin_wall"
    return "prismatic"


def _region(kind, sign, volume, vt, lo, hi) -> dict:
    return {"kind": kind, "sign": sign, "volume_mm3": round(float(volume), 6),
            "frac": round(float(volume) / vt, 9) if vt > 0 else 0.0,
            "min": [round(float(x), 6) for x in lo], "max": [round(float(x), 6) for x in hi]}


def classify_residual(program, target_mesh, hints=None, max_regions: int = 8, skin: bool = True) -> list[dict]:
    """Residual regions of ``program`` against ``target_mesh`` with their kinds (module
    docstring), largest first, at most ``max_regions``. ``[]`` when the kernel is unavailable,
    the target is not a valid manifold, or the two solids are equal. ``skin=False`` gives the M3
    kinds (no ``offset_skin``)."""
    try:
        from .mesh_kernel import HAVE_MANIFOLD, mesh_to_manifold, program_to_manifold
    except ImportError:
        return []
    if not HAVE_MANIFOLD or target_mesh is None:
        return []
    try:
        T = mesh_to_manifold(target_mesh)
        if T is None or T.is_empty():
            return []
        vt = float(T.volume())
        if vt <= 0:
            return []
        b = T.bounding_box()
        mf = _min_feature(hints, [[b[0], b[1], b[2]], [b[3], b[4], b[5]]])
        floor = FLOOR_FRAC * vt
        S = program_to_manifold(list(program or []))
        regions = []
        # 1. bodies of the program that do not touch the target's material
        kept = []
        for body in ([] if S.is_empty() else S.decompose()):
            bv = float(body.volume())
            if bv <= floor:
                continue
            if float((body ^ T).volume()) <= FLOOR_FRAC * bv:
                bb = body.bounding_box()
                regions.append(_region("extra_body", "extra", bv, vt, bb[:3], bb[3:]))
            else:
                kept.append(body)
        S_in = S if not regions else None  # nothing taken out: the program's solid as it is
        if S_in is None:
            S_in = kept[0] if kept else S - S
            for body in kept[1:]:
                S_in = S_in + body
        faces = []  # the program's faces, built for the first region that needs them
        tol = 1e-6 * max(float(np.linalg.norm(np.asarray(b[3:]) - np.asarray(b[:3]))), 1.0)

        def skin_of(sign, nrm, ar, cen):
            def f():
                if not faces:
                    faces.append(_ProgramFaces(S_in, tol))
                return faces[0].skin(nrm, ar, cen, sign)
            return f

        for sign, diff in (("missing", T - S_in), ("extra", S_in - T)):
            if diff.is_empty():
                continue
            for vol, area, lo, hi, nrm, ar, cen in _pieces(diff, floor):
                sk = skin_of(sign, nrm, ar, cen) if skin else None
                regions.append(_region(_kind(vol, area, lo, hi, nrm, ar, mf, sk), sign, vol, vt, lo, hi))
        regions.sort(key=lambda r: -r["volume_mm3"])
        return regions[: max(0, int(max_regions))]
    except Exception:  # a report: never stops the run or the benchmark
        return []


def kind_volumes(regions) -> dict:
    """``{kind: summed volume_mm3}`` over regions (every kind present, zero when absent)."""
    out = {k: 0.0 for k in KINDS}
    for r in regions or []:
        k = r.get("kind", "unknown")
        out[k] = out.get(k, 0.0) + float(r.get("volume_mm3") or 0.0)
    return {k: round(v, 6) for k, v in out.items()}
