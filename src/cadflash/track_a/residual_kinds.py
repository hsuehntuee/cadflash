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

   - ``small_features``: ``t`` is below ``min_feature`` (slivers and skins along faces the
     program placed slightly off, details below the smallest feature);
   - ``thin_wall``: ``t`` is below ``THIN_WALL_FACTOR * min_feature`` and the region is a plate:
     the two largest sides of its bounding box are at least ``PLATE_RATIO * t``;
   - ``prismatic``: the rest: the M2 operation set could have made it.
3. ``unknown``: a region whose boundary cannot be read (no triangles or no area).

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
]

KINDS = ("prismatic", "cone", "curved", "small_features", "thin_wall", "extra_body", "unknown")
TOL_DEG = 4.0
COMPOUND_MIN_SHARE = 0.01
CONE_MIN_SHARE = 0.8
THIN_WALL_FACTOR = 2.5
PLATE_RATIO = 8.0
FLOOR_FRAC = 1e-9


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
    """Connected pieces of a solid: ``[(volume, area, lo, hi, normals, areas)]`` (numpy; pieces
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
        out.append((float(vols[i]), float(area[sel].sum()), pts.min(axis=0), pts.max(axis=0), nrm[sel], area[sel]))
    return out


def _kind(volume, surface, lo, hi, normals, areas, min_feature) -> str:
    if surface <= 0 or not len(areas):
        return "unknown"
    comp = face_classes(normals) == 0
    if float(areas[comp].sum()) >= COMPOUND_MIN_SHARE * surface:
        return "cone" if _cone_share(normals[comp], areas[comp]) >= CONE_MIN_SHARE else "curved"
    t = 2.0 * volume / surface
    if t < min_feature:
        return "small_features"
    if t < THIN_WALL_FACTOR * min_feature and float(np.sort(hi - lo)[1]) >= PLATE_RATIO * t:
        return "thin_wall"
    return "prismatic"


def _region(kind, sign, volume, vt, lo, hi) -> dict:
    return {"kind": kind, "sign": sign, "volume_mm3": round(float(volume), 6),
            "frac": round(float(volume) / vt, 9) if vt > 0 else 0.0,
            "min": [round(float(x), 6) for x in lo], "max": [round(float(x), 6) for x in hi]}


def classify_residual(program, target_mesh, hints=None, max_regions: int = 8) -> list[dict]:
    """Residual regions of ``program`` against ``target_mesh`` with their kinds (module
    docstring), largest first, at most ``max_regions``. ``[]`` when the kernel is unavailable,
    the target is not a valid manifold, or the two solids are equal."""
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
        for sign, diff in (("missing", T - S_in), ("extra", S_in - T)):
            if diff.is_empty():
                continue
            for vol, area, lo, hi, nrm, ar in _pieces(diff, floor):
                regions.append(_region(_kind(vol, area, lo, hi, nrm, ar, mf), sign, vol, vt, lo, hi))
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
