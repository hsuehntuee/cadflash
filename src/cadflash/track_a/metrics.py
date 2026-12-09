"""Voxel metrics for Track A."""
from __future__ import annotations

import numpy as np

__all__ = ["iou", "missing_extra", "surface_voxels", "surface_points", "chamfer", "counts_iou"]


def iou(a, b) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    union = np.count_nonzero(a | b)
    if union == 0:
        return 1.0
    return np.count_nonzero(a & b) / union


def counts_iou(inter: int, union: int) -> float:
    return 1.0 if union == 0 else inter / union


def missing_extra(target, current):
    target = np.asarray(target, dtype=bool)
    current = np.asarray(current, dtype=bool)
    return target & ~current, current & ~target


def surface_voxels(grid) -> np.ndarray:
    """Occupied voxels with at least one empty 6-neighbour."""
    g = np.asarray(grid, dtype=bool)
    p = np.pad(g, 1)
    interior = (
        p[2:, 1:-1, 1:-1] & p[:-2, 1:-1, 1:-1] & p[1:-1, 2:, 1:-1]
        & p[1:-1, :-2, 1:-1] & p[1:-1, 1:-1, 2:] & p[1:-1, 1:-1, :-2]
    )
    return g & ~interior


def surface_points(grid, origin, pitch) -> np.ndarray:
    idx = np.argwhere(surface_voxels(grid))
    return np.asarray(origin, dtype=np.float64) + (idx + 0.5) * float(pitch)


def chamfer(a, b, origin, pitch) -> float:
    """Symmetric mean nearest-neighbour distance (mm) between the surface-voxel centres of two grids.
    Labelled voxel Chamfer: it is not a mesh-surface Chamfer."""
    from scipy.spatial import cKDTree

    pa = surface_points(a, origin, pitch)
    pb = surface_points(b, origin, pitch)
    if len(pa) == 0 or len(pb) == 0:
        return float("inf") if len(pa) != len(pb) else 0.0
    da, _ = cKDTree(pb).query(pa)
    db, _ = cKDTree(pa).query(pb)
    return float(0.5 * (da.mean() + db.mean()))
