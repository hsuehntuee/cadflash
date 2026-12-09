"""Metrics for Track A: voxel metrics, and exact mesh metrics (volume IoU, surface Chamfer)."""
from __future__ import annotations

import numpy as np

__all__ = ["iou", "missing_extra", "surface_voxels", "surface_points", "chamfer", "counts_iou", "mesh_chamfer",
           "mesh_volume_iou", "surface_samples", "mesh_surface_distance"]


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


# ---------------------------------------------------------------- mesh metrics

def surface_samples(mesh, n: int = 4096, seed: int = 0) -> np.ndarray:
    """``n`` points sampled uniformly by area on the mesh surface, deterministic for ``seed``."""
    tri = np.asarray(mesh.triangles, dtype=np.float64)
    if len(tri) == 0:
        return np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    total = area.sum()
    if not total > 0:
        return np.zeros((0, 3))
    face = rng.choice(len(tri), size=int(n), p=area / total)
    r1, r2 = rng.random(int(n)), rng.random(int(n))
    flip = r1 + r2 > 1.0
    r1[flip], r2[flip] = 1.0 - r1[flip], 1.0 - r2[flip]
    t = tri[face]
    return t[:, 0] + r1[:, None] * (t[:, 1] - t[:, 0]) + r2[:, None] * (t[:, 2] - t[:, 0])


def mesh_chamfer(mesh_a, mesh_b, n: int = 4096, seed: int = 0) -> float:
    """Symmetric Chamfer distance (mm): the mean of the two mean nearest-neighbour distances
    between ``n`` seeded area-uniform surface samples of each mesh. Same seed on both meshes, so
    a mesh against itself gives 0."""
    from scipy.spatial import cKDTree

    pa = surface_samples(mesh_a, n, seed)
    pb = surface_samples(mesh_b, n, seed)
    if len(pa) == 0 or len(pb) == 0:
        return 0.0 if len(pa) == len(pb) else float("inf")
    da, _ = cKDTree(pb).query(pa)
    db, _ = cKDTree(pa).query(pb)
    return float(0.5 * (da.mean() + db.mean()))


def mesh_surface_distance(mesh_a, mesh_b, n: int = 4096, seed: int = 0) -> float | None:
    """Symmetric mean point-to-surface distance (mm): ``n`` seeded samples of each mesh against the
    exact surface of the other. Unlike :func:`mesh_chamfer` it has no sampling floor (two different
    samplings of one surface give about 0, not about the sample spacing). Needs ``rtree`` (through
    trimesh's proximity queries); returns ``None`` without it."""
    try:
        import rtree  # noqa: F401
        import trimesh.proximity as prox
    except ImportError:
        return None
    pa = surface_samples(mesh_a, n, seed)
    pb = surface_samples(mesh_b, n, seed)
    if len(pa) == 0 or len(pb) == 0:
        return 0.0 if len(pa) == len(pb) else float("inf")
    da = prox.closest_point(mesh_b, pa)[1]
    db = prox.closest_point(mesh_a, pb)[1]
    return float(0.5 * (np.mean(da) + np.mean(db)))


def mesh_volume_iou(mesh_a, mesh_b, res: int = 128) -> tuple[float, str]:
    """Volume IoU of two meshes and the method used: ``"exact"`` (manifold3d booleans, when both
    meshes are valid manifolds) or ``"voxel"`` (both voxelised at ``res``^3 in one shared frame)."""
    from .mesh_kernel import HAVE_MANIFOLD

    if HAVE_MANIFOLD:
        from .mesh_kernel import mesh_to_manifold, volume_iou

        sa, sb = mesh_to_manifold(mesh_a), mesh_to_manifold(mesh_b)
        if sa is not None and sb is not None:
            return volume_iou(sa, sb), "exact"
    from .executor import grid_frame
    from .voxelize import voxelize_mesh

    bounds = [np.asarray(m.bounds) for m in (mesh_a, mesh_b) if len(m.faces)]
    if not bounds:
        return 1.0, "voxel"
    lo = np.min([b[0] for b in bounds], axis=0)
    hi = np.max([b[1] for b in bounds], axis=0)
    shape, origin, pitch = grid_frame(lo, hi, res=res)
    ga = voxelize_mesh(mesh_a, origin=origin, pitch=pitch, shape=shape)[0] if len(mesh_a.faces) else np.zeros(shape, bool)
    gb = voxelize_mesh(mesh_b, origin=origin, pitch=pitch, shape=shape)[0] if len(mesh_b.faces) else np.zeros(shape, bool)
    return iou(ga, gb), "voxel"
