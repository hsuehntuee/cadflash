"""Mesh <-> voxel conversion without embree or rtree.

``voxelize_mesh`` casts one ray along +Z through every (x, y) voxel-column centre, collects the
triangle crossings (vectorised over triangles), and marks a voxel inside when an odd number of
crossings lies below its centre (parity rule). The ray positions are nudged by a tiny irrational
offset so rays never hit mesh edges or vertices of axis-aligned parts exactly.
"""
from __future__ import annotations

import numpy as np

from .executor import grid_frame

__all__ = ["voxelize_mesh", "grid_to_blocky_mesh", "mesh_frame"]

_NUDGE = (1.234567e-6, 2.718281e-6)


def mesh_frame(mesh, res: int = 64, pad: int = 2):
    lo, hi = np.asarray(mesh.bounds[0]), np.asarray(mesh.bounds[1])
    return grid_frame(lo, hi, res=res, pad=pad)


def voxelize_mesh(mesh, res: int = 64, pad: int = 2, origin=None, pitch=None, shape=None):
    """Return ``(grid, origin, pitch)`` for a (nearly) watertight trimesh.Trimesh."""
    if origin is None or pitch is None or shape is None:
        shape, origin, pitch = mesh_frame(mesh, res=res, pad=pad)
    origin = np.asarray(origin, dtype=np.float64)
    pitch = float(pitch)
    nx, ny, nz = (int(s) for s in shape)
    tri = np.asarray(mesh.triangles, dtype=np.float64)  # (T, 3, 3)
    if len(tri) == 0:
        return np.zeros((nx, ny, nz), bool), origin, pitch

    # work in voxel-index space: column (i, j) has its ray at (i + 0.5 + nudge, j + 0.5 + nudge)
    g = (tri - origin) / pitch
    gx, gy, gz = g[..., 0], g[..., 1], g[..., 2]
    nux, nuy = _NUDGE
    i0 = np.clip(np.ceil(gx.min(1) - 0.5 - nux), 0, nx).astype(np.int64)
    i1 = np.clip(np.floor(gx.max(1) - 0.5 - nux), -1, nx - 1).astype(np.int64)
    j0 = np.clip(np.ceil(gy.min(1) - 0.5 - nuy), 0, ny).astype(np.int64)
    j1 = np.clip(np.floor(gy.max(1) - 0.5 - nuy), -1, ny - 1).astype(np.int64)
    ci = np.maximum(i1 - i0 + 1, 0)
    cj = np.maximum(j1 - j0 + 1, 0)
    counts = ci * cj
    keep = counts > 0
    if not keep.any():
        return np.zeros((nx, ny, nz), bool), origin, pitch
    tid = np.repeat(np.nonzero(keep)[0], counts[keep])
    starts = np.repeat(np.cumsum(counts[keep]) - counts[keep], counts[keep])
    local = np.arange(len(tid)) - starts
    cjt = cj[tid]
    ii = i0[tid] + local // cjt
    jj = j0[tid] + local % cjt
    px = ii + 0.5 + nux
    py = jj + 0.5 + nuy

    ax, ay, az = gx[tid, 0], gy[tid, 0], gz[tid, 0]
    bx, by, bz = gx[tid, 1], gy[tid, 1], gz[tid, 1]
    cx, cy, cz = gx[tid, 2], gy[tid, 2], gz[tid, 2]
    # signed areas (2D edge functions)
    w0 = (bx - px) * (cy - py) - (by - py) * (cx - px)
    w1 = (cx - px) * (ay - py) - (cy - py) * (ax - px)
    w2 = (ax - px) * (by - py) - (ay - py) * (bx - px)
    area = w0 + w1 + w2
    hit = (((w0 >= 0) & (w1 >= 0) & (w2 >= 0)) | ((w0 <= 0) & (w1 <= 0) & (w2 <= 0))) & (np.abs(area) > 1e-12)
    if not hit.any():
        return np.zeros((nx, ny, nz), bool), origin, pitch
    w0, w1, w2, area = w0[hit], w1[hit], w2[hit], area[hit]
    zc = (w0 * az[hit] + w1 * bz[hit] + w2 * cz[hit]) / area
    col = ii[hit] * ny + jj[hit]
    # first voxel whose centre (k + 0.5) lies above the crossing
    k = np.clip(np.ceil(zc - 0.5), 0, nz).astype(np.int64)
    toggles = np.bincount(col * (nz + 1) + k, minlength=nx * ny * (nz + 1)).reshape(nx * ny, nz + 1)
    parity = np.cumsum(toggles[:, :nz], axis=1) & 1
    return parity.astype(bool).reshape(nx, ny, nz), origin, pitch


def grid_to_blocky_mesh(grid, origin, pitch):
    """Triangle mesh of the exposed voxel faces (outward normals, merged vertices)."""
    import trimesh

    grid = np.asarray(grid, dtype=bool)
    origin = np.asarray(origin, dtype=np.float64)
    pitch = float(pitch)
    padded = np.pad(grid, 1)
    verts_all, faces_all = [], []
    n_verts = 0
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3  # e_b x e_c = e_a
        for sign in (1, -1):
            nb = np.roll(padded, -sign, axis=a)
            exposed = (padded & ~nb)[1:-1, 1:-1, 1:-1]
            idx = np.argwhere(exposed).astype(np.float64)
            if len(idx) == 0:
                continue
            base = idx.copy()
            if sign > 0:
                base[:, a] += 1.0
                quad = unit
            else:
                quad = unit[::-1]
            v = np.repeat(base[:, None, :], 4, axis=1)
            v[:, :, b] += quad[None, :, 0]
            v[:, :, c] += quad[None, :, 1]
            m = len(idx)
            verts_all.append(v.reshape(-1, 3))
            q = n_verts + np.arange(m)[:, None] * 4
            faces_all.append(np.concatenate([q + [0, 1, 2], q + [0, 2, 3]], axis=0))
            n_verts += 4 * m
    if not verts_all:
        return trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    verts = origin + np.concatenate(verts_all) * pitch
    faces = np.concatenate(faces_all).astype(np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)
