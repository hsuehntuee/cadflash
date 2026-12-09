"""Mesh <-> voxel conversion without embree or rtree, plus the trace ``mesh`` payload.

``voxelize_mesh`` casts one ray along +Z through every (x, y) voxel-column centre, collects the
triangle crossings (vectorised over triangles), and marks a voxel inside when an odd number of
crossings lies below its centre (parity rule). The ray positions are nudged by a tiny irrational
offset so rays never hit mesh edges or vertices of axis-aligned parts exactly.

Robust mode (meshes with holes): (1) every boundary loop is closed (``cap_holes``: a triangulation
that keeps cap triangles in the planes of the faces around the hole, so missing pieces of flat
faces come back exactly, also across a corner; very long loops get a centroid fan); (2) the parity
test is run along X, Y and Z, and a column with an odd number of crossings (it passed through a
hole that could not be closed) abstains; (3) a voxel that does not get two agreeing votes is decided
by the generalised winding number (within a work budget; otherwise the forward Z parity).
``mode="auto"`` runs the fast Z pass and switches to the robust mode only when some Z column has
an odd crossing count, so a watertight mesh costs nothing extra.

The trace payload ``kind: "mesh"`` (decision 0011) is built by ``mesh_payload`` and read back by
``decode_mesh_payload``.
"""
from __future__ import annotations

import base64

import numpy as np

from .executor import grid_frame

__all__ = ["voxelize_mesh", "winding_numbers", "grid_to_blocky_mesh", "mesh_frame", "mesh_payload",
           "decode_mesh_payload", "cap_holes", "boundary_loops", "thinnest_wall_estimate", "resolution_for_wall",
           "RES_LADDER", "MESH_ENCODING", "VOXELIZE_MODES"]

# Every voxel is sampled at its centre plus this tiny offset (voxel units), for rays along any axis,
# so the three ray directions agree on centres that lie exactly on an axis-aligned face, and rays
# never run exactly along edges of axis-aligned parts.
_NUDGE3 = (1.234567e-4, 2.718281e-4, 1.414213e-4)
# per ray axis w: the in-plane axes (u, v)
_PLANE = {2: (0, 1), 0: (1, 2), 1: (0, 2)}
VOXELIZE_MODES = ("auto", "fast", "robust")
MESH_ENCODING = "f32-u32-b64"
RES_LADDER = (64, 96, 128, 160)  # resolutions of ``--res auto`` (plan M2, package C)


def mesh_frame(mesh, res: int = 64, pad: int = 2):
    lo, hi = np.asarray(mesh.bounds[0]), np.asarray(mesh.bounds[1])
    return grid_frame(lo, hi, res=res, pad=pad)


def _toggles(vg: np.ndarray, faces: np.ndarray, shape, w: int) -> np.ndarray:
    """Crossing counts for rays along axis ``w``: array (nu * nv, nw + 1) where entry [col, k]
    counts crossings between voxel centres k - 1 and k (k = nw: above the last centre)."""
    u, v = _PLANE[w]
    nu, nv, nw = int(shape[u]), int(shape[v]), int(shape[w])
    out_len = nu * nv * (nw + 1)
    if len(faces) == 0:
        return np.zeros((nu * nv, nw + 1), np.int64)
    U = vg[:, u][faces]  # (T, 3)
    V = vg[:, v][faces]
    nuu, nvv, nww = _NUDGE3[u], _NUDGE3[v], _NUDGE3[w]
    # columns whose ray (i + 0.5 + nudge) lies inside the triangle's bounding box
    i0 = np.ceil(U.min(1) - 0.5 - nuu)
    i1 = np.floor(U.max(1) - 0.5 - nuu)
    j0 = np.ceil(V.min(1) - 0.5 - nvv)
    j1 = np.floor(V.max(1) - 0.5 - nvv)
    np.maximum(i0, 0, out=i0)
    np.minimum(i1, nu - 1, out=i1)
    np.maximum(j0, 0, out=j0)
    np.minimum(j1, nv - 1, out=j1)
    ci = i1 - i0 + 1
    cj = j1 - j0 + 1
    keep = np.nonzero((ci > 0) & (cj > 0))[0]
    if len(keep) == 0:
        return np.zeros((nu * nv, nw + 1), np.int64)
    ci = ci[keep].astype(np.int64)
    cj = cj[keep].astype(np.int64)
    counts = ci * cj
    tot = int(counts.sum())
    rep = np.repeat(np.arange(len(keep)), counts)
    starts = np.cumsum(counts) - counts
    local = np.arange(tot) - starts[rep]
    cjt = cj[rep]
    ii = i0[keep].astype(np.int64)[rep] + local // cjt
    jj = j0[keep].astype(np.int64)[rep] + local % cjt
    px = ii + (0.5 + nuu)
    py = jj + (0.5 + nvv)

    tid = keep[rep]
    Uk, Vk = U[tid], V[tid]
    ax, bx, cx = Uk[:, 0] - px, Uk[:, 1] - px, Uk[:, 2] - px
    ay, by, cy = Vk[:, 0] - py, Vk[:, 1] - py, Vk[:, 2] - py
    # signed areas (2D edge functions) relative to the ray position
    w0 = bx * cy - by * cx
    w1 = cx * ay - cy * ax
    w2 = ax * by - ay * bx
    area = w0 + w1 + w2
    hit = (((w0 >= 0) & (w1 >= 0) & (w2 >= 0)) | ((w0 <= 0) & (w1 <= 0) & (w2 <= 0))) & (np.abs(area) > 1e-12)
    if not hit.any():
        return np.zeros((nu * nv, nw + 1), np.int64)
    w0, w1, w2, area = w0[hit], w1[hit], w2[hit], area[hit]
    W = vg[:, w][faces[tid[hit]]]
    zc = (w0 * W[:, 0] + w1 * W[:, 1] + w2 * W[:, 2]) / area
    col = ii[hit] * nv + jj[hit]
    # first voxel whose (nudged) centre k + 0.5 + nww lies above the crossing
    k = np.clip(np.ceil(zc - 0.5 - nww), 0, nw).astype(np.int64)
    return np.bincount(col * (nw + 1) + k, minlength=out_len).reshape(nu * nv, nw + 1)


def _to_xyz(a: np.ndarray, shape, w: int) -> np.ndarray:
    """Reshape a per-axis (nu * nv, nw) array into grid order (nx, ny, nz)."""
    u, v = _PLANE[w]
    a = a.reshape(int(shape[u]), int(shape[v]), int(shape[w]))
    order = np.argsort([u, v, w])  # position of x, y, z among (u, v, w)
    return np.transpose(a, order)


def voxelize_mesh(mesh, res: int = 64, pad: int = 2, origin=None, pitch=None, shape=None, mode: str = "auto",
                  info: dict | None = None, winding_budget: float = 2e6):
    """Return ``(grid, origin, pitch)`` for a trimesh.Trimesh.

    ``mode``: ``"fast"`` (Z parity, for watertight meshes), ``"robust"`` (X/Y/Z parity with
    majority vote, for meshes with holes) or ``"auto"`` (fast, switching to robust when a Z column
    has an odd number of crossings). When ``info`` is a dict it receives ``mode`` (the mode used)
    and ``odd_columns`` (Z columns with an odd crossing count); in robust mode also
    ``capped_loops`` (boundary loops closed before casting), ``uncertain_voxels`` (voxels without
    two agreeing clean votes) and ``winding`` (whether those were decided by winding numbers; skipped,
    in favour of the forward Z parity, when uncertain voxels x triangles exceeds ``winding_budget``).
    """
    if mode not in VOXELIZE_MODES:
        raise ValueError(f"mode must be one of {VOXELIZE_MODES}, got {mode!r}")
    if origin is None or pitch is None or shape is None:
        if res < 2 * pad + 2:
            raise ValueError(f"res={res} is too small for pad={pad}")
        shape, origin, pitch = mesh_frame(mesh, res=res, pad=pad)
    origin = np.asarray(origin, dtype=np.float64)
    pitch = float(pitch)
    shape = tuple(int(s) for s in shape)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        if info is not None:
            info.update(mode=mode, odd_columns=0)
        return np.zeros(shape, bool), origin, pitch
    vg = (np.asarray(mesh.vertices, dtype=np.float64) - origin) / pitch  # voxel-index space

    tz = _toggles(vg, faces, shape, 2)
    nz = shape[2]
    cz = np.cumsum(tz[:, :nz], axis=1)
    odd_z = (tz.sum(1) & 1).astype(bool)
    n_odd = int(np.count_nonzero(odd_z))
    use_robust = mode == "robust" or (mode == "auto" and n_odd > 0)
    if info is not None:
        info.update(mode="robust" if use_robust else "fast", odd_columns=n_odd)
    if not use_robust:
        return (cz & 1).astype(bool).reshape(shape), origin, pitch

    # robust: (1) close the boundary loops with fans, (2) X / Y / Z parity votes from columns with an
    # even crossing count, (3) voxels without two agreeing votes go to the generalised winding number
    vg_c, faces_c, n_loops = cap_holes(vg, faces)
    if n_loops:
        tz = _toggles(vg_c, faces_c, shape, 2)
        cz = np.cumsum(tz[:, :nz], axis=1)
        odd_z = (tz.sum(1) & 1).astype(bool)
    score = np.zeros(shape, np.int8)  # sum of +-1 votes
    for w in (2, 0, 1):
        if w == 2:
            c, odd = cz, odd_z
        else:
            t = _toggles(vg_c, faces_c, shape, w)
            c = np.cumsum(t[:, : shape[w]], axis=1)
            odd = (t.sum(1) & 1).astype(bool)
        clean = (~odd)[:, None].astype(np.int8)
        score += _to_xyz((2 * (c & 1).astype(np.int8) - 1) * clean, shape, w)
    grid = score > 0
    uncertain = np.abs(score) < 2
    n_unc = int(np.count_nonzero(uncertain))
    wind = n_unc > 0 and n_unc * len(faces_c) <= winding_budget
    if wind:
        pts = np.argwhere(uncertain) + 0.5 + np.asarray(_NUDGE3)
        grid[uncertain] = np.abs(winding_numbers(pts, vg_c[faces_c])) > 0.5
    elif n_unc:
        tie = uncertain & (score == 0)
        grid[tie] = (cz & 1).astype(bool).reshape(shape)[tie]  # forward Z parity
    if info is not None:
        info.update(capped_loops=int(n_loops), uncertain_voxels=n_unc, winding=bool(wind))
    return grid, origin, pitch


def winding_numbers(points, tri, chunk_pairs: int = 262_144) -> np.ndarray:
    """Generalised winding number of each point (P, 3) with respect to triangles (T, 3, 3):
    +-1 inside a closed surface (sign = orientation), 0 outside, in between near holes
    (Van Oosterom-Strackee solid angles, chunked over points, float64)."""
    points = np.asarray(points, dtype=np.float64)
    tri = np.asarray(tri, dtype=np.float64)
    out = np.empty(len(points))
    if len(tri) == 0:
        out[:] = 0.0
        return out
    step = max(1, chunk_pairs // len(tri))
    T = [tri[None, :, i, k].copy() for i in range(3) for k in range(3)]  # 9 arrays (1, T)
    for s0 in range(0, len(points), step):
        p = points[s0 : s0 + step]
        px, py, pz = p[:, 0:1], p[:, 1:2], p[:, 2:3]
        ax, ay, az = T[0] - px, T[1] - py, T[2] - pz
        bx, by, bz = T[3] - px, T[4] - py, T[5] - pz
        cx, cy, cz = T[6] - px, T[7] - py, T[8] - pz
        la = np.sqrt(ax * ax + ay * ay + az * az)
        lb = np.sqrt(bx * bx + by * by + bz * bz)
        lc = np.sqrt(cx * cx + cy * cy + cz * cz)
        num = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
        den = (la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (ax * cx + ay * cy + az * cz) * lb
               + (bx * cx + by * cy + bz * cz) * la)
        out[s0 : s0 + step] = np.arctan2(num, den).sum(1) / (2.0 * np.pi)
    return out


def _boundary(faces: np.ndarray, with_edges: bool = False):
    """Directed boundary edges (edges used by exactly one face), the face each belongs to and,
    optionally, all unique undirected edges (n, 2)."""
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    lo, hi = directed.min(axis=1), directed.max(axis=1)
    nv = int(hi.max()) + 1
    uniq, inv, cnt = np.unique(lo * nv + hi, return_inverse=True, return_counts=True)
    sel = np.flatnonzero(cnt[inv.reshape(-1)] == 1)
    if with_edges:
        return directed[sel], sel % len(faces), np.stack([uniq // nv, uniq % nv], axis=1)
    return directed[sel], sel % len(faces)


def boundary_loops(faces) -> list[np.ndarray]:
    """Closed loops of boundary edges (edges used by exactly one face), each as a vertex index
    array in the direction of its face's winding. Open chains (non-manifold leftovers) are dropped."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0:
        return []
    bnd, _ = _boundary(faces)
    if len(bnd) == 0:
        return []
    nxt: dict[int, list[int]] = {}
    for a, b in bnd.tolist():
        nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        cur = start
        while True:
            outs = nxt.get(cur)
            if not outs:
                loop = None  # open chain
                break
            n = outs.pop()
            if not outs:
                del nxt[cur]
            if n == start:
                break
            loop.append(n)
            cur = n
            if len(loop) > len(bnd):
                loop = None
                break
        if loop is not None:
            loops += [np.asarray(sub, dtype=np.int64) for sub in _split_simple(loop) if len(sub) >= 3]
    return loops


def _split_simple(loop: list[int]) -> list[list[int]]:
    """Split a closed vertex walk that visits a vertex more than once (holes touching at a vertex)
    into simple loops."""
    out, stack, pos = [], [], {}
    for v in loop:
        if v in pos:
            i = pos[v]
            sub = stack[i:]
            out.append(sub)
            for w in sub:
                del pos[w]
            del stack[i:]
        pos[v] = len(stack)
        stack.append(v)
    out.append(stack)
    return out


def _triangulate_loop(P: np.ndarray, adj_normals: np.ndarray, chords=None) -> list[tuple[int, int, int]] | None:
    """Triangulate a boundary loop (points in boundary-edge order) by dynamic programming over its
    polygon triangulations. Cost of a cap triangle: area x (1 - best alignment of its normal with the
    faces around the hole), plus 1e-6 x area. A hole cut out of flat faces of a CAD mesh, even across
    a corner, is thus rebuilt from triangles that lie in those faces (cost 0) instead of a chamfer.
    ``chords``: (n, n) bool, loop-vertex pairs already joined by a mesh edge; triangles using such a
    chord are not allowed (they would make that edge non-manifold).
    Returns local index triples, oriented against the loop (consistent with the surrounding faces),
    or None when every triangulation needs a forbidden chord."""
    n = len(P)
    idx = np.array([(i, m, k) for i in range(n) for m in range(i + 1, n) for k in range(m + 1, n)])
    i, m, k = idx[:, 0], idx[:, 1], idx[:, 2]
    nrm = np.cross(P[m] - P[k], P[i] - P[k])  # orientation (k, m, i): reversed loop order
    area2 = np.linalg.norm(nrm, axis=1)
    unit = nrm / np.maximum(area2, 1e-300)[:, None]
    fit = (unit @ adj_normals.T).max(axis=1) if len(adj_normals) else np.zeros(len(idx))
    cost = 0.5 * area2 * (1.0 - fit) + 0.5e-6 * area2
    if chords is not None:
        bad = ((chords[i, m] & (m - i > 1)) | (chords[m, k] & (k - m > 1))
               | (chords[i, k] & (k - i > 1) & (k - i < n - 1)))
        cost[bad] = np.inf
    tc = np.full((n, n, n), np.inf)
    tc[i, m, k] = cost
    C = np.zeros((n, n))
    arg = np.full((n, n), -1, dtype=np.int64)
    for gap in range(2, n):
        for a in range(0, n - gap):
            b = a + gap
            mids = np.arange(a + 1, b)
            tot = C[a, mids] + C[mids, b] + tc[a, mids, b]
            j = int(np.argmin(tot))
            C[a, b] = tot[j]
            arg[a, b] = mids[j]
    if not np.isfinite(C[0, n - 1]):
        return None
    out: list[tuple[int, int, int]] = []
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        mm = int(arg[a, b])
        out.append((b, mm, a))
        stack += [(a, mm), (mm, b)]
    return out


def cap_holes(vertices, faces, max_loop: int = 4096, max_dp: int = 48):
    """Close every boundary loop. Loops of up to ``max_dp`` vertices are triangulated by
    :func:`_triangulate_loop` (rebuilds missing pieces of flat faces exactly, also across corners);
    longer loops get a fan around their centroid. The caps are oriented against the loop, so the
    result is consistently wound. Returns ``(vertices, faces, n_loops)`` (new arrays)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0:
        return vertices, faces, 0
    loops = [lp for lp in boundary_loops(faces) if len(lp) <= max_loop]
    if not loops:
        return vertices, faces, 0
    bnd, bface, edges = _boundary(faces, with_edges=True)
    edge_face = {(int(a), int(b)): int(f) for (a, b), f in zip(bnd.tolist(), bface.tolist())}
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-300)[:, None]
    new_v, new_f = [vertices], [faces]
    nv = len(vertices)
    for lp in loops:
        if len(lp) == 3:
            new_f.append(lp[::-1][None, :])
            continue
        if len(lp) <= max_dp:
            adj = [edge_face.get((int(lp[t]), int(lp[(t + 1) % len(lp)]))) for t in range(len(lp))]
            adj_n = fn[[f for f in adj if f is not None]]
            ein = edges[np.isin(edges[:, 0], lp) & np.isin(edges[:, 1], lp)]
            pos = {int(v): t for t, v in enumerate(lp.tolist())}
            chords = np.zeros((len(lp), len(lp)), bool)
            for a, b in ein.tolist():
                if a in pos and b in pos:
                    chords[pos[a], pos[b]] = chords[pos[b], pos[a]] = True
            tris = _triangulate_loop(vertices[lp], adj_n, chords)
            if tris is not None:
                new_f.append(lp[np.asarray(tris, dtype=np.int64)])
                continue
        c = vertices[lp].mean(axis=0)
        new_v.append(c[None, :])
        a, b = lp, np.roll(lp, -1)
        new_f.append(np.stack([b, a, np.full(len(lp), nv)], axis=1))
        nv += 1
    return np.concatenate(new_v), np.concatenate(new_f), len(loops)


# ------------------------------------------------------------------ trace payload (decision 0011)

def mesh_payload(mesh) -> dict:
    """Trace payload of kind ``mesh``: little-endian float32 vertices (n, 3) and uint32 faces (m, 3),
    base64 encoded, C order."""
    v = np.ascontiguousarray(np.asarray(mesh.vertices, dtype="<f4").reshape(-1, 3))
    f = np.asarray(mesh.faces).reshape(-1, 3)
    if len(f) and (f.min() < 0 or f.max() >= 2 ** 32):
        raise ValueError("face indices out of uint32 range")
    f = np.ascontiguousarray(f.astype("<u4"))
    return {
        "kind": "mesh",
        "n_vertices": int(len(v)),
        "n_faces": int(len(f)),
        "encoding": MESH_ENCODING,
        "vertices": base64.b64encode(v.tobytes()).decode("ascii"),
        "faces": base64.b64encode(f.tobytes()).decode("ascii"),
    }


def decode_mesh_payload(payload: dict):
    """Inverse of :func:`mesh_payload`: ``(vertices float32 (n, 3), faces uint32 (m, 3))``."""
    if payload.get("kind") != "mesh":
        raise ValueError(f"not a mesh payload (kind={payload.get('kind')!r})")
    if payload.get("encoding") != MESH_ENCODING:
        raise ValueError(f"unknown mesh encoding {payload.get('encoding')!r}")
    n, m = int(payload["n_vertices"]), int(payload["n_faces"])
    v = np.frombuffer(base64.b64decode(payload["vertices"]), dtype="<f4")
    f = np.frombuffer(base64.b64decode(payload["faces"]), dtype="<u4")
    if v.size != 3 * n or f.size != 3 * m:
        raise ValueError(f"mesh payload size mismatch: {v.size} floats for {n} vertices, "
                         f"{f.size} indices for {m} faces")
    if m and int(f.max()) >= n:
        raise ValueError("mesh payload face index out of range")
    return v.reshape(n, 3), f.reshape(m, 3)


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


# ------------------------------------------------------------------ resolution from the part (M2)

def _point_in_triangles_2d(pts: np.ndarray, tri: np.ndarray, chunk: int = 2_000_000) -> np.ndarray:
    """For 2D points (P, 2) and triangles (T, 3, 2): bool (P,), point strictly inside any triangle."""
    out = np.zeros(len(pts), bool)
    if len(pts) == 0 or len(tri) == 0:
        return out
    step = max(1, chunk // len(tri))
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    for s0 in range(0, len(pts), step):
        p = pts[s0:s0 + step, None, :]
        d1 = (b[..., 0] - a[..., 0]) * (p[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (p[..., 0] - a[..., 0])
        d2 = (c[..., 0] - b[..., 0]) * (p[..., 1] - b[..., 1]) - (c[..., 1] - b[..., 1]) * (p[..., 0] - b[..., 0])
        d3 = (a[..., 0] - c[..., 0]) * (p[..., 1] - c[..., 1]) - (a[..., 1] - c[..., 1]) * (p[..., 0] - c[..., 0])
        inside = ((d1 > 0) & (d2 > 0) & (d3 > 0)) | ((d1 < 0) & (d2 < 0) & (d3 < 0))
        out[s0:s0 + step] = inside.any(axis=1)
    return out


def thinnest_wall_estimate(mesh, plane_deg: float = 1.0, min_area_frac: float = 1e-4,
                           max_samples: int = 4000) -> float | None:
    """Smallest distance (mm) between two parallel, opposite-facing, axis-aligned faces of ``mesh``
    whose projections overlap: a wall (outward normals pointing away from each other) or a gap
    (pointing toward each other). ``None`` when there is no such pair.

    Faces within ``plane_deg`` of an axis are grouped by axis, normal sign and offset (tolerance
    1e-4 of the diagonal); groups under ``min_area_frac`` of the surface are ignored. Pairs are
    tested in order of distance; a pair counts when a sample point (triangle centroids and three
    interior points per triangle, at most ``max_samples``) of one group lies inside the projection
    of the other. Used by ``--res auto`` when the search package's ``mesh_hints.thinnest_wall`` is
    not available."""
    v = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    if len(f) == 0:
        return None
    t = v[f]
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a2 = np.linalg.norm(cr, axis=1)
    ok = a2 > 0
    n = cr / np.where(ok, a2, 1.0)[:, None]
    area = 0.5 * a2
    total = float(area.sum())
    if total <= 0:
        return None
    lo, hi = v.min(0), v.max(0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-4 * diag
    cos_p = np.cos(np.radians(plane_deg))
    bary = np.array([[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    rng = np.random.default_rng(0)
    groups = []  # (axis, sign, offset, tri2d, samples2d)
    for ax in range(3):
        u, w = [k for k in range(3) if k != ax]
        for sign in (1.0, -1.0):
            m = np.flatnonzero(ok & (n[:, ax] * sign >= cos_p))
            if len(m) == 0:
                continue
            off = t[m, :, ax].mean(axis=1)
            o = np.argsort(off)
            off, m = off[o], m[o]
            cuts = np.flatnonzero(np.diff(off) > tol) + 1
            for idx in np.split(np.arange(len(m)), cuts):
                fm = m[idx]
                ga = float(area[fm].sum())
                if ga < min_area_frac * total:
                    continue
                tri2 = t[fm][:, :, [u, w]]
                smp = np.einsum("kj,tjd->tkd", bary, tri2).reshape(-1, 2)
                if len(smp) > max_samples:
                    smp = smp[rng.choice(len(smp), max_samples, replace=False)]
                offset = float((off[idx] * area[fm]).sum() / ga)
                groups.append((ax, sign, offset, tri2, smp, tri2.reshape(-1, 2).min(0), tri2.reshape(-1, 2).max(0)))
    pairs = []
    for i, (ax, sg, o1, _, _, lo1, hi1) in enumerate(groups):
        for j, (ax2, sg2, o2, _, _, lo2, hi2) in enumerate(groups):
            if ax2 != ax or sg2 != -sg or o2 <= o1 + tol:
                continue
            # i below j: a wall when i faces down (-) and j up (+); a gap when i faces up and j down
            if np.any(np.minimum(hi1, hi2) - np.maximum(lo1, lo2) <= tol):
                continue
            pairs.append((o2 - o1, i, j))
    for d, i, j in sorted(pairs):
        gi, gj = groups[i], groups[j]
        if _point_in_triangles_2d(gi[4], gj[3]).any() or _point_in_triangles_2d(gj[4], gi[3]).any():
            return float(d)
    return None


def resolution_for_wall(wall: float | None, bounds, ladder=RES_LADDER, voxels: float = 2.0, pad: int = 2) -> int:
    """Smallest resolution of ``ladder`` at which ``wall`` (mm) spans at least ``voxels`` voxels of
    the frame of ``voxelize_mesh`` (pitch = longest side / (res - 2 pad)); the largest one when none
    does; the first one when ``wall`` is ``None``."""
    if wall is None or wall <= 0:
        return int(ladder[0])
    b = np.asarray(bounds, dtype=np.float64)
    size = float(np.max(b[1] - b[0]))
    for r in ladder:
        if wall >= voxels * size / (r - 2 * pad) - 1e-9:
            return int(r)
    return int(ladder[-1])
