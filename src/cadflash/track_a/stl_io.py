"""Mesh files without trimesh on the hot path (cold start, plan M2 package C).

``read_stl(path)`` reads binary and ASCII STL with numpy only and returns ``(vertices, faces)``
with one vertex per triangle corner (``load_mesh`` merges them). ``load(path)`` returns a
:class:`Mesh`: STL through ``read_stl``, every other format through ``trimesh.load`` (imported
only then).

:class:`Mesh` is a small triangle-mesh container (``vertices`` float64 (n, 3), ``faces`` int64
(m, 3)) with the few properties the pipeline uses (``bounds``, ``extents``, ``triangles``,
``area_faces``, ``area``, ``volume``, ``is_watertight``) and a numpy STL writer. Anything else
(``bounding_box_oriented``, ``split``, ...) is delegated to a ``trimesh.Trimesh`` built on first
use, so code written for trimesh keeps working and only pays for the trimesh import when it needs
trimesh.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

__all__ = ["Mesh", "read_stl", "write_stl", "load", "as_arrays", "MESH_SUFFIXES"]

# formats the convert command picks up in a folder (STL natively, the rest through trimesh)
MESH_SUFFIXES = (".stl", ".obj", ".ply", ".off", ".3mf", ".glb", ".gltf")

_FLOAT = rb"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf))"
_VERTEX = re.compile(rb"vertex\s+" + _FLOAT + rb"\s+" + _FLOAT + rb"\s+" + _FLOAT, re.IGNORECASE)


def _is_binary(data: bytes) -> bool:
    if len(data) < 84:
        return False
    n = int.from_bytes(data[80:84], "little")
    if 84 + 50 * n == len(data):
        return True
    head = data[:5].lower()
    if head == b"solid" and b"facet" in data[:4096].lower():
        return False
    return 84 + 50 * n <= len(data)  # binary with trailing bytes


def read_stl(path) -> tuple[np.ndarray, np.ndarray]:
    """Binary or ASCII STL -> ``(vertices float64 (3m, 3), faces int64 (m, 3))``, unmerged.
    ASCII files with several ``solid`` blocks are read as one mesh. Raises ``ValueError`` on a
    file that is neither."""
    data = Path(path).read_bytes()
    if _is_binary(data):
        n = int.from_bytes(data[80:84], "little")
        rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        arr = np.frombuffer(data, dtype=rec, count=n, offset=84)
        v = arr["v"].reshape(-1, 3).astype(np.float64)
    elif data[:5].lower() == b"solid" or b"vertex" in data[:4096].lower():
        nums = _VERTEX.findall(data)
        if len(nums) % 3:
            raise ValueError(f"{path}: ASCII STL with {len(nums)} vertices (not a multiple of 3)")
        v = np.array(nums, dtype=np.float64).reshape(-1, 3) if nums else np.zeros((0, 3))
    else:
        raise ValueError(f"{path}: not an STL file")
    f = np.arange(len(v), dtype=np.int64).reshape(-1, 3)
    return v, f


def write_stl(path, vertices, faces) -> None:
    """Binary STL (float32, unit normals from the winding)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    rec = np.zeros(len(f), dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["normal"] = n
    rec["v"] = t
    header = b"cadflash binary STL".ljust(80, b" ")
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.uint32(len(f)).tobytes())
        fh.write(rec.tobytes())


class Mesh:
    """Plain triangle mesh (see the module docstring). Unknown attributes are looked up on a
    ``trimesh.Trimesh`` of the same arrays, built once."""

    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        self._tm = None

    # ------------------------------------------------------------ geometry
    @property
    def bounds(self) -> np.ndarray:
        if len(self.vertices) == 0:
            return np.zeros((2, 3))
        used = self.vertices[self.faces.reshape(-1)] if len(self.faces) else self.vertices
        return np.stack([used.min(0), used.max(0)])

    @property
    def extents(self) -> np.ndarray:
        b = self.bounds
        return b[1] - b[0]

    @property
    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    @property
    def area_faces(self) -> np.ndarray:
        t = self.triangles
        return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)

    @property
    def area(self) -> float:
        return float(self.area_faces.sum())

    @property
    def volume(self) -> float:
        t = self.triangles
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)

    @property
    def is_watertight(self) -> bool:
        f = self.faces
        if len(f) == 0:
            return False
        a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
        b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
        nv = int(f.max()) + 1
        und = np.sort(np.minimum(a, b) * nv + np.maximum(a, b))
        _, counts = np.unique(und, return_counts=True)
        return bool((counts == 2).all())

    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces.copy())

    def export(self, path, file_type: str | None = None):
        """Write ``path``; STL with numpy, other formats through trimesh."""
        kind = (file_type or Path(str(path)).suffix.lstrip(".")).lower()
        if kind == "stl":
            write_stl(path, self.vertices, self.faces)
            return None
        return self.to_trimesh().export(str(path), file_type=file_type)

    # ------------------------------------------------------------ trimesh bridge
    def to_trimesh(self):
        if self._tm is None:
            import trimesh

            self._tm = trimesh.Trimesh(self.vertices, self.faces, process=False)
        return self._tm

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_tm", "vertices", "faces"):
            raise AttributeError(name)
        return getattr(self.to_trimesh(), name)

    def __len__(self) -> int:  # pragma: no cover - convenience
        return len(self.faces)

    def __repr__(self) -> str:
        return f"Mesh({len(self.vertices)} vertices, {len(self.faces)} faces)"


def as_arrays(mesh) -> tuple[np.ndarray, np.ndarray]:
    """``(vertices float64, faces int64)`` of a :class:`Mesh`, a ``trimesh.Trimesh`` or any object
    with ``vertices`` and ``faces``."""
    return (np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3),
            np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3))


def load(path) -> Mesh:
    """Read a mesh file into a :class:`Mesh` (STL natively; other formats through trimesh, scenes
    concatenated)."""
    p = Path(path)
    if p.suffix.lower() == ".stl":
        return Mesh(*read_stl(p))
    import trimesh

    loaded = trimesh.load(str(p), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):  # force="mesh" normally concatenates already
        geoms = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh)]
        loaded = trimesh.util.concatenate(geoms) if geoms else trimesh.Trimesh()
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"{p.name}: no triangle mesh found ({type(loaded).__name__})")
    return Mesh(np.asarray(loaded.vertices, dtype=np.float64), np.asarray(loaded.faces, dtype=np.int64))


# ---------------------------------------------------------------- M4 (package S): one conversion per mesh

# Above this many faces a target's coplanar triangles are merged before its solid is used: the
# exact judge of the search is off above the same size (``GreedyResidualPolicy.exact_max_faces``),
# so the judge always works on the full solid.
MERGE_MIN_FACES = 60_000
# the merged solid replaces the converted one only when it is the same solid: volume equal to this
# (relative), bounding box equal, body count equal
MERGE_VOLUME_RTOL = 1e-9


class ConversionMemo:
    """The solid of a mesh object, kept while the object lives: ``mesh_kernel.mesh_to_manifold``
    converts the same target once per run instead of once per stage (phase 0 counted six). Keyed
    by the object's identity and checked against its arrays (the same array objects, the same
    shapes, the same CRC of their bytes); an entry goes when the mesh object is collected."""

    def __init__(self):
        self._d: dict = {}

    @staticmethod
    def _sig(mesh):
        import zlib

        v, f = getattr(mesh, "vertices", None), getattr(mesh, "faces", None)
        if not isinstance(v, np.ndarray) or not isinstance(f, np.ndarray):
            return None
        return (v, f, v.shape, f.shape, v.dtype.str, f.dtype.str,
                zlib.crc32(np.ascontiguousarray(v).view(np.uint8)), zlib.crc32(np.ascontiguousarray(f).view(np.uint8)))

    def get(self, mesh):
        """``(solid,)`` when the mesh was converted and has not changed since, else None."""
        e = self._d.get(id(mesh))
        if e is None or e[0]() is not mesh:
            return None
        sig = self._sig(mesh)
        old = e[1]
        if sig is None or sig[0] is not old[0] or sig[1] is not old[1] or sig[2:] != old[2:]:
            return None
        return (e[2],)

    def put(self, mesh, solid) -> None:
        import weakref

        sig = self._sig(mesh)
        if sig is None:
            return
        key = id(mesh)
        d = self._d
        try:
            ref = weakref.ref(mesh, lambda r, k=key: d.pop(k, None) if d.get(k, (None,))[0] is r else None)
        except TypeError:  # not weak-referenceable: not kept
            return
        d[key] = (ref, sig, solid)

    def clear(self) -> None:
        self._d.clear()

    def __len__(self) -> int:
        return len(self._d)


conversions = ConversionMemo()


def merge_coplanar(vertices, faces, tol: float = 2e-7, ang_tol: float = 3e-3):
    """Merge the coplanar triangles of a closed mesh: every vertex that lies inside a planar region,
    or on a straight crease between two planar regions, is removed and each planar region is
    triangulated again from its outline (``manifold3d.triangulate``). The surface is the same
    point set; only the triangulation changes. Returns ``(vertices, faces)`` or None when the mesh
    is not a closed oriented 2-manifold of non-degenerate triangles or a region cannot be traced
    (the caller then keeps the mesh as it is). ``tol`` (distance from a plane, straightness of a
    crease) is relative to the bounding box, ``ang_tol`` is in radians."""
    from .labels import graph_components

    V = np.asarray(vertices, dtype=np.float64)
    Fc = np.asarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or Fc.ndim != 2 or Fc.shape[1] != 3 or len(Fc) < 4:
        return None
    nf = len(Fc)
    scale = float(np.max(V.max(axis=0) - V.min(axis=0)))
    if not scale > 0:
        return None
    eps = tol * scale
    p0, p1, p2 = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    ln = np.linalg.norm(nrm, axis=1)
    if not np.all(ln > eps * eps):
        return None
    nrm = nrm / ln[:, None]
    cen = (p0 + p1 + p2) / 3.0
    # edges: each undirected edge of a closed manifold belongs to exactly two faces
    a = Fc.ravel()
    b = Fc[:, [1, 2, 0]].ravel()
    fid = np.repeat(np.arange(nf), 3)
    lo_, hi_ = np.minimum(a, b), np.maximum(a, b)
    key = lo_ * len(V) + hi_
    order = np.argsort(key, kind="stable")
    ks = key[order]
    if len(ks) % 2 or not np.all(ks[0::2] == ks[1::2]) or (len(ks) > 2 and np.any(ks[2::2] == ks[1:-1:2])):
        return None
    e1, e2 = order[0::2], order[1::2]  # the two directed half-edges of every edge
    if not np.all(a[e1] == b[e2]) or not np.all(b[e1] == a[e2]):  # orientation consistent
        return None
    f1, f2 = fid[e1], fid[e2]
    # neighbours on one plane: two faces that share an edge and have parallel normals lie on one
    # plane. An STL stores float32 coordinates, so the points of a face lie on its plane only to
    # about 1e-7 of the part's size and the normals of small or thin triangles differ by up to
    # 1e-3 rad: the angle test is loose, each region is then checked point by point against its
    # fitted plane, and the caller checks the solid
    cop = (np.linalg.norm(np.cross(nrm[f1], nrm[f2]), axis=1) <= ang_tol) & (np.einsum("ij,ij->i", nrm[f1], nrm[f2]) > 0)
    ng, grp = graph_components(nf, f1[cop], f2[cop])
    # every vertex of a region lies on the region's plane (area-weighted normal and centroid)
    gn = np.zeros((ng, 3))
    gc = np.zeros((ng, 3))
    ga_ = np.bincount(grp, weights=ln, minlength=ng)
    for c in range(3):
        gn[:, c] = np.bincount(grp, weights=nrm[:, c] * ln, minlength=ng)
        gc[:, c] = np.bincount(grp, weights=cen[:, c] * ln, minlength=ng) / ga_
    gn /= np.linalg.norm(gn, axis=1)[:, None]
    goff = np.einsum("ij,ij->i", gn, gc)
    for c in range(3):
        d = np.abs(np.einsum("ij,ij->i", gn[grp], V[Fc[:, c]]) - goff[grp])
        if np.any(d > eps):
            return None
    # vertex classes: number of regions around each vertex; crease edges between two regions
    nv = len(V)
    vg = np.unique(Fc.ravel() * ng + np.repeat(grp, 3))
    nreg = np.bincount(vg // ng, minlength=nv)
    crease = grp[f1] != grp[f2]
    ca, cb = a[e1][crease], b[e1][crease]
    ends = np.concatenate([ca, cb])
    other = np.concatenate([cb, ca])
    ncrease = np.bincount(ends, minlength=nv)
    keep = np.ones(nv, bool)
    keep[nreg == 1] = False
    two = np.flatnonzero((nreg == 2) & (ncrease == 2))
    if len(two):
        o = np.argsort(ends, kind="stable")
        se, so = ends[o], other[o]
        first = np.searchsorted(se, two)
        u = V[so[first]] - V[two]
        w = V[so[first + 1]] - V[two]
        lu, lw = np.linalg.norm(u, axis=1), np.linalg.norm(w, axis=1)
        # straight: the vertex lies on the segment between its two crease neighbours
        straight = (np.linalg.norm(np.cross(u, w), axis=1) <= eps * (lu + lw)) & (np.einsum("ij,ij->i", u, w) < 0)
        keep[two[straight]] = False
    # outlines: half-edges of a region whose twin lies in another region, in the faces' direction
    he_a = np.concatenate([a[e1][crease], a[e2][crease]])
    he_b = np.concatenate([b[e1][crease], b[e2][crease]])
    he_g = np.concatenate([grp[f1][crease], grp[f2][crease]])
    if len(np.unique(he_g)) != ng:  # a region without an outline would be a whole closed surface
        return None
    k_a = he_g * nv + he_a
    o = np.argsort(k_a, kind="stable")
    he_a, he_b, he_g, k_a = he_a[o], he_b[o], he_g[o], k_a[o]
    if len(k_a) > 1 and np.any(k_a[1:] == k_a[:-1]):  # a vertex where a region touches itself
        return None
    nxt = np.searchsorted(k_a, he_g * nv + he_b)  # the half-edge that follows, in the same region
    if np.any(nxt >= len(k_a)) or np.any(k_a[np.minimum(nxt, len(k_a) - 1)] != he_g * nv + he_b):
        return None
    # skip the removed vertices: from each half-edge to the next one that starts at a kept vertex
    ks = keep[he_a]
    step = nxt.copy()
    for _ in range(4096):
        bad = ~ks[step]
        if not bad.any():
            break
        step[bad] = nxt[step[bad]]
    else:
        return None
    import manifold3d as m

    sel = np.flatnonzero(ks)
    succ = dict(zip(sel.tolist(), step[sel].tolist()))
    gsel = he_g[sel]
    bounds_ = np.searchsorted(gsel, np.arange(ng + 1))
    # a basis of every region's plane (u, v, normal right-handed: outlines are counter-clockwise)
    gu = np.cross(gn, np.eye(3)[np.argmin(np.abs(gn), axis=1)])
    gu /= np.linalg.norm(gu, axis=1)[:, None]
    gv = np.cross(gn, gu)
    new_faces = []
    for g in range(ng):
        hs = sel[bounds_[g]:bounds_[g + 1]].tolist()
        if len(hs) < 3:
            return None
        u, v = gu[g], gv[g]
        loops = []
        seen = set()
        for h0 in hs:
            if h0 in seen:
                continue
            loop = []
            h = h0
            while h not in seen:
                seen.add(h)
                loop.append(int(he_a[h]))
                h = succ[h]
            if h != h0 or len(loop) < 3:
                return None
            loops.append(loop)
        polys = [np.stack([V[lp] @ u, V[lp] @ v], axis=1) for lp in loops]
        try:
            tri = np.asarray(m.triangulate(polys, eps), dtype=np.int64)
        except Exception:
            return None
        if len(tri) == 0:
            return None
        new_faces.append(np.concatenate([np.asarray(lp, np.int64) for lp in loops])[tri])
    Fn = np.concatenate(new_faces)
    used = np.flatnonzero(keep)
    remap = np.full(nv, -1, np.int64)
    remap[used] = np.arange(len(used))
    Fn = remap[Fn]
    if np.any(Fn < 0):
        return None
    return V[used], Fn


def _bodies(faces: np.ndarray, nv: int) -> int:
    from .labels import graph_components

    f = np.asarray(faces, dtype=np.int64)
    used = np.unique(f)
    n, _ = graph_components(nv, np.concatenate([f[:, 0], f[:, 1]]), np.concatenate([f[:, 1], f[:, 2]]))
    return int(n - (nv - len(used)))  # vertices of no face are components of their own


def merged_solid(m, solid, vertices, faces):
    """The solid of ``merge_coplanar(vertices, faces)`` (``m`` is ``manifold3d``) when the mesh has
    more than ``MERGE_MIN_FACES`` faces and the merged solid is the same as ``solid`` (volume equal
    to ``MERGE_VOLUME_RTOL`` relative, bounding box equal, body count equal); else None."""
    if len(faces) <= MERGE_MIN_FACES:
        return None
    r = merge_coplanar(vertices, faces)
    if r is None:
        return None
    v2, f2 = r
    vol = float(solid.volume())
    p0, p1, p2 = v2[f2[:, 0]], v2[f2[:, 1]], v2[f2[:, 2]]
    quick = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) / 6.0
    if not abs(quick - vol) <= 10 * MERGE_VOLUME_RTOL * abs(vol):  # before building the solid
        return None
    try:
        s2 = m.Manifold(m.Mesh64(vert_properties=np.ascontiguousarray(v2),
                                 tri_verts=np.ascontiguousarray(f2, dtype=np.uint32)))
    except Exception:
        return None
    if s2.status() != m.Error.NoError or s2.is_empty():
        return None
    if not abs(float(s2.volume()) - vol) <= MERGE_VOLUME_RTOL * abs(vol):
        return None
    if tuple(s2.bounding_box()) != tuple(solid.bounding_box()):
        return None
    if _bodies(f2, len(v2)) != _bodies(faces, len(vertices)):
        return None
    return s2
