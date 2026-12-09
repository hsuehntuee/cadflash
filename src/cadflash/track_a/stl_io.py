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
