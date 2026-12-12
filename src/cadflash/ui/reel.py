"""Reels: compact, derived files for the showcase player (decision 0047, plan-demo section 5).

``build_reel(run_dir)`` reads a run folder written by ``cadflash convert`` (or ``cadflash demo a``)
or by a Track B run and returns one JSON-ready dict:

- ``kind: "mesh"``: the loop's steps from the trace (scan regions, up to six scored candidates
  with the exact kernel's tool solid of each, the chosen action, loop IoU, the exact solid after
  the step and the residual heat on the target's surface), the clean-up and the written files,
  and up to two parameter sweeps rebuilt with the exact kernel;
- ``kind: "sketch"``: the Track B trace events with every path reduced to its file name.

Nothing in a reel is invented: every field is copied from the run folder or computed from it by
the rules of decision 0047. A reel carries no absolute path and no user name.

``validate_reel`` checks the structure and raises ``ValueError`` naming the field path;
``write_reel``/``read_reel`` store plain JSON; ``embedded_size`` is the size as gzip + base64,
the form a showcase page embeds.
"""
from __future__ import annotations

import base64
import datetime as _dt
import gzip
import json
import math
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

__all__ = ["REEL_VERSION", "MAX_EMBEDDED", "build_reel", "validate_reel", "write_reel", "read_reel",
           "embedded_size", "find_run_dir", "reel_text"]

REEL_VERSION = 1
MAX_EMBEDDED = 1_500_000  # bytes as gzip + base64; ``cadflash reel`` fails above unless --allow-large
HEAT_WINDOW = 7  # voxels per side of the neighbourhood (plan 5.2)
HEAT_FULL = 0.5  # error share that maps to 255
SWEEP_SHARE = 0.6  # default sweep: value0 .. value0 + 0.6 * (max - value0)
FLUSH_TOL_MM = 1e-3  # a replayed cut this close to the material's bounding box is moved onto it
SKIN_MAX_MM2 = 1.0  # inward-facing area on a bounding-box face that a state may have beyond the final mesh
GHOST_KINDS = ("extrude", "hole", "revolve")  # kinds whose tool solid the exact kernel builds
MAX_SWEEP_TRIES = 4  # parameters tried per kind when sweeps="auto"
_B64_KEYS = frozenset({"vertices", "faces", "data", "missing", "extra", "heat", "heat0"})
_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_SEP = re.compile(r"[\\/]")
_FILE_TAIL = re.compile(r"^[\w .()+-]+\.[A-Za-z0-9]{1,8}$")
_ABS_IN_TEXT = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:Users|home|tmp|mnt|var|private)/)[^\s\"'<>|*?]*")


# ---------------------------------------------------------------- small helpers

def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None


def _num(x, default=None):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        return default
    return float(x)


def _r(x, nd=4):
    v = _num(x)
    return None if v is None else round(v, nd)


def _basename(s: str) -> str:
    return _SEP.split(s.rstrip("\\/"))[-1]


def _is_path(s: str) -> bool:
    """A string that names a file through a path: a separator, a file-like last segment, and no
    character a base64 payload could not contain explains away (base64 has no '.', '_' or '\\')."""
    if "\n" in s or len(s) > 1024 or not _SEP.search(s):
        return False
    if re.fullmatch(r"[A-Za-z0-9+/=]+", s):  # base64
        return False
    tail = _basename(s)
    if not _FILE_TAIL.match(tail):
        return False
    return " " not in s or bool(re.match(r"^(?:[A-Za-z]:|[\\/]|\.{1,2}[\\/])", s))


def _scrub(obj, key: str | None = None):
    """Copy of ``obj`` with every path reduced to its file name (payload fields untouched)."""
    if isinstance(obj, dict):
        return {k: _scrub(v, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v, key) for v in obj]
    if isinstance(obj, str) and key not in _B64_KEYS:
        if _is_path(obj):
            return _basename(obj)
        if _ABS_IN_TEXT.search(obj):  # an absolute path inside a message
            return _ABS_IN_TEXT.sub(lambda m: _basename(m.group(0)) or "", obj)
    return obj


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _slug(s: str) -> str:
    out = re.sub(r"[^a-z0-9_]+", "_", s.lower()).strip("_")
    return out or "part"


def find_run_dir(path) -> Path:
    """The folder holding ``trace.jsonl``: ``path`` itself, the folder of a given trace file, or
    the only sub-folder with a trace (``cadflash demo --out DIR`` writes ``DIR/a-0``)."""
    p = Path(path)
    if p.is_file() and p.name.endswith(".jsonl"):
        return p.parent
    if (p / "trace.jsonl").is_file():
        return p
    if p.is_dir():
        subs = sorted(d for d in p.iterdir() if d.is_dir() and (d / "trace.jsonl").is_file())
        if len(subs) == 1:
            return subs[0]
        if len(subs) > 1:
            raise ValueError(f"{p.name}: {len(subs)} run folders inside; give one of them "
                             f"({', '.join(d.name for d in subs[:4])})")
    raise ValueError(f"no trace.jsonl in {p.name or p}: give a run folder written by cadflash convert/demo")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    h = out.stdout.strip()
    return h if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{4,40}", h) else None


def _run_date(run_id: str) -> str:
    m = re.search(r"(\d{4})(\d{2})(\d{2})-\d{6}", run_id or "")
    if m:
        try:
            return _dt.date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        except ValueError:
            pass
    return _dt.date.today().isoformat()


def _made(start_ev: dict, command: str) -> dict:
    from .. import __version__

    return {"cadflash": __version__, "commit": _git_commit(), "date": _run_date(start_ev.get("run_id", "")),
            "command": command, "policy": str(start_ev["data"].get("policy", "")),
            "cpu": platform.processor() or platform.machine() or "unknown",
            "os": f"{platform.system()} {platform.release()}".strip()}


# ---------------------------------------------------------------- meshes

def _payload(vertices, faces) -> dict:
    from .meshcodec import mesh_payload

    return mesh_payload(vertices, faces)


def _solid_payload(solid) -> dict:
    mesh = solid.to_mesh()
    vp = np.asarray(mesh.vert_properties, dtype=np.float32)
    v = vp[:, :3] if vp.size else np.zeros((0, 3), np.float32)
    f = np.asarray(mesh.tri_verts, dtype=np.uint32).reshape(-1, 3)
    return _payload(v, f)


def decode_mesh(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """(vertices float32 (n, 3), faces uint32 (m, 3)) of a mesh payload."""
    v = np.frombuffer(base64.b64decode(p["vertices"]), dtype="<f4").reshape(-1, 3)
    f = np.frombuffer(base64.b64decode(p["faces"]), dtype="<u4").reshape(-1, 3)
    return v, f


def _merge(v: np.ndarray, f: np.ndarray, decimals: int = 6) -> tuple[np.ndarray, np.ndarray]:
    _, idx, inv = np.unique(np.round(v, decimals), axis=0, return_index=True, return_inverse=True)
    f2 = inv.reshape(-1)[f]
    keep = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    return v[idx], f2[keep]


def _cluster(v: np.ndarray, f: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering on a grid of ``cell``: the decimation for inputs already over the limit."""
    key = np.floor((v - v.min(axis=0)) / cell).astype(np.int64)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    nv = np.zeros((len(counts), 3))
    np.add.at(nv, inv, v)
    nv /= counts[:, None]
    f2 = inv[f]
    f2 = f2[(f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])]
    first = np.unique(np.sort(f2, axis=1), axis=0, return_index=True)[1]
    return nv, f2[np.sort(first)]


def _in_triangles(pts: np.ndarray, tri: np.ndarray, eps: float) -> np.ndarray:
    """Which 2D points lie in (or within ``eps`` of) any of the 2D triangles ``tri`` (t, 3, 2)."""
    inside = np.zeros(len(pts), dtype=bool)
    for start in range(0, len(tri), 256):
        t = tri[start:start + 256]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(d) > 1e-18
        if not ok.any():
            continue
        a, b, c, d = a[ok], b[ok], c[ok], d[ok]
        px, py = pts[:, None, 0] - c[None, :, 0], pts[:, None, 1] - c[None, :, 1]
        l1 = ((b[:, 1] - c[:, 1]) * px + (c[:, 0] - b[:, 0]) * py) / d
        l2 = ((c[:, 1] - a[:, 1]) * px + (a[:, 0] - c[:, 0]) * py) / d
        l3 = 1.0 - l1 - l2
        inside |= ((l1 >= -eps) & (l2 >= -eps) & (l3 >= -eps)).any(axis=1)
    return inside


def _seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of each 2D point to the nearest of the segments a[i]-b[i]."""
    out = np.full(len(pts), np.inf)
    ab = b - a
    ll = np.maximum((ab ** 2).sum(axis=1), 1e-30)
    for start in range(0, len(a), 512):
        sa, sab, sll = a[start:start + 512], ab[start:start + 512], ll[start:start + 512]
        ap = pts[:, None, :] - sa[None, :, :]
        t = np.clip((ap * sab[None]).sum(axis=2) / sll[None], 0.0, 1.0)
        d = np.linalg.norm(ap - t[..., None] * sab[None], axis=2)
        out = np.minimum(out, d.min(axis=1))
    return out


def remesh_planar(v: np.ndarray, f: np.ndarray, edge: float, max_region_faces: int = 4000):
    """Display remesh with edges of about ``edge``: each planar region (coplanar adjacent faces)
    gets its boundary resampled at <= ``edge`` (points shared with the neighbouring region) and a
    triangular lattice of interior points, and is re-triangulated by 2D Delaunay. A region whose
    Delaunay result does not reproduce its boundary and area keeps its own triangles, split only
    where its boundary got new points, so the mesh stays free of cracks. Orientation is kept."""
    import trimesh
    from scipy.spatial import Delaunay

    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    m = len(f)
    region = np.arange(m)
    for k, fs in enumerate(mesh.facets):
        region[fs] = m + k
    _, region = np.unique(region, return_inverse=True)
    n_reg = int(region.max()) + 1 if m else 0
    normals = mesh.face_normals
    areas = mesh.area_faces

    # unique edges; boundary edges between regions are resampled once, shared by both sides
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    uniq, inv = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True)
    inv = inv.reshape(3, m).T
    owner = np.full((len(uniq), 2), -1, dtype=np.int64)
    for k in range(3):
        for fi in range(m):  # small loop on purpose: at most two faces per edge
            ue = inv[fi, k]
            owner[ue, 0 if owner[ue, 0] < 0 else 1] = fi
    reg_a = region[owner[:, 0]]
    reg_b = np.where(owner[:, 1] >= 0, region[np.maximum(owner[:, 1], 0)], -1)
    boundary = reg_a != reg_b
    verts = [np.asarray(v, dtype=np.float64)]
    nv = len(v)
    chain: dict[int, np.ndarray] = {}
    lengths = np.linalg.norm(v[uniq[:, 0]] - v[uniq[:, 1]], axis=1)
    for ue in np.nonzero(boundary)[0]:
        n = int(math.ceil(lengths[ue] / edge - 1e-9))
        a, b = uniq[ue]
        if n <= 1:
            chain[ue] = np.array([a, b])
            continue
        t = np.arange(1, n)[:, None] / n
        verts.append(v[a] * (1 - t) + v[b] * t)
        chain[ue] = np.concatenate([[a], nv + np.arange(n - 1), [b]])
        nv += n - 1

    order = np.argsort(region, kind="stable")
    bounds = np.searchsorted(region[order], np.arange(n_reg + 1))
    faces_out = []
    for r in range(n_reg):
        fids = order[bounds[r]:bounds[r + 1]]
        rf = f[fids]
        split = [chain[ue] for k in range(3) for ue in inv[fids, k] if ue in chain and len(chain[ue]) > 2]
        area = float(areas[fids].sum())
        if not split and area <= edge * edge:
            faces_out.append(rf)
            continue
        nrm = normals[fids[np.argmax(areas[fids])]]
        ax = np.eye(3)[np.argmin(np.abs(nrm))]
        u = np.cross(nrm, ax)
        u /= np.linalg.norm(u)
        w = np.cross(nrm, u)
        allv = np.concatenate(verts) if len(verts) > 1 else verts[0]
        verts = [allv]
        bsegs = []
        for fi in fids:
            for k in range(3):
                ue = inv[fi, k]
                if ue in chain:
                    c = chain[ue]
                    bsegs += list(zip(c[:-1], c[1:]))
        bids = np.unique(np.array(bsegs, dtype=np.int64).ravel()) if bsegs else np.unique(rf)
        o = allv[rf[0, 0]]
        to2 = lambda X: np.stack([(X - o) @ u, (X - o) @ w], axis=1)  # noqa: E731
        tri2 = to2(allv[rf.reshape(-1)]).reshape(-1, 3, 2)
        res = None
        if len(fids) <= max_region_faces and bsegs:
            bp = to2(allv[bids])
            lo, hi = bp.min(axis=0), bp.max(axis=0)
            dy = edge * math.sqrt(3) / 2
            ys = np.arange(lo[1] + dy / 2, hi[1], dy)
            grid = [np.stack([np.arange(lo[0] + (edge / 2 if i % 2 else 0) + edge / 4, hi[0], edge),
                              np.full(1, y).repeat(len(np.arange(lo[0] + (edge / 2 if i % 2 else 0) + edge / 4,
                                                                 hi[0], edge)))], 1)
                    for i, y in enumerate(ys)]
            gp = np.concatenate(grid) if grid else np.zeros((0, 2))
            if len(gp):
                gp = gp[_in_triangles(gp, tri2, 1e-9)]
            if len(gp):
                sa = np.array([to2(allv[[x for x, _ in bsegs]]), to2(allv[[y for _, y in bsegs]])])
                gp = gp[_seg_dist(gp, sa[0], sa[1]) >= 0.5 * edge]
            pts = np.concatenate([bp, gp])
            try:
                dt = Delaunay(pts)
                simp = dt.simplices
                cen = pts[simp].mean(axis=1)
                p0, p1, p2 = pts[simp[:, 0]], pts[simp[:, 1]], pts[simp[:, 2]]
                ar = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
                keep = (np.abs(ar) > 1e-9 * edge * edge) & _in_triangles(cen, tri2, 1e-9)
                simp, ar = simp[keep], ar[keep]
                flip = ar < 0
                simp[flip] = simp[flip][:, [0, 2, 1]]
                ids = np.concatenate([bids, nv + np.arange(len(gp))])
                cand = ids[simp]
                have = {tuple(sorted(x)) for t in cand for x in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
                if (abs(float(np.abs(ar).sum()) - area) <= 1e-6 * max(area, 1e-12)
                        and all(tuple(sorted((int(a), int(b)))) in have for a, b in bsegs)):
                    # 2D orientation (u, w, n) is right-handed: counter-clockwise faces point along n
                    res = cand
                    if len(gp):
                        verts.append(np.outer(gp[:, 0], u) + np.outer(gp[:, 1], w) + o
                                     + np.outer(((allv[bids] - o) @ nrm).mean() * np.ones(len(gp)), nrm))
                        nv += len(gp)
            except Exception:
                res = None
        if res is None:  # keep the region's triangles, fanned around a centroid where edges got points
            res = []
            for fi in fids:
                tri = f[fi]
                ring = []
                for k in range(3):
                    a, b = tri[k], tri[(k + 1) % 3]
                    c = chain.get(inv[fi, k])
                    seg = [a] if c is None or len(c) <= 2 else (list(c[:-1]) if c[0] == a else list(c[::-1][:-1]))
                    ring += seg
                if len(ring) == 3:
                    res.append(tri)
                    continue
                allv = np.concatenate(verts) if len(verts) > 1 else verts[0]
                verts = [allv]
                cid = nv
                verts.append(allv[tri].mean(axis=0, keepdims=True))
                nv += 1
                res += [[ring[i], ring[(i + 1) % len(ring)], cid] for i in range(len(ring))]
            res = np.asarray(res, dtype=np.int64)
        faces_out.append(np.asarray(res, dtype=np.int64).reshape(-1, 3))
    allv = np.concatenate(verts) if len(verts) > 1 else verts[0]
    fo = np.concatenate(faces_out) if faces_out else np.zeros((0, 3), np.int64)
    used = np.unique(fo)
    remap = np.full(len(allv), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return allv[used], remap[fo]


def display_mesh(v, f, max_vertices: int, min_edge: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The target's display mesh: remeshed (:func:`remesh_planar`) so that no edge of a planar
    region is longer than ``max(diagonal / 100, min_edge)``, the edge limit coarsened (x1.25)
    until at most ``max_vertices`` vertices remain (plan 5.2). A mesh already over the limit is
    decimated by vertex clustering instead.

    The reel passes ``min_edge`` = half the heat window (3.5 voxel pitches): the heat is a 7-voxel
    box average, so vertices closer than that sample the same value and only add bytes."""
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    v, f = _merge(v, f)
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0))) or 1.0
    if len(v) > max_vertices:
        cell = diag / 200.0
        while True:
            cv, cf = _cluster(v, f, cell)
            if len(cv) <= max_vertices:
                return cv, cf
            cell *= 1.25
    edge = max(diag / 100.0, float(min_edge))
    for _ in range(40):
        sv, sf = remesh_planar(v, f, edge)
        if len(sv) <= max_vertices:
            return sv, sf
        edge *= 1.25
    return v, f


# ---------------------------------------------------------------- heat

class _Heat:
    """Residual heat at the target's vertices: share of error voxels in the 7x7x7 neighbourhood,
    box-filtered with an integral volume and sampled trilinearly at the vertices."""

    def __init__(self, vertices: np.ndarray):
        self.v = np.asarray(vertices, dtype=np.float64)

    def __call__(self, error_payload: dict) -> np.ndarray:
        from ..core.events import decode_voxels

        if not isinstance(error_payload, dict) or error_payload.get("kind") not in ("voxels_pair", "voxels"):
            raise ValueError("verify.metrics has no voxel error grids")
        g = decode_voxels(error_payload)
        err = (g[0] | g[1]) if error_payload["kind"] == "voxels_pair" else g
        nx, ny, nz = err.shape
        integ = np.zeros((nx + 1, ny + 1, nz + 1), dtype=np.int32)
        integ[1:, 1:, 1:] = err.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32).cumsum(2, dtype=np.int32)
        origin = np.asarray(error_payload["origin"], dtype=np.float64)
        pitch = float(error_payload["pitch"])
        u = (self.v - origin) / pitch - 0.5
        i0 = np.floor(u).astype(np.int64)
        w = u - i0
        h = HEAT_WINDOW // 2
        shape = np.array([nx, ny, nz])
        f = np.zeros(len(self.v))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    c = i0 + np.array([dx, dy, dz])
                    lo = np.clip(c - h, 0, shape)
                    hi = np.clip(c + h + 1, 0, shape)
                    s = (integ[hi[:, 0], hi[:, 1], hi[:, 2]] - integ[lo[:, 0], hi[:, 1], hi[:, 2]]
                         - integ[hi[:, 0], lo[:, 1], hi[:, 2]] - integ[hi[:, 0], hi[:, 1], lo[:, 2]]
                         + integ[lo[:, 0], lo[:, 1], hi[:, 2]] + integ[lo[:, 0], hi[:, 1], lo[:, 2]]
                         + integ[hi[:, 0], lo[:, 1], lo[:, 2]] - integ[lo[:, 0], lo[:, 1], lo[:, 2]])
                    wt = ((w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1])
                          * (w[:, 2] if dz else 1 - w[:, 2]))
                    f += wt * s
        f /= HEAT_WINDOW ** 3
        return np.minimum(255, np.round(255.0 * f / HEAT_FULL)).astype(np.uint8)


# ---------------------------------------------------------------- actions

def _mode(a: dict) -> str:
    op = a.get("op")
    if op in ("extrude", "revolve"):
        return "add" if (a.get("params") or {}).get("mode") == "add" else "cut"
    if op == "hole":
        return "cut"
    return "other"


def _label(a: dict) -> str:
    from ..core.dsl import Action
    from ..track_a.ops import action_label

    try:
        return action_label(Action.from_dict(a))
    except Exception:
        return str(a.get("op", "?"))


def _akey(a: dict) -> str:
    return json.dumps(a, sort_keys=True, separators=(",", ":"))


class _Ghosts:
    """Tool solid of one action (exact kernel), clipped to the target's bounds grown by 5%."""

    def __init__(self, bounds: np.ndarray):
        lo, hi = bounds
        g = 0.05 * (hi - lo) + 1e-6
        self.lo, self.hi = lo - g, hi + g
        self.cache: dict[str, dict | None] = {}

    def __call__(self, a: dict) -> dict | None:
        k = _akey(a)
        if k not in self.cache:
            self.cache[k] = self._build(a)
        return self.cache[k]

    def _build(self, a: dict) -> dict | None:
        # a kind the kernel does not know yet raises inside the try below: no ghost, no message
        if a.get("op") not in GHOST_KINDS:
            return None
        try:
            from ..core.dsl import Action
            from ..track_a import mesh_kernel as mk

            m = mk._require()
            solid = mk.action_to_manifold(Action.from_dict(a), extent=(self.lo, self.hi))
            if solid is None or solid.is_empty():
                return None
            box = m.Manifold.cube(tuple(float(x) for x in (self.hi - self.lo))).translate(
                tuple(float(x) for x in self.lo))
            solid = solid ^ box
            if solid.is_empty():
                return None
            return _solid_payload(solid)
        except Exception:
            return None


class _States:
    """Exact solid after each applied action, incrementally: one boolean per action; a fillet
    rewrites an earlier extrude's corner radius, so the states from that extrude on are rebuilt."""

    def __init__(self):
        from ..track_a import mesh_kernel as mk

        self.mk = mk
        self.m = mk._require()
        self.eff: list = []  # effective actions (None for fillets and reverted ones)
        self.states: list = []  # state after eff[i]
        self.skipped: dict[str, str] = {}  # kind -> why the kernel could not apply it (state kept)

    def _base(self, i: int):
        return self.states[i - 1] if i > 0 else (self.m.Manifold(), None)

    def _step(self, state, a):
        if a is None:
            return state
        try:
            return self.mk._apply_action(state, self._flush(a, state[1]), self.mk.DEFAULT_SEGMENTS)
        except Exception as e:
            if a.op in ("extrude", "hole"):
                raise
            # a kind this kernel cannot build (a revolve before package V's kernel): the state
            # before it is shown, and the reel says so under warnings
            self.skipped.setdefault(a.op, f"{type(e).__name__}: {e}")
            return state

    @staticmethod
    def _flush(a, extent, tol: float = FLUSH_TOL_MM):
        """A cut whose polygon corners or extrusion limits lie within ``tol`` of the material's
        bounding box gets them moved onto the box. The trace stores coordinates with four
        decimals, so a cut that ended on the outer face in the run can end 0.00005 mm short of
        it in the replay and leave a skin thinner than a micrometre over the opening. The kernel
        then treats the cut as flush and opens the face. Display only: nothing is written back."""
        import copy as _copy

        from ..core.dsl import Action
        from ..track_a.ops import PLANE_AXES

        if extent is None or a.op != "extrude" or a.params.get("mode") != "cut":
            return a
        p = a.params
        if p.get("plane") not in PLANE_AXES:
            return a
        ua, va, na = PLANE_AXES[p["plane"]]
        lo, hi = extent

        def snap(x, ax):
            x = float(x)
            for b in (float(lo[ax]), float(hi[ax])):
                if math.isfinite(b) and x != b and abs(x - b) <= tol:
                    return b, True
            return x, False

        q = _copy.deepcopy(p)
        changed = False
        for key in ("z0", "z1"):
            if q.get(key) is not None:
                q[key], c = snap(q[key], na)
                changed |= c
        prof = q.get("profile") or {}
        if prof.get("type") == "polygon":
            pts = []
            for pt in prof.get("points") or []:
                u, cu = snap(pt[0], ua)
                v, cv = snap(pt[1], va)
                changed |= cu or cv
                pts.append([u, v])
            prof["points"] = pts
        return Action("extrude", q) if changed else a

    def push(self, action: dict | None):
        """Apply one action (None: a reverted step, nothing changes); return the solid."""
        import copy as _copy

        from ..core.dsl import Action

        if action is not None and action.get("op") == "fillet":
            s = int(action["params"]["step"])
            tgt = self.eff[s] if 0 <= s < len(self.eff) else None
            if tgt is None or tgt.op != "extrude" or tgt.params["profile"]["type"] not in ("rect", "polygon"):
                raise ValueError(f"fillet refers to step {s}, which is not an earlier rect/polygon extrude")
            params = _copy.deepcopy(tgt.params)
            params["profile"]["corner_r"] = float(action["params"]["r"])
            self.eff[s] = Action("extrude", params)
            st = self._base(s)
            for j in range(s, len(self.eff)):
                st = self._step(st, self.eff[j])
                self.states[j] = st
            self.eff.append(None)
            self.states.append(st)
        else:
            a = Action.from_dict(action) if action is not None else None
            st = self._step(self._base(len(self.eff)), a)
            self.eff.append(a)
            self.states.append(st)
        return self.states[-1][0]


def _numbers(x) -> list | None:
    """Flat numeric leaves of an action's params, or None when structure differs."""
    out = []

    def walk(v):
        if isinstance(v, bool):
            out.append(float(v))
        elif isinstance(v, (int, float)):
            out.append(float(v))
        elif isinstance(v, dict):
            for k in sorted(v):
                walk(v[k])
        elif isinstance(v, list):
            for e in v:
                walk(e)
    walk(x)
    return out


def _signature(a: dict) -> tuple:
    p = a.get("params") or {}
    prof = p.get("profile") or {}
    if not isinstance(prof, dict):  # a revolve's profile is a list of (r, h) points
        prof = {"type": "points", "points": prof}
    keys = tuple(sorted(p)) + tuple(sorted(prof))
    return (a.get("op"), p.get("plane"), p.get("mode"), prof.get("type"), len(prof.get("points") or []),
            p.get("z0") is None, keys if a.get("op") != "fillet" else ())


def match_removed(step_actions: list, program: list, scale: float) -> list[int]:
    """Indices of ``step_actions`` with no counterpart in ``program`` (best effort): an action
    matches the closest unused program action of the same kind and shape whose numbers differ by at
    most 5% of ``scale`` (the part's diagonal); fillets match by radius."""
    cands = []
    for i, a in enumerate(step_actions):
        if a is None:
            continue
        sa, na = _signature(a), _numbers(a.get("params") if a.get("op") != "fillet" else
                                        {"r": (a.get("params") or {}).get("r")})
        for j, b in enumerate(program):
            if _signature(b) != sa:
                continue
            nb = _numbers(b.get("params") if b.get("op") != "fillet" else {"r": (b.get("params") or {}).get("r")})
            if len(nb) != len(na):
                continue
            d = max((abs(x - y) for x, y in zip(na, nb)), default=0.0) / max(scale, 1e-9)
            if d <= 0.05:
                cands.append((d, i, j))
    cands.sort()
    used_i, used_j = set(), set()
    for _, i, j in cands:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
    return [i for i, a in enumerate(step_actions) if a is not None and i not in used_i]


# ---------------------------------------------------------------- sweeps

def _sweep(program: list, table: dict, name: str, lo: float | None, hi: float | None, stops: int,
           warnings: list) -> dict | None:
    from ..track_a import mesh_kernel as mk
    from ..track_a.params import apply_params

    params = {p["name"]: p for p in table.get("params") or []}
    p = params.get(name)
    if p is None:
        warnings.append(f"sweep {name}: no such parameter")
        return None
    v0, pmin, pmax = float(p["value"]), float(p["min"]), float(p["max"])
    if lo is None or hi is None:
        if pmax - v0 > 1e-9:
            lo, hi = v0, v0 + SWEEP_SHARE * (pmax - v0)
        else:  # the value sits at its upper limit: sweep downwards instead
            lo, hi = v0 - SWEEP_SHARE * (v0 - pmin), v0
    lo, hi = max(float(lo), pmin), min(float(hi), pmax)
    if not hi > lo:
        warnings.append(f"sweep {name}: empty range inside the limits {pmin:g}..{pmax:g}")
        return None
    values = [float(x) for x in np.linspace(lo, hi, stops)]
    meshes, times, vols = [], [], []
    m = mk._require()
    for v in values:
        t = time.perf_counter()
        try:
            prog = apply_params(program, table, {name: v})
            solid = mk.program_to_manifold(prog)
            payload = _solid_payload(solid)
            bodies = 0 if solid.is_empty() else len(solid.decompose())
        except Exception as e:
            warnings.append(f"sweep {name}: dropped, {v:g} fails ({type(e).__name__}: {e})")
            return None
        ms = (time.perf_counter() - t) * 1000.0
        if bodies != 1 or solid.status() != m.Error.NoError or not _watertight(payload):
            warnings.append(f"sweep {name}: dropped, {v:g} gives {bodies} bodies"
                            + ("" if bodies != 1 else " and a mesh that is not watertight"))
            return None
        meshes.append(payload)
        times.append(round(ms, 2))
        vols.append(round(float(solid.volume()), 3))
    return {"param": name, "label": str(p.get("label") or name), "unit": str(p.get("unit") or "mm"),
            "value0": v0, "min": pmin, "max": pmax, "values": values, "meshes": meshes, "ms": times,
            "volume_mm3": vols}


def _watertight(payload: dict) -> bool:
    """Every edge used by exactly two faces, once in each direction."""
    _, f = decode_mesh(payload)
    if not len(f):
        return False
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64)
    n = int(e.max()) + 1
    fwd = e[:, 0] * n + e[:, 1]
    rev = e[:, 1] * n + e[:, 0]
    if len(np.unique(fwd)) != len(fwd):
        return False
    return bool(np.all(np.isin(rev, fwd)))


def _parse_sweep(item: str) -> tuple[str, float | None, float | None]:
    name, _, rng = item.partition("=")
    name = name.strip()
    if not name:
        raise ValueError(f"bad sweep {item!r}: give NAME or NAME=LO:HI")
    if not rng:
        return name, None, None
    a, sep, b = rng.partition(":")
    try:
        lo, hi = float(a), float(b)
    except ValueError:
        raise ValueError(f"bad sweep {item!r}: give NAME=LO:HI with two numbers") from None
    if not sep or not (math.isfinite(lo) and math.isfinite(hi)) or not hi > lo:
        raise ValueError(f"bad sweep {item!r}: LO must be below HI")
    return name, lo, hi


def _sweeps(program, table, sweeps, stops, warnings) -> list[dict]:
    if not sweeps or table is None or not program:
        return []
    if sweeps == "auto":
        plist = table.get("params") or []
        holes = [p["name"] for p in plist if p.get("kind") == "diameter" and str(p["name"]).endswith("_d")]
        depths = [p["name"] for p in plist if p.get("kind") == "depth"]
        out = []
        for group in (holes, depths):
            for name in group[:MAX_SWEEP_TRIES]:
                s = _sweep(program, table, name, None, None, stops, warnings)
                if s is not None:
                    out.append(s)
                    break
        return out
    if isinstance(sweeps, str):
        sweeps = [sweeps]
    out = []
    for item in sweeps:
        name, lo, hi = _parse_sweep(item)
        s = _sweep(program, table, name, lo, hi, stops, warnings)
        if s is not None:
            out.append(s)
        if len(out) == 2:
            break
    return out


# ---------------------------------------------------------------- builders

def _group_steps(events: list[dict]) -> dict[int, dict]:
    by: dict[int, dict] = {}
    for ev in events:
        s = ev.get("step", -1)
        if s < 0:
            continue
        d = by.setdefault(s, {})
        d.setdefault(ev["type"], ev)
    return by


def _initial_verify(events):
    for ev in events:
        if ev["type"] == "verify.metrics" and ev.get("step", -1) < 0:
            return ev
    return None


def _timing(summary: dict | None, end: dict, start: dict) -> dict:
    t = dict((summary or {}).get("timings") or {})
    tin = (start.get("input") or {}).get("timings") or {}
    tend = end.get("timing") or {}

    def tsum(k):
        return _r((tend.get(k) or {}).get("sum"), 3)

    pre_keys = ("load_ms", "repair_ms", "align_ms", "voxelize_ms", "hints_ms")
    pre_vals = [_num(t.get(k, tin.get(k))) for k in pre_keys]
    pre = round(sum(x for x in pre_vals if x is not None), 3) if any(x is not None for x in pre_vals) else None
    loop = _r(t.get("loop_ms"), 3)
    if loop is None:
        loop = tsum("total_ms")
    return {"pre_ms": pre, "loop_ms": loop, "observe_ms": tsum("observe_ms"), "decide_ms": tsum("decide_ms"),
            "exec_ms": tsum("exec_ms"), "verify_ms": tsum("verify_ms"), "cleanup_ms": _r(t.get("cleanup_ms"), 3),
            "export_ms": _r(t.get("export_ms"), 3), "total_ms": _r(t.get("total_ms"), 3),
            "step_ms": _r(t.get("step_ms"), 3)}


def _target_mesh(start: dict) -> tuple[np.ndarray, np.ndarray]:
    from ..core.events import decode_voxels

    tm = start.get("target_mesh")
    if isinstance(tm, dict) and tm.get("kind") == "mesh":
        v, f = decode_mesh(tm)
        return v.astype(np.float64), f.astype(np.int64)
    tgt = start.get("target")
    if isinstance(tgt, dict) and tgt.get("kind") == "voxels":  # a generated target: its voxel surface
        from ..track_a.voxelize import grid_to_blocky_mesh

        mesh = grid_to_blocky_mesh(decode_voxels(tgt), tgt["origin"], tgt["pitch"])
        return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    raise ValueError("the trace has neither a target mesh nor a voxel target")


def _script_head(path: Path, n: int = 24) -> list[str]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(line.rstrip())
        if len(out) == n:
            break
    return out


def _outputs(run: Path, names) -> list[dict]:
    return [{"name": n, "bytes": (run / n).stat().st_size} for n in names if (run / n).is_file()]


def _source_common(start_ev: dict, credit, license, url, generated, split) -> tuple[dict, str, str]:
    inp = start_ev["data"].get("input") or {}
    kind = inp.get("kind")
    gen = bool(generated) if generated is not None else kind in ("generated", "synthetic")
    family, seed = inp.get("family"), inp.get("seed")
    if inp.get("path"):
        file = _basename(str(inp["path"]))
    elif family is not None:
        file = f"{family}-{seed}"
    else:
        file = "part"
    if credit is None:
        if gen and family is not None:
            credit = f"generated by cadflash ({family}, seed {seed})"
        elif gen:
            credit = "generated by cadflash"
        else:
            credit = file
    if license is None:
        license = "generated" if gen else "unknown"
    src = {"file": file, "credit": str(credit), "license": str(license), "url": url, "generated": gen,
           "split": split}
    return src, file, kind or ""


def _world_box(region: dict) -> list[float]:
    """A scan region's box in world (aligned-frame) coordinates. The search writes ``bbox`` in
    the frame of the region's sketch plane, ``[u0, v0, n0, u1, v1, n1]`` (``PLANE_AXES``:
    XY = (x, y, z), XZ = (x, z, y), YZ = (y, z, x)); a region without a known plane is taken
    as world already."""
    b = [float(x) for x in region["bbox"]]
    plane = region.get("plane")
    from ..track_a.ops import PLANE_AXES

    if plane not in PLANE_AXES:
        return [round(x, 4) for x in b]
    ua, va, na = PLANE_AXES[plane]
    lo, hi = [0.0] * 3, [0.0] * 3
    for k, ax in enumerate((ua, va, na)):
        lo[ax], hi[ax] = b[k], b[k + 3]
    return [round(x, 4) for x in lo + hi]


def _build_mesh(run: Path, events: list[dict], opts: dict) -> dict:
    from ..track_a import mesh_kernel as mk

    err = mk.kernel_error() if mk.HAVE_MANIFOLD else "manifold3d is not installed"
    if err:
        raise RuntimeError(f"building a mesh reel needs the exact kernel: {err} (pip install cadflash[mesh])")
    warnings: list[str] = []
    start_ev = events[0]
    start = start_ev["data"]
    end = next((e["data"] for e in reversed(events) if e["type"] == "run.end"), {})
    summary = _read_json(run / "summary.json")
    src, file, in_kind = _source_common(start_ev, opts["credit"], opts["license"], opts["url"], opts["generated"],
                                        opts["split"])
    inp = start.get("input") or {}

    # target and heat
    tv, tf = _target_mesh(start)
    src["triangles"] = int(inp.get("triangles") or len(tf))
    bounds = np.array([tv.min(axis=0), tv.max(axis=0)])
    if isinstance(inp.get("bounds"), list) and len(inp["bounds"]) == 2:
        bounds = np.asarray(inp["bounds"], dtype=np.float64)
    v0 = _initial_verify(events)
    pitch = _num((((v0 or {}).get("data") or {}).get("error") or {}).get("pitch"),
                 _num((start.get("target") or {}).get("pitch"), 0.0))
    dv, df = display_mesh(tv, tf, opts["max_target_vertices"], min_edge=0.5 * HEAT_WINDOW * pitch)
    heat = _Heat(dv)
    heat0 = heat(v0["data"]["error"]) if v0 else np.full(len(dv), 255, np.uint8)
    iou_prev = _num(((v0 or {}).get("data") or {}).get("metrics", {}).get("iou"), 0.0)

    # steps
    by = _group_steps(events)
    # The loop clock starts at run.start. Events are written when a step has decided, so the
    # time of a step's verify event is the loop time at which that step was done, and a step
    # starts where the one before it ended (step 0 at 0: its observation and decision are in it).
    t_first = float(_num(start_ev.get("t_ms"), 0.0) or 0.0)
    t_prev = 0.0
    loop_total = _num(_timing(summary, end, start).get("loop_ms"))
    ghosts = _Ghosts(bounds)
    states = _States()
    steps, step_actions = [], []
    stop = None
    last_heat = heat0
    for s in sorted(by):
        g = by[s]
        chosen_ev = g.get("decision.chosen")
        applied = g.get("exec.applied")
        if chosen_ev is not None and (chosen_ev["data"].get("action") or {}).get("op") == "stop":
            stop = {"ms": _r(chosen_ev["data"].get("ms"), 3), "confidence": _r(chosen_ev["data"].get("confidence"))}
            continue
        if applied is None or not applied["data"].get("ok"):
            continue
        action = applied["data"]["action"]
        reverted = "exec.reverted" in g
        scan, feat, cands_ev, verify = g.get("observe.scan"), g.get("feature.detected"), \
            g.get("decision.candidates"), g.get("verify.metrics")
        cd = chosen_ev["data"] if chosen_ev else {"action": action, "label": _label(action)}

        # candidates: score descending, at most N, the chosen one always present
        raw = list((cands_ev or {}).get("data", {}).get("candidates") or [])
        ckey = _akey(cd["action"])
        order = sorted(range(len(raw)), key=lambda i: -(_num(raw[i].get("score"), -math.inf)))
        chosen_i = next((i for i in order if _akey(raw[i].get("action") or {}) == ckey), None)
        if chosen_i is None:
            raw.append({"action": cd["action"], "score": cd.get("score"), "confidence": cd.get("confidence")})
            chosen_i = len(raw) - 1
            order = sorted(range(len(raw)), key=lambda i: -(_num(raw[i].get("score"), -math.inf)))
        top = order[:opts["max_candidates"]]
        if chosen_i not in top:
            top = top[:-1] + [chosen_i]
            top.sort(key=lambda i: -(_num(raw[i].get("score"), -math.inf)))
        cands = []
        for i in top:
            c = raw[i]
            a = c.get("action") or {}
            cands.append({"label": _label(a), "score": _r(c.get("score"), 6) or 0.0,
                          "confidence": _r(c.get("confidence"), 6) or 0.0, "mode": _mode(a),
                          "chosen": i == chosen_i, "ghost": ghosts(a)})
        cand_index = top.index(chosen_i)

        # chosen
        p = action.get("params") or {}
        plane = p.get("plane") if action.get("op") in ("extrude", "hole") else None
        axis = span = None
        if plane in ("XY", "XZ", "YZ"):
            from ..track_a.ops import PLANE_AXES

            axis = int(PLANE_AXES[plane][2])
            blo, bhi = float(bounds[0][axis]), float(bounds[1][axis])
            if p.get("z0") is not None and p.get("z1") is not None:
                a0, a1 = max(float(p["z0"]), blo), min(float(p["z1"]), bhi)
                span = [round(a0, 4), round(a1, 4)] if a1 > a0 else [round(float(p["z0"]), 4), round(float(p["z1"]), 4)]
            else:
                span = [round(blo, 4), round(bhi, 4)]
        chosen = {"label": str(cd.get("label") or _label(action)), "op": action.get("op"), "mode": _mode(action),
                  "plane": plane, "axis": axis, "span": span, "confidence": _r(cd.get("confidence"), 6) or 0.0,
                  "score": _r(cd.get("score"), 6) or 0.0, "candidate": cand_index}

        # exact state, heat, IoU
        solid = states.push(None if reverted else action)
        vd = (verify or {}).get("data") or {}
        if reverted:
            iou, d_iou, h = iou_prev, 0.0, last_heat
        else:
            iou = _num(vd.get("metrics", {}).get("iou"), iou_prev)
            d_iou = _num(vd.get("delta", {}).get("iou"), iou - iou_prev)
            try:
                h = heat(vd.get("error"))
            except (ValueError, KeyError, TypeError):
                h = last_heat
                warnings.append(f"step {len(steps)}: no residual grids, heat carried over")
        regions = list((scan or {}).get("data", {}).get("regions") or [])

        def rvol(r):
            b = r.get("bbox") or []
            if _num(r.get("volume")) is not None:
                return float(r["volume"])
            return float(np.prod(np.subtract(b[3:6], b[0:3]))) if len(b) == 6 else 0.0
        boxes = [_world_box(r) for r in sorted(regions, key=lambda r: -rvol(r))
                 if isinstance(r.get("bbox"), list) and len(r["bbox"]) == 6][:opts["max_regions"]]
        t1 = max((float(verify["t_ms"]) if verify else float(applied["t_ms"])) - t_first, t_prev)
        if loop_total is not None:
            t1 = max(min(t1, float(loop_total)), t_prev)
        t0, t_prev = t_prev, t1
        step = {"i": len(steps), "t0_ms": round(t0, 3), "t1_ms": round(t1, 3),
                "ms": {"observe": _r((scan or {}).get("data", {}).get("ms"), 3) or 0.0,
                       "decide": _r(cd.get("ms"), 3) or 0.0, "exec": _r(applied["data"].get("ms"), 3) or 0.0,
                       "verify": _r(vd.get("ms"), 3) or 0.0},
                "regions": boxes,
                "counts": {"regions": len(regions), "features": len((feat or {}).get("data", {}).get("features") or []),
                           "candidates": len((cands_ev or {}).get("data", {}).get("candidates") or [])},
                "candidates": cands, "chosen": chosen, "iou": round(iou, 6), "d_iou": round(d_iou, 6),
                "state": _solid_payload(solid), "heat": _b64(h)}
        if reverted:
            step["reverted"] = True
        steps.append(step)
        step_actions.append(None if reverted else action)
        iou_prev, last_heat = iou, h

    for kind, why in states.skipped.items():
        warnings.append(f"the exact kernel cannot build {kind!r} ({why}); those steps show the solid before them")

    # final
    program = _read_json(run / "program.json")
    if not isinstance(program, list):
        program = list(end.get("program") or [])
    raw_prog = _read_json(run / "program_raw.json")
    if not isinstance(raw_prog, list):
        raw_prog = [a for a in step_actions if a is not None]
    table = _read_json(run / "params.json")
    if not (isinstance(table, dict) and isinstance(table.get("params"), list)):
        table = None
    metrics = end.get("metrics") or {}
    status = (summary or {}).get("status") or end.get("status") or "unknown"
    exact = _num((summary or {}).get("exact_iou"), _num(metrics.get("exact_iou")))
    loop_iou = _num((summary or {}).get("voxel_iou"), _num(metrics.get("iou")))
    fm_path = run / "model.stl"
    if fm_path.is_file():
        import trimesh

        fm = trimesh.load(str(fm_path), force="mesh", process=True)
        final_mesh = _payload(fm.vertices, fm.faces)
    else:
        final_mesh = _solid_payload(mk.program_to_manifold(program))
        warnings.append("no model.stl: the final mesh is the exact kernel's solid of program.json")
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))
    final = {"status": str(status), "exact_iou": exact if exact is not None else loop_iou,
             "loop_iou": loop_iou if loop_iou is not None else 0.0,
             "ops_raw": len(raw_prog), "ops": len(program),
             "removed": match_removed(step_actions, program, diag),
             "lines": [{"text": _label(a), "mode": _mode(a)} for a in program],
             "program": program, "params": table, "mesh": final_mesh,
             "script_head": _script_head(run / "model.py"),
             "outputs": _outputs(run, ("model.step", "model.stl", "model.scad", "model.py", "program.json",
                                       "params.json")),
             "counts": {"params": len(table["params"]) if table else 0,
                        "shared": sum(1 for p in (table or {}).get("params", []) if p.get("shared"))}}
    if exact is None:
        warnings.append("no exact IoU in summary.json: final.exact_iou is the loop's IoU")

    sweeps = _sweeps(program, table, opts["sweeps"], opts["sweep_stops"], warnings) if opts["sweeps"] else []

    if in_kind == "generated":
        command = f"cadflash demo a --seed {inp.get('seed', 0)}"
    else:
        command = f"cadflash convert {file} -o {run.name}" + ("" if (run / "model.step").is_file() else " --no-step")
    title = opts["title"] or (Path(file).stem.replace("_", " ") if file else "part")
    reel = {"reel": REEL_VERSION, "kind": "mesh", "name": opts["name"] or _slug(Path(file).stem), "title": title,
            "source": src, "made": _made(start_ev, command), "units": str(start.get("units") or "mm"),
            "bounds": [[round(float(x), 4) for x in bounds[0]], [round(float(x), 4) for x in bounds[1]]],
            "target": {"mesh": _payload(dv, df), "heat0": _b64(heat0)},
            "timing": _timing(summary, end, start), "steps": steps, "stop": stop, "final": final,
            "edit": {"sweeps": sweeps}}
    if warnings:
        reel["warnings"] = warnings
    return reel


def _build_sketch(run: Path, events: list[dict], opts: dict) -> dict:
    start_ev = events[0]
    inp = start_ev["data"].get("input") or {}
    src, file, in_kind = _source_common(start_ev, opts["credit"], opts["license"], opts["url"], opts["generated"],
                                        opts["split"])
    tgt = start_ev["data"].get("target") or {}
    src["width"] = int(inp.get("w") or tgt.get("w") or 0)
    src["height"] = int(inp.get("h") or tgt.get("h") or 0)
    if in_kind == "synthetic":
        command = f"cadflash demo b --seed {inp.get('seed', 0)}"
    else:
        command = f"cadflash sketch2dxf {file} -o {run.name}"
    name = opts["name"] or _slug(Path(file).stem if in_kind != "synthetic" else f"{inp.get('family', 'sketch')}_{inp.get('seed', 0)}")
    title = opts["title"] or (str(inp.get("family") or Path(file).stem).replace("_", " "))
    reel = {"reel": REEL_VERSION, "kind": "sketch", "name": name, "title": title, "source": src,
            "made": _made(start_ev, command), "units": str(start_ev["data"].get("units") or "mm"),
            "events": _scrub(events), "outputs": _outputs(run, ("part.dxf", "program.json", "overlay.png"))}
    return reel


def build_reel(run_dir, *, name=None, title=None, credit=None, license=None, url=None, generated=None, split=None,
               sweeps="auto", sweep_stops=16, max_candidates=6, max_regions=16, max_target_vertices=40000) -> dict:
    """The reel of one run folder (plan-demo section 5). Raises ``ValueError`` for a folder that
    is not a run, ``RuntimeError`` when a mesh reel cannot be built without manifold3d."""
    from ..core.events import read_trace

    run = find_run_dir(run_dir)
    events = read_trace(run / "trace.jsonl")
    if not events or events[0].get("type") != "run.start":
        raise ValueError(f"{run.name}/trace.jsonl does not start with run.start")
    if name is not None and not _NAME_RE.match(name):
        raise ValueError(f"name {name!r} must match [a-z0-9_]+")
    if not 2 <= int(sweep_stops) <= 256:
        raise ValueError("sweep_stops must be 2..256")
    opts = {"name": name, "title": title, "credit": credit, "license": license, "url": url, "generated": generated,
            "split": split, "sweeps": sweeps, "sweep_stops": int(sweep_stops), "max_candidates": max(1, int(max_candidates)),
            "max_regions": max(0, int(max_regions)), "max_target_vertices": max(100, int(max_target_vertices))}
    track = events[0].get("track")
    if track == "a":
        reel = _build_mesh(run, events, opts)
    elif track == "b":
        reel = _build_sketch(run, events, opts)
    else:
        raise ValueError(f"unknown track {track!r} in {run.name}/trace.jsonl")
    for w in reel.get("warnings", []):
        print(f"warning: {w}", file=sys.stderr)
    reel = _scrub(reel)
    validate_reel(reel)
    return reel


# ---------------------------------------------------------------- validation

def _is_num(x) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))


def _need(d, key, path):
    if not isinstance(d, dict):
        raise ValueError(f"reel.{path}: must be an object")
    if key not in d:
        raise ValueError(f"reel.{path}.{key}: missing" if path else f"reel.{key}: missing")
    return d[key]


def _check(cond: bool, path: str, msg: str):
    if not cond:
        raise ValueError(f"reel.{path}: {msg}")


def _num_at(d, key, path, *, null=False, lo=None, hi=None):
    v = _need(d, key, path)
    p = f"{path}.{key}" if path else key
    if v is None and null:
        return None
    _check(_is_num(v), p, "must be a finite number" + (" or null" if null else ""))
    if lo is not None:
        _check(v >= lo, p, f"must be >= {lo}")
    if hi is not None:
        _check(v <= hi, p, f"must be <= {hi}")
    return v


def _int_at(d, key, path, lo=None):
    v = _need(d, key, path)
    p = f"{path}.{key}" if path else key
    _check(isinstance(v, int) and not isinstance(v, bool), p, "must be an integer")
    if lo is not None:
        _check(v >= lo, p, f"must be >= {lo}")
    return v


def _str_at(d, key, path, *, null=False, choices=None):
    v = _need(d, key, path)
    p = f"{path}.{key}" if path else key
    if v is None and null:
        return None
    _check(isinstance(v, str), p, "must be a string" + (" or null" if null else ""))
    if choices is not None:
        _check(v in choices, p, f"must be one of {', '.join(map(str, choices))}")
    return v


def _list_at(d, key, path, *, null=False):
    v = _need(d, key, path)
    p = f"{path}.{key}" if path else key
    if v is None and null:
        return None
    _check(isinstance(v, list), p, "must be a list")
    return v


def _b64_len(s, path) -> int:
    _check(isinstance(s, str), path, "must be a base64 string")
    try:
        return len(base64.b64decode(s, validate=True))
    except (ValueError, TypeError):
        raise ValueError(f"reel.{path}: invalid base64") from None


def _check_mesh(m, path, *, null=False):
    if m is None and null:
        return 0
    _check(isinstance(m, dict), path, "must be a mesh object" + (" or null" if null else ""))
    _check(m.get("kind") == "mesh", f"{path}.kind", "must be 'mesh'")
    _check(m.get("encoding") == "f32-u32-b64", f"{path}.encoding", "must be 'f32-u32-b64'")
    nv = _int_at(m, "n_vertices", path, 0)
    nf = _int_at(m, "n_faces", path, 0)
    _check(_b64_len(m.get("vertices"), f"{path}.vertices") == nv * 12, f"{path}.vertices",
           f"must hold {nv} vertices")
    nb = _b64_len(m.get("faces"), f"{path}.faces")
    _check(nb == nf * 12, f"{path}.faces", f"must hold {nf} faces")
    if nf:
        f = np.frombuffer(base64.b64decode(m["faces"]), dtype="<u4")
        _check(int(f.max()) < nv, f"{path}.faces", "face index out of range")
        v = np.frombuffer(base64.b64decode(m["vertices"]), dtype="<f4")
        _check(bool(np.all(np.isfinite(v))), f"{path}.vertices", "must be finite")
    return nv


def _check_box6(b, path):
    _check(isinstance(b, list) and len(b) == 6 and all(_is_num(x) for x in b), path, "must be 6 finite numbers")


def _check_outputs(lst, path):
    for i, o in enumerate(lst):
        p = f"{path}[{i}]"
        n = _str_at(o, "name", p)
        _check(not _SEP.search(n), f"{p}.name", "must be a file name")
        _int_at(o, "bytes", p, 0)


def _check_finite(obj, path):
    if isinstance(obj, float):
        _check(math.isfinite(obj), path, "must be finite")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


def inward_box_area(v: np.ndarray, f: np.ndarray, axis: int, side: int, at: float,
                    tol: float = FLUSH_TOL_MM) -> float:
    """Area (mm2) of the triangles that lie in the plane ``x[axis] = at`` (all three corners within
    ``tol``) and face into the box: towards -axis on its upper face (``side`` 1), +axis on its lower
    face (``side`` 0). On a face of a closed solid's bounding box such triangles are one side of a
    sheet of no thickness: a skin over an opening (decision 0054 item 1)."""
    if not len(f):
        return 0.0
    t = v[f].astype(np.float64)
    on = np.all(np.abs(t[:, :, axis] - at) <= tol, axis=1)
    if not on.any():
        return 0.0
    t = t[on]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    inward = n[:, axis] < 0 if side == 1 else n[:, axis] > 0
    return float(0.5 * np.linalg.norm(n[inward], axis=1).sum())


def _check_skins(steps, final_mesh):
    """No state of a mesh reel may carry more than SKIN_MAX_MM2 of inward-facing triangles on a face
    of its own bounding box beyond what the final mesh has in that plane (decision 0054 item 10)."""
    fv, ff = decode_mesh(final_mesh)
    for i, s in enumerate(steps):
        v, f = decode_mesh(s["state"])
        if not len(f):
            continue
        lo, hi = v.min(axis=0).astype(np.float64), v.max(axis=0).astype(np.float64)
        for axis in range(3):
            for side, at in ((0, float(lo[axis])), (1, float(hi[axis]))):
                area = inward_box_area(v, f, axis, side, at)
                if area <= SKIN_MAX_MM2:
                    continue
                extra = area - inward_box_area(fv, ff, axis, side, at)
                _check(extra <= SKIN_MAX_MM2, f"steps[{i}].state",
                       f"{extra:.1f} mm2 of inward-facing triangles on the {'-+'[side]}{'xyz'[axis]} face of its "
                       f"bounding box ({at:g} mm) that the final mesh does not have: a skin over an opening")


def validate_reel(reel) -> None:
    """Check a reel against schema version 1 (plan-demo section 5). Raises ``ValueError`` whose
    message starts with the path of the offending field, e.g. ``reel.steps[3].heat: ...``."""
    if not isinstance(reel, dict):
        raise ValueError("reel: must be a JSON object")
    v = _need(reel, "reel", "")
    if v != REEL_VERSION:
        raise ValueError(f"reel.reel: version {v!r} is not supported (this cadflash reads version {REEL_VERSION}); "
                         "rebuild the reel with 'cadflash reel'")
    kind = _str_at(reel, "kind", "", choices=("mesh", "sketch"))
    name = _str_at(reel, "name", "")
    _check(bool(_NAME_RE.match(name)), "name", "must match [a-z0-9_]+")
    _str_at(reel, "title", "")
    src = _need(reel, "source", "")
    _check(isinstance(src, dict), "source", "must be an object")
    f = _str_at(src, "file", "source")
    _check(not _SEP.search(f), "source.file", "must be a file name, not a path")
    _str_at(src, "credit", "source")
    _str_at(src, "license", "source")
    _str_at(src, "url", "source", null=True)
    _check(isinstance(_need(src, "generated", "source"), bool), "source.generated", "must be true or false")
    _str_at(src, "split", "source", null=True, choices=("dev",))
    made = _need(reel, "made", "")
    _check(isinstance(made, dict), "made", "must be an object")
    for k in ("cadflash", "date", "command", "policy", "cpu", "os"):
        _str_at(made, k, "made")
    _str_at(made, "commit", "made", null=True)
    _check(bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", made["date"])), "made.date", "must be an ISO day")
    _str_at(reel, "units", "", choices=("mm",))
    _check_finite(reel, "")
    if kind == "sketch":
        _int_at(src, "width", "source", 0)
        _int_at(src, "height", "source", 0)
        evs = _list_at(reel, "events", "")
        _check(len(evs) > 0, "events", "must not be empty")
        for i, ev in enumerate(evs):
            _check(isinstance(ev, dict) and isinstance(ev.get("type"), str) and isinstance(ev.get("data"), dict),
                   f"events[{i}]", "must be a trace event with type and data")
        _check(evs[0]["type"] == "run.start", "events[0].type", "must be run.start")
        _check_outputs(_list_at(reel, "outputs", ""), "outputs")
        return
    _int_at(src, "triangles", "source", 0)
    b = _list_at(reel, "bounds", "")
    _check(len(b) == 2 and all(isinstance(x, list) and len(x) == 3 and all(_is_num(y) for y in x) for x in b),
           "bounds", "must be [[x0,y0,z0],[x1,y1,z1]]")
    tgt = _need(reel, "target", "")
    nv = _check_mesh(_need(tgt, "mesh", "target"), "target.mesh")
    _check(_b64_len(_need(tgt, "heat0", "target"), "target.heat0") == nv, "target.heat0",
           f"must hold one byte per target vertex ({nv})")
    tm = _need(reel, "timing", "")
    _check(isinstance(tm, dict), "timing", "must be an object")
    for k in ("pre_ms", "loop_ms", "observe_ms", "decide_ms", "exec_ms", "verify_ms", "cleanup_ms", "export_ms",
              "total_ms", "step_ms"):
        _num_at(tm, k, "timing", null=True, lo=0)
    steps = _list_at(reel, "steps", "")
    for i, s in enumerate(steps):
        p = f"steps[{i}]"
        _check(isinstance(s, dict), p, "must be an object")
        _check(_int_at(s, "i", p, 0) == i, f"{p}.i", f"must be {i}")
        t0 = _num_at(s, "t0_ms", p, lo=0)
        _check(_num_at(s, "t1_ms", p) >= t0, f"{p}.t1_ms", "must be >= t0_ms")
        ms = _need(s, "ms", p)
        for k in ("observe", "decide", "exec", "verify"):
            _num_at(ms, k, f"{p}.ms", lo=0)
        for j, r in enumerate(_list_at(s, "regions", p)):
            _check_box6(r, f"{p}.regions[{j}]")
        cnt = _need(s, "counts", p)
        for k in ("regions", "features", "candidates"):
            _int_at(cnt, k, f"{p}.counts", 0)
        cands = _list_at(s, "candidates", p)
        _check(1 <= len(cands) <= 6, f"{p}.candidates", "must hold 1 to 6 candidates")
        nchosen = 0
        prev = math.inf
        for j, c in enumerate(cands):
            q = f"{p}.candidates[{j}]"
            _str_at(c, "label", q)
            sc = _num_at(c, "score", q)
            _check(sc <= prev + 1e-12, f"{q}.score", "candidates must be in descending score order")
            prev = sc
            _num_at(c, "confidence", q)
            _str_at(c, "mode", q, choices=("add", "cut", "other"))
            ch = _need(c, "chosen", q)
            _check(isinstance(ch, bool), f"{q}.chosen", "must be true or false")
            nchosen += ch
            _check_mesh(_need(c, "ghost", q), f"{q}.ghost", null=True)
        _check(nchosen == 1, f"{p}.candidates", "exactly one candidate must be chosen")
        ch = _need(s, "chosen", p)
        q = f"{p}.chosen"
        _str_at(ch, "label", q)
        _str_at(ch, "op", q)
        _str_at(ch, "mode", q, choices=("add", "cut", "other"))
        _str_at(ch, "plane", q, null=True, choices=("XY", "XZ", "YZ"))
        ax = _need(ch, "axis", q)
        _check(ax is None or ax in (0, 1, 2), f"{q}.axis", "must be 0, 1, 2 or null")
        sp = _need(ch, "span", q)
        _check(sp is None or (isinstance(sp, list) and len(sp) == 2 and all(_is_num(x) for x in sp)), f"{q}.span",
               "must be [a, b] or null")
        _num_at(ch, "confidence", q)
        _num_at(ch, "score", q)
        ci = _int_at(ch, "candidate", q, 0)
        _check(ci < len(cands) and cands[ci]["chosen"], f"{q}.candidate", "must index the chosen candidate")
        _num_at(s, "iou", p)
        _num_at(s, "d_iou", p)
        _check_mesh(_need(s, "state", p), f"{p}.state")
        _check(_b64_len(_need(s, "heat", p), f"{p}.heat") == nv, f"{p}.heat",
               f"must hold one byte per target vertex ({nv})")
    stop = _need(reel, "stop", "")
    if stop is not None:
        _num_at(stop, "ms", "stop", null=True)
        _num_at(stop, "confidence", "stop", null=True)
    fin = _need(reel, "final", "")
    _check(isinstance(fin, dict), "final", "must be an object")
    _str_at(fin, "status", "final")
    _num_at(fin, "exact_iou", "final")
    _num_at(fin, "loop_iou", "final")
    _int_at(fin, "ops_raw", "final", 0)
    ops = _int_at(fin, "ops", "final", 0)
    for j, x in enumerate(_list_at(fin, "removed", "final")):
        _check(isinstance(x, int) and 0 <= x < len(steps), f"final.removed[{j}]", "must index steps")
    lines = _list_at(fin, "lines", "final")
    _check(len(lines) == ops, "final.lines", f"must hold one line per operation ({ops})")
    for j, ln in enumerate(lines):
        _str_at(ln, "text", f"final.lines[{j}]")
        _str_at(ln, "mode", f"final.lines[{j}]", choices=("add", "cut", "other"))
    prog = _list_at(fin, "program", "final")
    _check(len(prog) == ops, "final.program", f"must hold {ops} actions")
    par = _need(fin, "params", "final")
    _check(par is None or (isinstance(par, dict) and isinstance(par.get("params"), list)), "final.params",
           "must be a parameter table or null")
    _check_mesh(_need(fin, "mesh", "final"), "final.mesh")
    for j, ln in enumerate(_list_at(fin, "script_head", "final")):
        _check(isinstance(ln, str), f"final.script_head[{j}]", "must be a string")
    _check_outputs(_list_at(fin, "outputs", "final"), "final.outputs")
    cnt = _need(fin, "counts", "final")
    _int_at(cnt, "params", "final.counts", 0)
    _int_at(cnt, "shared", "final.counts", 0)
    _check_skins(steps, fin["mesh"])
    ed = _need(reel, "edit", "")
    sw = _list_at(ed, "sweeps", "edit")
    _check(len(sw) <= 2, "edit.sweeps", "must hold at most 2 sweeps")
    for j, s in enumerate(sw):
        p = f"edit.sweeps[{j}]"
        _str_at(s, "param", p)
        _str_at(s, "label", p)
        _str_at(s, "unit", p)
        _num_at(s, "value0", p)
        lo, hi = _num_at(s, "min", p), _num_at(s, "max", p)
        vals = _list_at(s, "values", p)
        _check(len(vals) >= 2 and all(_is_num(x) for x in vals), f"{p}.values", "must be at least 2 numbers")
        _check(all(b > a for a, b in zip(vals, vals[1:])), f"{p}.values", "must be ascending")
        _check(lo - 1e-9 <= vals[0] and vals[-1] <= hi + 1e-9, f"{p}.values", "must lie inside min..max")
        meshes = _list_at(s, "meshes", p)
        _check(len(meshes) == len(vals), f"{p}.meshes", "must hold one mesh per stop")
        for k, m in enumerate(meshes):
            _check_mesh(m, f"{p}.meshes[{k}]")
        for key in ("ms", "volume_mm3"):
            lst = _list_at(s, key, p)
            _check(len(lst) == len(vals) and all(_is_num(x) and x >= 0 for x in lst), f"{p}.{key}",
                   "must hold one non-negative number per stop")


# ---------------------------------------------------------------- files

def reel_text(reel: dict) -> str:
    return json.dumps(reel, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def write_reel(reel: dict, path) -> int:
    """Write the reel as plain JSON; returns the bytes written."""
    data = reel_text(reel).encode("utf-8")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return len(data)


def read_reel(path) -> dict:
    """Read a ``.reel.json`` file; raises ``ValueError`` for another reel version."""
    try:
        reel = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{Path(path).name}: not JSON ({e})") from None
    if not isinstance(reel, dict) or "reel" not in reel:
        raise ValueError(f"{Path(path).name}: not a reel (no 'reel' version field)")
    if reel["reel"] != REEL_VERSION:
        raise ValueError(f"{Path(path).name}: reel version {reel['reel']!r} is not supported "
                         f"(this cadflash reads version {REEL_VERSION}); rebuild it with 'cadflash reel'")
    return reel


def embedded_gzip_b64(reel: dict) -> str:
    return base64.b64encode(gzip.compress(reel_text(reel).encode("utf-8"), compresslevel=9, mtime=0)).decode("ascii")


def embedded_size(reel: dict) -> int:
    """Bytes of the reel as a showcase page embeds it (gzip level 9, then base64)."""
    return len(embedded_gzip_b64(reel))

