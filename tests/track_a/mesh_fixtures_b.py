"""Exact prismatic test meshes for the Track A front end (package B), built with manifold3d.

Every fixture is axis-aligned and lies in the positive octant with integer-mm dimensions, so the
"planar" faces (normal along a coordinate axis) are known exactly. Rotated copies are made about
the origin (no translation), matching the convention ``p_aligned = R @ p_input`` of
``cadflash.track_a.align``.

Import this module only after ``pytest.importorskip("manifold3d")``.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "FIXTURES", "make", "bracket", "l_bracket", "flange", "box",
    "rotate", "random_rotation", "fixed_rotation", "planar_mask", "axis_error_deg", "drop_faces",
    "FIXED_AXIS", "FIXED_ANGLE_DEG", "thin_box", "two_boxes", "hollow_block", "light",
    "three_boxes", "nine_cubes", "box_with_debris",
]

FIXED_AXIS = (0.3, 0.5, 0.8)
FIXED_ANGLE_DEG = 27.0


def _to_trimesh(part):
    import trimesh

    me = part.to_mesh()
    return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3].astype(np.float64),
                           np.asarray(me.tri_verts).astype(np.int64), process=True)


def bracket():
    """80x50x6 plate, four r=3 through holes, a 6x50x30 rib, an r=8 hole through the rib along X."""
    import manifold3d as m

    plate = m.Manifold.cube([80, 50, 6])
    for x, y in [(10, 10), (70, 10), (10, 40), (70, 40)]:
        plate -= m.Manifold.cylinder(10, 3, 3, 48).translate([x, y, -2])
    rib = m.Manifold.cube([6, 50, 30]).translate([37, 0, 6])
    part = plate + rib - m.Manifold.cylinder(20, 8, 8, 64).rotate([0, 90, 0]).translate([30, 25, 22])
    return _to_trimesh(part)


def l_bracket():
    """L-bracket: 60x40x8 foot and an 8x40x45 upright, two r=4 holes in the foot, one r=5 in the upright."""
    import manifold3d as m

    foot = m.Manifold.cube([60, 40, 8])
    up = m.Manifold.cube([8, 40, 45])
    part = foot + up
    for x, y in [(35, 12), (35, 28)]:
        part -= m.Manifold.cylinder(12, 4, 4, 48).translate([x, y, -2])
    part -= m.Manifold.cylinder(12, 5, 5, 48).rotate([0, 90, 0]).translate([-2, 20, 30])
    return _to_trimesh(part)


def flange():
    """Flange disc r=40, 10 thick, an r=12 bore, a hub r=20 up to 22, six r=3.5 bolts on a r=30 circle."""
    import manifold3d as m

    disc = m.Manifold.cylinder(10, 40, 40, 96) + m.Manifold.cylinder(22, 20, 20, 96)
    disc -= m.Manifold.cylinder(30, 12, 12, 64).translate([0, 0, -4])
    for k in range(6):
        a = 2 * np.pi * k / 6
        disc -= m.Manifold.cylinder(14, 3.5, 3.5, 32).translate([30 * np.cos(a), 30 * np.sin(a), -2])
    return _to_trimesh(disc.translate([40, 40, 0]))


def box():
    """Plain 40x25x12 box."""
    import manifold3d as m

    return _to_trimesh(m.Manifold.cube([40, 25, 12]))


def thin_box(wall: float = 1.6):
    """Open-top 100x80x50 box with ``wall`` mm walls and floor (a thin-walled enclosure)."""
    import manifold3d as m

    outer = m.Manifold.cube([100, 80, 50])
    inner = m.Manifold.cube([100 - 2 * wall, 80 - 2 * wall, 50]).translate([wall, wall, wall])
    return _to_trimesh(outer - inner)


def two_boxes():
    """Two separate bodies: a 40x30x10 box and a 10x10x10 cube 20 mm away (volumes 12000 and 1000)."""
    import manifold3d as m

    return _to_trimesh(m.Manifold.cube([40, 30, 10]) + m.Manifold.cube([10, 10, 10]).translate([60, 0, 0]))


def hollow_block():
    """A 40x40x40 block with a closed 20 mm cubic void inside: one body made of two shells."""
    import manifold3d as m

    return _to_trimesh(m.Manifold.cube([40, 40, 40]) - m.Manifold.cube([20, 20, 20]).translate([10, 10, 10]))


def three_boxes():
    """Three separate bodies in a row: 40x30x10, 20x20x10 and 10x10x10 (volumes 12000, 4000, 1000)."""
    import manifold3d as m

    return _to_trimesh(m.Manifold.cube([40, 30, 10]) + m.Manifold.cube([20, 20, 10]).translate([50, 0, 0])
                       + m.Manifold.cube([10, 10, 10]).translate([80, 0, 0]))


def nine_cubes():
    """Nine separate cubes on a line, sides 12, 11, ..., 4 mm, 6 mm gaps: more bodies than one
    target takes (decision 0038: at most 8)."""
    import manifold3d as m

    part, x = None, 0.0
    for side in range(12, 3, -1):
        c = m.Manifold.cube([side, side, side]).translate([x, 0, 0])
        part = c if part is None else part + c
        x += side + 6.0
    return _to_trimesh(part)


def box_with_debris():
    """A 40x30x10 box and a 0.1 mm speck 5 mm beside it (a body far below any feature size)."""
    import manifold3d as m

    return _to_trimesh(m.Manifold.cube([40, 30, 10]) + m.Manifold.cube([0.1, 0.1, 0.1]).translate([45, 15, 5]))


def light(mesh):
    """The same mesh as a ``cadflash.track_a.stl_io.Mesh``."""
    from cadflash.track_a.stl_io import Mesh

    return Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces))


FIXTURES = {"bracket": bracket, "l_bracket": l_bracket, "flange": flange, "box": box, "thin_box": thin_box,
            "two_boxes": two_boxes, "hollow_block": hollow_block, "three_boxes": three_boxes,
            "nine_cubes": nine_cubes, "box_with_debris": box_with_debris}
_CACHE: dict = {}


def make(name: str):
    """A fresh copy of fixture ``name`` (built once per process)."""
    if name not in _CACHE:
        _CACHE[name] = FIXTURES[name]()
    return _CACHE[name].copy()


def random_rotation(seed: int) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.random(random_state=seed).as_matrix()


def fixed_rotation() -> np.ndarray:
    from scipy.spatial.transform import Rotation

    ax = np.asarray(FIXED_AXIS, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    return Rotation.from_rotvec(np.radians(FIXED_ANGLE_DEG) * ax).as_matrix()


def rotate(mesh, Q):
    """Copy of ``mesh`` with vertices ``Q @ p`` (rotation about the origin)."""
    out = mesh.copy()
    out.vertices = np.asarray(mesh.vertices) @ np.asarray(Q).T
    return out


def planar_mask(aligned_mesh, tol: float = 1e-6) -> np.ndarray:
    """Faces of an aligned fixture whose normal lies on a coordinate axis."""
    n = np.asarray(aligned_mesh.face_normals)
    return np.abs(n).max(axis=1) >= 1.0 - tol


def axis_error_deg(normals) -> np.ndarray:
    """Angle in degrees between each unit normal and its nearest coordinate axis."""
    c = np.clip(np.abs(np.asarray(normals)).max(axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def drop_faces(mesh, frac: float, seed: int):
    """Copy of ``mesh`` with a seeded random ``frac`` of its faces deleted (not watertight)."""
    import trimesh

    rng = np.random.default_rng(seed)
    n = len(mesh.faces)
    keep = np.ones(n, bool)
    keep[rng.choice(n, size=max(1, int(round(frac * n))), replace=False)] = False
    return trimesh.Trimesh(np.asarray(mesh.vertices).copy(), np.asarray(mesh.faces)[keep].copy(), process=False)


# ---------------------------------------------------------------- measurements for docs/results/m1-B-frontend.md

def _subdivided(mesh, times: int):
    import trimesh

    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    for _ in range(times):
        v, f = trimesh.remesh.subdivide(v, f)
    return trimesh.Trimesh(v, f, process=False)


def _noisy(mesh, seed: int, sigma: float = 0.08):
    import trimesh

    m = _subdivided(mesh, 2)
    rng = np.random.default_rng(seed)
    return trimesh.Trimesh(np.asarray(m.vertices) + rng.normal(0.0, sigma, m.vertices.shape), m.faces, process=False)


def _m0_voxelize():
    """``voxelize_mesh`` of the M0 commit (``git show HEAD:...``), for an A/B timing in one process."""
    import importlib.util
    import subprocess
    import tempfile
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src = subprocess.run(["git", "show", "HEAD:src/cadflash/track_a/voxelize.py"], cwd=root, capture_output=True,
                         text=True, check=True).stdout
    d = Path(tempfile.mkdtemp())
    (d / "voxelize_m0.py").write_text(src.replace("from .executor import", "from cadflash.track_a.executor import"),
                                      encoding="utf-8")
    spec = importlib.util.spec_from_file_location("voxelize_m0", d / "voxelize_m0.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.voxelize_mesh


def report(seeds=range(8), out_root="cadflash_out/m1b/report", sections=("align", "voxel", "stages", "runs")):
    """Print the tables of docs/results/m1-B-frontend.md (report seeds 0..7, rotations 0..19)."""
    import statistics as st
    import time
    from pathlib import Path

    import trimesh

    from cadflash.track_a.align import align_mesh
    from cadflash.track_a.metrics import iou
    from cadflash.track_a.voxelize import voxelize_mesh

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if "align" in sections:
        print("\n### Alignment: 20 random rotations (seeds 0..19) + 27 deg about (0.3, 0.5, 0.8)\n")
        print("| fixture | triangles | max planar-face error (deg) | min area within 0.5 deg | identity when aligned "
              "| method | align ms (median) | noisy: max frame error (deg), seeds 0..7 | noisy method |")
        print("|---|---|---|---|---|---|---|---|---|")
        for name in FIXTURES:
            mesh = make(name)
            pm = planar_mask(mesh)
            area = mesh.area_faces[pm]
            worst, minfrac, ms, methods = 0.0, 1.0, [], set()
            for s in list(range(20)) + ["fixed"]:
                Q = fixed_rotation() if s == "fixed" else random_rotation(s)
                rot = rotate(mesh, Q)
                R, info = align_mesh(rot)
                err = axis_error_deg(np.asarray(rot.face_normals)[pm] @ R.T)
                worst = max(worst, float(err.max()))
                minfrac = min(minfrac, float(area[err <= 0.5].sum() / area.sum()))
                ms.append(info["ms"])
                methods.add(info["method"])
            ident = bool(np.array_equal(align_mesh(mesh)[0], np.eye(3)))
            nerr, nmeth = [], set()
            for s in seeds:
                Q = random_rotation(s)
                R, info = align_mesh(rotate(_noisy(mesh, s), Q))
                P = R @ Q
                if name == "flange":  # free rotation about the disc axis: only that axis counts
                    nerr.append(np.degrees(np.arccos(min(1.0, np.abs(P[:, 2]).max()))))
                else:
                    c = (np.trace(np.round(P).T @ P) - 1.0) / 2.0
                    nerr.append(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
                nmeth.add(info["method"])
            print(f"| {name} | {len(mesh.faces)} | {worst:.1e} | {minfrac:.4f} | {ident} | {'/'.join(sorted(methods))} "
                  f"| {st.median(ms):.1f} | {max(nerr):.3f} | {'/'.join(sorted(nmeth))} |")

    if "voxel" in sections:
        print("\n### Voxelisation\n")
        m0 = _m0_voxelize()
        ico = trimesh.creation.icosphere(subdivisions=6, radius=20.0)
        for _ in range(3):
            m0(ico, res=64), voxelize_mesh(ico, res=64)
        tm0, tm1 = [], []
        for _ in range(31):  # interleaved A/B
            t = time.perf_counter()
            m0(ico, res=64)
            tm0.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            voxelize_mesh(ico, res=64)
            tm1.append((time.perf_counter() - t) * 1000)
        print(f"icosphere {len(ico.faces)} triangles, res 64, 31 interleaved runs: M0 median {st.median(tm0):.1f} ms, "
              f"M1 fast path median {st.median(tm1):.1f} ms (ratio {st.median(tm1) / st.median(tm0):.2f})\n")
        print("| fixture | faces deleted | pose | IoU vs intact: min / mean (seeds 0..7) | M0 voxeliser min / mean "
              "| robust ms (median) |")
        print("|---|---|---|---|---|---|")
        for name in FIXTURES:
            mesh = make(name)
            for frac in (0.02, 0.05):
                for pose in ("aligned", "rotated"):
                    vals, vals0, ms = [], [], []
                    for s in seeds:
                        base = rotate(mesh, random_rotation(s)) if pose == "rotated" else mesh
                        ref = voxelize_mesh(base, res=64)[0]
                        broken = drop_faces(base, frac, s)
                        t = time.perf_counter()
                        g = voxelize_mesh(broken, res=64)[0]
                        ms.append((time.perf_counter() - t) * 1000)
                        vals.append(iou(g, ref))
                        vals0.append(iou(m0(broken, res=64)[0], ref))
                    print(f"| {name} | {frac:.0%} | {pose} | {min(vals):.4f} / {np.mean(vals):.4f} "
                          f"| {min(vals0):.4f} / {np.mean(vals0):.4f} | {st.median(ms):.0f} |")

    if "stages" in sections:
        from cadflash.track_a.env import MeshToCadEnv

        print("\n### Front-end stage timings (bracket, STL on disk, res 64, median of 5 runs, ms)\n")
        print("| triangles | pose | load | repair | align | voxelise | hints | sum |")
        print("|---|---|---|---|---|---|---|---|")
        for k in (0, 2, 3):
            mesh = _subdivided(make("bracket"), k)
            for pose, Q in (("aligned", np.eye(3)), ("rotated 27", fixed_rotation())):
                p = out_root / f"bracket_s{k}_{pose[:3]}.stl"
                rotate(mesh, Q).export(str(p))
                MeshToCadEnv.from_mesh(p)  # warm-up
                rows = [MeshToCadEnv.from_mesh(p).input_info["timings"] for _ in range(5)]
                med = {key: st.median(r[key] for r in rows) for key in rows[0]}
                print(f"| {len(mesh.faces)} | {pose} | {med['load_ms']:.1f} | {med['repair_ms']:.1f} "
                      f"| {med['align_ms']:.1f} | {med['voxelize_ms']:.1f} | {med['hints_ms']:.1f} "
                      f"| {sum(med.values()):.1f} |")

    if "runs" in sections:
        from cadflash.track_a.cli import run_mesh2cad

        print("\n### run_mesh2cad: aligned versus rotated input (res 64, max 32 steps, search policy in the tree)\n")
        print("| fixture | input | status | steps | voxel IoU | load | align | voxelise | hints | loop | export "
              "| total ms |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name in FIXTURES:
            mesh = make(name)
            cases = [("aligned", np.eye(3)), ("rotated 27", fixed_rotation())]
            if name == "bracket":
                cases += [(f"random seed {s}", random_rotation(s)) for s in seeds]
            for label, Q in cases:
                p = out_root / f"{name}_{label.replace(' ', '_')}.stl"
                rotate(mesh, Q).export(str(p))
                r = run_mesh2cad(p, out_root / f"run_{name}_{label.replace(' ', '_')}")
                iou_v = r["metrics"].get("iou", float("nan"))
                print(f"| {name} | {label} | {r['status']} | {r['steps']} | {iou_v:.4f} "
                      f"| {r['load_ms']:.1f} | {r['align_ms']:.1f} | {r['voxelize_ms']:.1f} | {r['hints_ms']:.1f} "
                      f"| {r['loop_ms']:.0f} | {r['export_ms']:.0f} | {r['total_ms']:.0f} |")


if __name__ == "__main__":  # python tests/track_a/mesh_fixtures_b.py [align voxel stages runs]
    import sys

    report(sections=tuple(sys.argv[1:]) or ("align", "voxel", "stages", "runs"))
