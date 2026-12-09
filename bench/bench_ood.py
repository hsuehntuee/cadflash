"""Out-of-family probe ``a_ood_v0``: hand-built parts the generator never produces.

    python bench/bench_ood.py --json cadflash_out/bench/a_ood_m1.json

``a_mesh_v1`` draws its parts from the six generator families the search was developed on, so
it cannot say what happens on a part of another shape. This probe builds 14 parts directly with
manifold3d (not through the cadflash DSL) and runs each through ``run_mesh2cad`` exactly like
``bench_mesh.py``: clean and under one fixed random rotation.

- group ``in_dsl``: shapes the DSL can express (prisms on the three principal planes with rect,
  circle or polygon profiles of at most 16 points), but not from a generator family;
- group ``out_dsl``: shapes the DSL cannot express exactly (chamfers, countersinks, cones,
  3D fillets, spheres, angled holes, profiles with more than 16 corners). Here the best possible
  answer is an approximation, and the row says what a good approximation scores.

Scoring is the same as ``a_mesh_v1``: exact volume IoU of the rebuilt program against the input
mesh in the input frame, success at >= 0.97, end-to-end wall time. This is a probe with 14
hand-picked parts, not a benchmark: it was written after the M1 code was frozen, nothing was
tuned on it, and it must not be tuned on (new parts are added instead).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import shutil
import statistics as st
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

SUCCESS_IOU = 0.97
SEG = 96


# ---------------------------------------------------------------- part builders (manifold3d only)

def _m():
    import manifold3d

    return manifold3d


def box(x0, y0, z0, x1, y1, z1):
    return _m().Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(cx, cy, r, z0, z1, r_top=None):
    return _m().Manifold.cylinder(z1 - z0, r, r if r_top is None else r_top, SEG).translate([cx, cy, z0])


def cyl_x(cy, cz, r, x0, x1):
    return _m().Manifold.cylinder(x1 - x0, r, r, SEG).rotate([0, 90, 0]).translate([x0, cy, cz])


def cyl_y(cx, cz, r, y0, y1):
    return _m().Manifold.cylinder(y1 - y0, r, r, SEG).rotate([-90, 0, 0]).translate([cx, y0, cz])


def prism_z(points, z0, z1):
    cs = _m().CrossSection([np.asarray(points, dtype=np.float64)])
    return cs.extrude(z1 - z0).translate([0, 0, z0])


def prism_y(points_xz, y0, y1):
    """Extrude an (x, z) polygon along +y."""
    pts = [(x, -z) for x, z in points_xz][::-1]  # keep CCW after the mirror
    return prism_z(pts, 0.0, y1 - y0).rotate([-90, 0, 0]).translate([0, y0, 0])


def u_channel():
    body = prism_y([(0, 0), (60, 0), (60, 40), (52, 40), (52, 8), (8, 8), (8, 40), (0, 40)], 0, 80)
    for y in (20, 60):
        body -= cyl_x(y, 26, 4, -1, 61)
    return body


def t_slot_plate():
    body = box(0, 0, 0, 90, 60, 8)
    body -= prism_z([(35, 10), (55, 10), (55, 30), (70, 30), (70, 42), (20, 42), (20, 30), (35, 30)], -1, 9)
    for x, y in ((8, 8), (82, 8), (8, 52), (82, 52)):
        body -= cyl_z(x, y, 3, -1, 9)
    return body


def hex_standoff():
    pts = [(12 * math.cos(math.radians(60 * k)), 12 * math.sin(math.radians(60 * k))) for k in range(6)]
    return prism_z(pts, 0, 30) - cyl_z(0, 0, 4, -1, 31)


def enclosure():
    body = box(0, 0, 0, 80, 60, 30) - box(3, 3, 3, 77, 57, 31)
    for x, y in ((8, 8), (72, 8), (8, 52), (72, 52)):
        body += cyl_z(x, y, 5, 3, 24)
        body -= cyl_z(x, y, 1.6, 6, 31)
    body -= box(30, -1, 12, 50, 4, 22)
    return body


def pillow_block():
    body = box(0, 0, 0, 100, 40, 10) + box(30, 0, 10, 70, 40, 50)
    body += cyl_y(50, 50, 20, 0, 40)
    body -= cyl_y(50, 50, 11, -1, 41)
    for x in (12, 88):
        body -= cyl_z(x, 20, 4.5, -1, 11)
    return body


def gusset_bracket():
    body = box(0, 0, 0, 60, 50, 6) + box(0, 0, 0, 6, 50, 50)
    body += prism_y([(6, 6), (45, 6), (6, 45)], 22, 28)
    for y in (12, 38):
        body -= cyl_z(42, y, 3.5, -1, 7)
        body -= cyl_x(y, 36, 3.5, -1, 7)
    return body


def cross_drilled_block():
    body = box(0, 0, 0, 50, 40, 30)
    body -= cyl_z(25, 20, 8, -1, 31)
    body -= cyl_x(20, 15, 5, -1, 51)
    body -= cyl_y(25, 15, 4, -1, 41)
    return body


def chamfered_block():
    c = 5.0
    body = prism_y([(0, 0), (70, 0), (70, 25 - c), (70 - c, 25), (c, 25), (0, 25 - c)], 0, 50)
    # chamfer the two remaining top edges too (the y = 0 and y = 50 ones): no longer one prism
    wedge = _m().Manifold.hull_points(np.array(
        [[-1, -1, 25 - c], [71, -1, 25 - c], [-1, c, 26], [71, c, 26], [-1, -1, 26], [71, -1, 26]], dtype=np.float64))
    body -= wedge
    body -= wedge.mirror([0, 1, 0]).translate([0, 50, 0])
    body -= cyl_z(35, 25, 6, -1, 26)
    return body


def countersunk_plate():
    body = box(0, 0, 0, 80, 50, 8)
    for x, y in ((12, 12), (68, 12), (12, 38), (68, 38)):
        body -= cyl_z(x, y, 2.8, -1, 9)
        body -= cyl_z(x, y, 2.8, 5, 8.001, r_top=5.8)
    return body


def tapered_knob():
    body = cyl_z(0, 0, 18, 0, 6) + cyl_z(0, 0, 12, 6, 22, r_top=8)
    body += _m().Manifold.sphere(9, SEG).translate([0, 0, 24])
    body -= cyl_z(0, 0, 3, -1, 12)
    return body


def rounded_block_3d():
    r = 4.0
    pts = [_m().Manifold.sphere(r, 32).translate([x, y, z])
           for x in (r, 60 - r) for y in (r, 40 - r) for z in (r, 20 - r)]
    body = _m().Manifold.batch_hull(pts)
    return body - cyl_z(30, 20, 7, -1, 21)


def angled_hole_block():
    body = box(0, 0, 0, 60, 40, 30)
    drill = _m().Manifold.cylinder(80, 5, 5, SEG).translate([0, 0, -40]).rotate([0, 30, 0]).translate([30, 20, 15])
    return body - drill


def gear_blank():
    pts = []
    teeth = 12
    for k in range(teeth):
        a = 2 * math.pi * k / teeth
        w = 2 * math.pi / teeth
        for da, rr in ((-0.25 * w, 24), (-0.12 * w, 30), (0.12 * w, 30), (0.25 * w, 24)):
            pts.append((rr * math.cos(a + da), rr * math.sin(a + da)))
    return prism_z(pts, 0, 10) - cyl_z(0, 0, 6, -1, 11)


def ribbed_heatsink():
    body = box(0, 0, 0, 60, 40, 4)
    for k in range(7):
        x = 2 + k * 9.0
        body += box(x, 0, 4, x + 2.5, 40, 22)
    return body


PARTS = [
    ("u_channel", "in_dsl", u_channel, 3),
    ("t_slot_plate", "in_dsl", t_slot_plate, 6),
    ("hex_standoff", "in_dsl", hex_standoff, 2),
    ("enclosure", "in_dsl", enclosure, 11),
    ("pillow_block", "in_dsl", pillow_block, 6),
    ("gusset_bracket", "in_dsl", gusset_bracket, 6),
    ("cross_drilled_block", "in_dsl", cross_drilled_block, 4),
    ("ribbed_heatsink", "in_dsl", ribbed_heatsink, 8),
    ("chamfered_block", "out_dsl", chamfered_block, None),
    ("countersunk_plate", "out_dsl", countersunk_plate, None),
    ("tapered_knob", "out_dsl", tapered_knob, None),
    ("rounded_block_3d", "out_dsl", rounded_block_3d, None),
    ("angled_hole_block", "out_dsl", angled_hole_block, None),
    ("gear_blank", "out_dsl", gear_blank, None),
]


def fixed_rotation(i: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + i)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------- run and score

def run_part(i: int, name: str, group: str, build, ideal_ops, variant: str, out: Path, max_steps: int) -> dict:
    import trimesh

    from bench_mesh import read_frame, result_mesh_in_input_frame
    from cadflash.track_a.cli import run_mesh2cad
    from cadflash.track_a.mesh_kernel import manifold_to_trimesh
    from cadflash.track_a.metrics import mesh_surface_distance, mesh_volume_iou

    tag = f"{name}-{variant}"
    row = {"part": name, "group": group, "variant": variant, "ideal_ops": ideal_ops, "status": "crashed",
           "steps": None, "volume_iou": 0.0, "success": False, "wall_ms": None}
    try:
        mesh = manifold_to_trimesh(build())
        if variant == "rotated":
            R0 = fixed_rotation(i)
            mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices) @ R0.T, faces=mesh.faces, process=False)
        row["input_triangles"] = int(len(mesh.faces))
        row["watertight"] = bool(mesh.is_watertight)
        in_path = out / "inputs" / f"{tag}.stl"
        in_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(in_path))
        run_dir = out / "runs" / tag
        if run_dir.exists():
            shutil.rmtree(run_dir)
        t = time.perf_counter()
        res = run_mesh2cad(str(in_path), str(run_dir), max_steps=max_steps)
        row["wall_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
        row["status"] = res.get("status", "unknown")
        row["steps"] = res.get("steps")
        row["voxel_iou"] = (res.get("metrics") or {}).get("iou")
        program = res.get("program") or []
        row["program_ops"] = len(program)
        if program:
            R, _ = read_frame(run_dir)
            got = result_mesh_in_input_frame(program, R)
            iou, method = mesh_volume_iou(got, mesh)
            row["volume_iou"] = round(float(iou), 6)
            row["iou_method"] = method
            sd = mesh_surface_distance(got, mesh)
            row["surface_dist_mm"] = None if sd is None else round(sd, 5)
        row["success"] = bool(row["status"] != "failed" and row["volume_iou"] >= SUCCESS_IOU)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc(limit=5)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=str(ROOT / "cadflash_out" / "bench" / "a_ood_v0"))
    ap.add_argument("--variants", nargs="+", default=["clean", "rotated"], choices=["clean", "rotated"])
    ap.add_argument("--max-steps", type=int, default=32)
    args = ap.parse_args(argv)
    out = Path(args.out)

    from bench_mesh import machine_string
    from cadflash.track_a.cli import run_mesh2cad  # noqa: F401  (import cost outside the timers)

    # untimed warm-up, as in bench_mesh
    run_part(0, "warmup", "in_dsl", lambda: box(0, 0, 0, 20, 10, 5), 1, "clean", out, 8)

    rows = []
    for v in args.variants:
        for i, (name, group, build, ideal) in enumerate(PARTS):
            r = run_part(i, name, group, build, ideal, v, out, args.max_steps)
            rows.append(r)
            print(f"  {name:<20} {group:<8} {v:<8} {r['status']:<10} IoU {r['volume_iou']:.4f} "
                  f"steps {r['steps']} (ideal {ideal}) wall {r['wall_ms']} ms"
                  + (f"  ERROR {r['error']}" if r.get("error") else ""), flush=True)

    def summ(rs):
        walls = [r["wall_ms"] for r in rs if r["wall_ms"] is not None]
        return {"n": len(rs), "success": sum(r["success"] for r in rs),
                "mean_volume_iou": float(np.mean([r["volume_iou"] for r in rs])) if rs else None,
                "min_volume_iou": float(np.min([r["volume_iou"] for r in rs])) if rs else None,
                "median_wall_ms": st.median(walls) if walls else None,
                "max_wall_ms": max(walls) if walls else None}

    summary = {f"{g}/{v}": summ([r for r in rows if r["group"] == g and r["variant"] == v])
               for g in ("in_dsl", "out_dsl") for v in args.variants}
    summary["overall"] = summ(rows)
    print()
    for k, s in summary.items():
        print(f"{k}: success {s['success']}/{s['n']}, mean IoU {s['mean_volume_iou']:.4f}, "
              f"min {s['min_volume_iou']:.4f}, median {s['median_wall_ms']:.0f} ms, max {s['max_wall_ms']:.0f} ms")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"benchmark": "a_ood_v0", "date": _dt.datetime.now().isoformat(timespec="seconds"),
                                 "machine": machine_string(), "success_iou": SUCCESS_IOU,
                                 "summary": summary, "rows": rows}, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
