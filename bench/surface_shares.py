"""Surface-kind shares of the real dev meshes (decision 0037).

For every file of the ``real_v0`` dev split, in the aligned frame, each triangle is put into one
of three classes by its unit normal ``n`` (tolerance 4 degrees):

* ``axis``: ``n`` is parallel to a principal axis (a face of a sketch plane);
* ``wall``: exactly one component of ``n`` is zero (the side wall of an extrusion along that
  axis: a slanted plane, a cylinder; the share is also given per extrusion axis);
* ``compound``: no component is zero (a cone, sphere, torus, drafted or free-form face, or a
  chamfer on an edge that is not parallel to a principal axis). ``cone_like`` is the part of it
  whose angle to one principal axis falls into the two fullest 2-degree bins (constant slope).

``axis`` and ``wall`` faces can be made by the M2 operation set (extrusions on the three
principal planes); ``compound`` faces cannot. Shares are fractions of the surface area.
The script reads the dev files only and downloads nothing.

    python bench/surface_shares.py --json cadflash_out/bench/m3_surface_shares_dev.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

TOL_DEG = 4.0


def shares(mesh) -> dict:
    from cadflash.track_a.align import face_normals_areas

    n, a = face_normals_areas(mesh)
    total = float(a.sum())
    an = np.abs(n)
    zero = an < np.sin(np.radians(TOL_DEG))
    k0 = zero.sum(axis=1)
    comp = k0 == 0
    cone, cone_axis = 0.0, None
    for ax in range(3):
        ang = np.degrees(np.arccos(np.clip(an[comp, ax], 0.0, 1.0)))
        h, _ = np.histogram(ang, bins=np.arange(0.0, 91.0, 2.0), weights=a[comp])
        top = float(np.sort(h)[-2:].sum()) / total
        if top > cone:
            cone, cone_axis = top, "XYZ"[ax]
    return {
        "axis": float(a[k0 == 2].sum()) / total,
        "wall": float(a[k0 == 1].sum()) / total,
        "wall_by_extrusion_axis": {"XYZ"[ax]: float(a[(k0 == 1) & zero[:, ax]].sum()) / total for ax in range(3)},
        "compound": float(a[comp].sum()) / total,
        "cone_like": cone,
        "cone_axis": cone_axis,
        "triangles": int(len(a)),
    }


def main(argv=None) -> int:
    import bench_real as R
    from cadflash.track_a.env import prepare_mesh, split_bodies

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", default=None)
    ap.add_argument("--results", default=str(ROOT / "cadflash_out" / "bench" / "real_v0_all.json"),
                    help="a bench_real result JSON; its exact IoU per file is copied into the table")
    args = ap.parse_args(argv)
    iou = {}
    if Path(args.results).is_file():
        for r in json.loads(Path(args.results).read_text(encoding="utf-8")).get("rows", []):
            iou[r["name"]] = r.get("exact_iou")
    folder = R.real_dir()
    rows = []
    for name in R.load_split()["dev"]:
        prep = prepare_mesh(folder / f"{name}.stl", hints=False)
        row = {"name": name, "exact_iou": iou.get(name), "bodies": len(split_bodies(prep.mesh)), **shares(prep.mesh)}
        rows.append(row)
        w = row["wall_by_extrusion_axis"]
        print(f"{name:15s} iou {row['exact_iou'] if row['exact_iou'] is not None else float('nan'):.4f} "
              f"bodies {row['bodies']} axis {row['axis']:.3f} wall {row['wall']:.3f} "
              f"(X {w['X']:.3f} Y {w['Y']:.3f} Z {w['Z']:.3f}) compound {row['compound']:.3f} "
              f"cone-like {row['cone_like']:.3f}", flush=True)
    fail = [r for r in rows if r["exact_iou"] is not None and r["exact_iou"] < 0.97]
    summary = {
        "files": len(rows),
        "failing": len(fail),
        "failing_compound_ge_0.02": sorted(r["name"] for r in fail if r["compound"] >= 0.02),
        "failing_compound_ge_0.05": sorted(r["name"] for r in fail if r["compound"] >= 0.05),
        "failing_compound_lt_0.01": sorted(r["name"] for r in fail if r["compound"] < 0.01),
        "failing_walls_on_two_axes_ge_0.02": sorted(
            r["name"] for r in fail if sum(v >= 0.02 for v in r["wall_by_extrusion_axis"].values()) >= 2),
        "multi_body": sorted(r["name"] for r in rows if r["bodies"] > 1),
    }
    print(json.dumps(summary, indent=1))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"benchmark": "real_v0", "split": "dev", "tol_deg": TOL_DEG,
                                               "rows": rows, "summary": summary}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
