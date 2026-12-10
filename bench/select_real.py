"""The sampling rule for a larger real-mesh set (plan M3 A5, owner item 2 of decision 0042).

    python bench/select_real.py --table META.csv --n 200 --out cadflash_out/bench/real_v1_candidates.csv
    python bench/select_real.py --table META.csv --meshes DIR --n 200 --out ...   # second stage
    python bench/select_real.py --self-test

This script downloads nothing and opens no network connection. It reads a metadata table in the
style of Thingi10K (CSV or JSON rows; column aliases below) and applies a fixed rule, with no
manual choice anywhere:

1. licence in the allow-list (CC0, public domain, CC BY, CC BY-SA in any version; the forms
   Thingi10K writes, such as ``Creative Commons - Attribution - Share Alike``, are recognised;
   ``NonCommercial`` and ``NoDerivatives`` variants are refused);
2. 1 to 8 bodies (``num_components``);
3. triangles between ``--min-triangles`` and ``--max-triangles`` (default 100 to 200,000);
4. bounding-box aspect (largest side / smallest side) at most ``--max-aspect`` (default 20), and
   a smallest side of at least 1 mm when the box is given;
5. not one of the 40 files of ``real_v0`` (``MANIFEST.csv`` of ``CADFLASH_REAL_STL``) or of
   ``--exclude`` (so a new set is unseen);
6. share of the surface area on ``axis`` and ``wall`` faces (``bench/surface_shares.py``: the
   faces the operation set can make) at least ``--min-axis-wall`` (default 0.9). The share is read
   from the table (``axis_wall_share``, or ``axis_share + wall_share``) or, with ``--meshes DIR``,
   computed from ``DIR/<id>.stl`` after alignment; a row without either is kept for the second
   stage and marked ``share_pending``;
7. of the rows left, sorted by id, ``--n`` are drawn with ``numpy.random.default_rng(--seed)``
   (default seed 20261210), without replacement.

The funnel (rows left after each rule) is printed and written with ``--json``. Column aliases:
id ``file_id | id | thing_id``; licence ``license | licence``; bodies ``num_components | bodies``;
triangles ``num_faces | triangles | faces``; box ``bbox_x, bbox_y, bbox_z`` or ``extents``
(three numbers).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = 20261210

ID_KEYS = ("file_id", "id", "thing_id")
LICENSE_KEYS = ("license", "licence")
BODY_KEYS = ("num_components", "bodies", "components")
TRI_KEYS = ("num_faces", "triangles", "faces")


def licence_ok(text) -> bool:
    """Allow-list: CC0, public domain, CC BY, CC BY-SA (any version); never NC or ND."""
    t = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()
    if not t:
        return False
    if re.search(r"\b(nc|noncommercial|non commercial|nd|noderivatives|no derivatives|noderivs|gnu|gpl|lgpl)\b", t):
        return False
    if re.search(r"\bcc0\b|\bcc zero\b|public domain|\bpd\b", t):
        return True
    if re.search(r"\bcc by\b|creative commons attribution|creative commons by\b", t):
        return True
    return False


def _get(row: dict, keys):
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return None


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def extents_of(row: dict):
    if all(_num(row.get(k)) is not None for k in ("bbox_x", "bbox_y", "bbox_z")):
        return [float(row[k]) for k in ("bbox_x", "bbox_y", "bbox_z")]
    e = row.get("extents")
    if isinstance(e, str):
        e = [p for p in re.split(r"[\s,;]+", e.strip("[]() ")) if p]
    if isinstance(e, (list, tuple)) and len(e) == 3 and all(_num(x) is not None for x in e):
        return [float(x) for x in e]
    return None


def axis_wall_share_of(row: dict):
    v = _num(row.get("axis_wall_share"))
    if v is not None:
        return v
    a, w = _num(row.get("axis_share")), _num(row.get("wall_share"))
    return None if a is None or w is None else a + w


def mesh_share(path: Path):
    """``axis + wall`` share of the surface of a local mesh in its aligned frame (the rule of
    ``bench/surface_shares.py``), or None when it cannot be read."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "bench"))
    try:
        from surface_shares import shares

        from cadflash.track_a.env import prepare_mesh

        s = shares(prepare_mesh(Path(path), hints=False).mesh)
        return float(s["axis"] + s["wall"])
    except Exception:
        return None


def read_table(path: Path) -> list[dict]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        return list(d.get("rows", d) if isinstance(d, dict) else d)
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def real_v0_ids() -> set:
    """Ids of the files of ``real_v0`` (from its ``MANIFEST.csv``: the ``thingi_<id>`` names and
    any id column), so that a new set never repeats them."""
    env = os.environ.get("CADFLASH_REAL_STL")
    folder = Path(env) if env else ROOT.parent / "cadflash-data" / "real_stl"
    out = set()
    man = folder / "MANIFEST.csv"
    if man.is_file():
        with open(man, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                m = re.search(r"(\d+)", Path(str(r.get("file", ""))).stem)
                if m:
                    out.add(m.group(1))
                for k in ID_KEYS:
                    if r.get(k):
                        out.add(str(r[k]).strip())
    return out


def _norm_id(x) -> str:
    s = str(x).strip()
    m = re.fullmatch(r"(?:thingi_)?(\d+)(?:\.stl)?", s)
    return m.group(1) if m else s


def select(rows: list[dict], *, n: int = 200, seed: int = DEFAULT_SEED, min_bodies: int = 1, max_bodies: int = 8,
           min_triangles: int = 100, max_triangles: int = 200_000, max_aspect: float = 20.0,
           min_side_mm: float = 1.0, min_axis_wall: float = 0.9, exclude=(), meshes: Path | None = None) -> dict:
    """Apply the rule (module docstring). Returns ``{"selected", "pending", "funnel"}``: the
    drawn rows (each with ``id`` and ``axis_wall_share``), the rows whose share is still unknown
    (for the second stage) and the number of rows left after each rule."""
    excl = {_norm_id(x) for x in exclude}
    funnel = {"table": len(rows)}
    keep = []
    for r in rows:
        rid = _get(r, ID_KEYS)
        if rid is None:
            continue
        keep.append(dict(r, id=_norm_id(rid)))
    funnel["with_id"] = len(keep)
    keep = [r for r in keep if licence_ok(_get(r, LICENSE_KEYS))]
    funnel["licence"] = len(keep)
    keep = [r for r in keep if _num(_get(r, BODY_KEYS)) is not None
            and min_bodies <= _num(_get(r, BODY_KEYS)) <= max_bodies]
    funnel["bodies"] = len(keep)
    keep = [r for r in keep if _num(_get(r, TRI_KEYS)) is not None
            and min_triangles <= _num(_get(r, TRI_KEYS)) <= max_triangles]
    funnel["triangles"] = len(keep)

    def box_ok(r):
        e = extents_of(r)
        if e is None:
            return True  # unknown box: decided on the mesh in the second stage
        lo, hi = min(e), max(e)
        return lo >= min_side_mm and hi / lo <= max_aspect

    keep = [r for r in keep if box_ok(r)]
    funnel["aspect"] = len(keep)
    keep = [r for r in keep if r["id"] not in excl]
    funnel["not_in_real_v0"] = len(keep)
    ready, pending = [], []
    for r in keep:
        share = axis_wall_share_of(r)
        if share is None and meshes is not None and (Path(meshes) / f"{r['id']}.stl").is_file():
            share = mesh_share(Path(meshes) / f"{r['id']}.stl")
        if share is None:
            pending.append(dict(r, share_pending=True))
        elif share >= min_axis_wall:
            ready.append(dict(r, axis_wall_share=round(float(share), 4)))
    funnel["axis_wall_share"] = len(ready)
    funnel["share_pending"] = len(pending)
    ready.sort(key=lambda r: (len(r["id"]), r["id"]))
    rng = np.random.default_rng(int(seed))
    k = min(int(n), len(ready))
    idx = sorted(rng.choice(len(ready), size=k, replace=False).tolist()) if k else []
    selected = [ready[i] for i in idx]
    funnel["selected"] = len(selected)
    return {"selected": selected, "pending": pending, "funnel": funnel,
            "rule": {"n": int(n), "seed": int(seed), "bodies": [min_bodies, max_bodies],
                     "triangles": [min_triangles, max_triangles], "max_aspect": max_aspect,
                     "min_side_mm": min_side_mm, "min_axis_wall": min_axis_wall, "excluded": len(excl)}}


# ---------------------------------------------------------------- self-test

def _synthetic_table(n: int = 3000, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    lic = ["Creative Commons - Attribution", "Creative Commons - Attribution - Share Alike",
           "Creative Commons - Public Domain Dedication", "Public Domain", "CC0",
           "Creative Commons - Attribution - Non-Commercial", "Creative Commons - Attribution - No Derivatives",
           "GNU - GPL", "All Rights Reserved", "BSD License"]
    rows = []
    for i in range(n):
        e = rng.uniform(0.5, 200.0, 3)
        rows.append({"file_id": str(100000 + i), "license": lic[int(rng.integers(len(lic)))],
                     "num_components": int(rng.integers(0, 12)), "num_faces": int(rng.integers(10, 400_000)),
                     "bbox_x": round(float(e[0]), 3), "bbox_y": round(float(e[1]), 3),
                     "bbox_z": round(float(e[2]), 3), "axis_wall_share": round(float(rng.uniform(0.7, 1.0)), 4)})
    rows.append({"file_id": "37272", "license": "CC0", "num_components": 1, "num_faces": 1000,
                 "bbox_x": 10, "bbox_y": 10, "bbox_z": 10, "axis_wall_share": 1.0})  # a real_v0 id
    rows.append({"file_id": "999001", "license": "CC0", "num_components": 1, "num_faces": 1000,
                 "bbox_x": 10, "bbox_y": 20, "bbox_z": 30})  # share from the mesh folder
    rows.append({"file_id": "999002", "license": "CC0", "num_components": 1, "num_faces": 1000,
                 "extents": "[10, 20, 30]"})  # no share, no mesh: pending
    return rows


def self_test() -> int:
    """Runs the rule on a synthetic table and checks it; returns the number of failed checks."""
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)

    for t, ok in (("CC0", True), ("Public Domain", True), ("Creative Commons - Attribution", True),
                  ("Creative Commons - Attribution - Share Alike", True), ("CC BY-SA 4.0", True),
                  ("Creative Commons - Attribution - Non-Commercial", False), ("CC BY-NC-SA", False),
                  ("CC BY-ND", False), ("GNU - GPL", False), ("All Rights Reserved", False), ("", False),
                  ("BSD License", False)):
        check(licence_ok(t) is ok, f"licence {t!r}")
    rows = _synthetic_table()
    with tempfile.TemporaryDirectory() as tmp:
        import trimesh

        trimesh.creation.box((10, 20, 30)).export(str(Path(tmp) / "999001.stl"))
        res = select(rows, n=40, exclude={"37272"}, meshes=Path(tmp))
        all_rows = {r["id"]: r["axis_wall_share"]
                    for r in select(rows, n=10_000, exclude={"37272"}, meshes=Path(tmp))["selected"]}
    sel, f = res["selected"], res["funnel"]
    check(len(sel) == 40, "n rows drawn")
    check(len({r["id"] for r in sel}) == len(sel), "no repeats")
    for r in sel:
        e = extents_of(r)
        check(licence_ok(r["license"]), f"licence of {r['id']}")
        check(1 <= int(r["num_components"]) <= 8, f"bodies of {r['id']}")
        check(100 <= int(r["num_faces"]) <= 200_000, f"triangles of {r['id']}")
        check(e is None or (min(e) >= 1.0 and max(e) / min(e) <= 20.0), f"aspect of {r['id']}")
        check(r["axis_wall_share"] >= 0.9, f"share of {r['id']}")
        check(r["id"] != "37272", "real_v0 file excluded")
    check(all(f[a] >= f[b] for a, b in (("table", "licence"), ("licence", "bodies"), ("bodies", "triangles"),
                                        ("triangles", "aspect"), ("aspect", "not_in_real_v0"))), "funnel shrinks")
    check([r["id"] for r in res["pending"]] == ["999002"], "row without a share waits for the mesh stage")
    check(all_rows.get("999001") == 1.0, "share computed from the mesh folder (a box: all axis faces)")
    check(any(r["id"] == "999001" for r in select(rows, n=10_000, exclude={"37272"}, meshes=None)["pending"]),
          "without the mesh folder the row is pending")
    check(_order_independent(rows), "same seed, same rows; shuffled table, same rows")
    other = select(rows, n=40, seed=1, exclude={"37272"})["selected"]
    check({r["id"] for r in other} != {r["id"] for r in sel}, "another seed draws other rows")
    check(f["selected"] == 40 and f["axis_wall_share"] >= 40, "enough rows")
    for w in fails:
        print(f"self-test FAILED: {w}")
    print(f"self-test: {'ok' if not fails else str(len(fails)) + ' failed'}; funnel {f}")
    return len(fails)


def _order_independent(rows) -> bool:
    a = [r["id"] for r in select(rows, n=40, exclude={"37272"})["selected"]]
    rng = np.random.default_rng(3)
    shuffled = [rows[i] for i in rng.permutation(len(rows))]
    b = [r["id"] for r in select(shuffled, n=40, exclude={"37272"})["selected"]]
    return a == b and len(a) == 40


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", help="metadata table (CSV or JSON)")
    ap.add_argument("--meshes", default=None, help="folder of downloaded meshes <id>.stl (second stage)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--min-triangles", type=int, default=100)
    ap.add_argument("--max-triangles", type=int, default=200_000)
    ap.add_argument("--max-aspect", type=float, default=20.0)
    ap.add_argument("--min-axis-wall", type=float, default=0.9)
    ap.add_argument("--exclude", nargs="*", default=[], help="more ids to leave out")
    ap.add_argument("--out", default=None, help="CSV of the selected rows")
    ap.add_argument("--json", default=None, help="the funnel, the rule and the selected ids")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return 1 if self_test() else 0
    if not args.table:
        ap.error("--table is required (or --self-test)")
    res = select(read_table(Path(args.table)), n=args.n, seed=args.seed, min_triangles=args.min_triangles,
                 max_triangles=args.max_triangles, max_aspect=args.max_aspect, min_axis_wall=args.min_axis_wall,
                 exclude=set(args.exclude) | real_v0_ids(), meshes=Path(args.meshes) if args.meshes else None)
    for k, v in res["funnel"].items():
        print(f"  {k:<16} {v}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for r in res["selected"] for k in r})
        with open(args.out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(res["selected"])
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"rule": res["rule"], "funnel": res["funnel"],
                                               "selected": [r["id"] for r in res["selected"]],
                                               "pending": [r["id"] for r in res["pending"]]}, indent=1),
                                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
