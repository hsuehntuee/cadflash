"""A SYNTHETIC mesh reel (plan section 5) and a standalone showcase test page, for tests only.

The reel is marked ``source.generated = True`` with the credit ``synthetic test fixture``. Its
solids are real: every state, ghost and edit stop is built by the exact kernel
(``cadflash.ui.editing.mesh_preview``) from a small Track A program (a plate, a boss, a hole, a
fillet and a cut in empty space that the clean-up removes), and the edit stops carry the kernel
time measured while building them. The loop figures (times, scores, IoU, heat) are invented to
look like a run and must never be shown as a result: this reel is not for media.

``write_test_page`` inlines the showcase's own static files (CSS, and the JavaScript bundled by
``cadflash.ui.share.bundle_modules``) and the reels into one HTML file that opens from file://,
without the HTML writer of package A.
"""
from __future__ import annotations

import base64
import copy
import functools
import gzip
import html
import json
from pathlib import Path

import numpy as np

__all__ = ["FIXTURE_CREDIT", "build_fixture_reel", "fixture_variant", "write_test_page", "expected_timeline"]

FIXTURE_CREDIT = "synthetic test fixture"

PLATE = {"op": "extrude", "params": {"plane": "XY", "profile": {"type": "rect", "cx": 0.0, "cy": 0.0, "w": 60.0, "h": 40.0},
                                     "z0": 0.0, "z1": 8.0, "mode": "add"}}
BOSS = {"op": "extrude", "params": {"plane": "XY", "profile": {"type": "circle", "cx": 0.0, "cy": 0.0, "r": 9.0},
                                    "z0": 8.0, "z1": 20.0, "mode": "add"}}
HOLE = {"op": "hole", "params": {"plane": "XY", "cx": 0.0, "cy": 0.0, "r": 4.0}}
FILLET = {"op": "fillet", "params": {"step": 0, "r": 4.0}}
NOOP_CUT = {"op": "extrude", "params": {"plane": "XY", "profile": {"type": "rect", "cx": 40.0, "cy": 0.0, "w": 2.0, "h": 2.0},
                                        "z0": 0.0, "z1": 8.0, "mode": "cut"}}
PROGRAM = [PLATE, BOSS, HOLE, FILLET, NOOP_CUT]
LABELS = ["add rect 60.0x40.0 on XY [0.0..8.0]", "add circle r=9.0 on XY [8.0..20.0]", "hole r=4.0 on XY thru",
          "fillet step 0 r=4.0", "cut rect 2.0x2.0 on XY [0.0..8.0]"]


def _solid(actions):
    from cadflash.ui.editing import mesh_preview, validate_actions

    return mesh_preview(validate_actions(copy.deepcopy(actions)))


def _tool(op, params):
    return _solid([{"op": op, "params": params}])["mesh"]


def _rect(cx, cy, w, h, z0, z1):
    return {"plane": "XY", "profile": {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h}, "z0": z0, "z1": z1, "mode": "add"}


def _circle(cx, cy, r, z0, z1):
    return {"plane": "XY", "profile": {"type": "circle", "cx": cx, "cy": cy, "r": r}, "z0": z0, "z1": z1, "mode": "add"}


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, dtype=np.uint8).tobytes()).decode("ascii")


def _target():
    """Display mesh of the target: the final solid refined so that no edge is longer than diag/40."""
    from cadflash.track_a import mesh_kernel as mk
    from cadflash.ui.editing import validate_actions
    from cadflash.ui.meshcodec import mesh_payload

    solid = mk.program_to_manifold(validate_actions(copy.deepcopy(PROGRAM[:4])), mk.DEFAULT_SEGMENTS)
    bb = np.asarray(solid.bounding_box(), float)
    lo, hi = bb[:3], bb[3:]
    diag = float(np.linalg.norm(hi - lo))
    mesh = solid.refine_to_length(diag / 40).to_mesh()
    v = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
    f = np.asarray(mesh.tri_verts, dtype=np.uint32).reshape(-1, 3)
    return v, f, mesh_payload(v, f), [lo.tolist(), hi.tolist()]


def _heat(v: np.ndarray):
    """Invented residual per target vertex after each step (one byte each)."""
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    r = np.hypot(x, y)
    hole = r < 4.3
    boss = (z > 8.05) & ~hole
    corner = (np.abs(x) > 26) & (np.abs(y) > 16)
    rim = hole & (z > 19.5)
    h0 = np.full(len(v), 255, np.uint8)
    h1 = np.where(boss | hole, 255, np.where(corner, 150, 0))
    h2 = np.where(hole, 255, np.where(corner, 150, 0))
    h3 = np.where(corner, 150, 0)
    h4 = np.where(rim, 14, 0)
    return h0, [h1, h2, h3, h4, h4]


@functools.lru_cache(maxsize=1)
def _base_reel() -> dict:
    from cadflash.ui.editing import apply_table, build_table

    v, f, target_payload, bounds = _target()
    h0, heats = _heat(v)
    states = [_solid(PROGRAM[: i + 1]) for i in range(len(PROGRAM))]
    ghosts = [
        [(_tool("extrude", PLATE["params"]), 0.91, 0.88, True), (_tool("extrude", _rect(0, 0, 50, 40, 0, 8)), 0.74, 0.61, False),
         (_tool("extrude", _circle(0, 0, 22, 0, 8)), 0.52, 0.34, False)],
        [(_tool("extrude", BOSS["params"]), 0.83, 0.79, True), (_tool("extrude", _rect(0, 0, 18, 18, 8, 20)), 0.71, 0.55, False),
         (_tool("extrude", _circle(0, 0, 12, 8, 20)), 0.4, 0.21, False)],
        [(_tool("extrude", _circle(0, 0, 4, -0.5, 20.5)), 0.95, 0.93, True), (_tool("extrude", _circle(0, 0, 3, -0.5, 20.5)), 0.6, 0.44, False),
         (_tool("extrude", _rect(0, 0, 8, 8, -0.5, 20.5)), 0.31, 0.2, False), (None, 0.2, 0.1, False)],
        [(None, 0.66, 0.71, True)],
        [(_tool("extrude", _rect(40, 0, 2, 2, 0, 8)), 0.12, 0.3, True), (_tool("extrude", _rect(-40, 0, 2, 2, 0, 8)), 0.11, 0.28, False)],
    ]
    modes = ["add", "add", "cut", "other", "cut"]
    ops = ["extrude", "extrude", "hole", "fillet", "extrude"]
    axes = [2, 2, 2, None, 2]
    spans = [[0.0, 8.0], [8.0, 20.0], [0.0, 20.0], None, [0.0, 8.0]]
    ious = [0.712, 0.884, 0.951, 0.985, 0.985]
    t_ms = [(0.0, 182.4), (190.1, 321.7), (330.2, 452.9), (461.0, 598.6), (604.3, 612.0)]
    steps = []
    for i in range(len(PROGRAM)):
        cands = []
        for j, (g, score, conf, chosen) in enumerate(ghosts[i]):
            label = LABELS[i] if chosen else f"{modes[i]} candidate {j}"
            cands.append({"label": label, "score": score, "confidence": conf, "mode": modes[i] if modes[i] != "other" else "other",
                          "chosen": chosen, "ghost": g})
        lo, hi = t_ms[i]
        d = hi - lo
        regions = [[-30, -20, 0, 30, 20, 8], [-9, -9, 8, 9, 9, 20], [-4, -4, 0, 4, 4, 20], [26, 16, 0, 30, 20, 8], [-30, 16, 0, -26, 20, 8]]
        steps.append({
            "i": i, "t0_ms": lo, "t1_ms": hi,
            "ms": {"observe": round(d * 0.2, 1), "decide": round(d * 0.5, 1), "exec": round(d * 0.2, 1), "verify": round(d * 0.1, 1)},
            "regions": regions[i:] + regions[:i],
            "counts": {"regions": 9 - i, "features": 14 - 2 * i, "candidates": 3 * len(cands) + 2},
            "candidates": cands,
            "chosen": {"label": LABELS[i], "op": ops[i], "mode": modes[i], "plane": "XY" if axes[i] is not None else None,
                       "axis": axes[i], "span": spans[i], "confidence": [c for c in cands if c["chosen"]][0]["confidence"],
                       "score": [c for c in cands if c["chosen"]][0]["score"], "candidate": [k for k, c in enumerate(cands) if c["chosen"]][0]},
            "iou": ious[i], "d_iou": round(ious[i] - (ious[i - 1] if i else 0.0), 6),
            "state": states[i]["mesh"],
            "heat": _b64(heats[i]),
        })
    program = copy.deepcopy(PROGRAM[:4])
    table = build_table(program)
    # one edit sweep: the hole diameter, 16 stops built by the exact kernel (time measured here)
    values = [float(x) for x in np.linspace(5.0, 12.0, 16)]
    sweep = {"param": "hole_1_d", "label": "hole_1_d", "unit": "mm", "value0": 8.0, "min": 5.0, "max": 12.0, "values": values,
             "meshes": [], "ms": [], "volume_mm3": []}
    for val in values:
        prog = apply_table(program, table, {"hole_1_d": val}, enforce_limits=False) if table else program
        out = _solid(prog)
        sweep["meshes"].append(out["mesh"])
        sweep["ms"].append(round(out["ms"], 2))
        sweep["volume_mm3"].append(round(out["volume_mm3"], 2))
    reel = {
        "reel": 1, "kind": "mesh", "name": "fixture_plate", "title": "Synthetic plate (test fixture)",
        "source": {"file": "fixture_plate.stl", "triangles": int(len(f)), "credit": FIXTURE_CREDIT, "license": "CC0",
                   "url": None, "generated": True, "split": None},
        "made": {"cadflash": "test", "commit": None, "date": "2026-12-11", "command": "cadflash convert fixture_plate.stl -o run",
                 "policy": "search", "cpu": "synthetic", "os": "synthetic"},
        "units": "mm",
        "bounds": bounds,
        "target": {"mesh": target_payload, "heat0": _b64(h0)},
        "timing": {"pre_ms": 121.5, "loop_ms": 620.0, "observe_ms": 120.0, "decide_ms": 300.0, "exec_ms": 120.0, "verify_ms": 60.0,
                   "cleanup_ms": 84.2, "export_ms": 41.7, "total_ms": 905.3, "step_ms": None},
        "steps": steps,
        "stop": {"ms": 3.1, "confidence": 0.9},
        "final": {
            "status": "converged", "exact_iou": 0.9812, "loop_iou": 0.985, "ops_raw": 5, "ops": 4, "removed": [4],
            "lines": [{"text": LABELS[k], "mode": modes[k]} for k in range(4)],
            "program": program, "params": table, "mesh": states[3]["mesh"],
            "script_head": ["import cadquery as cq", "plate_thickness = 8.0", "plate_size_x = 60.0", "plate_size_y = 40.0",
                            "boss_1_height = 12.0", "boss_1_d = 18.0", "hole_1_d = 8.0", "plate_corner_r = 4.0",
                            "result = (cq.Workplane('XY')", "    .rect(plate_size_x, plate_size_y)", "    .extrude(plate_thickness))"],
            "outputs": [{"name": "model.step", "bytes": 48211}, {"name": "model.stl", "bytes": 120484}, {"name": "model.scad", "bytes": 1893},
                        {"name": "model.py", "bytes": 2210}],
            "counts": {"params": len(table["params"]) if table else 0, "shared": sum(1 for p in (table or {}).get("params", []) if p.get("shared"))},
        },
        "edit": {"sweeps": [sweep]},
    }
    return reel


def build_fixture_reel() -> dict:
    """The synthetic reel (a deep copy; built once per process, about a second)."""
    return copy.deepcopy(_base_reel())


def fixture_variant(*, sweeps: bool = True, empty_candidates: tuple = (), null_ghosts: bool = False, name: str | None = None,
                    title: str | None = None, steps: int | None = None) -> dict:
    """The fixture with optional data removed, to check that the stage degrades without errors."""
    reel = build_fixture_reel()
    if not sweeps:
        reel["edit"] = {"sweeps": []}
    for i in empty_candidates:
        reel["steps"][i]["candidates"] = []
        reel["steps"][i]["chosen"]["candidate"] = None
    if null_ghosts:
        for s in reel["steps"]:
            for c in s["candidates"]:
                c["ghost"] = None
    if steps is not None:
        reel["steps"] = reel["steps"][:steps]
    if name:
        reel["name"] = name
    if title:
        reel["title"] = title
    return reel


def expected_timeline(reel: dict) -> list[tuple[str, float, float]]:
    """Segments by the rule of plan section 6.3, computed independently of the page."""
    n = len(reel.get("steps") or [])
    lens = [0.9 if i < 3 else 0.5 for i in range(n)]
    if sum(lens) > 9.0 and n > 3:
        each = max(0.3, (9.0 - 2.7) / (n - 3))
        lens = lens[:3] + [each] * (n - 3)
    sweeps = [s for s in (reel.get("edit") or {}).get("sweeps") or [] if len(s.get("values") or []) >= 2][:2]
    parts = [("intro", 1.2), ("scan", 1.3), ("build", sum(lens)), ("cleanup", 1.2),
             ("edit", (1.8 if sweeps else 0) + (1.2 if len(sweeps) > 1 else 0)), ("export", 0.8), ("end", 0.8)]
    out, t = [], 0.0
    for sid, d in parts:
        if d > 0:
            out.append((sid, t, t + d))
            t += d
    return out


def _embed(reel: dict, encoding: str) -> str:
    text = json.dumps(reel, separators=(",", ":"))
    name = html.escape(str(reel.get("name", "")), quote=True)
    if encoding == "gzip-b64":
        data = base64.b64encode(gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0)).decode("ascii")
        return f'<script type="application/octet-stream" class="showcase-reel" data-encoding="gzip-b64" data-name="{name}">\n{data}\n</script>'
    return f'<script type="application/json" class="showcase-reel" data-encoding="json" data-name="{name}">\n{text.replace("<", chr(92) + "u003c")}\n</script>'


def write_test_page(out_dir, reels=(), *, about: dict | None = None, encodings=None, name: str = "showcase_test.html") -> Path:
    """One self-contained page: showcase.html with showcase.css inlined, the showcase bundle, the reels."""
    from cadflash.ui.server import STATIC
    from cadflash.ui.share import bundle_modules

    page = (STATIC / "showcase.html").read_text(encoding="utf-8")
    css = (STATIC / "showcase.css").read_text(encoding="utf-8")
    link = '<link rel="stylesheet" href="showcase.css">'
    sketch = '<script type="module" src="showcase_sketch.js"></script>'
    main = '<script type="module" src="showcase.js"></script>'
    for tag in (link, sketch, main):
        if page.count(tag) != 1:
            raise ValueError(f"showcase.html must contain {tag} exactly once")
    page = page.replace(link, f"<style>\n{css}</style>")
    page = page.replace(sketch + "\n", "").replace(sketch, "")
    encodings = list(encodings or ["gzip-b64"] * len(reels))
    parts = [_embed(r, e) for r, e in zip(reels, encodings)]
    if about is not None:
        parts.append(f'<script type="application/json" id="showcase-about">{json.dumps(about).replace("<", chr(92) + "u003c")}</script>')
    parts.append(f'<script type="module">\n{bundle_modules(STATIC, "showcase.js")}\n</script>')
    page = page.replace(main, "\n".join(parts))
    out = Path(out_dir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    return out
