"""A generated 12-operation flange with a hand-written parameter table (decision 0027 format).

Used by the viewer tests and by ``tools/measure_viewer.py --edit``. No real mesh is involved.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

BOLT_ANGLES = (45.0, 135.0, 225.0, 315.0)


def flange_program() -> list[dict]:
    """12 operations: plate, boss, bore, four bolt-circle holes, two pockets, a rib, a cross hole, a fillet."""
    def ext(plane, profile, z0, z1, mode="add"):
        return {"op": "extrude", "params": {"plane": plane, "profile": profile, "z0": z0, "z1": z1, "mode": mode}}

    r_bc = 30.0
    holes = [{"op": "hole", "params": {"plane": "XY", "cx": r_bc * math.cos(math.radians(a)),
                                       "cy": r_bc * math.sin(math.radians(a)), "r": 2.5}}
             for a in BOLT_ANGLES]
    return [
        ext("XY", {"type": "rect", "cx": 0.0, "cy": 0.0, "w": 80.0, "h": 60.0}, 0.0, 6.0),          # 0 plate
        ext("XY", {"type": "circle", "cx": 0.0, "cy": 0.0, "r": 14.0}, 6.0, 18.0),                  # 1 boss
        {"op": "hole", "params": {"plane": "XY", "cx": 0.0, "cy": 0.0, "r": 6.0}},                   # 2 bore
        *holes,                                                                                      # 3..6
        ext("XY", {"type": "rect", "cx": -34.0, "cy": 0.0, "w": 6.0, "h": 16.0}, 3.0, 6.0, "cut"),  # 7 pocket
        ext("XY", {"type": "rect", "cx": 34.0, "cy": 0.0, "w": 6.0, "h": 16.0}, 3.0, 6.0, "cut"),   # 8 pocket
        ext("XZ", {"type": "rect", "cx": 0.0, "cy": 10.0, "w": 4.0, "h": 8.0}, -28.0, -13.0),       # 9 rib
        {"op": "hole", "params": {"plane": "YZ", "cx": 0.0, "cy": 13.0, "r": 2.0}},                  # 10 cross hole
        {"op": "fillet", "params": {"step": 0, "r": 4.0}},                                           # 11 fillet
    ]


def flange_table() -> dict:
    def p(name, value, kind, lo, hi, label, shared=False):
        return {"name": name, "value": value, "unit": "mm", "kind": kind, "min": lo, "max": hi, "shared": shared,
                "label": label}

    refs = [
        {"step": 0, "path": ["z1"], "const": 0.0, "terms": [["plate_thickness", 1.0]]},
        {"step": 0, "path": ["profile", "w"], "const": 0.0, "terms": [["plate_width", 1.0]]},
        {"step": 1, "path": ["z0"], "const": 0.0, "terms": [["plate_thickness", 1.0]]},
        {"step": 1, "path": ["z1"], "const": 0.0, "terms": [["plate_thickness", 1.0], ["boss_height", 1.0]]},
        {"step": 1, "path": ["profile", "r"], "const": 0.0, "terms": [["boss_d", 0.5]]},
        {"step": 2, "path": ["r"], "const": 0.0, "terms": [["bore_d", 0.5]]},
    ]
    for k, a in enumerate(BOLT_ANGLES):
        s = 3 + k
        refs += [
            {"step": s, "path": ["r"], "const": 0.0, "terms": [["mount_hole_d", 0.5]]},
            {"step": s, "path": ["cx"], "const": 0.0, "terms": [["bolt_circle_d", 0.5, "cos", a]]},
            {"step": s, "path": ["cy"], "const": 0.0, "terms": [["bolt_circle_d", 0.5, "sin", a]]},
        ]
    for s in (7, 8):
        refs += [
            {"step": s, "path": ["z1"], "const": 0.0, "terms": [["plate_thickness", 1.0]]},
            {"step": s, "path": ["z0"], "const": 0.0, "terms": [["plate_thickness", 1.0], ["pocket_depth", -1.0]]},
        ]
    refs.append({"step": 11, "path": ["r"], "const": 0.0, "terms": [["plate_corner_r", 1.0]]})
    return {
        "version": 1,
        "params": [
            p("plate_thickness", 6.0, "depth", 2.0, 12.0, "plate: thickness"),
            p("plate_width", 80.0, "length", 70.0, 100.0, "plate: width"),
            p("boss_d", 28.0, "diameter", 16.0, 40.0, "boss: diameter"),
            p("boss_height", 12.0, "depth", 2.0, 30.0, "boss: height"),
            p("bore_d", 12.0, "diameter", 2.0, 20.0, "bore: diameter"),
            p("mount_hole_d", 5.0, "diameter", 1.0, 9.0, "4 mounting holes: diameter", True),
            p("bolt_circle_d", 60.0, "diameter", 44.0, 70.0, "bolt circle: diameter", True),
            p("pocket_depth", 3.0, "depth", 0.5, 5.5, "2 pockets: depth", True),
            p("plate_corner_r", 4.0, "radius", 0.5, 10.0, "plate corners: radius"),
        ],
        "refs": refs,
        "groups": [{"kind": "bolt_circle", "members": [3, 4, 5, 6], "params": ["bolt_circle_d", "mount_hole_d"]},
                   {"kind": "equal_depth", "members": [7, 8], "params": ["pocket_depth"]}],
    }


def apply_by_hand(program: list[dict], table: dict, values: dict) -> list[dict]:
    """Reference arithmetic of decision 0027, written independently of the code under test."""
    vals = {p["name"]: p["value"] for p in table["params"]}
    vals.update(values)
    prog = copy.deepcopy(program)
    for r in table["refs"]:
        v = r["const"]
        for t in r["terms"]:
            f = 1.0 if len(t) == 2 else (math.cos if t[2] == "cos" else math.sin)(math.radians(t[3]))
            v += t[1] * vals[t[0]] * f
        o = prog[r["step"]]["params"]
        for k in r["path"][:-1]:
            o = o[k]
        o[r["path"][-1]] = v
    return prog


def write_flange_run(folder: Path, *, summary: dict | None = None, with_params: bool = True) -> Path:
    """A minimal Track A trace of the flange (start, end with the program) plus optional side files."""
    from cadflash.core.events import TraceWriter

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    prog = flange_program()
    trace = folder / "trace.jsonl"
    with TraceWriter(trace, track="a", run_id="flange-x") as tw:
        tw.emit("run.start", {"input": {"family": "flange", "seed": 0}, "config": {}, "policy": "hand", "target": {},
                              "units": "mm"})
        tw.emit("run.end", {"status": "converged", "steps": len(prog), "metrics": {"iou": 0.9931},
                            "timing": {}, "program": prog, "outputs": {"program": "program.json"}})
    try:
        from cadflash.track_a.mesh_kernel import program_to_trimesh

        program_to_trimesh(prog).export(str(folder / "model.stl"))
    except ImportError:
        pass
    if with_params:
        (folder / "params.json").write_text(json.dumps(flange_table(), indent=1), encoding="utf-8")
    if summary is not None:
        (folder / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return trace


SUMMARY = {
    "status": "approximate",
    "exact_iou": 0.9612,
    "voxel_iou": 0.9931,
    "iou_method": "exact",
    "params": "params.json",
    "cleanliness": {"redundant_ops": [9], "tiny_ops": [], "sliver_ops": [], "near_coincident": [], "bodies": 1,
                    "bodies_extra": 0, "sliver_faces": 0, "n_ops": 12, "n_params": 9, "n_shared": 3,
                    "untidy_values": 0, "min_feature_mm": 2.0, "min_feature_used": 0.4, "dirt": 1, "clean": False},
    "cleanup": {"changes": [], "removed_small": [{"op": 4, "label": "hole r 0.3", "volume_mm3": 0.42,
                                                  "bbox": [[0, 0, 0], [1, 1, 6]]}],
                "iou_before": 0.9610, "iou_after": 0.9612, "ops_before": 13, "ops_after": 12,
                "program_before": [], "guard": "exact", "ms": 12.0},
    "unexplained": {"missing_frac": 0.012, "extra_frac": 0.003,
                    "boxes": [{"kind": "missing", "min": [10.0, 10.0, 0.0], "max": [14.0, 13.0, 6.0], "volume_mm3": 72.0},
                              {"kind": "extra", "min": [-20.0, -5.0, 6.0], "max": [-18.0, 5.0, 8.0], "volume_mm3": 40.0}]},
}

# M3 summary keys (contracts K9, K14, K15): residual kinds, bodies, time budget, status partial.
SUMMARY_M3 = {
    **SUMMARY,
    "status": "partial",
    "exact_iou_converted": 0.9874,
    "bodies": {"n": 3, "converted": 2, "mode": "largest", "dropped_small": 1, "volumes_mm3": [41000.0, 380.5, 12.25],
               "triangles": [5200, 412, 36]},
    "budget": {"seconds": 20.0, "exhausted": True, "stage": "residual_kinds"},
    "unexplained": {
        "missing_frac": 0.012, "extra_frac": 0.003, "method": "exact",
        "boxes": SUMMARY["unexplained"]["boxes"],
        "regions": [
            {"kind": "prismatic", "sign": "missing", "volume_mm3": 72.0, "frac": 0.0021,
             "min": [10.0, 10.0, 0.0], "max": [14.0, 13.0, 6.0]},
            {"kind": "cone", "sign": "missing", "volume_mm3": 18.5, "frac": 0.0006,
             "min": [-4.0, -4.0, 16.0], "max": [4.0, 4.0, 18.0]},
            {"kind": "curved", "sign": "extra", "volume_mm3": 9.0, "frac": 0.0003,
             "min": [30.0, 20.0, 0.0], "max": [32.0, 22.0, 6.0]},
            {"kind": "small_features", "sign": "missing", "volume_mm3": 1.5, "frac": 0.00005,
             "min": [-30.0, 20.0, 0.0], "max": [-29.0, 21.0, 6.0]},
            {"kind": "thin_wall", "sign": "missing", "volume_mm3": 3.2, "frac": 0.0001,
             "min": [-40.0, -30.0, 0.0], "max": [-39.6, 30.0, 6.0]},
            {"kind": "extra_body", "sign": "extra", "volume_mm3": 40.0, "frac": 0.0012,
             "min": [-20.0, -5.0, 6.0], "max": [-18.0, 5.0, 8.0]},
            {"kind": "unknown", "sign": "missing", "volume_mm3": 2.0, "frac": 0.00006,
             "min": [0.0, 25.0, 0.0], "max": [1.0, 26.0, 1.0]},
            {"kind": "a_kind_from_the_future", "sign": "missing", "volume_mm3": 1.0, "frac": 0.00003,
             "min": [5.0, 25.0, 0.0], "max": [6.0, 26.0, 1.0]},
        ],
    },
}
