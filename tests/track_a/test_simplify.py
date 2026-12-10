"""Clean-up pass (decision 0026, contract K4)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.track_a import simplify
from cadflash.track_a.simplify import LOSSLESS_TOL, cleanup_program, program_valid

mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
if not mk.HAVE_MANIFOLD:  # pragma: no cover
    pytest.skip("manifold3d is not installed", allow_module_level=True)
trimesh = pytest.importorskip("trimesh")

ROOT = Path(__file__).resolve().parents[2]
LOG_KEYS = {"changes", "removed_small", "iou_before", "iou_after", "ops_before", "ops_after", "program_before",
            "guard", "ms"}


def ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def rect(cx, cy, w, h):
    return {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h}


def hole(cx, cy, r, z0=None, z1=None, plane="XY"):
    p = {"plane": plane, "cx": cx, "cy": cy, "r": r}
    if z0 is not None:
        p["z0"], p["z1"] = z0, z1
    return Action("hole", p)


IDEAL = [ext("XY", rect(30, 20, 60, 40), 0.0, 10.0), hole(15, 20, 4), hole(45, 20, 3, 5.0, 10.0)]
DIRTY = [
    ext("XY", rect(30, 20, 60, 40), 0.0, 5.0),        # 0: plate, lower slab
    ext("XY", rect(30, 20, 60, 40), 5.05, 10.0),      # 1: upper slab, its face 0.05 mm from slab 0's
    ext("XY", rect(30, 20, 10, 10), 10.0, 15.0),      # 2: an addition ...
    hole(15, 20, 4, -1.0, 5.0),                       # 3: hole A, lower piece
    hole(15, 20, 4, 5.0, 11.0),                       # 4: hole A, upper piece (coaxial, touching)
    hole(45, 20, 3, 5.0, 10.0),                       # 5: hole B
    hole(45, 20, 3, 5.0, 10.0),                       # 6: hole B again
    ext("XY", rect(30, 20, 10, 10), 10.0, 15.0, "cut"),  # 7: ... exactly undone by this cut
    ext("XY", rect(50, 35, 5, 5), 10.0, 10.1),        # 8: a 0.1 mm sliver
]


def exact_iou(program, mesh) -> float:
    return mk.volume_iou(mk.program_to_manifold(program), mk.mesh_to_manifold(mesh))


def test_dirty_plate_reduced_to_ideal():
    target = mk.program_to_trimesh(IDEAL)
    before = exact_iou(DIRTY, target)
    out, log = cleanup_program(DIRTY, target, time_budget_ms=None)
    assert LOG_KEYS <= set(log)
    assert log["guard"] == "exact"
    assert program_valid(out) is None
    assert len(out) == len(IDEAL), [a.to_dict() for a in out]
    after = exact_iou(out, target)
    assert after >= before - LOSSLESS_TOL
    assert after > 0.9999
    assert log["ops_before"] == 9 and log["ops_after"] == 3
    assert [r["op"] for r in log["removed_small"]] == [8]
    rs = log["removed_small"][0]
    assert {"op", "label", "volume_mm3", "bbox"} <= set(rs)
    assert rs["volume_mm3"] == pytest.approx(2.5, rel=0.05)
    assert rs["bbox"][0][2] == pytest.approx(10.0, abs=1e-6)
    stages = {c["stage"] for c in log["changes"]}
    assert {"merge", "small"} <= stages
    assert stages & {"bodies", "unify"}  # the 0.05 mm gap: the bodies stage joins the slab (it runs first)
    assert log["program_before"] == [a.to_dict() for a in DIRTY]
    json.dumps(log)  # the log is JSON-serialisable (written to summary.json)


def test_lossless_stages_only_with_min_feature_zero():
    target = mk.program_to_trimesh(IDEAL)
    before = exact_iou(DIRTY, target)
    out, log = cleanup_program(DIRTY, target, min_feature=0, time_budget_ms=None)
    assert log["removed_small"] == []
    assert len(out) == len(IDEAL) + 1  # the sliver stays
    assert exact_iou(out, target) >= before - LOSSLESS_TOL


def test_never_lowers_iou_more_than_the_guard_allows():
    # an operation that matters is never removed: the result keeps the accuracy
    target = mk.program_to_trimesh(IDEAL)
    out, log = cleanup_program(IDEAL, target, time_budget_ms=None)
    assert [a.to_dict() for a in out] == [a.to_dict() for a in IDEAL]
    assert log["changes"] == [] and log["removed_small"] == []


def test_input_as_dicts_and_stop_removed():
    target = mk.program_to_trimesh(IDEAL)
    prog = [a.to_dict() for a in IDEAL] + [{"op": "stop", "params": {}}]
    out, log = cleanup_program(prog, target, time_budget_ms=None)
    assert all(isinstance(a, Action) for a in out)
    assert [a.op for a in out] == ["extrude", "hole", "hole"]


def test_fillet_steps_follow_their_extrude():
    plate = ext("XY", rect(0, 0, 40, 30), 0.0, 6.0)
    prog = [hole(0, 0, 2), plate, hole(10, 5, 3), Action("fillet", {"step": 1, "r": 4.0})]
    target = mk.program_to_trimesh(prog)
    out, log = cleanup_program(prog, target, time_budget_ms=None)
    assert program_valid(out) is None
    fil = [a for a in out if a.op == "fillet"]
    assert len(fil) == 1
    assert out[fil[0].params["step"]].params["profile"]["type"] == "rect"
    # the hole before any material cuts nothing and is gone
    assert len(out) == 3
    assert exact_iou(out, target) >= exact_iou(prog, target) - LOSSLESS_TOL


def test_order_moves_additions_before_cuts():
    prog = [ext("XY", rect(0, 0, 40, 30), 0.0, 6.0), hole(-10, 0, 2), ext("XY", rect(10, 0, 8, 8), 6.0, 12.0)]
    target = mk.program_to_trimesh(prog)
    out, log = cleanup_program(prog, target, time_budget_ms=None)
    assert [a.op for a in out] == ["extrude", "extrude", "hole"]
    assert exact_iou(out, target) == pytest.approx(exact_iou(prog, target), abs=1e-9)


def test_tidy_numbers_and_preferred():
    truth = [ext("XY", rect(0, 0, 40, 30), 0.0, 6.0), hole(5, 5, 2.49)]
    target = mk.program_to_trimesh(truth)
    prog = [ext("XY", rect(0.01, 0, 40.01, 30), 0.0, 6.0), hole(5, 5, 2.5)]
    out, log = cleanup_program(prog, target, preferred={"diameter": [4.98]}, time_budget_ms=None)
    assert out[0].params["profile"]["cx"] == 0.0
    assert out[0].params["profile"]["w"] == 40.0
    assert out[1].params["r"] == pytest.approx(2.49)  # 4.98 is a preferred diameter
    assert exact_iou(out, target) > exact_iou(prog, target)
    # without the preference 2.5 is already a round value and stays
    out, _ = cleanup_program(prog, target, time_budget_ms=None)
    assert out[1].params["r"] == 2.5


def test_tidy_never_trades_accuracy():
    prog = [ext("XY", rect(0.01, 0, 40.01, 30), 0.0, 6.0)]
    target = mk.program_to_trimesh(prog)
    out, log = cleanup_program(prog, target, time_budget_ms=None)
    assert exact_iou(out, target) >= 1.0 - LOSSLESS_TOL


def test_open_target_uses_voxel_guard():
    from cadflash.track_a.voxelize import voxelize_mesh

    closed = mk.program_to_trimesh(IDEAL)
    open_mesh = trimesh.Trimesh(vertices=closed.vertices, faces=closed.faces[10:], process=False)
    assert mk.mesh_to_manifold(open_mesh) is None
    grid, origin, pitch = voxelize_mesh(closed, res=64)
    out, log = cleanup_program(DIRTY, open_mesh, voxel_ctx=(grid, origin, pitch), time_budget_ms=None)
    assert log["guard"] == "voxel"
    assert program_valid(out) is None
    assert len(out) <= len(DIRTY)


def test_invalid_program_returned_unchanged():
    bad = list(IDEAL) + [Action("extrude", {"plane": "XY", "profile": rect(0, 0, -1, 2), "z0": 0.0, "z1": 1.0,
                                             "mode": "add"})]
    target = mk.program_to_trimesh(IDEAL)
    out, log = cleanup_program(bad, target)
    assert out == bad
    assert log["changes"] and "not valid" in log["changes"][0]["note"]
    out, log = cleanup_program(IDEAL + [Action("fillet", {"step": 1, "r": 1.0})], target)  # fillet on a hole
    assert len(out) == 4 and "not valid" in log["changes"][0]["note"]


def test_not_a_program_and_no_target_never_raise():
    out, log = cleanup_program([{"no": "op"}], None)
    assert log["changes"] and out == [{"no": "op"}]
    out, log = cleanup_program(IDEAL, None)
    assert [a.key() for a in out] == [a.key() for a in IDEAL]
    out, log = cleanup_program([], mk.program_to_trimesh(IDEAL))
    assert out == []


def test_stage_failure_is_skipped_and_logged(monkeypatch):
    def boom(st):
        raise RuntimeError("boom")

    funcs = tuple((n, boom if n == "unify" else f) for n, f in simplify._STAGE_FUNCS)
    monkeypatch.setattr(simplify, "_STAGE_FUNCS", funcs)
    target = mk.program_to_trimesh(IDEAL)
    out, log = cleanup_program(DIRTY, target, time_budget_ms=None)
    assert program_valid(out) is None
    assert any(c["stage"] == "unify" and "skipped" in c["note"] for c in log["changes"])


def test_default_min_feature():
    assert simplify.default_min_feature([[0, 0, 0], [10, 10, 10]]) == 0.4
    assert simplify.default_min_feature([[0, 0, 0], [300, 400, 0]]) == pytest.approx(2.0)


# ---------------------------------------------------------------- pipeline parts

def _run_pipeline(mesh, tmp: Path):
    from cadflash.track_a.cli import run_mesh2cad

    tmp.mkdir(parents=True, exist_ok=True)
    mesh.export(str(tmp / "in.stl"))
    try:  # the raw loop output: no clean-up inside the pipeline, no STEP export
        res = run_mesh2cad(str(tmp / "in.stl"), str(tmp / "run"), step=False, cleanup=False)
    except TypeError:  # the M1 signature
        res = run_mesh2cad(str(tmp / "in.stl"), str(tmp / "run"))
    program = [Action.from_dict(a) if isinstance(a, dict) else a for a in res.get("program") or []]
    R = np.eye(3)
    f = tmp / "run" / "frame.json"
    if f.exists():
        R = np.asarray(json.loads(f.read_text(encoding="utf-8")).get("rotation", np.eye(3)), dtype=float)
    target = trimesh.Trimesh(vertices=np.asarray(mesh.vertices) @ R.T, faces=mesh.faces, process=False)
    return program, target


def _dirt(program, target):
    try:
        from cadflash.track_a.cleanliness import cleanliness_report
    except ImportError:
        return None
    return cleanliness_report(program, target)["dirt"]


@pytest.mark.parametrize("family", ["plate_holes", "plate_slot_rounded", "l_bracket", "stepped_block", "flange",
                                    "block_pocket_boss"])
def test_generated_families_guard(family, tmp_path):
    from cadflash.track_a.meshgen import make_mesh_sample

    budget = 1e-3
    for seed in range(8):
        smp = make_mesh_sample(seed, family, "clean")
        program, target = _run_pipeline(smp.mesh, tmp_path / f"{family}-{seed}")
        assert program, f"{family}-{seed}: the pipeline returned no program"
        out, log = cleanup_program(program, target, simplify_budget=budget, time_budget_ms=None)
        assert program_valid(out) is None
        assert len(out) <= len(program)
        before, after = exact_iou(program, target), exact_iou(out, target)
        assert after >= before - budget - 1e-9, (family, seed, before, after)  # the whole pass: one budget
        assert before < 0.97 or after >= 0.97 - 1e-12, (family, seed, before, after)
        d0, d1 = _dirt(program, target), _dirt(out, target)
        if d0 is not None:
            assert d1 <= d0, (family, seed, d0, d1)


def _ood_module():
    path = ROOT / "bench" / "bench_ood.py"
    if not path.exists():
        pytest.skip("bench/bench_ood.py is missing")
    spec = importlib.util.spec_from_file_location("_bench_ood_for_cleanup", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "bench"))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "bench"))
    return mod


def test_cross_drilled_block_probe(tmp_path):
    ood = _ood_module()
    build = getattr(ood, "cross_drilled_block", None)
    if build is None:  # bench_ood.py takes its parts from ood_parts_dev.PARTS
        build = next((p[2] for p in getattr(ood, "PARTS", []) if p[0] == "cross_drilled_block"), None)
    if build is None:
        pytest.skip("cross_drilled_block is not in bench_ood.py")
    mesh = mk.manifold_to_trimesh(build())
    program, target = _run_pipeline(mesh, tmp_path / "xdrill")
    out, log = cleanup_program(program, target, time_budget_ms=None)
    assert program_valid(out) is None
    assert len(out) <= 5, [a.to_dict() for a in out]
    assert exact_iou(out, target) >= 0.995


def test_time_budget_stops_evaluations():
    target = mk.program_to_trimesh(IDEAL)
    out, log = cleanup_program(DIRTY, target, time_budget_ms=0.0)
    assert program_valid(out) is None
    assert any(c["stage"] == "budget" for c in log["changes"])
    assert log["removed_small"] == []  # stage 4 needs evaluations
    # changes that need no evaluation still happen, and the final check still holds
    assert len(out) < len(DIRTY)
    assert exact_iou(out, target) >= exact_iou(DIRTY, target) - LOSSLESS_TOL


def test_guard_matches_the_kernel_on_through_holes():
    # a through hole after a cut and on a boss: the guard builds the same solid as the kernel
    prog = [ext("XY", rect(0, 0, 40, 30), 0.0, 6.0), ext("XY", rect(10, 0, 8, 8), 6.0, 14.0),
            ext("XY", rect(-10, 0, 10, 30), 3.0, 6.0, "cut"), hole(10, 0, 2), hole(-10, 0, 1.5)]
    target = mk.program_to_trimesh(IDEAL)
    g = simplify._Guard(target, None)
    for n in range(1, len(prog) + 1):
        assert g.iou(prog[:n]) == pytest.approx(exact_iou(prog[:n], target), abs=1e-9)


def test_unify_never_makes_a_sliver():
    # the cut's left face is 0.36 mm from the plate's right face; setting it to 20.0 would leave a
    # 0.64 mm wide cut, below min_feature: the IoU guard allows it, the dirt check does not
    prog = [ext("XY", rect(0, 0, 40, 40), 0.0, 10.0), ext("XY", rect(25, 0, 10, 10), 0.0, 10.0),
            ext("XY", rect(20.14, 0, 1.0, 1.0), 9.0, 10.0, "cut")]
    target = mk.program_to_trimesh(prog)
    mf = 0.75
    d_in = simplify._proxy_dirt(simplify._to_items(prog), mf)
    assert d_in == 2  # the cut's faces are near the plate's and the block's face at x = 20
    out, log = cleanup_program(prog, target, min_feature=mf, stages=("unify",), time_budget_ms=None)
    assert simplify._proxy_dirt(simplify._to_items(out), mf) <= d_in
    cut = [a for a in out if a.op == "extrude" and a.params["mode"] == "cut"]
    assert cut and cut[0].params["profile"]["w"] >= mf
    d0, d1 = _dirt(prog, target), _dirt(out, target)
    if d0 is not None:
        assert d1 <= d0


def test_polygon_faces_only_on_axis_parallel_edges():
    poly = {"type": "polygon", "points": [[0, 0], [10, 0], [10, 5], [3, 9], [0, 9]]}
    faces = simplify._faces([(0, ext("XY", poly, 0.0, 2.0))])
    xs = sorted(v for ax, v, _, k in faces if ax == 0)
    ys = sorted(v for ax, v, _, k in faces if ax == 1)
    assert xs == [0.0, 10.0]  # 3.0 is the end of a slanted edge, not a face
    assert ys == [0.0, 9.0]  # 5.0 likewise


@pytest.mark.parametrize("with_target", [True, False])
def test_windowed_screen_equals_full_replay(with_target):
    from cadflash.track_a.voxelize import voxelize_mesh

    target = mk.program_to_trimesh(IDEAL)
    prog = DIRTY + [Action("fillet", {"step": 0, "r": 3.0})]
    ctx = voxelize_mesh(target, res=64) if with_target else None
    sc = simplify._Screen(target, ctx, prog)
    items = simplify._to_items(prog)
    for iid, _ in items:
        new = simplify._remove_ids(items, [iid])
        if not any(simplify._is_add(a) for _, a in new):
            continue
        new_prog = simplify._emit(new)
        removed = simplify._removed_eff(items, [iid])
        assert sc.removal_loss(new_prog, prog, removed) == pytest.approx(sc.loss(new_prog, prog), abs=1e-12)
        full = int(np.count_nonzero(sc.grid(prog) ^ sc.grid(new_prog)))
        assert sc.removal_voxels(new_prog, prog, removed) == full
