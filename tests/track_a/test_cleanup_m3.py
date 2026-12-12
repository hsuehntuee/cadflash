"""Clean-up pass, M3 additions (plan-m3 package E): deadline, kernel safety, extra bodies,
near-coincident faces, the guard's budget, shorter parameter tables."""
from __future__ import annotations

import time

import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.track_a import simplify
from cadflash.track_a.simplify import cleanup_program, program_valid

mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
if not mk.HAVE_MANIFOLD:  # pragma: no cover
    pytest.skip("manifold3d is not installed", allow_module_level=True)
pytest.importorskip("trimesh")


def ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def rect(cx, cy, w, h):
    return {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h}


def hole(cx, cy, r, z0=None, z1=None, plane="XY"):
    p = {"plane": plane, "cx": cx, "cy": cy, "r": r}
    if z0 is not None:
        p["z0"], p["z1"] = z0, z1
    return Action("hole", p)


def iou(program, mesh) -> float:
    return mk.volume_iou(mk.program_to_manifold(program), mk.mesh_to_manifold(mesh))


def bodies(program) -> int:
    return len(mk.program_to_manifold(program).decompose())


IDEAL = [ext("XY", rect(30, 20, 60, 40), 0.0, 10.0), hole(15, 20, 4), hole(45, 20, 3, 5.0, 10.0)]
DIRTY = [
    ext("XY", rect(30, 20, 60, 40), 0.0, 5.0),
    ext("XY", rect(30, 20, 60, 40), 5.05, 10.0),  # 0.05 mm above slab 0: near-coincident faces
    hole(15, 20, 4, -1.0, 5.0),
    hole(15, 20, 4, 5.0, 11.0),
    hole(45, 20, 3, 5.0, 10.0),
    ext("XY", rect(50, 35, 5, 5), 10.0, 10.1),  # a sliver
]


# ---------------------------------------------------------------- deadline (contract K18)

def test_deadline_in_the_past_returns_the_input_and_flags_it():
    target = mk.program_to_trimesh(IDEAL)
    out, log = cleanup_program(DIRTY, target, deadline=time.perf_counter() - 1.0)
    assert program_valid(out) is None
    assert log["deadline"] is True
    assert [a.to_dict() for a in out] == [a.to_dict() for a in DIRTY]
    # equal in solid to its input (within the guard: here identical)
    assert iou(out, target) == pytest.approx(iou(DIRTY, target), abs=1e-12)
    assert any(c["stage"] == "budget" for c in log["changes"])


def test_tight_deadline_returns_a_valid_program_within_the_guard():
    target = mk.program_to_trimesh(IDEAL)
    t0 = time.perf_counter()
    out, log = cleanup_program(DIRTY, target, deadline=t0 + 0.002, max_evals=None)
    assert program_valid(out) is None
    assert log["deadline"] is True
    assert iou(out, target) >= iou(DIRTY, target) - 1e-3 - 1e-9


def test_no_deadline_flag_when_there_is_time():
    target = mk.program_to_trimesh(IDEAL)
    out, log = cleanup_program(IDEAL, target, deadline=time.perf_counter() + 60.0)
    assert log["deadline"] is False
    assert [a.to_dict() for a in out] == [a.to_dict() for a in IDEAL]


def test_automatic_work_budget_follows_program_length_and_dirt():
    # M4 (contract K21): the clean-up's own budget is a count of guard work, not milliseconds
    assert simplify.auto_eval_budget(1) <= simplify.auto_eval_budget(10) < simplify.auto_eval_budget(40)
    assert simplify.auto_eval_budget(10) < simplify.auto_eval_budget(10, dirt=3)
    assert simplify.auto_eval_budget(10_000) == simplify.EVAL_BUDGET_MAX
    assert isinstance(simplify.auto_eval_budget(7, dirt=1), int)
    target = mk.program_to_trimesh(IDEAL)
    _, log = cleanup_program(DIRTY, target)
    dirt = simplify._proxy_dirt(simplify._to_items(DIRTY), simplify.default_min_feature(target.bounds))
    assert dirt >= 2  # the near slab faces and the sliver
    assert log["budget_evals"] == simplify.auto_eval_budget(len(DIRTY), dirt)
    assert log["budget_ms"] is None  # no time limit of its own
    _, log = cleanup_program(IDEAL, target)
    assert log["budget_evals"] == simplify.auto_eval_budget(len(IDEAL))
    _, log = cleanup_program(DIRTY, target, max_evals=None)
    assert log["budget_evals"] is None


def test_work_budget_stops_evaluations_and_says_so():
    target = mk.program_to_trimesh(IDEAL)
    out, log = cleanup_program(DIRTY, target, max_evals=0)
    assert program_valid(out) is None
    assert log["by"] == "work" and log["deadline"] is False
    assert any(c["stage"] == "budget" and "work budget" in c["note"] for c in log["changes"])
    assert log["removed_small"] == []  # removing needs evaluations
    assert iou(out, target) >= iou(DIRTY, target) - 1e-3 - 1e-9


def test_same_work_budget_same_result_whatever_the_clock(monkeypatch):
    # the clean-up's choices do not read the clock: a clock three times slower gives the same program
    target = mk.program_to_trimesh(IDEAL)
    ref, log_ref = cleanup_program(DIRTY, target)
    real = time.perf_counter
    t0 = real()
    monkeypatch.setattr(time, "perf_counter", lambda: t0 + 3.0 * (real() - t0))
    slow, log_slow = cleanup_program(DIRTY, target)
    monkeypatch.setattr(time, "perf_counter", real)
    assert [a.to_dict() for a in slow] == [a.to_dict() for a in ref]
    assert log_slow["work"] == log_ref["work"] and log_slow["by"] == log_ref["by"] != "clock"


# ---------------------------------------------------------------- kernel safety (contract K19)

def _invalid_solid():
    import numpy as np

    m = mk._require()
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    f = np.array([[0, 1, 2]], dtype=np.uint32)
    s = m.Manifold(m.Mesh(vert_properties=v, tri_verts=f))
    assert "NoError" not in str(s.status())
    return s


def test_solid_ok_and_checked_booleans():
    m = mk._require()
    good = m.Manifold.cube([1.0, 1.0, 1.0])
    assert simplify.solid_ok(good)
    assert not simplify.solid_ok(None)
    assert not simplify.solid_ok(_invalid_solid())
    assert simplify._checked(lambda: (good ^ good).volume(), good, good) == pytest.approx(1.0)
    empty = m.Manifold()
    assert simplify._checked(lambda: (good ^ empty).volume(), good, empty) == 0.0  # empty is allowed
    for bad in (None, _invalid_solid()):
        with pytest.raises(simplify._KernelSkip):
            simplify._checked(lambda: (good ^ bad).volume(), good, bad)


@pytest.mark.parametrize("kind", ["none", "empty", "invalid"])
@pytest.mark.parametrize("stage", ["bodies", "unify", "drop"])
def test_bad_solids_skip_the_stage_with_a_note(monkeypatch, kind, stage):
    """A missing, empty or invalid solid never reaches a native boolean: the stage that needs it is
    skipped with a note, the pass does not raise and returns a valid program."""
    m = mk._require()
    make = {"none": lambda: None, "empty": m.Manifold, "invalid": _invalid_solid}[kind]
    monkeypatch.setattr(simplify._Guard, "solid", lambda self, program: make())
    target = mk.program_to_trimesh(IDEAL)
    # near faces, a body far away, and a duplicate the drop stage evaluates
    prog = DIRTY[:2] + [ext("XY", rect(90, 20, 5, 5), 0.0, 5.0), DIRTY[0]]
    out, log = cleanup_program(prog, target, stages=(stage,), max_evals=None)
    assert program_valid(out) is None
    assert [a.to_dict() for a in out] == [a.to_dict() for a in prog]
    notes = [c for c in log["changes"] if c["stage"] in (stage, "guard")]
    assert notes and any("skipped" in c["note"] for c in notes), log["changes"]


def test_invalid_target_falls_back_to_the_voxel_guard():
    import numpy as np
    import trimesh

    from cadflash.track_a.voxelize import voxelize_mesh

    good = mk.program_to_trimesh(IDEAL)
    ctx = voxelize_mesh(good, res=48)
    torn = trimesh.Trimesh(vertices=np.asarray(good.vertices), faces=np.asarray(good.faces)[:-10], process=False)
    out, log = cleanup_program(DIRTY, torn, voxel_ctx=ctx, max_evals=None)
    assert log["guard"] == "voxel"
    assert program_valid(out) is None


# ---------------------------------------------------------------- extra bodies (decision 0038)

def test_body_on_a_hair_gap_is_joined():
    # a block standing 1e-4 mm above the plate is a body of its own; the target is one body
    plate = ext("XY", rect(30, 20, 60, 40), 0.0, 5.0)
    block = ext("XY", rect(15, 20, 10, 10), 5.0001, 15.0)
    target = mk.program_to_trimesh([plate, ext("XY", rect(15, 20, 10, 10), 5.0, 15.0)])
    prog = [plate, block]
    assert bodies(prog) == 2
    out, log = cleanup_program(prog, target, max_evals=None, stages=("bodies",))
    assert bodies(out) == 1
    assert any(c["stage"] == "bodies" and "joined" in c["note"] for c in log["changes"])
    assert iou(out, target) >= iou(prog, target) - 1e-3
    assert log["bodies_after"] == 1 and log["target_bodies"] == 1
    out, log = cleanup_program(prog, target, max_evals=None)  # the whole pass: unify closes the gap
    assert bodies(out) == 1 and log["bodies_after"] == 1


def test_stray_body_is_removed():
    target = mk.program_to_trimesh(IDEAL)
    prog = IDEAL + [ext("XY", rect(90, 20, 4, 4), 0.0, 4.0)]  # material the target does not have
    out, log = cleanup_program(prog, target, max_evals=None, stages=("bodies",))
    assert bodies(out) == 1
    assert len(out) == len(IDEAL)
    assert iou(out, target) > iou(prog, target)


def test_a_body_the_target_has_is_kept():
    two = [ext("XY", rect(0, 0, 30, 20), 0.0, 4.0), ext("XY", rect(50, 0, 20, 20), 0.0, 6.0)]
    target = mk.program_to_trimesh(two)
    out, log = cleanup_program(two, target, max_evals=None)
    assert bodies(out) == 2
    assert [a.to_dict() for a in out] == [a.to_dict() for a in two]
    assert log["target_bodies"] == 2


def test_cut_remnant_is_removed_by_lengthening_the_cut():
    # a slot cut that stops 0.3 mm short of the plate's end leaves a thin island the target lacks
    plate = ext("XY", rect(30, 20, 60, 40), 0.0, 5.0)
    slot_full = ext("XY", rect(30, 20, 60.0, 2.0), 0.0, 5.0, "cut")  # the true slot splits the plate
    target = mk.program_to_trimesh([plate, slot_full, ext("XY", rect(30, 30.5, 60, 19), 0.0, 5.0, "cut")])
    assert len(mk.mesh_to_manifold(target).decompose()) == 1
    short = ext("XY", rect(30, 20, 60.0, 2.0), 0.0, 5.0, "cut")
    upper = ext("XY", rect(30, 30.65, 60, 18.7), 0.0, 5.0, "cut")  # leaves a 0.3 mm strip at the top
    prog = [plate, short, upper]
    assert bodies(prog) == 2
    out, log = cleanup_program(prog, target, max_evals=None)
    assert bodies(out) == 1
    assert iou(out, target) >= iou(prog, target) - 1e-3


# ---------------------------------------------------------------- near-coincident faces

def test_near_faces_unified_on_a_bound_or_an_evaluation():
    target = mk.program_to_trimesh(IDEAL)
    out, log = cleanup_program(DIRTY[:5], target, max_evals=None, stages=("merge", "unify"))
    mf = log["min_feature"]
    assert simplify._near_clusters(simplify._to_items(out), mf) == []
    assert any(c["stage"] == "unify" for c in log["changes"])


def test_bound_is_an_upper_bound_of_the_loss():
    target = mk.program_to_trimesh(IDEAL)
    g = simplify._Guard(target, None)
    a = ext("XY", rect(30, 20, 60, 40), 0.0, 10.0)
    for z1 in (10.05, 9.9, 9.5):
        b = ext("XY", rect(30, 20, 60, 40), 0.0, z1)
        bound = g.bound([a], [b])
        loss = g.iou([a]) - g.iou([b])
        assert bound is not None and loss <= bound + 1e-12
    assert g.bound([hole(15, 20, 4)], [hole(15, 20, 4.1)]) is None  # through holes are not bounded


# ---------------------------------------------------------------- the guard's budget

def test_cap_keeps_a_success_a_success():
    target = mk.program_to_trimesh(IDEAL)
    g = simplify._Guard(target, None)
    st = simplify._State([], g, None, 0.4, 1e-3, None, None, {"changes": [], "removed_small": []})
    st.base = 0.9704
    assert st.cap() == pytest.approx(4e-4 - simplify.WRITE_MARGIN)
    assert not st._fits(4e-4, True)
    st.base = 0.95
    assert st.cap() == pytest.approx(1e-3 - simplify.WRITE_MARGIN)
    assert st._fits(9e-4, True) and not st._fits(9e-4, False)  # the lossless stages keep their 1e-4


@pytest.mark.parametrize("budget", [0.0, 1e-3])
def test_whole_pass_stays_within_the_budget(budget):
    target = mk.program_to_trimesh(IDEAL)
    before = iou(DIRTY, target)
    out, log = cleanup_program(DIRTY, target, simplify_budget=budget, max_evals=None)
    assert iou(out, target) >= before - budget - 1e-9
    if log["iou_before"] is not None:
        assert log["iou_before"] - log["iou_after"] <= budget + 1e-9


# ---------------------------------------------------------------- parameter tables (decision 0027)

def test_param_table_reproduces_generated_solids_exactly():
    from cadflash.track_a.annotate import annotate
    from cadflash.track_a.generator import FAMILIES, generate
    from cadflash.track_a.params import apply_params, build_param_table

    n = 0
    for fam in FAMILIES:
        for seed in range(8):
            prog = generate(seed, fam).program
            for table in (build_param_table(prog), build_param_table(prog, annotate(prog))):
                out = apply_params(prog, table)
                v0 = float(mk.program_to_manifold(prog).volume())
                v1 = float(mk.program_to_manifold(out).volume())
                assert abs(v1 - v0) <= 1e-9 * max(v0, 1.0), (fam, seed, v0, v1)
            n += 1
    assert n == 48


def test_faces_that_coincide_follow_and_cost_no_parameter():
    from cadflash.track_a.params import apply_params, build_param_table

    plate = ext("XY", rect(0, 0, 80, 50), 0.0, 6.0)
    rib = ext("XY", rect(35, 0, 10, 50), 6.0, 16.0)  # flush with the plate's right edge, full depth
    boss = ext("XY", rect(-20, 0, 10, 10), 6.0, 16.0)  # same height as the rib, free position
    prog = [plate, rib, boss]
    table = build_param_table(prog)
    names = {p["name"]: p for p in table["params"]}
    assert not any(n.startswith("boss_1_y") for n in names)  # the rib spans the plate: no y parameter
    assert "boss_1_x" not in names  # the rib's right edge is the plate's: only its width is free
    height = [p for p in table["params"] if p["kind"] == "depth" and p["value"] == 10.0]
    assert len(height) == 1  # the boss's top is on the rib's top face: one height for both
    out = apply_params(prog, table, {"plate_size_x": 90.0})
    assert out[1].params["profile"]["cx"] + out[1].params["profile"]["w"] / 2 == pytest.approx(45.0)
    out = apply_params(prog, table, {height[0]["name"]: 12.0})
    assert out[1].params["z1"] == pytest.approx(18.0) and out[2].params["z1"] == pytest.approx(18.0)


def test_slanted_polygon_vertices_stay_literal():
    from cadflash.track_a.params import apply_params, build_param_table

    poly = {"type": "polygon", "points": [[0, 0], [40, 0], [40, 10], [25, 30], [0, 30]]}
    prog = [ext("XY", poly, 0.0, 5.0)]
    table = build_param_table(prog)
    lengths = [p for p in table["params"] if p["kind"] == "length"]
    assert len(lengths) == 2  # the faces x = 40 and y = 30; x = 25 and y = 10 end slanted edges
    out = apply_params(prog, table)
    assert out[0].to_dict() == prog[0].to_dict()


# ---------------------------------------------------------------- local evaluation of the guard

def _poly(points, z0, z1, mode="add", plane="XY"):
    return Action("extrude", {"plane": plane, "profile": {"type": "polygon", "points": points},
                              "z0": z0, "z1": z1, "mode": mode})


LOCAL_BASE = [
    ext("XY", rect(30, 20, 60, 40), 0.0, 10.0),
    _poly([[0, 0], [20, 0], [20, 15], [5, 25], [0, 15]], 10.0, 14.0),
    ext("XZ", rect(50, 12, 10, 4), -40.0, 0.0, "cut"),
    hole(45, 20, 3),  # through-all: spans the extent of every addition
    hole(15, 30, 2, 6.0, 10.0),
    ext("XY", rect(50, 30, 8, 8), 10.0, 13.0),
]


@pytest.mark.parametrize("k, change", [
    (0, {"z1": 10.3}),                       # a cap
    (5, {"profile": rect(50.2, 30, 8.4, 8)}),  # rect sides
    (1, {"profile": {"type": "polygon", "points": [[0, 0], [20, 0], [20, 15], [5.3, 25.2], [0, 15]]}}),  # a vertex
    (2, {"z0": -41.0, "z1": 0.5}),            # both caps of a cut
    (4, {"r": 2.5}),                          # a hole: whole boxes
])
def test_local_evaluation_equals_the_whole_boolean(k, change):
    target = mk.program_to_trimesh([ext("XY", rect(30, 20, 60, 40), 0.0, 12.0)])
    g = simplify._Guard(target, None)
    ref = list(LOCAL_BASE)
    new = list(ref)
    new[k] = Action(ref[k].op, {**ref[k].params, **change})
    g.iou(ref)  # known values of the reference
    box = simplify._change_box(simplify._to_items(ref), simplify._to_items(new))
    assert box is not None
    parts = g._local_parts(new, ref, box)
    full = simplify._Guard(target, None)
    s = mk.program_to_manifold(new)
    vi, vs = float((s ^ full.target_solid()).volume()), float(s.volume())
    if parts is not None:  # None only when the box is too large to save anything
        assert parts[0] == pytest.approx(vi, rel=1e-9, abs=1e-6)
        assert parts[1] == pytest.approx(vs, rel=1e-9, abs=1e-6)
    assert g.iou(new, ref, box) == pytest.approx(mk.volume_iou(s, full.target_solid()), abs=1e-9)


def test_change_box_refuses_a_reordering():
    items = simplify._to_items(LOCAL_BASE)
    swapped = [items[1], items[0]] + items[2:]
    assert simplify._change_box(items, swapped) is None
    lo, hi = simplify._change_box(items, list(items))
    assert np.all(lo > hi)  # nothing changed: an empty box


def test_written_bodies_ignores_zero_thickness_shells():
    target = mk.program_to_trimesh(IDEAL)
    g = simplify._Guard(target, None)
    assert g.written_bodies(IDEAL) == 1
    two = IDEAL + [ext("XY", rect(90, 20, 4, 4), 0.0, 4.0)]
    assert g.written_bodies(two) == 2
    assert len(g.components(two)) == 2


def test_batched_unify_takes_many_clusters_in_one_change():
    # bosses standing 0.05 mm above the plate (one cluster along z) and a rib whose side is 0.05 mm
    # past the plate's (one cluster along x): one change sets both
    plate = ext("XY", rect(50, 50, 100, 100), 0.0, 10.0)
    bosses = [ext("XY", rect(15 + 23 * i, 50, 8, 8), 10.05, 20.0) for i in range(3)]
    rib = ext("XY", rect(95.025, 50, 10.05, 100), 10.0, 14.0)
    truth = [plate] + [ext("XY", rect(15 + 23 * i, 50, 8, 8), 10.0, 20.0) for i in range(3)] + \
        [ext("XY", rect(95, 50, 10, 100), 10.0, 14.0)]
    target = mk.program_to_trimesh(truth)
    prog = [plate] + bosses + [rib]
    assert len(simplify._near_clusters(simplify._to_items(prog), 0.58)) >= 2
    out, log = cleanup_program(prog, target, max_evals=None, stages=("unify",))
    assert simplify._near_clusters(simplify._to_items(out), log["min_feature"]) == []
    assert any("groups of near faces" in c["note"] for c in log["changes"])
    assert iou(out, target) >= iou(prog, target)


# ---------------------------------------------------------------- faces as a program file writes them

@pytest.mark.parametrize("lo, hi, keep_lo, keep_hi", [
    (35.14825, 38.3605, False, True), (35.1482, 38.3605, True, True), (0.0, 3.2123, True, False), (1.0, 2.0, True, True),
])
def test_rect_sides_survive_rounding(lo, hi, keep_lo, keep_hi):
    c, w = simplify._rect_side_values(lo, hi, keep_lo, keep_hi)
    assert round(c, 4) == c and round(w, 4) == w  # written unchanged
    a, b = c - w / 2, c + w / 2
    assert abs(a - round(a, 4)) < 1e-9 and abs(b - round(b, 4)) < 1e-9  # both sides on the grid
    if keep_hi:
        assert b == pytest.approx(round(hi, 4), abs=1e-9)
    elif keep_lo:
        assert a == pytest.approx(round(lo, 4), abs=1e-9)
    assert a <= round(lo, 4) + 1e-9 and b >= round(hi, 4) - 1e-9 or keep_lo and keep_hi  # grows, never opens a gap


def test_touching_additions_are_not_made():
    a = ext("XY", rect(0, 0, 20, 20), 0.0, 5.0)
    b = ext("XY", rect(0, 0, 10, 10), 4.99995, 9.0)  # overlaps a by 5e-5
    items = simplify._to_items([a, b])
    touching = simplify._to_items([a, ext("XY", rect(0, 0, 10, 10), 5.0, 9.0)])
    assert simplify._makes_touch(items, touching, [1])
    deeper = simplify._to_items([a, ext("XY", rect(0, 0, 10, 10), 4.0, 9.0)])
    assert not simplify._makes_touch(items, deeper, [1])


def test_overlap_by_a_hair_moves_through_the_other_addition():
    plate = ext("XY", rect(0, 0, 40, 40), 0.0, 5.0)
    boss = ext("XY", rect(0, 0, 10, 10), 4.99995, 12.0)  # a near pair with the plate's top
    target = mk.program_to_trimesh([plate, ext("XY", rect(0, 0, 10, 10), 5.0, 12.0)])
    prog = [plate, boss]
    out, log = cleanup_program(prog, target, max_evals=None, stages=("unify",))
    assert bodies(out) == 1
    assert simplify._near_clusters(simplify._to_items(out), log["min_feature"]) == []
    assert iou(out, target) >= iou(prog, target) - 1e-9


def test_nearly_identical_polygons_share_their_vertices():
    pts = [[0, 0], [30, 0], [30, 10], [12, 25], [0, 25]]
    a = _poly(pts, 0.0, 6.0)
    b = _poly([[0, 0], [30, 0], [30.0004, 10.0003], [12.0002, 24.9998], [0, 25]], 6.0, 9.0)
    target = mk.program_to_trimesh([a, _poly(pts, 6.0, 9.0)])
    out, log = cleanup_program([a, b], target, max_evals=None, stages=("unify",))
    assert any("nearly identical profile" in c["note"] for c in log["changes"])
    # the two slabs now have one profile and touch: unify's merge makes them one extrusion
    assert len(out) == 1 and out[0].params["profile"]["points"] == [[float(x), float(y)] for x, y in pts]
    assert (out[0].params["z0"], out[0].params["z1"]) == (0.0, 9.0)
    assert iou(out, target) == pytest.approx(1.0)


# ---- the written-result check without trimesh (decision 0043: cold start)
def _stl_bytes(v, f) -> bytes:
    rec = np.zeros(len(f), dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = v[f]
    return b" " * 80 + np.uint32(len(f)).tobytes() + rec.tobytes()


def test_stl_readback_matches_trimesh_load():
    import io

    import trimesh

    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d not installed")
    programs = [
        [ext("XY", rect(0, 0, 40, 30), 0, 10), hole(5, 5, 4)],
        # two additions whose faces coincide exactly, and a second body that only touches along an edge
        [ext("XY", rect(0, 0, 40, 30), 0, 10), ext("XY", rect(0, 0, 20, 30), 10, 16),
         ext("XY", rect(30, 0, 20, 30), 10, 13)],
        [ext("XY", rect(0, 0, 20.0000004, 20), 0, 5.0000003), ext("XY", rect(20, 20, 20, 20), 0, 5)],
    ]
    for prog in programs:
        s = mk.program_to_manifold(prog)
        mesh = s.to_mesh64()
        v = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
        f = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
        ours = simplify._stl_readback(v, f)
        theirs = trimesh.load(io.BytesIO(_stl_bytes(v, f)), file_type="stl", force="mesh")
        assert len(ours.vertices) == len(theirs.vertices)
        assert len(ours.faces) == len(theirs.faces)
        a, b = mk.mesh_to_manifold(ours), mk.mesh_to_manifold(theirs)
        assert (a is None) == (b is None)
        if a is not None:
            assert abs(float(a.volume()) - float(b.volume())) <= 1e-9 * max(1.0, abs(float(b.volume())))
            assert len(a.decompose()) == len(b.decompose())


def test_cleanup_does_not_import_trimesh():
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from cadflash.core.dsl import Action\n"
        "from cadflash.track_a.simplify import cleanup_program\n"
        "from cadflash.track_a import mesh_kernel as mk\n"
        "rect = lambda w, h: {'type': 'rect', 'cx': 0.0, 'cy': 0.0, 'w': w, 'h': h}\n"
        "ext = lambda p, z0, z1: Action('extrude', {'plane': 'XY', 'profile': p, 'z0': z0, 'z1': z1, 'mode': 'add'})\n"
        "prog = [ext(rect(40.0, 30.0), 0.0, 10.0), ext(rect(20.0, 30.0), 10.0005, 16.0)]\n"
        "target = mk.program_to_manifold([ext(rect(40.0, 30.0), 0.0, 10.0), ext(rect(20.0, 30.0), 10.0, 16.0)])\n"
        "before = 'trimesh' in sys.modules\n"
        "cleanup_program(prog, target)\n"
        "print('TRIMESH', before, 'trimesh' in sys.modules)\n"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "TRIMESH False False" in p.stdout, p.stdout
