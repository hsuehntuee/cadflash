"""Cleanliness report (decision 0025, contract K1): every defect on a hand-written program, the
clean case, and the region algebra checked against brute-force rebuilds with the kernel."""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("manifold3d")

from cadflash.core.dsl import Action  # noqa: E402
from cadflash.track_a.cleanliness import (  # noqa: E402
    _Program,
    _Region,
    _Target,
    cleanliness_report,
    default_min_feature,
    format_cleanliness,
    op_dimensions,
    polygon_min_width,
)
from cadflash.track_a.generator import FAMILIES, generate  # noqa: E402
from cadflash.track_a.mesh_kernel import program_to_manifold, program_to_trimesh  # noqa: E402

KEYS = {"redundant_ops", "tiny_ops", "sliver_ops", "near_coincident", "bodies", "bodies_extra", "sliver_faces",
        "n_ops", "n_params", "n_shared", "untidy_values", "min_feature_mm", "min_feature_used", "dirt", "clean", "ms"}


def ext(prof, z0, z1, mode="add", plane="XY"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def rect(cx, cy, w, h, **k):
    return {"type": "rect", "cx": cx, "cy": cy, "w": w, "h": h, **k}


def circle(cx, cy, r):
    return {"type": "circle", "cx": cx, "cy": cy, "r": r}


def hole(cx, cy, r, plane="XY", **k):
    return Action("hole", {"plane": plane, "cx": cx, "cy": cy, "r": r, **k})


def plate4():
    """80 x 50 x 6 plate with four 6 mm holes: the clean reference part."""
    return [ext(rect(0, 0, 80, 50), 0, 6)] + [hole(x, y, 3) for x in (-30, 30) for y in (-15, 15)]


def defects(r):
    return {k: r[k] for k in ("redundant_ops", "tiny_ops", "sliver_ops", "near_coincident", "bodies_extra")}


# ---------------------------------------------------------------- the five defects

@pytest.mark.parametrize("with_target", [False, True])
def test_plate_with_four_holes_is_clean(with_target):
    prog = plate4()
    r = cleanliness_report(prog, program_to_trimesh(prog) if with_target else None)
    assert KEYS <= set(r)
    assert r["clean"] is True and r["dirt"] == 0
    assert defects(r) == {"redundant_ops": [], "tiny_ops": [], "sliver_ops": [], "near_coincident": [],
                          "bodies_extra": 0}
    assert r["bodies"] == 1 and r["n_ops"] == 5
    assert r["min_feature_mm"] == pytest.approx(6.0)
    assert r["untidy_values"] == 0
    assert r["reference"] == ("target" if with_target else "self")
    if with_target:
        assert r["iou"] == pytest.approx(1.0)
    assert format_cleanliness(r).startswith("clean: yes, 5 operations")


@pytest.mark.parametrize("with_target", [False, True])
def test_duplicated_hole_is_one_redundant_op(with_target):
    prog = plate4() + [hole(30, 15, 3)]
    r = cleanliness_report(prog, program_to_trimesh(plate4()) if with_target else None)
    assert defects(r) == {"redundant_ops": [5], "tiny_ops": [], "sliver_ops": [], "near_coincident": [],
                          "bodies_extra": 0}
    assert r["clean"] is False and r["dirt"] == 1
    assert "1 redundant [5]" in format_cleanliness(r)


def test_extrude_0_1_mm_deep_is_a_sliver():
    prog = plate4() + [ext(rect(0, 0, 20, 20), 6, 6.1)]
    r = cleanliness_report(prog)
    assert r["sliver_ops"] == [5]
    assert r["min_feature_mm"] == pytest.approx(0.1)
    assert r["clean"] is False
    # its top face is 0.1 mm above the plate's: also a step nobody designed
    assert r["near_coincident"] == [[0, 5]]
    assert r["dirt"] == 2
    line = format_cleanliness(r)
    assert line.startswith("clean: no (") and "1 sliver [5]" in line and "near-coincident [0-5]" in line


def test_parallel_faces_0_05_mm_apart_are_near_coincident():
    # a block whose top is 0.05 mm above the plate's top, overlapping the plate
    prog = plate4() + [ext(rect(20, 0, 20, 20), 0, 6.05)]
    r = cleanliness_report(prog)
    assert r["near_coincident"] == [[0, 5]]
    assert r["sliver_ops"] == [] and r["redundant_ops"] == [] and r["bodies_extra"] == 0
    assert r["clean"] is False and r["dirt"] == 1


def test_faces_of_steps_that_do_not_overlap_are_not_paired():
    # two separate bosses whose tops differ by 0.1 mm but are 40 mm apart: not a defect
    prog = plate4() + [ext(circle(-10, 0, 4), 6, 10), ext(circle(10, 0, 4), 6, 10.1)]
    r = cleanliness_report(prog)
    assert r["near_coincident"] == []
    # exactly coplanar faces (a stack of slabs) are not near-coincident either
    stack = [ext(rect(0, 0, 40, 40), 0, 5), ext(rect(0, 0, 20, 20), 5, 10)]
    assert cleanliness_report(stack)["near_coincident"] == []


@pytest.mark.parametrize("with_target", [False, True])
def test_detached_second_body(with_target):
    prog = plate4() + [ext(rect(100, 0, 10, 10), 0, 6)]
    target = program_to_trimesh(prog) if with_target else None  # the input itself has two bodies?
    r = cleanliness_report(prog, None)
    assert r["bodies"] == 2 and r["bodies_extra"] == 1
    assert r["clean"] is False and r["dirt"] == 1
    assert "1 extra body" in format_cleanliness(r)
    if with_target:
        # the input has the same two bodies: not a defect
        r2 = cleanliness_report(prog, target)
        assert r2["bodies"] == 2 and r2["bodies_extra"] == 0
        # decision 0038: the target's own body count wins over input_bodies (convert passes 1)
        r3 = cleanliness_report(prog, target, input_bodies=1)
        assert r3["bodies_extra"] == 0 and r3["target_bodies"] == 2
    else:
        # without a target, input_bodies is the reference
        assert cleanliness_report(prog, None, input_bodies=2)["bodies_extra"] == 0


@pytest.mark.parametrize("with_target", [False, True])
def test_tiny_op(with_target):
    # 4 mm^3 on a 23,321 mm^3 part: 1.7e-4 of it, above the 1e-4 of "redundant", below the 2e-4
    # of "tiny"
    prog = plate4() + [ext(rect(0, 0, 2, 2), 6, 7)]
    r = cleanliness_report(prog, program_to_trimesh(prog) if with_target else None)
    assert r["tiny_ops"] == [5] and r["sliver_ops"] == [] and r["redundant_ops"] == []
    assert r["clean"] is False and r["dirt"] == 1
    # 1 mm^3 is below 1e-4 of the part: removing it leaves the solid unchanged, so it is redundant
    r1 = cleanliness_report(plate4() + [ext(rect(0, 0, 1, 1), 6, 7)])
    assert r1["redundant_ops"] == [5] and r1["tiny_ops"] == []


def test_redundant_against_the_target_but_not_against_itself():
    target = program_to_trimesh(plate4())
    # a block that sticks out of the target as much as it fills it adds nothing to the IoU
    prog = plate4() + [ext(rect(0, 40, 20, 40), 0, 6)]
    assert cleanliness_report(prog)["redundant_ops"] == []
    r = cleanliness_report(prog, target)
    assert r["redundant_ops"] == [5]
    # removing it improves the IoU, so the holes stay needed (judged against the better IoU)
    assert all(i not in r["redundant_ops"] for i in range(1, 5))


def test_overwritten_fillet_is_redundant():
    prog = [ext(rect(0, 0, 60, 40), 0, 5), Action("fillet", {"step": 0, "r": 3.0}),
            Action("fillet", {"step": 0, "r": 6.0})]
    r = cleanliness_report(prog)
    assert r["redundant_ops"] == [1]
    assert r["n_ops"] == 3


def test_fillet_that_rounds_is_needed_and_counted_as_a_dimension():
    prog = [ext(rect(0, 0, 60, 40), 0, 5), Action("fillet", {"step": 0, "r": 6.0})]
    r = cleanliness_report(prog, program_to_trimesh(prog))
    assert r["clean"] is True
    small = [ext(rect(0, 0, 60, 40), 0, 5), Action("fillet", {"step": 0, "r": 0.2})]
    assert cleanliness_report(small)["sliver_ops"] == [1]


def test_program_as_dicts_and_stop_steps():
    prog = [a.to_dict() for a in plate4()] + [{"op": "stop", "params": {}}]
    r = cleanliness_report(prog)
    assert r["clean"] and r["n_ops"] == 5


def test_empty_program_does_not_crash():
    r = cleanliness_report([])
    assert r["n_ops"] == 0 and r["bodies"] == 0 and r["dirt"] == 0
    assert r["min_feature_used"] == pytest.approx(0.4)


def test_result_mesh_gives_the_same_report():
    prog = plate4() + [hole(30, 15, 3), ext(rect(0, 0, 20, 20), 6, 6.1)]
    a = cleanliness_report(prog)
    b = cleanliness_report(prog, result_mesh=program_to_trimesh(prog))
    assert defects(a) == defects(b) and a["bodies"] == b["bodies"]
    assert b["mesh_source"] == "result_mesh" and a["mesh_source"].startswith("kernel_")


# ---------------------------------------------------------------- thresholds and helpers

def test_default_min_feature():
    assert default_min_feature([[0, 0, 0], [10, 10, 10]]) == pytest.approx(0.4)
    assert default_min_feature([[0, 0, 0], [300, 400, 0]]) == pytest.approx(2.0)
    r = cleanliness_report(plate4(), min_feature=7.0)
    assert r["min_feature_used"] == 7.0 and r["sliver_ops"] == [0, 1, 2, 3, 4]
    assert cleanliness_report(plate4(), min_feature=0)["sliver_ops"] == []


def test_polygon_min_width_and_dimensions():
    L = [[0, 0], [46, 0], [46, 6], [6, 6], [6, 60], [0, 60]]
    assert polygon_min_width(L) == pytest.approx(6.0)
    assert polygon_min_width([[0, 0], [10, 0], [10, 2], [0, 2]]) == pytest.approx(2.0)
    a = ext({"type": "polygon", "points": L}, 0, 30, plane="YZ")
    assert dict(op_dimensions(a)) == {"depth": 30, "width": pytest.approx(6.0)}
    assert dict(op_dimensions(hole(0, 0, 2, z0=1, z1=4))) == {"diameter": 4.0, "depth": 3.0}


def test_untidy_values_and_params():
    prog = [ext(rect(0, 0, 80.123, 50), 0, 6)] + [hole(x, y, 3) for x in (-30, 30) for y in (-15, 15)]
    r = cleanliness_report(prog)
    assert r["untidy_values"] == 1
    assert r["n_params"] >= 3 and r["n_shared"] >= 1


def test_format_lists_many_defects_briefly():
    r = {"clean": False, "redundant_ops": list(range(9)), "tiny_ops": [], "sliver_ops": [],
         "near_coincident": [], "bodies_extra": 2, "n_ops": 12, "n_params": 4, "n_shared": 0,
         "min_feature_mm": 1.25, "dirt": 11}
    line = format_cleanliness(r)
    assert "9 redundant [0, 1, 2, 3, 4, 5, ...]" in line and "2 extra bodies" in line
    assert line.endswith("12 operations, 4 parameters (0 shared), smallest feature 1.2 mm")


# ---------------------------------------------------------------- exactness of the region algebra

def _without(acts, i):
    out, removed, old_to_new = [], {i}, {}
    for j, a in enumerate(acts):
        if a.op == "fillet" and int(a.params["step"]) in removed:
            removed.add(j)
    for j, a in enumerate(acts):
        if j in removed:
            continue
        old_to_new[j] = len(out)
        if a.op == "fillet":
            a = Action("fillet", {**a.params, "step": old_to_new[int(a.params["step"])]})
        out.append(a)
    return out


@pytest.mark.parametrize("family", FAMILIES)
def test_effects_equal_brute_force_rebuilds(family):
    """The flipped region of every removable step has exactly the volume of the symmetric
    difference between the kernel solids with and without the step; the solid's volume and its
    overlap with a target come out exact as well."""
    for seed in (0, 1):
        prog = list(generate(seed, family).program)
        prog = prog + [prog[-1]]  # a duplicate too
        S = program_to_manifold(prog)
        V = S.volume()
        P = _Program(prog, 96)
        adds = [k for k, p in P.prisms.items() if p.mode == "add"]
        assert sum(P.last_cover(k).volume() for k in adds) == pytest.approx(V, rel=1e-9)
        T = _Target(P.m, S)
        assert sum(T.inter(P.last_cover(k)) for k in adds) == pytest.approx(V, rel=1e-9)
        for i, a in enumerate(prog):
            if a.op == "fillet" or i not in P.prisms:
                continue
            Si = program_to_manifold(_without(prog, i))
            sym = Si.volume() + V - 2.0 * (Si ^ S).volume()
            A = P.last_cover(i)
            pieces, sign = P.changed_region(A, i, None) if not A.empty() else ([], 1)
            e = sum(p.volume() for p in pieces)
            assert e == pytest.approx(sym, abs=1e-6 * V)
            assert sign * e == pytest.approx(Si.volume() - V, abs=1e-6 * V)


def test_region_falls_back_to_3d_for_round_prisms_on_other_axes():
    # a hole along z crossing a hole along x: neither can be written along the other's axis
    prog = [ext(rect(0, 0, 40, 40), 0, 40), hole(0, 0, 5), hole(0, 20, 5, plane="YZ")]
    P = _Program(prog, 96)
    region = P.last_cover(1)
    assert isinstance(region, _Region)
    cut = region.intersect(P.prisms[2])
    assert cut.solids  # the crossing went to 3D
    S = program_to_manifold(prog)
    for i in (1, 2):
        Si = program_to_manifold(_without(prog, i))
        sym = Si.volume() + S.volume() - 2 * (Si ^ S).volume()
        A = P.last_cover(i)
        pieces, _sign = P.changed_region(A, i, None)
        assert sum(p.volume() for p in pieces) == pytest.approx(sym, rel=1e-9)
    assert cleanliness_report(prog, program_to_trimesh(prog))["clean"]


def test_generated_parts_are_clean_against_their_own_mesh():
    for family in FAMILIES:
        prog = generate(3, family).program
        r = cleanliness_report(prog, program_to_trimesh(prog))
        assert r["clean"], (family, format_cleanliness(r))
        assert r["iou"] == pytest.approx(1.0, abs=1e-9)


def test_speed_on_a_12_operation_program():
    """Contract K1 budget is 60 ms median; the assertion is looser so that a loaded machine does
    not fail the suite (the measured figure is reported in docs/results/m2-A-bench.md)."""
    prog = plate4() + [hole(0, 0, 2), ext(rect(0, 0, 20, 10), 3, 6, "cut"), ext(circle(30, 0, 5), 6, 10),
                       hole(30, 0, 2), hole(-30, 0, 2), ext(rect(-20, 0, 8, 8), 6, 9), hole(-20, 0, 1.5)]
    assert len(prog) == 12
    cleanliness_report(prog)
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        r = cleanliness_report(prog)
        ts.append((time.perf_counter() - t) * 1000.0)
    assert r["clean"]
    assert statistics.median(ts) < 300.0
    assert np.isfinite(r["ms"])


# ---------------------------------------------------------------- M3: frozen counts, bounded cost

SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "cleanliness_snapshot.json"
BENCH = Path(__file__).resolve().parents[2] / "bench"


def _cases_module():
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    import cleanliness_cases

    return cleanliness_cases


@pytest.mark.parametrize("family", FAMILIES)
def test_counts_equal_the_snapshot_on_generated_clean_seeds(family):
    """The counts frozen before the report was made bounded (bench/bench_cleanliness.py
    --snapshot-write), on the generator programs of a_mesh_v2 clean seeds 0 to 7."""
    C = _cases_module()
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    rows = [e for e in snap["generated"] if e["family"] == family]
    assert sorted(e["seed"] for e in rows) == list(range(8))
    for e in rows:
        smp_prog = [a.to_dict() for a in generate(e["seed"], family).program]
        rep = cleanliness_report(smp_prog, program_to_trimesh(smp_prog))
        assert C.counts_equal(e["counts"], C.snapshot_counts(rep)) == [], (family, e["seed"])


def test_counts_equal_the_snapshot_on_out_of_family_dev_programs():
    C = _cases_module()
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert len(snap["ood"]) >= 40
    dirty = 0
    for e in snap["ood"]:
        tgt = C.ood_target(e["part"], e["variant"], np.asarray(e["rotation"]))
        rep = cleanliness_report(e["program"], tgt)
        assert C.counts_equal(e["counts"], C.snapshot_counts(rep)) == [], (e["part"], e["variant"])
        dirty += not rep["clean"]
    assert dirty >= 3  # the frozen set exercises the defect rules, not only clean programs


def test_report_imports_neither_trimesh_nor_scipy():
    """Inside convert these imports cost seconds on a cold machine (the 14.6 s report of M2)."""
    code = (
        "import sys, numpy as np\n"
        "from cadflash.core.dsl import Action\n"
        "from cadflash.track_a.cleanliness import cleanliness_report\n"
        "from cadflash.track_a.mesh_kernel import program_to_manifold\n"
        "from cadflash.track_a.stl_io import Mesh\n"
        "P = lambda pts, z0, z1, mode='add': Action('extrude', {'plane': 'XY', 'profile': {'type': 'polygon',"
        " 'points': pts}, 'z0': z0, 'z1': z1, 'mode': mode})\n"
        "prog = [P([[0,0],[40,0],[40,30],[20,30],[20,10],[0,10]], 0, 5),"
        " Action('hole', {'plane': 'XY', 'cx': 30, 'cy': 20, 'r': 3}),"
        " P([[50,0],[60,0],[60,5],[50,5]], 0, 5)]\n"
        "m = program_to_manifold(prog).to_mesh64()\n"
        "mesh = Mesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))\n"
        "for kw in ({}, {'result_mesh': mesh}):\n"
        "    r = cleanliness_report(prog, mesh, **kw)\n"
        "    assert r['bodies'] == 2 and r['bodies_extra'] == 0, r\n"
        "r = cleanliness_report(prog)\n"
        "assert r['bodies_extra'] == 1, r\n"
        "print(sorted(m for m in ('trimesh', 'scipy') if m in sys.modules))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.strip().splitlines()[-1] == "[]"


def test_deadline_truncates_and_never_claims_clean():
    prog = plate4() + [hole(-30, -15, 3), ext(rect(0, 0, 10, 10), 6, 6.1)]
    target = program_to_trimesh(prog)
    full = cleanliness_report(prog, target)
    assert full["truncated"] is False and full["steps_judged"] == 7
    assert cleanliness_report(prog, target, deadline=time.perf_counter() + 600.0)["dirt"] == full["dirt"]
    past = cleanliness_report(prog, target, deadline=time.perf_counter() - 1.0)
    assert past["truncated"] is True and past["clean"] is False and past["steps_judged"] == 0
    assert past["redundant_ops"] == [] and past["sliver_ops"] == full["sliver_ops"]
    clean_prog = plate4()
    past = cleanliness_report(clean_prog, program_to_trimesh(clean_prog), deadline=time.perf_counter() - 1.0)
    assert past["dirt"] == 0 and past["clean"] is False  # nothing found, but not checked either


def test_edge_components_of_a_triangle_soup():
    from cadflash.track_a.cleanliness import _edge_components

    a = program_to_trimesh([ext(rect(0, 0, 10, 10), 0, 5)])
    b = program_to_trimesh([ext(rect(30, 0, 10, 10), 0, 5)])
    v = np.concatenate([a.vertices, b.vertices])
    f = np.concatenate([a.faces, b.faces + len(a.vertices)])
    soup = v[f].reshape(-1, 3)  # every triangle with its own vertices, as in an STL file

    class M:
        vertices = soup
        faces = np.arange(len(soup)).reshape(-1, 3)

    assert _edge_components(M) == 2
    M.faces = M.faces[:-1]  # an open surface is still two pieces
    assert _edge_components(M) == 2


def test_hull_and_width_without_scipy():
    from cadflash.track_a.cleanliness import _hull

    sq = [[0, 0], [2, 0], [4, 0], [4, 3], [0, 3], [1, 1]]
    h = _hull(sq)
    assert sorted(map(tuple, h.tolist())) == [(0.0, 0.0), (0.0, 3.0), (4.0, 0.0), (4.0, 3.0)]
    assert polygon_min_width([[0, 0], [4, 0], [4, 3], [0, 3]]) == pytest.approx(3.0)
    assert polygon_min_width([[0, 0], [1, 1], [2, 2]]) == 0.0  # collinear
    # an L: arms 2 thick
    assert polygon_min_width([[0, 0], [10, 0], [10, 2], [2, 2], [2, 10], [0, 10]]) == pytest.approx(2.0)
