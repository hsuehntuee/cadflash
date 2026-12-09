"""Verified STEP (decision 0031): the generated model.py is executed with CadQuery for every
operation and profile kind and for the six generator families (seeds 0-7), with and without a
parameter table; the result must be one valid solid, the STEP file must read back, and its volume
must be within 0.1% of the manifold3d kernel at 256 segments per circle."""
import importlib.util
import math
from pathlib import Path

import pytest

cq = pytest.importorskip("cadquery")
pytest.importorskip("manifold3d")

from cadflash.track_a.codegen_cq import program_to_cadquery  # noqa: E402
from cadflash.track_a.export import export_program, export_step, run_cadquery_script  # noqa: E402
from cadflash.track_a.mesh_kernel import program_to_manifold, volume_iou  # noqa: E402

pytestmark = pytest.mark.cad

STEP_REL_TOL = 1e-3


def _shared():
    spec = importlib.util.spec_from_file_location("_cadflash_export_m2_shared", Path(__file__).with_name("test_export_m2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _shared()
GEN = S.generator_programs(range(8))


def kernel_volume(program) -> float:
    return float(program_to_manifold(program, segments=256).volume())


def step_volume(program, tmp_path: Path, params=None, script=None) -> float:
    """Run the script, check it is one valid solid, write STEP, read it back; returns its volume."""
    script = script or program_to_cadquery(program, version="test", params=params)
    result = run_cadquery_script(script)
    solids = result.solids().vals()
    assert len(solids) == 1, f"{len(solids)} solids"
    assert solids[0].isValid()
    path = tmp_path / "model.step"
    cq.exporters.export(result, str(path))
    back = cq.importers.importStep(str(path)).solids().vals()
    assert len(back) == 1 and back[0].isValid()
    return float(back[0].Volume())


def rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


@pytest.mark.parametrize("name", sorted(S.OP_CASES))
def test_step_matches_kernel_on_every_op_kind(name, tmp_path):
    prog = S.OP_CASES[name]
    assert rel(step_volume(prog, tmp_path), kernel_volume(prog)) <= STEP_REL_TOL


@pytest.mark.parametrize("name", sorted(GEN))
def test_step_matches_kernel_on_generator_samples(name, tmp_path):
    prog = GEN[name]
    assert rel(step_volume(prog, tmp_path), kernel_volume(prog)) <= STEP_REL_TOL


@pytest.mark.parametrize("name", sorted(GEN)[::3] + sorted(S.OP_CASES)[::2])
def test_step_with_a_parameter_table(name, tmp_path):
    prog = GEN.get(name) or S.OP_CASES[name]
    table = S.make_table(prog)
    assert rel(step_volume(prog, tmp_path, params=table), kernel_volume(prog)) <= STEP_REL_TOL


@pytest.mark.parametrize("name", ["flange-0", "flange-3", "l_bracket-1", "plate_slot_rounded-2", "block_pocket_boss-0",
                                  "polygon_fillet_cut", "rect_add_xz_yz"])
def test_editing_a_parameter_line_matches_the_edited_program(name, tmp_path):
    """Changing one parameter line of model.py changes the part exactly as applying the table
    with that value does (volume within 0.1%)."""
    prog = GEN.get(name) or S.OP_CASES[name]
    table = S.make_table(prog)
    src = program_to_cadquery(prog, version="test", params=table)
    shared = [p for p in table["params"] if p["shared"]]
    chosen = (shared + [p for p in table["params"] if not p["shared"]])[:3]
    for prm in chosen:
        new = prm["value"] * 1.05
        edited = S.edit_param_line(src, prm["name"], new)
        moved = S.apply_table(prog, table, {prm["name"]: new})
        assert rel(step_volume(prog, tmp_path, script=edited), kernel_volume(moved)) <= STEP_REL_TOL, prm["name"]
        assert volume_iou(moved, prog) < 1 - 1e-4, prm["name"]  # the edit changed the part


def test_rounded_concave_polygon_area_cadquery_vs_kernel():
    ns = {"__name__": "cadflash_model"}
    from cadflash.track_a import codegen_cq

    exec(compile(codegen_cq._HEADER.format(version="t") + codegen_cq._HELPERS, "model.py", "exec"), ns)
    for prof in (S.ROUNDED_CONCAVE, {"type": "polygon", "points": S.star16(), "corner_r": 12.0},
                 {"type": "polygon", "points": S.L_ROUNDED, "corner_r": 4.0}):
        face = ns["opened_polygon"]([tuple(p) for p in prof["points"]], prof["corner_r"])
        area = sum(f.Area() for f in face.Faces())
        assert rel(area, S.kernel_area(prof)) <= 1e-3, prof["corner_r"]
    # a radius above the inradius keeps the polygon sharp, as in the executor and the kernel
    tri = [(0.0, 0.0), (6.0, 0.0), (0.0, 5.0)]
    assert ns["opened_polygon"](tri, 5.0).Area() == pytest.approx(15.0)


def test_export_step_and_export_program_write_step(tmp_path):
    prog = GEN["plate_slot_rounded-1"]
    logs = []
    path = export_step(prog, tmp_path / "a", log=lambda lvl, m: logs.append(m))
    assert path == tmp_path / "a" / "model.step" and path.stat().st_size > 1000, logs
    back = cq.importers.importStep(str(path)).val()
    assert rel(back.Volume(), kernel_volume(prog)) <= STEP_REL_TOL
    table = S.make_table(prog)
    out = export_program(prog, None, None, None, tmp_path / "b", params=table)
    assert set(out) == {"program", "cadquery", "scad", "stl", "params", "step"}
    assert rel(cq.importers.importStep(str(out["step"])).val().Volume(), kernel_volume(prog)) <= STEP_REL_TOL
    # a failing script is reported, not raised
    bad = [S._ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 10, "h": 10}, 0, 5),
           S._hole("XY", 0, 0, math.inf)]
    logs.clear()
    assert export_step(bad, tmp_path / "c", log=lambda lvl, m: logs.append((lvl, m))) is None
    assert logs and logs[0][0] == "warning"


@pytest.mark.parametrize("family", sorted({k.rsplit("-", 1)[0] for k in GEN}))
def test_step_with_the_parameter_table_of_package_e(family, tmp_path):
    """Contract K5 end to end, when cadflash.track_a.params is present: the table it builds goes
    into model.py, the script reproduces the part, and editing a parameter line gives the part of
    apply_params with that value."""
    params = pytest.importorskip("cadflash.track_a.params")
    prog = GEN[f"{family}-0"]
    table = params.build_param_table(prog)
    src = program_to_cadquery(prog, version="test", params=table)
    assert rel(step_volume(prog, tmp_path, script=src), kernel_volume(prog)) <= STEP_REL_TOL
    prm = sorted(table["params"], key=lambda p: (not p.get("shared"), p["name"]))[0]
    new = prm["value"] * 1.02
    if prm.get("max") is not None and new > prm["max"]:
        new = prm["value"] * 0.98
    moved = params.apply_params(prog, table, {prm["name"]: new})
    edited = S.edit_param_line(src, prm["name"], new)
    assert rel(step_volume(prog, tmp_path, script=edited), kernel_volume(moved)) <= STEP_REL_TOL, prm["name"]
