"""``cadflash edit`` (decisions 0027, 0032)."""
from __future__ import annotations

import argparse
import io
import json
import math

import pytest

from cadflash.core.dsl import Action, program_to_json
from cadflash.track_a import edit_cli
from cadflash.track_a.params import build_param_table

T = 5.0
R0 = 2.0
PROGRAM = [Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 0.0, "cy": 0.0, "w": 60.0, "h": 40.0},
                              "z0": 0.0, "z1": T, "mode": "add"})] + [
    Action("hole", {"plane": "XY", "cx": sx * 22.0, "cy": sy * 12.0, "r": R0}) for sx in (-1, 1) for sy in (-1, 1)]


@pytest.fixture()
def run_dir(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "program.json").write_text(program_to_json(PROGRAM), encoding="utf-8")
    return out


def parser():
    p = argparse.ArgumentParser(prog="cadflash")
    sub = p.add_subparsers(dest="cmd")
    edit_cli.register(sub)
    return p


def call(argv, capsys):
    args = parser().parse_args(argv)
    code = args.func(args)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def hole_d_name(table):
    refs = [r for r in table["refs"] if r["step"] == 1 and r["path"] == ["r"]]
    return refs[0]["terms"][0][0]


def test_list_prints_every_parameter(run_dir, capsys):
    code, out, err = call(["edit", str(run_dir), "--list"], capsys)
    assert code == 0, err
    table = build_param_table(PROGRAM)
    for p in table["params"]:
        assert p["name"] in out
    assert not (run_dir / "edited").exists()  # listing writes nothing


def test_list_reads_params_json(run_dir, capsys):
    table = build_param_table(PROGRAM)
    table["params"][0]["label"] = "my own label"
    (run_dir / "params.json").write_text(json.dumps(table), encoding="utf-8")
    code, out, _ = call(["edit", str(run_dir), "--list"], capsys)
    assert code == 0 and "my own label" in out


def test_set_hole_diameter_writes_outputs(run_dir, tmp_path, capsys):
    trimesh = pytest.importorskip("trimesh")
    from cadflash.track_a.mesh_kernel import HAVE_MANIFOLD

    if not HAVE_MANIFOLD:
        pytest.skip("the expected volume needs the exact STL (manifold3d)")
    table = build_param_table(PROGRAM)
    name = hole_d_name(table)
    assert next(p for p in table["params"] if p["name"] == name)["shared"]
    out2 = tmp_path / "out2"
    code, out, err = call(["edit", str(run_dir), "--set", f"{name}=8", "-o", str(out2), "--no-step"], capsys)
    assert code == 0, err
    for f in ("program.json", "params.json", "model.py", "model.scad", "model.stl"):
        assert (out2 / f).is_file(), f
    assert not (out2 / "model.step").exists()
    prog = json.loads((out2 / "program.json").read_text(encoding="utf-8"))
    assert [a["params"]["r"] for a in prog[1:]] == [4.0] * 4
    saved = json.loads((out2 / "params.json").read_text(encoding="utf-8"))
    assert next(p for p in saved["params"] if p["name"] == name)["value"] == 8.0
    vol = float(trimesh.load(str(out2 / "model.stl"), force="mesh").volume)
    plate = 60.0 * 40.0 * T
    before = plate - 4 * math.pi * R0 ** 2 * T
    expected_change = -4 * math.pi * (4.0 ** 2 - R0 ** 2) * T
    assert (vol - before) == pytest.approx(expected_change, rel=0.01)
    # the edited folder can be edited again with its own params.json
    code, out, err = call(["edit", str(out2), "--list"], capsys)
    assert code == 0 and "8" in out


def test_default_output_folder(run_dir, capsys):
    table = build_param_table(PROGRAM)
    code, _, err = call(["edit", str(run_dir), "--set", "plate_thickness=6", "--no-step"], capsys)
    assert code == 0, err
    prog = json.loads((run_dir / "edited" / "program.json").read_text(encoding="utf-8"))
    assert prog[0]["params"]["z1"] == 6.0
    assert table  # unchanged input
    assert json.loads((run_dir / "program.json").read_text(encoding="utf-8"))[0]["params"]["z1"] == T


@pytest.mark.parametrize("argv_tail,word", [
    (["--set", "no_such_param=3"], "no_such_param"),
    (["--set", "plate_thickness=1000"], "plate_thickness"),
    (["--set", "plate_thickness=abc"], "plate_thickness"),
    (["--set", "plate_thickness"], "plate_thickness"),
])
def test_bad_values_exit_2(run_dir, capsys, argv_tail, word):
    code, out, err = call(["edit", str(run_dir)] + argv_tail + ["--no-step"], capsys)
    assert code == 2
    assert word in err
    assert not (run_dir / "edited").exists()


def test_missing_folder_and_nothing_to_do(tmp_path, run_dir, capsys):
    code, _, err = call(["edit", str(tmp_path / "nope"), "--list"], capsys)
    assert code == 2 and "program.json" in err
    code, _, err = call(["edit", str(run_dir)], capsys)
    assert code == 2


def test_run_edit_function(run_dir, tmp_path):
    buf, ebuf = io.StringIO(), io.StringIO()
    code = edit_cli.run_edit(run_dir, sets=["plate_size_x=70"], out2=tmp_path / "o", step=False, stdout=buf,
                             stderr=ebuf)
    assert code == 0, ebuf.getvalue()
    assert "plate_size_x=70" in buf.getvalue()
    prog = json.loads((tmp_path / "o" / "program.json").read_text(encoding="utf-8"))
    assert prog[0]["params"]["profile"]["w"] == 70.0


def test_parse_sets():
    assert edit_cli.parse_sets(["a=1", "b = 2.5"]) == {"a": 1.0, "b": 2.5}
    for bad in (["a"], ["=3"], ["a=x"], ["a=inf"]):
        with pytest.raises(ValueError):
            edit_cli.parse_sets(bad)


def test_m1_export_signature_fallback(run_dir, tmp_path, monkeypatch):
    from cadflash.track_a import export as export_mod

    calls = []

    def export_m1(program, grid, origin, pitch, out_dir, log=None):  # no step=/params= keywords
        calls.append((len(program), grid, out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "program.json").write_text(program_to_json(program), encoding="utf-8")
        return {"program": str(out_dir / "program.json")}

    monkeypatch.setattr(export_mod, "export_program", export_m1)
    code = edit_cli.run_edit(run_dir, sets=["plate_thickness=7"], out2=tmp_path / "m1", step=False,
                             stdout=io.StringIO(), stderr=io.StringIO())
    assert code == 0 and len(calls) == 1
    assert (tmp_path / "m1" / "params.json").is_file()  # written by the command when export does not
    prog = json.loads((tmp_path / "m1" / "program.json").read_text(encoding="utf-8"))
    assert prog[0]["params"]["z1"] == 7.0


# ---------------------------------------------------------------- several disjoint bodies (decision 0038)

TWO_BODIES = [
    Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 0.0, "cy": 0.0, "w": 30.0, "h": 20.0},
                       "z0": 0.0, "z1": 4.0, "mode": "add"}),
    Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 50.0, "cy": 0.0, "w": 20.0, "h": 20.0},
                       "z0": 0.0, "z1": 6.0, "mode": "add"}),
    Action("hole", {"plane": "XY", "cx": 50.0, "cy": 0.0, "r": 3.0}),
]


def test_edit_two_disjoint_bodies(tmp_path, capsys):
    """``cadflash edit --list`` and ``--set`` on a program whose solid is two separate bodies: the
    table lists both bodies' parameters, a set changes one of them, and the exported solid still
    has two bodies."""
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:  # pragma: no cover
        pytest.skip("manifold3d is not installed")
    trimesh = pytest.importorskip("trimesh")
    run = tmp_path / "run"
    run.mkdir()
    (run / "program.json").write_text(program_to_json(TWO_BODIES), encoding="utf-8")
    assert len(mk.program_to_manifold(TWO_BODIES).decompose()) == 2
    code, out, err = call(["edit", str(run), "--list"], capsys)
    assert code == 0, err
    table = build_param_table(TWO_BODIES)
    names = [p["name"] for p in table["params"]]
    assert all(n in out for n in names)
    # the second body's height: the parameter that sets step 1's z1
    ref = next(r for r in table["refs"] if r["step"] == 1 and r["path"] == ["z1"])
    of_step0 = {u[0] for x in table["refs"] if x["step"] == 0 for u in x["terms"]}
    name = next(t[0] for t in ref["terms"] if t[0] not in of_step0)
    out2 = tmp_path / "edited"
    code, out, err = call(["edit", str(run), "--set", f"{name}=9", "-o", str(out2), "--no-step"], capsys)
    assert code == 0, err
    edited = json.loads((out2 / "program.json").read_text(encoding="utf-8"))
    edited = [Action.from_dict(a) for a in (edited["program"] if isinstance(edited, dict) else edited)]
    assert edited[1].params["z1"] == pytest.approx(9.0)
    assert edited[0].params["z1"] == pytest.approx(4.0)  # the other body is untouched
    solid = mk.program_to_manifold(edited)
    assert len(solid.decompose()) == 2
    stl = trimesh.load(str(out2 / "model.stl"), force="mesh")
    assert len(mk.mesh_to_manifold(stl).decompose()) == 2
    assert float(stl.volume) == pytest.approx(float(solid.volume()), rel=1e-3)
