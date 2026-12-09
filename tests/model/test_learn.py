"""``cadflash learn`` on a folder of generated parts (own parser; package C registers it later)."""
import argparse
import json

import pytest

from cadflash.core.dsl import program_to_json
from cadflash.model.learn_cli import find_inputs, register
from cadflash.model.profile import load_profile
from cadflash.track_a.generator import generate

pytest.importorskip("manifold3d")


def _parser():
    ap = argparse.ArgumentParser(prog="cadflash")
    sub = ap.add_subparsers(dest="command", required=True)
    register(sub)
    return ap


def test_learn_folder_with_meshes_and_programs(tmp_path, capsys):
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    src = tmp_path / "parts"
    src.mkdir()
    for s in (1000, 1001, 1004):  # family = seed mod 6: flange, block_pocket_boss, stepped_block
        program_to_trimesh(generate(s).program).export(str(src / f"part_{s}.stl"))
    for s in (1002, 1003):
        (src / f"p{s}").mkdir()
        (src / f"p{s}" / "program.json").write_text(program_to_json(generate(s).program), encoding="utf-8")
    (src / "broken.program.json").write_text('[{"op": "extrude", "params": {"plane": "QQ"}}]', encoding="utf-8")
    (src / "notes.json").write_text("{}", encoding="utf-8")  # not a program file name: ignored
    found = find_inputs(src)
    assert len(found["mesh"]) == 3 and len(found["program"]) == 3 and not found["step"]

    out = tmp_path / "me" / "profile.json"
    args = _parser().parse_args(["learn", str(src), "-o", str(out)])
    rc = args.func(args)
    text = capsys.readouterr().out
    assert rc == 0 and out.is_file()
    prof = load_profile(out)
    accepted = [ln.split("accepted: ", 1)[1].split(" (")[0] for ln in text.splitlines() if "  accepted: " in ln]
    rejected = [ln.split("rejected: ", 1)[1].split(":")[0] for ln in text.splitlines() if "  rejected: " in ln]
    assert prof["n_parts"] == len(accepted) >= 2
    assert "p1002/program.json" in accepted and "p1003/program.json" in accepted
    assert "broken.program.json" in rejected
    assert len(accepted) + len(rejected) == 6
    assert f"accepted {len(accepted)} of 6 parts" in text
    assert prof["ranker"] is None and prof["preferred"]["diameter"]
    # nothing but the profile is written next to it
    assert sorted(p.name for p in out.parent.iterdir()) == ["profile.json"]
    assert json.loads(out.read_text(encoding="utf-8"))["version"] == 1


def test_learn_missing_folder(tmp_path, capsys):
    args = _parser().parse_args(["learn", str(tmp_path / "nope"), "-o", str(tmp_path / "p.json")])
    assert args.func(args) == 2
    assert "not a folder" in capsys.readouterr().err


def test_learn_with_ranker_writes_weights(tmp_path, capsys):
    pytest.importorskip("torch")
    from cadflash.model.ranker import load_ranker

    src = tmp_path / "parts"
    for s in (1002, 1005):
        (src / f"p{s}").mkdir(parents=True)
        (src / f"p{s}" / "program.json").write_text(program_to_json(generate(s).program), encoding="utf-8")
    out = tmp_path / "mine.json"
    args = _parser().parse_args(["learn", str(src), "-o", str(out), "--ranker", "--augment", "1", "--epochs", "2",
                                 "--device", "cpu"])
    assert args.func(args) == 0
    prof = load_profile(out)
    assert prof["ranker"] == "mine.ranker.npz"
    r = load_ranker(tmp_path / prof["ranker"])
    assert r.n_params < 200_000
    assert "ranker:" in capsys.readouterr().out
