import json
import subprocess
import sys

from cadflash.core.events import read_trace, validate_trace


def test_demo_a_subprocess(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "cadflash", "demo", "a", "--seed", "0", "--out", str(out)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    d = out / "a-0"
    for name in ("trace.jsonl", "program.json", "model.py", "model.stl"):
        assert (d / name).exists(), name
    validate_trace(read_trace(d / "trace.jsonl"))
    assert json.loads((d / "program.json").read_text())
    assert "status=converged" in r.stdout or "status=stopped" in r.stdout

    r2 = subprocess.run([sys.executable, "-m", "cadflash", "validate", str(d / "trace.jsonl")],
                        capture_output=True, text=True, timeout=120)
    assert r2.returncode == 0 and r2.stdout.startswith("OK")

    r3 = subprocess.run([sys.executable, "-m", "cadflash", "mesh2cad", str(d / "model.stl"), "-o", str(tmp_path / "m")],
                        capture_output=True, text=True, timeout=300)
    assert r3.returncode == 0, r3.stderr
    validate_trace(read_trace(tmp_path / "m" / "trace.jsonl"))


def test_validate_rejects_broken_trace(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"v": 1}\n')
    r = subprocess.run([sys.executable, "-m", "cadflash", "validate", str(p)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 1


def test_gen_a(tmp_path):
    from cadflash.cli import main

    assert main(["gen", "a", "--n", "2", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "index.json").exists()
    assert len(list(tmp_path.glob("*/target.stl"))) == 2


def test_mesh2cad_help_lists_m1_flags():
    r = subprocess.run([sys.executable, "-m", "cadflash", "mesh2cad", "--help"], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0
    for flag in ("--no-align", "--beam", "--depth", "--res", "--policy"):
        assert flag in r.stdout, flag


def test_run_mesh2cad_keeps_positional_contract(tmp_path):
    import inspect

    from cadflash.track_a.cli import run_demo, run_mesh2cad

    params = list(inspect.signature(run_mesh2cad).parameters)
    assert params[:2] == ["path", "out_dir"]
    for k in ("res", "max_steps", "policy", "iou_done", "align", "beam", "depth"):
        assert k in params
    assert list(inspect.signature(run_demo).parameters)[:3] == ["seed", "out_dir", "policy"]
