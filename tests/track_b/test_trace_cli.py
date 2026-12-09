import json
import os
import subprocess
import sys
from pathlib import Path

from cadflash.track_b import _compat
from cadflash.track_b._compat import read_trace, validate_trace
from cadflash.track_b.cli import run_demo
from cadflash.track_b.dxf_io import read_dxf

SRC = Path(__file__).resolve().parents[2] / "src"
REQUIRED = ("observe.scan", "feature.detected", "decision.candidates", "decision.chosen", "exec.applied",
            "verify.metrics", "run.end")


def _check_trace(path):
    ev = read_trace(path)
    validate_trace(ev)
    types = {e["type"] for e in ev}
    for t in REQUIRED:
        assert t in types, t
    assert all(e["track"] == "b" for e in ev)
    scans = [e for e in ev if e["type"] == "observe.scan" and e["data"]["regions"]]
    assert scans and all("bbox" in r for r in scans[0]["data"]["regions"])
    end = ev[-1]["data"]
    assert end["status"] in ("converged", "stopped", "max_steps")
    for k in ("observe_ms", "decide_ms", "exec_ms", "verify_ms", "total_ms"):
        assert set(end["timing"][k]) == {"sum", "mean"}
    return ev


def test_demo_trace_current_mode(tmp_path):
    res = run_demo(0, tmp_path)
    ev = _check_trace(tmp_path / "trace.jsonl")
    assert res["status"] == ev[-1]["data"]["status"]
    assert read_dxf(tmp_path / "part.dxf")
    for f in ("part.dxf", "program.json", "overlay.png", "input.png", "trace.jsonl"):
        assert (tmp_path / f).exists(), f
    print("core used:", _compat.CORE)


def _cli(args, standalone, cwd):
    env = dict(os.environ, PYTHONPATH=str(SRC))
    if standalone:
        env["CADFLASH_TRACK_B_STANDALONE"] = "1"
    else:
        env.pop("CADFLASH_TRACK_B_STANDALONE", None)
    return subprocess.run([sys.executable, "-m", "cadflash.track_b", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


def test_cli_demo_smoke_both_modes(tmp_path):
    for standalone in (True, False):
        out = tmp_path / ("standalone" if standalone else "core")
        p = _cli(["demo", "--seed", "0", "--out", str(out)], standalone, tmp_path)
        assert p.returncode == 0, p.stderr[-2000:]
        assert (out / "part.dxf").exists() and (out / "trace.jsonl").exists()
        _check_trace(out / "trace.jsonl")
        assert read_dxf(out / "part.dxf")
        assert "F1=" in p.stdout


def test_compat_standalone_flag(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(SRC), CADFLASH_TRACK_B_STANDALONE="1")
    p = subprocess.run([sys.executable, "-c", "from cadflash.track_b import _compat; print(_compat.CORE)"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert p.stdout.strip() == "fallback"


def test_cli_sketch2dxf(tmp_path):
    import cv2

    from cadflash.track_b.generator import generate

    s = generate(2, "stadium_slot", 1)
    img = tmp_path / "sketch.png"
    cv2.imwrite(str(img), s.image)
    out = tmp_path / "res" / "slot.dxf"
    p = _cli(["sketch2dxf", str(img), "-o", str(out), "--width-mm", "120", "--polyline"], False, tmp_path)
    assert p.returncode == 0, p.stderr[-2000:]
    assert out.exists() and (out.parent / "trace.jsonl").exists()
    import ezdxf

    msp = ezdxf.readfile(str(out)).modelspace()
    assert any(e.dxftype() == "LWPOLYLINE" and e.closed for e in msp)
    from cadflash.track_b import geom
    from cadflash.track_b._compat import Action

    prog = json.loads((out.parent / "program.json").read_text())
    x0, _, x1, _ = geom.bounds([Action.from_dict(e) for e in prog["entities"]])
    assert abs((x1 - x0) - 120) < 3  # --width-mm sets the scale (ink width minus one stroke)
