"""External baselines stay outside the package (decision 0030): no import of potrace, potracer or
mesh2cad under src/, and the baseline scripts work when the tools are installed."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
BASELINES = ROOT / "bench" / "baselines"
IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+(potrace|potracer|mesh2cad)\b", re.MULTILINE)


def _offenders():
    found = {}
    for p in SRC.rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="replace")
        hits = [m.group(0).strip() for m in IMPORT_RE.finditer(text)]
        if hits:
            found[p.relative_to(ROOT).as_posix()] = hits
    return found


def test_no_baseline_import_under_src():
    bad = _offenders()
    assert not bad, f"baseline tools imported from package code: {bad}"


def test_track_b_potrace_baseline_runs_out_of_process():
    """track_b/baseline.py (M1) imported potrace in-process; it now probes with find_spec and
    traces in a child process, so importing it or running it never loads the GPL module here."""
    from cadflash.track_b import baseline

    assert baseline.potrace_available() in (True, False)
    if importlib.util.find_spec("potrace") is not None:
        pytest.importorskip("cv2")
        from cadflash.track_b.generator import generate
        from cadflash.track_b.preprocess import preprocess

        before = "potrace" in sys.modules
        r = baseline.run_potrace_baseline(preprocess(generate(0, "plate_rect_window", 0).image))
        assert r is not None and r["name"] == "potrace" and r["entities"] > 0 and r["curves"] > 0
        assert ("potrace" in sys.modules) == before


def test_the_regex_catches_the_forms_we_forbid():
    for line in ("import potrace", "from potrace import Bitmap", "  import mesh2cad.cli",
                 "from mesh2cad import x", "import potracer"):
        assert IMPORT_RE.search(line), line
    for line in ("# potrace is GPL", "x = 'import potrace'", "run_potrace(img)"):
        assert not IMPORT_RE.search(line), line


def test_only_run_potrace_imports_potrace_in_the_repository():
    users = []
    for p in list((ROOT / "bench").rglob("*.py")) + list((ROOT / "tools").rglob("*.py")):
        if re.search(r"^\s*import potrace\b|^\s*from potrace\b", p.read_text(encoding="utf-8"), re.MULTILINE):
            users.append(p.relative_to(ROOT).as_posix())
    assert users == ["bench/baselines/run_potrace.py"]
    for p in (ROOT / "bench").rglob("*.py"):
        assert not re.search(r"^\s*(import|from)\s+mesh2cad\b", p.read_text(encoding="utf-8"), re.MULTILINE), p


@pytest.mark.skipif(importlib.util.find_spec("potrace") is None, reason="potracer not installed")
def test_run_potrace_traces_a_square(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    img = np.full((60, 80), 255, np.uint8)
    img[10:30, 20:70] = 0  # rows 10..30, columns 20..70
    png, out = tmp_path / "sq.png", tmp_path / "sq.json"
    cv2.imwrite(str(png), img)
    r = subprocess.run([sys.executable, str(BASELINES / "run_potrace.py"), str(png), str(out)], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text())
    assert d["n_curves"] == 1 and d["closed_curves"] == 1 and d["n_segments"] >= 4
    pts = np.array(d["curves"][0]["points"])
    # outline of the ink in pixel-centre coordinates: x 19.5..69.5, y 9.5..29.5
    assert np.allclose(pts.min(axis=0), [19.5, 9.5], atol=0.6) and np.allclose(pts.max(axis=0), [69.5, 29.5], atol=0.6)


def test_mesh2cad_runner_reports_a_missing_tool_without_importing_it(monkeypatch):
    sys.path.insert(0, str(ROOT / "bench"))
    spec = importlib.util.spec_from_file_location("run_mesh2cad", BASELINES / "run_mesh2cad.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ok, version = mod.mesh2cad_available()
    assert isinstance(ok, bool) and isinstance(version, str)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None)
    assert mod.mesh2cad_available() == (False, "mesh2cad is not installed")
    s = mod.summarize([{"volume_iou": 0.99, "wall_ms": 1000.0, "step_ok": True, "script_ok": True,
                        "script_params": 12, "bodies": 1},
                       {"volume_iou": 0.5, "wall_ms": 3000.0, "step_ok": True, "script_ok": False, "bodies": 2},
                       {"status": "timeout"}])
    assert s["n"] == 3 and s["success"] == 1 and s["step_ok"] == 2 and s["script_ok"] == 1
    assert s["median_wall_ms"] == 2000.0 and s["median_script_params"] == 12 and s["extra_bodies"] == 1


def test_mesh2cad_log_lines_are_scrubbed_and_parsed():
    spec = importlib.util.spec_from_file_location("run_mesh2cad", BASELINES / "run_mesh2cad.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    line = f"wrote {ROOT / 'cadflash_out' / 'x' / 'model.step'}  [faceted-hybrid] faces={{'plane': 4}} valid=True"
    clean = mod.scrub(line)
    assert str(ROOT) not in clean and "cadflash_out" in clean
    assert mod.step_kind(line) == "faceted-hybrid" and mod.step_kind("[exact] faces={}") == "exact"
    assert mod.step_kind("cannot write [x]") is None and mod.step_kind(None) is None


def test_bench_b_potrace_flag_is_wired():
    text = (ROOT / "bench" / "bench_b.py").read_text(encoding="utf-8")
    assert "--potrace" in text and "run_potrace.py" in text
    assert not re.search(r"^\s*(import|from)\s+potrace\b", text, re.MULTILINE)
