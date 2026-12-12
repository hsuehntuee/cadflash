"""The real-mesh benchmark ``real_v0`` (bench/bench_real.py, bench/_worker.py; decision 0029),
the two CC0 files copied into tests/data/real/ and the NOTICE that lists the set.

Tests that need the real-mesh folder carry the ``real`` marker and skip when it is absent."""
import csv
import importlib.util
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"
DATA = ROOT / "tests" / "data" / "real"
COPIED = {"thingi_65002": 996, "thingi_65004": 1466}  # triangles in the manifest


def _load(name):
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def br():
    return _load("bench_real")


def _real_folder():
    return _load("bench_real").real_dir()


needs_real = pytest.mark.skipif(not (_real_folder() / "MANIFEST.csv").is_file(),
                                reason="real-mesh folder absent (CADFLASH_REAL_STL)")


# ---------------------------------------------------------------- split and protocol

def test_split_is_the_rule_of_decision_0029(br):
    s = br.load_split()
    assert len(s["dev"]) == 23 and len(s["test"]) == 17
    assert not set(s["dev"]) & set(s["test"])
    probed = {"thingi_107066", "thingi_129107", "thingi_145331", "thingi_153951", "thingi_65002", "thingi_70921"}
    assert probed <= set(s["dev"])
    rest = sorted((set(s["dev"]) | set(s["test"])) - probed, key=lambda n: f"{n}.stl")
    assert len(rest) == 34
    assert set(rest[0::2]) == set(s["dev"]) - probed and set(rest[1::2]) == set(s["test"])
    assert br.files_for("all", s) == sorted(s["dev"] + s["test"]) and br.files_for("dev", s) == s["dev"]


@pytest.mark.parametrize("split", ["test", "all"])
def test_held_out_splits_need_the_lead_flag(split):
    r = subprocess.run([sys.executable, str(BENCH / "bench_real.py"), "--split", split], capture_output=True,
                       text=True, timeout=120, cwd=str(ROOT))
    assert r.returncode != 0
    assert "--i-am-the-lead" in r.stderr
    assert "real_v0" not in r.stdout  # refused before anything ran


def test_files_outside_the_split_are_refused(br, capsys, monkeypatch, tmp_path):
    (tmp_path / "MANIFEST.csv").write_text("file\n", encoding="utf-8")
    monkeypatch.setenv("CADFLASH_REAL_STL", str(tmp_path))
    assert br.main(["--split", "dev", "--files", "thingi_136023"]) == 2  # a test file
    assert "not in split dev" in capsys.readouterr().err


def test_missing_folder_is_an_error_not_a_crash(br, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("CADFLASH_REAL_STL", str(tmp_path / "nowhere"))
    assert br.main(["--split", "dev"]) == 2
    assert "CADFLASH_REAL_STL" in capsys.readouterr().err


def test_reference_table_and_score_tolerance(br, tmp_path):
    path = tmp_path / "reference.md"
    path.write_text(
        "| name | category | split | triangles | exact | self | status | ops | ms |\n"
        "| `thingi_65002` | enclosure | dev | 996 | 0.5976 | 1.0000 | converged | 11 | 139 |\n"
        "| `thingi_65004` | enclosure | dev | 1466 | 0.9655 | 0.9946 | stopped | 12 | 236 |\n"
        "| `thingi_12345` | sample | test | 100 | 0.9800 | 0.99 | converged | 3 | 1,234 |\n"
        "| `thingi_65002` | incomplete row |\n",
        encoding="utf-8",
    )
    ref = br.parse_reference(path)
    assert len(ref) == 3
    assert {n for n, r in ref.items() if r["split"] == "dev"} == set(COPIED)
    assert ref["thingi_12345"]["loop_ms"] == 1234
    assert sum(r["exact_iou"] >= 0.97 for r in ref.values()) == 1
    assert ref["thingi_65002"]["exact_iou"] == pytest.approx(0.5976) and ref["thingi_65002"]["n_ops"] == 11
    rows = [{"name": "thingi_65002", "exact_iou": 0.5980}, {"name": "thingi_65004", "exact_iou": 0.9700},
            {"name": "thingi_x", "exact_iou": 1.0}]
    chk = br.reference_check(rows, ref)
    assert chk["n"] == 2 and chk["outside"] == ["thingi_65004"] and chk["max_diff"] == pytest.approx(0.0045)


# ---------------------------------------------------------------- scoring

def _box_program(w=40.0, h=20.0, t=6.0, hole_r=None):
    from cadflash.core.dsl import Action

    prog = [Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 0.0, "cy": 0.0, "w": w, "h": h},
                               "z0": 0.0, "z1": t, "mode": "add"})]
    if hole_r:
        prog.append(Action("hole", {"plane": "XY", "cx": 10.0, "cy": 0.0, "r": hole_r, "z0": None, "z1": None}))
    return prog


def _write_run(d: Path, program, R, summary):
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    d.mkdir(parents=True, exist_ok=True)
    program_to_trimesh(program).export(str(d / "model.stl"))
    (d / "program.json").write_text(json.dumps([a.to_dict() for a in program] + [{"op": "stop", "params": {}}]))
    (d / "frame.json").write_text(json.dumps({"rotation": np.asarray(R).tolist()}))
    (d / "summary.json").write_text(json.dumps(summary))


def _rot_z90():
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_score_run_rotates_the_input_into_the_output_frame(br, tmp_path):
    pytest.importorskip("manifold3d")
    import trimesh

    from cadflash.track_a.mesh_kernel import program_to_trimesh

    prog = _box_program(hole_r=3.0)
    R = _rot_z90()
    # the input is the part in its own frame; the run wrote it rotated by R (p_out = R @ p_in)
    out_mesh = program_to_trimesh(prog)
    inp = trimesh.Trimesh(vertices=np.asarray(out_mesh.vertices) @ R, faces=out_mesh.faces, process=False)
    _write_run(tmp_path / "run", prog, R, {"metrics": {"iou": 0.95}, "status": "converged",
                                           "timings": {"step_ms": 1200.0}})
    row = br.score_run(inp, tmp_path / "run")
    assert row["exact_iou"] == pytest.approx(1.0, abs=1e-6) and row["exact_method"] is True
    assert row["iou_method"] == "exact"
    assert row["self_iou"] == pytest.approx(0.95) and row["self_iou_source"] == "metrics.iou"
    assert row["self_report_error"] == pytest.approx(0.05, abs=1e-6)
    assert row["n_ops"] == 2
    if importlib.util.find_spec("rtree") is not None:
        assert row["surface_dist_mm"] == pytest.approx(0.0, abs=1e-6)
    else:
        assert row["surface_dist_mm"] is None
    assert row["clean"] is True and row["cleanliness"]["n_ops"] == 2 and row["cleanliness"]["dirt"] == 0
    assert row["step_ms"] == 1200.0 and row["summary_status"] == "converged"
    # without the frame the same files score lower: the rotation is really used
    (tmp_path / "run" / "frame.json").unlink()
    assert br.score_run(inp, tmp_path / "run")["exact_iou"] < 0.9


def test_score_run_prefers_the_exact_self_report_and_flags_a_missing_model(br, tmp_path):
    pytest.importorskip("manifold3d")
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    prog = _box_program()
    _write_run(tmp_path / "run", prog, np.eye(3), {"exact_iou": 0.97, "metrics": {"iou": 0.5}})
    # the input is a slightly thicker plate: IoU 6 / 6.3
    inp = program_to_trimesh(_box_program(t=6.3))
    row = br.score_run(inp, tmp_path / "run")
    assert row["exact_iou"] == pytest.approx(6.0 / 6.3, abs=1e-6)
    assert row["self_iou_source"] == "exact_iou" and row["self_report_error"] == pytest.approx(0.97 - 6.0 / 6.3, abs=1e-6)
    (tmp_path / "run" / "model.stl").unlink()
    row = br.score_run(inp, tmp_path / "run")
    assert row["error"] == "no model.stl" and "exact_iou" not in row
    # rescoring a pruned folder (--no-run): the program's kernel mesh stands in for model.stl
    row = br.score_run(inp, tmp_path / "run", rebuild_missing=True, surface_distance=False)
    assert row["result_source"] == "kernel" and row["exact_iou"] == pytest.approx(6.0 / 6.3, abs=1e-6)


def test_time_without_step_and_summary(br):
    assert br.time_without_step({"wall_ms": 1000.0, "step_ms": 300.0}) == 700.0
    assert br.time_without_step({"wall_ms": 1000.0, "step_written": True, "export_ms": 400.0}) == 600.0
    assert br.time_without_step({"wall_ms": 1000.0, "step_written": False, "export_ms": 400.0}) == 1000.0
    assert br.time_without_step({}) is None
    rows = [{"name": "a", "exact_iou": 0.99, "success": True, "clean": True, "clean_success": True, "n_ops": 4,
             "time_ms": 100.0, "self_report_error": 0.001, "status": "converged", "exact_method": True},
            {"name": "b", "exact_iou": 0.80, "success": False, "clean": True, "clean_success": False, "n_ops": 20,
             "time_ms": 300.0, "self_report_error": 0.05, "status": "converged", "exact_method": False},
            {"name": "c", "status": "crashed"}]
    s = br.summarize(rows)
    assert (s["n"], s["success"], s["clean_success"], s["clean"]) == (3, 1, 1, 2)
    assert s["median_ops"] == 12.0 and s["median_time_ms"] == 200.0 and s["ops_ge_20"] == 1
    assert s["self_report_over_tol"] == 1 and s["self_report_over_002"] == 1
    assert s["converged_below_success"] == 1 and s["non_exact_method"] == 1 and s["crashed"] == 1
    assert br.headline("real_v0 dev", s) == ("real_v0 dev: success 1/3, clean success 1/3, median operations 12, "
                                            "median time 200 ms (in-process, STEP excluded)")


def test_worker_converts_in_a_subprocess_and_never_keeps_the_input(br, tmp_path):
    """One generated part through bench/_worker.py with this repository's src; the trace keeps
    no copy of the input mesh."""
    pytest.importorskip("manifold3d")
    from cadflash.track_a.meshgen import make_mesh_sample

    inp = tmp_path / "in" / "part.stl"
    inp.parent.mkdir()
    make_mesh_sample(0, "plate_holes", "clean").mesh.export(str(inp))
    jobs = [{"name": "part", "path": str(inp), "out": str(tmp_path / "out" / "part")},
            {"name": "missing", "path": str(tmp_path / "nope.stl"), "out": str(tmp_path / "out" / "missing")}]
    header, rows = br.run_worker(jobs, ROOT / "src", True, tmp_path / "work", {"max_steps": 8}, warmup=False,
                                 timeout_s=600)
    assert header["block_cadquery"] is True and header["cadquery_importable"] is False
    assert [r["name"] for r in rows] == ["part", "missing"]
    assert rows[0]["status"] not in ("crashed", None) and rows[0]["wall_ms"] > 0, rows[0]
    assert rows[1]["status"] in ("crashed", "failed") or rows[1].get("error"), rows[1]
    out = tmp_path / "out" / "part"
    assert (out / "model.stl").is_file() and not (out / "model.step").exists()
    for f in out.rglob("*.stl"):
        assert f.name != inp.name
    trace = out / "trace.jsonl"
    if trace.is_file():
        start = json.loads(trace.read_text(encoding="utf-8").splitlines()[0])
        tm = (start.get("data") or {}).get("target_mesh")
        assert tm is None or "omitted" in tm


def test_strip_trace_removes_the_embedded_input(tmp_path):
    w = _load("_worker")
    t = tmp_path / "trace.jsonl"
    t.write_text(json.dumps({"type": "run.start", "data": {"target_mesh": {"vertices": [[0, 0, 0]]}, "x": 1}})
                 + "\n" + json.dumps({"type": "step"}) + "\n", encoding="utf-8")
    assert w.strip_trace(t) is True
    ev = json.loads(t.read_text(encoding="utf-8").splitlines()[0])
    assert "omitted" in ev["data"]["target_mesh"] and ev["data"]["x"] == 1
    assert w.strip_trace(t) is False and w.strip_trace(tmp_path / "none.jsonl") is False


# ---------------------------------------------------------------- the two copied CC0 files

def _binary_stl_count(p: Path) -> int:
    b = p.read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    assert len(b) == 84 + 50 * n, "not a binary STL"
    return n


def test_tests_data_real_holds_exactly_the_two_cc0_files():
    files = sorted(p.name for p in DATA.iterdir() if p.is_file())
    assert files == ["thingi_65002.stl", "thingi_65004.stl"]
    for name, n in COPIED.items():
        p = DATA / f"{name}.stl"
        assert p.stat().st_size < 100_000
        assert _binary_stl_count(p) == n


def test_copied_real_meshes_are_valid_inputs_and_score_exactly():
    """The two real CC0 parts load as watertight single-body solids, score IoU 1 against
    themselves with the exact kernel, and a rotated copy scores 1 after the rotation is undone."""
    pytest.importorskip("manifold3d")
    import trimesh

    from cadflash.track_a.metrics import mesh_volume_iou

    for name, n in COPIED.items():
        m = trimesh.load(str(DATA / f"{name}.stl"), force="mesh")
        assert len(m.faces) == n and m.is_watertight and m.volume > 0
        iou, method = mesh_volume_iou(m, m)
        assert method == "exact" and iou == pytest.approx(1.0, abs=1e-9)
        shifted = m.copy()
        shifted.apply_translation([0.5, 0.0, 0.0])
        iou2, _ = mesh_volume_iou(shifted, m)
        assert 0.5 < iou2 < 0.999


def test_cleanliness_of_a_program_against_a_real_mesh():
    """The report runs against a real (non-generated) target: a bounding-box program is one
    clean operation, and a duplicated copy of it is reported redundant."""
    pytest.importorskip("manifold3d")
    import trimesh

    from cadflash.core.dsl import Action
    from cadflash.track_a.cleanliness import cleanliness_report

    m = trimesh.load(str(DATA / "thingi_65004.stl"), force="mesh")
    lo, hi = m.bounds
    box = Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": float(lo[0] + hi[0]) / 2,
                                                         "cy": float(lo[1] + hi[1]) / 2, "w": float(hi[0] - lo[0]),
                                                         "h": float(hi[1] - lo[1])},
                             "z0": float(lo[2]), "z1": float(hi[2]), "mode": "add"})
    r = cleanliness_report([box], m)
    assert r["n_ops"] == 1 and r["redundant_ops"] == [] and r["reference"] == "target"
    assert 0.0 < r["iou"] < 1.0
    r2 = cleanliness_report([box, box], m)
    assert r2["redundant_ops"] == [1] and r2["clean"] is False


# ---------------------------------------------------------------- NOTICE and the folder

def test_notice_lists_the_copied_files():
    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    for name in COPIED:
        assert f"tests/data/real/{name}.stl" in text
    assert "CC0" in text and "binary STL" in text


@pytest.mark.real
@needs_real
def test_notice_lists_every_manifest_file_with_licence_and_source():
    folder = _real_folder()
    with open(folder / "MANIFEST.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 40
    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    for r in rows:
        line = next((ln for ln in text.splitlines() if f" {r['file']} " in ln), None)
        assert line is not None, r["file"]
        assert f"[{r['license']}]" in line and r["source_url"] in line
        assert r["attribution_text"] in text


@pytest.mark.real
@needs_real
def test_manifest_and_split_agree(br):
    folder = _real_folder()
    man = br.load_manifest(folder)
    s = br.load_split()
    assert set(man) == set(s["dev"]) | set(s["test"])
    for n in s["dev"]:  # only dev files are opened by the packages
        assert (folder / f"{n}.stl").is_file()


@pytest.mark.real
@needs_real
def test_copies_have_the_triangles_of_the_originals():
    """The binary copies carry the triangles of the ASCII originals (both are dev files)."""
    import trimesh

    folder = _real_folder()
    for name in COPIED:
        a = trimesh.load(str(folder / f"{name}.stl"), force="mesh", process=False)
        b = trimesh.load(str(DATA / f"{name}.stl"), force="mesh", process=False)
        ta = np.asarray(a.vertices)[np.asarray(a.faces)]
        tb = np.asarray(b.vertices)[np.asarray(b.faces)]
        assert ta.shape == tb.shape
        assert float(np.abs(ta - tb).max()) < 1e-5


# ---------------------------------------------------------------- cold command and the results table

def test_cold_command_lines():
    bc = _load("bench_cold")
    a = bc.build_argv("convert", Path("p.stl"), Path("o"), False)
    assert a[1:4] == ["-m", "cadflash", "convert"] and a[-1] == "--no-step"
    b = bc.build_argv("mesh2cad", Path("p.stl"), Path("o"), True)
    assert b[1] == "-c" and "sys.modules['cadquery'] = None" in b[2] and b[3:] == ["mesh2cad", "p.stl", "-o", "o"]
    for cmd in ("convert", "mesh2cad"):
        for blk in (False, True):
            shown = bc.shown_command(cmd, blk)
            assert cmd in shown and ":" not in shown.replace("launcher:", "")
    assert len(bc.parts(2)) == 12


def test_cold_launcher_hides_cadquery(tmp_path):
    bc = _load("bench_cold")
    code = bc.BLOCK_LAUNCHER.replace("runpy.run_module('cadflash', run_name='__main__', alter_sys=True)",
                                     "import importlib; print(importlib.util.find_spec('cadflash') is not None); "
                                     "import cadquery")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=bc.child_env(ROOT / "src"),
                       timeout=120)
    assert r.returncode != 0 and "True" in r.stdout and "import of cadquery halted" in r.stderr


def _write(p: Path, doc: dict):
    p.write_text(json.dumps(doc), encoding="utf-8")


def test_make_results_copies_numbers_and_lists_what_is_missing(tmp_path):
    spec = importlib.util.spec_from_file_location("make_results", ROOT / "tools" / "make_results.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    real_rows = [{"name": "thingi_1", "category": "plate", "license": "CC0", "exact_iou": 0.98, "success": True,
                  "clean": True, "clean_success": True, "n_ops": 5, "self_report_error": 0.001, "status": "converged",
                  "time_ms": 1234.0, "script_written": True, "cleanliness": {"bodies": 1}},
                 {"name": "thingi_2", "category": "cap", "license": "CC BY", "exact_iou": 0.5, "success": False,
                  "clean": False, "clean_success": False, "n_ops": 9, "self_report_error": 0.3, "status": "stopped",
                  "time_ms": 99.0, "script_written": True, "cleanliness": {"bodies": 2}}]
    _write(tmp_path / "real_v0_dev_m1.json", {
        "benchmark": "real_v0", "date": "2026-12-09T20:00:00", "code": "cadflash_out/m1_src/src", "git_commit": "abcdef0",
        "rows": real_rows, "summary": {}, "summary_by_split": {"dev": {
            "n": 2, "success": 1, "clean_success": 1, "median_ops": 7.0, "median_time_ms": 667.0,
            "median_exact_iou": 0.74, "self_report_over_tol": 1, "self_report_max_error": 0.3,
            "converged_below_success": 0}}})
    v2_rows = [{"variant": v, "family": "f", "success": True, "clean_success": v == "clean", "exact": False,
                "program_ops": 4, "ops_vs_ideal": 1, "time_ms": 200.0, "primary_iou": 0.99} for v in ("clean", "rotated")]
    _write(tmp_path / "a_mesh_v2_m1.json", {"benchmark": "a_mesh_v2", "date": "2026-12-09", "rows": v2_rows, "summary": {
        v: {"n": 1, "success": 1, "clean_success": int(v == "clean"), "exact": 0, "median_ops": 4.0,
            "median_ops_vs_ideal": 1.0, "median_time_ms": 200.0, "median_primary_iou": 0.99,
            "self_report_over_tol": 0, "self_report_max_error": 0.0, "converged_below_success": 0}
        for v in ("clean", "rotated")}})
    _write(tmp_path / "mesh2cad_real_v0_dev.json", {"version": "0.40.0", "date": "2026-12-09", "rows": [
        {"name": "thingi_1", "volume_iou": 0.9999, "iou_method": "exact", "wall_ms": 30000.0, "step_ok": True,
         "script_ok": False, "bodies": 1},
        {"name": "thingi_2", "volume_iou": 0.96, "iou_method": "voxel", "wall_ms": 50000.0, "step_ok": True,
         "script_ok": True, "script_params": 12, "bodies": 0}]})
    _write(tmp_path / "cold_m1.json", {"command": "python -m cadflash mesh2cad PART.stl -o OUT", "n": 12, "ok": 12,
                                       "median_ms": 3456.0, "min_ms": 3000.0, "max_ms": 4000.0, "date": "2026-12-09"})
    out = tmp_path / "res" / "README_numbers.md"
    assert mr.main(["--bench", str(tmp_path), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| real_v0 dev | M1 code | 1/2 | 1/2 | n/a (no truth) | 7 | - | 667 | 0.7400 |" in text
    assert "| a_mesh_v2 clean+rotated | M1 code | 2/2 | 1/2 | 0/2 | 4 | +1 | 200 | 0.9900 |" in text
    assert "| `thingi_2` | cap | CC BY | 0.5000 | no | no | 9 | 0.300 | stopped | 99 | 0.9600 (voxel) | 50.0 | yes |" in text
    assert "| real_v0 dev | mesh2cad 0.40.0 | 1/2 | 0.9799 | 2/2 | 1/2 | 1/2 | 12 | 40,000 (cold) |" in text
    assert "| real_v0 dev | cadflash (M1 code) | 1/2 | 0.7400 | 2/2 | 1/2 | 2/2 | 7 ops | 666 (in-process) |" in text
    assert "3,456" in text and "Not measured yet" in text and "real_v0 dev, this tree" in text
    assert str(tmp_path) not in text and str(ROOT) not in text


# ---------------------------------------------------------------- M3 columns (package A)

def test_score_run_adds_residual_kinds_bodies_and_budget(br, tmp_path):
    pytest.importorskip("manifold3d")
    from cadflash.track_a.mesh_kernel import program_to_trimesh

    prog = _box_program()
    summary = {"exact_iou": 6.0 / 6.3, "bodies": {"n": 1, "converted": 1, "mode": "whole", "dropped_small": 0},
               "budget": {"seconds": 20.0, "exhausted": True, "stage": "loop"},
               "timings": {"loop_ms": 12.5, "snap_ms": 3.0, "note": "x"}}
    _write_run(tmp_path / "run", prog, np.eye(3), summary)
    inp = program_to_trimesh(_box_program(t=6.3))  # the program misses a 0.3 mm slab
    row = br.score_run(inp, tmp_path / "run", surface_distance=False)
    assert row["bodies"]["mode"] == "whole" and row["budget_exhausted"] is True and row["budget"]["stage"] == "loop"
    assert row["stage_ms"] == {"loop_ms": 12.5, "snap_ms": 3.0}
    assert row["residual_iou"] == pytest.approx(row["exact_iou"], abs=1e-6)
    kinds = row["residual_kinds"]
    # a slab along one program face under min_feature: small_features, or offset_skin (K15, M4) where
    # the classifier knows that kind
    kind = kinds[0]["kind"]
    assert len(kinds) == 1 and kinds[0]["sign"] == "missing" and kind in ("small_features", "offset_skin")
    assert row["residual_kind_volumes"][kind] == pytest.approx(40 * 20 * 0.3, rel=1e-6)
    assert row["largest_residual_kind"] == kind
    assert row["iou_without_kind"][kind] == pytest.approx(1.0, abs=1e-9)
    no = br.score_run(inp, tmp_path / "run", surface_distance=False, residual=False)
    assert "residual_kinds" not in no


def test_summary_counts_budget_memory_kinds_and_exports(br):
    rows = [{"name": "a", "exact_iou": 0.96, "success": False, "budget_exhausted": True, "peak_mb": 300.0,
             "bodies": {"n": 2}, "residual_kind_volumes": {"prismatic": 30.0, "cone": 1.0},
             "residual_target_volume_mm3": 1000.0, "largest_residual_kind": "prismatic",
             "iou_without_kind": {"prismatic": 0.99, "cone": 0.961}, "step_rel_err": 1e-9, "step_ok": True,
             "scad_rel_err": 1e-6, "scad_ok": True},
            {"name": "b", "exact_iou": 0.99, "success": True, "budget_exhausted": False, "peak_mb": 500.0,
             "residual_kind_volumes": {"curved": 5.0}, "residual_target_volume_mm3": 500.0,
             "largest_residual_kind": "curved", "iou_without_kind": {"curved": 1.0}},
            {"name": "c", "status": "crashed"}]
    s = br.summarize(rows)
    assert s["budget_exhausted"] == 1 and s["budget_reported"] == 2
    assert s["median_peak_mb"] == 400.0 and s["max_peak_mb"] == 500.0 and s["multi_body_files"] == 1
    assert s["residual_kind_volume_mm3"]["prismatic"] == 30.0 and s["residual_kind_volume_mm3"]["curved"] == 5.0
    assert s["residual_kind_frac_sum"]["prismatic"] == pytest.approx(0.03)
    assert s["residual_kind_share"]["prismatic"] == pytest.approx(30 / 36, abs=1e-4)
    assert s["residual_kind_largest_files"] == {**{k: 0 for k in s["residual_kind_largest_files"]},
                                                "prismatic": 1, "curved": 1}
    assert s["residual_kind_lifts_failing"]["prismatic"] == 1 and s["residual_kind_lifts_failing"]["cone"] == 0
    assert s["residual_failing_files"] == 1
    assert s["step_checked"] == 1 and s["step_ok"] == 1 and s["scad_max_rel_err"] == 1e-6


def test_reference_json_check(br, tmp_path):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"rows": [{"name": "a", "exact_iou": 0.95}, {"name": "b", "exact_iou": 0.99}]}))
    c = br.reference_json_check([{"name": "a", "exact_iou": 0.9515}, {"name": "b", "exact_iou": 0.985},
                                 {"name": "z", "exact_iou": 0.5}], ref)
    assert c["n"] == 2 and c["within"] == 1 and c["outside"] == ["b"] and c["max_diff"] == pytest.approx(0.005)


def test_rss_sampler_reports_the_peak_of_a_block():
    pytest.importorskip("psutil")
    w = _load("_worker")
    with w.RssSampler(period=0.005) as s:
        big = np.ones(40_000_000 // 8)  # 40 MB held while the block runs
        import time

        time.sleep(0.05)
        del big
    cols = s.columns()
    assert cols["peak_mb"] >= cols["rss_before_mb"] + 30.0
    assert cols["process_peak_mb"] >= cols["peak_mb"] - 1.0


def test_check_exports_on_a_written_run(tmp_path):
    pytest.importorskip("manifold3d")
    ce = _load("check_exports")
    prog = _box_program(hole_r=3.0)
    _write_run(tmp_path / "run", prog, np.eye(3), {})
    row = ce.check_run(tmp_path / "run", tmp_path / "work")
    assert row["kernel_volume_mm3"] == pytest.approx(40 * 20 * 6 - np.pi * 9 * 6, rel=2e-3)
    if importlib.util.find_spec("cadquery") is not None:
        assert row["step_rel_err"] <= ce.STEP_REL_TOL and row["step_solids"] == 1 and row["step_ok"]
    else:
        assert row["step_rel_err"] is None and "cadquery" in row["step_note"]
    from cadflash.track_a.export import find_openscad

    if find_openscad() is not None:
        assert row["scad_rel_err"] <= ce.SCAD_REL_TOL and row["scad_ok"]
    assert ce.summarize([row])["n"] == 1
    assert ce.check_run(tmp_path / "nothing", tmp_path / "work") == {"name": "nothing", "note": "no program"}


def test_export_check_edge_counts_tell_holes_from_touching_pieces():
    ce = _load("check_exports")
    tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    assert ce.edge_counts(tet) == {"scad_open_edges": 0, "scad_shared_edges": 0}
    assert ce.edge_counts(tet[:3]) == {"scad_open_edges": 3, "scad_shared_edges": 0}
    # a second tetrahedron sharing the edge 0-1 only: closed, but that edge has four triangles
    other = np.array([[0, 5, 4], [0, 1, 5], [1, 4, 5], [0, 4, 1]])
    assert ce.edge_counts(np.vstack([tet, other])) == {"scad_open_edges": 0, "scad_shared_edges": 1}


def test_bench_real_help_lists_the_m3_flags():
    p = subprocess.run([sys.executable, str(BENCH / "bench_real.py"), "--help"], capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0
    for flag in ("--check-exports", "--reference-json", "--no-residual-kinds"):
        assert flag in p.stdout


NETWORK = ("urllib", "requests", "http.client", "socket", "httpx", "aiohttp", "ftplib", "webbrowser")


def test_select_real_runs_its_self_test_and_has_no_network_call():
    text = (BENCH / "select_real.py").read_text(encoding="utf-8")
    for mod in NETWORK:
        assert not re.search(rf"^\s*(import|from)\s+{re.escape(mod)}\b", text, re.MULTILINE), mod
    assert "urlopen" not in text and "http://" not in text and "https://" not in text
    p = subprocess.run([sys.executable, str(BENCH / "select_real.py"), "--self-test"], capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "self-test: ok" in p.stdout


def test_select_real_rule_on_a_small_table(tmp_path):
    sr = _load("select_real")
    rows = [{"file_id": "1", "license": "CC0", "num_components": 1, "num_faces": 500, "bbox_x": 10, "bbox_y": 10,
             "bbox_z": 10, "axis_wall_share": 0.95},
            {"file_id": "2", "license": "CC BY-NC", "num_components": 1, "num_faces": 500, "axis_wall_share": 1.0},
            {"file_id": "3", "license": "CC BY", "num_components": 9, "num_faces": 500, "axis_wall_share": 1.0},
            {"file_id": "4", "license": "CC BY", "num_components": 2, "num_faces": 50, "axis_wall_share": 1.0},
            {"file_id": "5", "license": "CC BY-SA", "num_components": 2, "num_faces": 500, "bbox_x": 1, "bbox_y": 50,
             "bbox_z": 50, "axis_wall_share": 1.0},
            {"file_id": "6", "license": "Public Domain", "num_components": 3, "num_faces": 500, "axis_share": 0.5,
             "wall_share": 0.3},
            {"file_id": "thingi_7", "license": "CC0", "num_components": 1, "num_faces": 500, "axis_wall_share": 1.0}]
    res = sr.select(rows, n=10, exclude={"7"})
    assert [r["id"] for r in res["selected"]] == ["1"]
    assert res["funnel"] == {"table": 7, "with_id": 7, "licence": 6, "bodies": 5, "triangles": 4, "aspect": 3,
                             "not_in_real_v0": 2, "axis_wall_share": 1, "share_pending": 0, "selected": 1}
    table = tmp_path / "t.csv"
    with open(table, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    assert len(sr.read_table(table)) == 7


def test_mesh2cad_runner_drops_large_outputs_and_knows_all_40(tmp_path):
    spec = importlib.util.spec_from_file_location("run_mesh2cad", BENCH / "baselines" / "run_mesh2cad.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "model.step").write_bytes(b"x" * 100)
    (tmp_path / "model.py").write_bytes(b"y" * 10)
    (tmp_path / "result.json").write_text("{}")
    assert mod.drop_outputs(tmp_path) == 110
    assert sorted(p.name for p in tmp_path.iterdir()) == ["result.json"]
    p = subprocess.run([sys.executable, str(BENCH / "baselines" / "run_mesh2cad.py"), "--help"], capture_output=True,
                       text=True, timeout=120)
    assert "{dev,all}" in p.stdout and "--keep-outputs" in p.stdout


def test_make_results_m3_sections(tmp_path):
    spec = importlib.util.spec_from_file_location("make_results", ROOT / "tools" / "make_results.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    rows = [{"name": "thingi_1", "exact_iou": 0.95, "success": False, "peak_mb": 400.0,
             "residual_kind_volumes": {"prismatic": 20.0, "cone": 5.0}, "residual_target_volume_mm3": 1000.0,
             "largest_residual_kind": "prismatic", "step_rel_err": 1e-10, "step_solids": 1, "step_valid": True,
             "scad_rel_err": 2e-7, "scad_watertight": True}]
    summ = {"n": 1, "success": 0, "clean_success": 0, "median_exact_iou": 0.95, "budget_exhausted": 1,
            "budget_reported": 1, "median_time_ms": 2000.0, "p90_time_ms": 2000.0, "max_time_ms": 2000.0,
            "median_peak_mb": 400.0, "max_peak_mb": 400.0, "residual_kind_largest_files": {"prismatic": 1},
            "residual_kind_lifts_failing": {"prismatic": 1}, "residual_failing_files": 1}
    _write(tmp_path / "m3_A_real_dev.json", {"date": "2026-12-10", "rows": rows, "summary": summ,
                                            "summary_by_split": {"dev": summ}})
    m2c = [{"name": f"thingi_{i}", "split": "dev" if i < 23 else "test", "status": "ok", "volume_iou": 0.99,
            "iou_method": "exact", "wall_ms": 1000.0 * i, "script_ok": i % 2 == 0, "bodies": 1} for i in range(40)]
    _write(tmp_path / "mesh2cad_real_v0_all.json", {"version": "0.40.0", "rows": m2c, "summary": {
        "n": 40, "step_ok": 40, "success": 40, "median_volume_iou": 0.99, "median_wall_ms": 19500.0, "script_ok": 20},
        "summary_by_split": {"dev": {"n": 23}, "test": {"n": 17}}})
    _write(tmp_path / "a_mesh_v2.json", {"rows": [], "summary": {"multi": {
        "n": 48, "success": 45, "converged_below_success": 0, "median_primary_iou": 0.98}}})
    out = tmp_path / "out.md"
    assert mr.main(["--bench", str(tmp_path), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "## Residual volume by kind (contract K15)" in text
    # seven M3 kinds and offset_skin (M4, package W) as the last column
    assert "| `thingi_1` | 0.9500 | no | 20.0 | 5.0 | - | - | - | - | - | - | 2.50 | prismatic |" in text
    assert "| **share of the residual volume** |  |  | 80.0% | 20.0% |" in text
    assert "| real_v0 dev | M3 tree | 0/1 | 0/1 | 0.9500 | 1/1 | 2,000 | 2,000 | 2,000 | 400 | 400 |" in text
    assert sum(1 for i in range(40) if f"| `thingi_{i}` |" in text.split("## mesh2cad on all 40")[1]) == 40
    assert "| a_mesh_v2 multi | this tree | 45/48 | 0 | 0.9800 |" in text
    assert "<!-- numbers:start" in text and "success 40/40" in text
    assert "max 1.0e-10" in text
    # still runs with nothing there
    assert mr.main(["--bench", str(tmp_path / "empty"), "--out", str(tmp_path / "e.md")]) == 0
