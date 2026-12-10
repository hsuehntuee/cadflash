"""Editing endpoints of the viewer server (contract K10): parameter tables, exact preview, export zip,
and the summary fields injected into served traces."""
import io
import json
import zipfile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from paramparts import SUMMARY, apply_by_hand, flange_program, flange_table, write_flange_run  # noqa: E402


def client(trace=None, out_dir="cadflash_out"):
    from fastapi.testclient import TestClient

    from cadflash.ui.server import create_app

    return TestClient(create_app(trace, out_dir=out_dir))


def ndjson(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def decode_mesh(p):
    import base64

    import numpy as np

    assert p["kind"] == "mesh" and p["encoding"] == "f32-u32-b64"
    v = np.frombuffer(base64.b64decode(p["vertices"]), "<f4").reshape(-1, 3)
    f = np.frombuffer(base64.b64decode(p["faces"]), "<u4").reshape(-1, 3)
    assert len(v) == p["n_vertices"] and len(f) == p["n_faces"] > 0 and int(f.max()) < len(v)
    return v, f


def zip_names(content: bytes) -> set:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        assert z.testzip() is None
        return set(z.namelist())


# ---------------------------------------------------------------- /api/execute, preview "mesh"

def test_mesh_preview_of_a_shared_hole_diameter_matches_the_kernel():
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing")
    prog, table = flange_program(), flange_table()
    body = {"program": prog, "params": table, "values": {"mount_hole_d": 7.0}, "preview": "mesh"}
    r = client().post("/api/execute", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    v, f = decode_mesh(out["mesh"])
    edited = apply_by_hand(prog, table, {"mount_hole_d": 7.0})
    expect = float(mk.program_to_manifold(edited).volume())
    assert out["volume_mm3"] == pytest.approx(expect, rel=1e-6)
    # the four holes of the bolt circle got the new radius, nothing else moved
    assert [a["params"]["r"] for a in out["program"][3:7]] == pytest.approx([3.5] * 4)
    assert out["program"][2]["params"]["r"] == pytest.approx(6.0)
    for a, b in zip(out["program"], edited):
        assert a["op"] == b["op"]
    assert out["warnings"] == [] and out["bodies"] == 1
    assert isinstance(out["ms"], float) and out["ms"] > 0
    assert "cleanliness" in out  # null when the cleanliness module is missing
    # the mesh bounds are those of the part (80 x 60 plate, boss up to 18 mm)
    assert v[:, 2].max() == pytest.approx(18.0, abs=1e-4) and v[:, 0].max() == pytest.approx(40.0, abs=1e-4)


def test_mesh_preview_without_values_reproduces_the_program():
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing")
    prog = flange_program()
    c = client()
    out = c.post("/api/execute", json={"program": prog, "params": flange_table(), "preview": "mesh", "fast": True}).json()
    assert out["volume_mm3"] == pytest.approx(float(mk.program_to_manifold(prog).volume()), rel=1e-9)
    assert out["cleanliness"] is None and out["checked"] is False
    full = c.post("/api/execute", json={"program": prog, "params": flange_table(), "preview": "mesh"}).json()
    assert full["checked"] is True and full["mesh"] == out["mesh"] and full["volume_mm3"] == out["volume_mm3"]
    pytest.importorskip("cadflash.track_a.cleanliness")
    assert isinstance(full["cleanliness"], dict) and full["cleanliness"]["n_ops"] == 12


def test_mesh_preview_reports_warnings_instead_of_failing():
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing")
    # a bolt circle larger than its limit pushes the holes off the plate: they no longer cut anything
    body = {"program": flange_program(), "params": flange_table(), "values": {"bolt_circle_d": 140.0},
            "preview": "mesh"}
    r = client().post("/api/execute", json=body)
    assert r.status_code == 200, r.text
    w = r.json()["warnings"]
    assert any("bolt_circle_d" in x and "limits" in x for x in w), w
    assert sum("no longer changes the solid" in x for x in w) == 4, w
    assert "operation 4 (hole) no longer changes the solid" in w
    body["fast"] = True  # the fast preview keeps the limit warning, not the per-operation checks
    w = client().post("/api/execute", json=body).json()["warnings"]
    assert len(w) == 1 and "bolt_circle_d" in w[0]


def test_mesh_preview_reports_separate_bodies_and_empty_solids():
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing")

    def box(cx):
        return {"op": "extrude", "params": {"plane": "XY", "profile": {"type": "rect", "cx": cx, "cy": 0, "w": 4, "h": 4},
                                            "z0": 0, "z1": 4, "mode": "add"}}

    out = client().post("/api/execute", json={"program": [box(0), box(20)], "preview": "mesh"}).json()
    assert out["bodies"] == 2 and any("2 separate bodies" in w for w in out["warnings"])
    cut = {"op": "extrude", "params": {"plane": "XY", "profile": {"type": "rect", "cx": 0, "cy": 0, "w": 10, "h": 10},
                                       "z0": -1, "z1": 5, "mode": "cut"}}
    out = client().post("/api/execute", json={"program": [box(0), cut], "preview": "mesh"}).json()
    assert out["volume_mm3"] == 0 and any("empty" in w for w in out["warnings"])


def test_the_m1_body_still_returns_voxels_and_params_apply_to_voxels():
    from cadflash.core.events import decode_voxels

    prog = flange_program()
    body = {"program": prog, "shape": [50, 40, 12], "origin": [-50.0, -40.0, 0.0], "pitch": 2.0}
    r = client().post("/api/execute", json=body)
    assert r.status_code == 200
    p = r.json()
    assert p["kind"] == "voxels" and "warnings" not in p and "program" not in p
    base = int(decode_voxels(p).sum())
    r = client().post("/api/execute", json={**body, "params": flange_table(), "values": {"boss_height": 4.0}})
    p2 = r.json()
    assert r.status_code == 200 and p2["kind"] == "voxels" and p2["warnings"] == []
    assert int(decode_voxels(p2).sum()) < base
    assert p2["program"][1]["params"]["z1"] == pytest.approx(10.0)


def test_apply_without_the_params_module_matches_the_reference_arithmetic():
    from cadflash.ui.editing import _apply_here, check_table, evaluate_ref

    t = check_table(flange_table())
    vals = {"bolt_circle_d": 50.0, "plate_thickness": 8.0, "pocket_depth": 2.0}
    got = _apply_here(flange_program(), t, vals)
    assert got == apply_by_hand(flange_program(), flange_table(), vals)
    assert got[7]["params"]["z0"] == pytest.approx(6.0) and got[7]["params"]["z1"] == pytest.approx(8.0)
    assert evaluate_ref({"const": 1.0, "terms": [["a", 2.0], ["b", 4.0, "sin", 30.0]]}, {"a": 3.0, "b": 1.0}) == pytest.approx(9.0)


@pytest.mark.parametrize("mutate, word", [
    (lambda b: b["values"].update(nope=1.0), "nope"),
    (lambda b: b["values"].update(mount_hole_d="x"), "mount_hole_d"),
    (lambda b: b["values"].update(mount_hole_d=float("nan")), None),
    (lambda b: b["params"]["params"].append(dict(b["params"]["params"][0])), "defined twice"),
    (lambda b: b["params"]["params"][0].update(name="a b"), "invalid name"),
    (lambda b: b["params"]["refs"][0]["terms"].append(["ghost", 1.0]), "ghost"),
    # with cadflash.track_a.params installed its messages name the parameter; without, ours name the operation
    (lambda b: b["params"]["refs"][0].update(path=["profile", "nothere", "x"]), ("operation 1", "plate_thickness")),
    (lambda b: b["params"]["refs"][0].update(step=99), ("operation 100", "plate_thickness")),
    (lambda b: b["params"]["refs"][0]["terms"][0].extend(["tan", 3.0]), "cos"),
    (lambda b: b["params"].update(params="x"), "params.params"),
    (lambda b: b.update(preview="pixels"), "preview"),
    (lambda b: b.update(fast="yes"), "fast"),
    (lambda b: b.pop("params"), "values need a parameter table"),
    (lambda b: b["values"].update(plate_thickness=-50.0), ("operation 1 (extrude)", "plate_thickness")),
])
def test_execute_rejects_bad_tables_and_values(mutate, word):
    body = {"program": flange_program(), "params": flange_table(), "values": {"mount_hole_d": 6.0}, "preview": "mesh"}
    mutate(body)
    if word is None:  # NaN is not valid JSON: send it raw
        r = client().post("/api/execute", content=json.dumps(body).encode(), headers={"content-type": "application/json"})
    else:
        r = client().post("/api/execute", json=body)
    assert r.status_code == 400, r.text
    if word:
        msg = r.json()["error"]
        assert any(w in msg for w in ((word,) if isinstance(word, str) else word)), msg


def test_execute_rejects_oversize_programs():
    from cadflash.ui.server import MAX_PROGRAM

    r = client().post("/api/execute", json={"program": flange_program() * (MAX_PROGRAM // 12 + 1), "preview": "mesh"})
    assert r.status_code == 400 and "at most" in r.json()["error"]


def test_health_lists_features():
    f = client().get("/api/health").json()["features"]
    assert set(f) == {"mesh", "params", "unlink", "cleanliness", "step"} and all(isinstance(v, bool) for v in f.values())


# ---------------------------------------------------------------- /api/export

def test_export_zip_of_an_edited_part(tmp_path):
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing")
    body = {"program": flange_program(), "params": flange_table(), "values": {"mount_hole_d": 7.0},
            "formats": ["program", "params", "py", "scad", "stl"]}
    r = client(out_dir=tmp_path).post("/api/export", json=body)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"]
    names = zip_names(r.content)
    assert names == {"program.json", "params.json", "model.py", "model.scad", "model.stl"}
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        prog = json.loads(z.read("program.json"))
        table = json.loads(z.read("params.json"))
        stl = z.read("model.stl")
    prog = prog["program"] if isinstance(prog, dict) else prog
    assert [a["params"]["r"] for a in prog[3:7]] == pytest.approx([3.5] * 4)
    assert {p["name"]: p["value"] for p in table["params"]}["mount_hole_d"] == 7.0
    import trimesh

    m = trimesh.load(io.BytesIO(stl), file_type="stl")
    edited = apply_by_hand(flange_program(), flange_table(), {"mount_hole_d": 7.0})
    assert m.volume == pytest.approx(float(mk.program_to_manifold(edited).volume()), rel=1e-4)
    # the temporary folder is gone
    assert not any((tmp_path / "ui-exports").iterdir())


def test_export_without_a_table_has_no_params_json(tmp_path):
    r = client(out_dir=tmp_path).post("/api/export", json={"program": flange_program(), "formats": ["program", "params", "scad"]})
    assert r.status_code == 200, r.text
    assert zip_names(r.content) == {"program.json", "model.scad"}


@pytest.mark.parametrize("mutate, word", [
    (lambda b: b["values"].update(mount_hole_d=12.0), "mount_hole_d"),
    (lambda b: b["values"].update(plate_thickness=0.5), "plate_thickness"),
    (lambda b: b["values"].update(hole_d=3.0), "hole_d"),
    (lambda b: b.update(formats=["stl", "dwg"]), "dwg"),
    (lambda b: b.update(formats=[]), "formats"),
    (lambda b: b.update(program=[{"op": "teleport", "params": {}}], params=None, values=None), "teleport"),
    (lambda b: b.update(program=[], params=None, values=None), "no operation"),
    (lambda b: b.update(program="../../etc/passwd"), "program"),
])
def test_export_rejects_bad_requests_naming_the_problem(tmp_path, mutate, word):
    body = {"program": flange_program(), "params": flange_table(), "values": {"mount_hole_d": 6.0}}
    mutate(body)
    r = client(out_dir=tmp_path).post("/api/export", json=body)
    assert r.status_code == 400, r.text
    assert word in r.json()["error"], r.json()["error"]
    assert not (tmp_path / "ui-exports").exists() or not any((tmp_path / "ui-exports").iterdir())


@pytest.mark.cad
def test_export_with_step(tmp_path):
    pytest.importorskip("cadquery")
    body = {"program": flange_program(), "params": flange_table(), "values": {"mount_hole_d": 7.0},
            "formats": ["program", "params", "py", "scad", "stl", "step"]}
    r = client(out_dir=tmp_path).post("/api/export", json=body)
    assert r.status_code == 200, r.text
    names = zip_names(r.content)
    assert {"program.json", "params.json", "model.py", "model.scad", "model.stl", "model.step"} <= names
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        assert z.read("model.step").startswith(b"ISO-10303-21")


# ---------------------------------------------------------------- summary injection

def test_served_trace_gets_summary_fields_and_params(tmp_path):
    trace = write_flange_run(tmp_path / "run", summary=SUMMARY)
    before = trace.read_bytes()
    end = ndjson(client(trace).get("/api/trace").text)[-1]
    d = end["data"]
    assert end["type"] == "run.end"
    assert d["params"] == flange_table()
    assert d["cleanliness"] == SUMMARY["cleanliness"] and d["cleanup"] == SUMMARY["cleanup"]
    assert d["unexplained"] == SUMMARY["unexplained"]
    assert d["exact_iou"] == 0.9612 and d["summary_status"] == "approximate" and d["status"] == "converged"
    assert trace.read_bytes() == before
    from cadflash.core.events import validate_trace

    validate_trace(ndjson(client(trace).get("/api/trace").text))


def test_served_trace_without_side_files_is_the_m1_trace(tmp_path):
    from cadflash.ui.meshcodec import inject_final_mesh, load_final_mesh

    trace = write_flange_run(tmp_path / "run", with_params=False)
    served = client(trace).get("/api/trace").text
    m1 = inject_final_mesh(trace.read_text(encoding="utf-8"), load_final_mesh(trace))
    assert served == m1
    d = ndjson(served)[-1]["data"]
    for k in ("params", "cleanliness", "cleanup", "unexplained", "exact_iou", "summary_status"):
        assert k not in d


def test_broken_side_files_change_nothing(tmp_path):
    trace = write_flange_run(tmp_path / "run", with_params=False)
    (trace.parent / "summary.json").write_text("{not json", encoding="utf-8")
    (trace.parent / "params.json").write_text('{"params": "x"}', encoding="utf-8")
    d = ndjson(client(trace).get("/api/trace").text)[-1]["data"]
    assert "params" not in d and "summary_status" not in d


def test_share_embeds_the_same_fields(tmp_path):
    import base64
    import gzip
    import re

    from cadflash.ui.share import build_share_html

    trace = write_flange_run(tmp_path / "run", summary=SUMMARY)
    m = re.search(r'id="cadflash-trace" data-encoding="gzip-b64"[^>]*>\s*(.*?)</script>', build_share_html(trace), re.S)
    text = gzip.decompress(base64.b64decode(m.group(1).strip())).decode("utf-8")
    d = ndjson(text)[-1]["data"]
    assert d["params"]["params"][0]["name"] == "plate_thickness" and d["exact_iou"] == 0.9612


def test_export_keeps_working_when_the_scripts_refuse_a_parameter_name(tmp_path):
    """A table name the script generator reserves (if it reserves any) costs the named head of the
    scripts, not the export: params.json still carries the edited table."""
    table = flange_table()
    for p in table["params"]:
        if p["name"] == "plate_corner_r":
            p["name"] = "corner_r"
    for r in table["refs"]:
        r["terms"] = [[("corner_r" if t[0] == "plate_corner_r" else t[0]), *t[1:]] for t in r["terms"]]
    body = {"program": flange_program(), "params": table, "values": {"corner_r": 3.0}, "formats": ["params", "py", "scad"]}
    r = client(out_dir=tmp_path).post("/api/export", json=body)
    assert r.status_code == 200, r.text
    assert zip_names(r.content) == {"params.json", "model.py", "model.scad"}
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        t = json.loads(z.read("params.json"))
    assert {p["name"]: p["value"] for p in t["params"]}["corner_r"] == 3.0
