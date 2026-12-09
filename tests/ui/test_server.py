"""Viewer server: every endpoint through FastAPI's TestClient (no browser)."""
import json
import re

import numpy as np
import pytest

from cadflash.core.events import TraceWriter, decode_voxels, read_trace, validate_trace

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def client(trace=None, out_dir="cadflash_out", **kw):
    from fastapi.testclient import TestClient

    from cadflash.ui.server import create_app

    return TestClient(create_app(trace, out_dir=out_dir, **kw))


def ndjson(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def small_trace(path):
    with TraceWriter(path, track="a", run_id="a-x") as tw:
        tw.emit("run.start", {"input": {}, "config": {}, "policy": "p", "target": {}, "units": "mm"})
        tw.emit("run.end", {"status": "stopped", "steps": 0, "metrics": {}, "timing": {}, "program": [], "outputs": {}})
    return path


# ---------------------------------------------------------------- static page

def test_index_and_static_files_have_no_external_references(tmp_path):
    c = client(small_trace(tmp_path / "trace.jsonl"))
    r = c.get("/")
    assert r.status_code == 200 and "cadflash" in r.text
    assert "importmap" not in r.text and "cdn" not in r.text.lower()
    for name in ("app.js", "style.css", "gl.js", "geometry.js", "viewport3d.js", "sketch2d.js", "trace.js", "theme.js"):
        rr = c.get("/" + name)
        assert rr.status_code == 200, name
        assert not re.search(r"https?://", rr.text), f"{name} references an external URL"
    assert c.get("/favicon.ico").status_code == 200


def test_static_modules_only_import_local_files():
    from cadflash.ui.server import STATIC

    for js in STATIC.glob("*.js"):
        for m in re.finditer(r'^\s*import\b.*?from\s+"([^"]+)"', js.read_text(encoding="utf-8"), re.M):
            assert m.group(1).startswith("./"), f"{js.name} imports {m.group(1)}"
            assert (STATIC / m.group(1)[2:]).is_file()


def test_health_and_trace(tmp_path):
    p = small_trace(tmp_path / "trace.jsonl")
    c = client(p)
    h = c.get("/api/health").json()
    assert h["ok"] is True and h["trace"] == str(p)
    r = c.get("/api/trace")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    assert r.headers["x-trace-name"] == "trace.jsonl"
    evs = ndjson(r.text)
    assert [e["type"] for e in evs] == ["run.start", "run.end"]
    assert "final_mesh" not in evs[-1]["data"]  # no model.stl next to this trace
    assert client(None).get("/api/trace").status_code == 404


def test_trace_gets_final_mesh_from_model_stl_without_touching_the_file(mesh_trace):
    before = mesh_trace.read_bytes()
    evs = ndjson(client(mesh_trace).get("/api/trace").text)
    fm = evs[-1]["data"]["final_mesh"]
    assert evs[-1]["type"] == "run.end"
    assert fm["kind"] == "mesh" and fm["encoding"] == "f32-u32-b64" and fm["n_faces"] > 0
    assert evs[0]["data"]["target_mesh"]["kind"] == "mesh"
    assert mesh_trace.read_bytes() == before
    validate_trace(evs)


# ---------------------------------------------------------------- /api/run

def test_run_mesh_returns_trace_and_creates_run_dir(tmp_path, box_stl):
    out = tmp_path / "out"
    c = client(out_dir=out)
    r = c.post("/api/run?kind=mesh&name=box.stl", content=box_stl.read_bytes())
    assert r.status_code == 200, r.text
    evs = ndjson(r.text)
    assert evs[0]["type"] == "run.start" and evs[-1]["type"] == "run.end"
    validate_trace(evs)
    rid = r.headers["x-run-id"]
    run_dir = out / "ui-runs" / rid
    assert run_dir.is_dir() and (run_dir / "box.stl").is_file() and (run_dir / "trace.jsonl").is_file()
    if (run_dir / "model.stl").is_file():
        assert evs[-1]["data"]["final_mesh"]["kind"] == "mesh"
        assert "final_mesh" not in read_trace(run_dir / "trace.jsonl")[-1]["data"]  # file on disk unchanged
    # outputs of that run can be downloaded, and only those
    names = [p.name for p in run_dir.iterdir() if p.is_file()]
    f = c.get(f"/api/file?run={rid}&name={names[0]}")
    assert f.status_code == 200 and f.content == (run_dir / names[0]).read_bytes()
    assert c.get(f"/api/file?run={rid}&name=nope.txt").status_code == 404


def test_run_image(tmp_path, trace_b):
    png = trace_b.parent / "input.png"
    if not png.exists():
        pytest.skip("track B demo wrote no input.png")
    r = client(out_dir=tmp_path).post("/api/run?kind=image&name=sketch.png", content=png.read_bytes())
    assert r.status_code == 200, r.text
    evs = ndjson(r.text)
    assert evs[0]["track"] == "b" and evs[-1]["type"] == "run.end"


@pytest.mark.parametrize("name", ["../evil.stl", "..\\evil.stl", "a/b.stl", "C:evil.stl", "..", "x\x00.stl", ""])
def test_run_rejects_path_traversal_names(tmp_path, name):
    from urllib.parse import quote

    r = client(out_dir=tmp_path).post(f"/api/run?kind=mesh&name={quote(name)}", content=b"solid x\nendsolid x\n")
    assert r.status_code == 400
    assert "error" in r.json()
    assert not (tmp_path / "ui-runs").exists() or not any((tmp_path / "ui-runs").iterdir())
    assert not (tmp_path / "evil.stl").exists() and not (tmp_path.parent / "evil.stl").exists()


def test_run_rejects_wrong_kind_or_extension(tmp_path):
    c = client(out_dir=tmp_path)
    assert c.post("/api/run?kind=mesh&name=a.png", content=b"x").status_code == 400
    assert c.post("/api/run?kind=image&name=a.stl", content=b"x").status_code == 400
    assert c.post("/api/run?kind=video&name=a.stl", content=b"x").status_code == 400
    assert c.post("/api/run?kind=mesh&name=a.stl", content=b"").status_code == 400


def test_run_rejects_oversize_body(tmp_path):
    c = client(out_dir=tmp_path, max_upload=1000)
    r = c.post("/api/run?kind=mesh&name=big.stl", content=b"x" * 1001)
    assert r.status_code == 413 and "too large" in r.json()["error"]
    assert not (tmp_path / "ui-runs").exists()


def test_default_upload_limit_is_64_mb():
    from cadflash.ui.server import MAX_UPLOAD

    assert MAX_UPLOAD == 64 * 1024 * 1024


def test_run_reports_pipeline_errors_as_json(tmp_path):
    r = client(out_dir=tmp_path).post("/api/run?kind=mesh&name=broken.stl", content=b"this is not a mesh")
    assert r.status_code in (422, 500)
    assert "broken.stl" in r.json()["error"]


def test_safe_upload_name():
    from cadflash.ui.server import BadRequest, safe_upload_name

    assert safe_upload_name("part one (v2).STL", "mesh") == "part one _v2_.STL"
    assert safe_upload_name("sketch.jpeg", "image") == "sketch.jpeg"
    for bad in ("../x.stl", "x/y.stl", "x.exe", "..stl", "c:x.stl"):
        with pytest.raises(BadRequest):
            safe_upload_name(bad, "mesh")


# ---------------------------------------------------------------- /api/execute

def one_extrude(**kw):
    a = {"op": "extrude", "params": {"plane": "XY", "profile": {"type": "rect", "cx": 10, "cy": 10, "w": 10, "h": 6},
                                     "z0": 0, "z1": 5, "mode": "add"}}
    return {"program": [a], "shape": [20, 20, 20], "origin": [0, 0, 0], "pitch": 1.0, **kw}


def test_execute_one_extrude():
    r = client().post("/api/execute", json=one_extrude())
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["kind"] == "voxels" and p["shape"] == [20, 20, 20]
    grid = decode_voxels(p)
    # voxel centres inside x 5..15 (10), y 7..13 (6), z 0..5 (5)
    assert int(grid.sum()) == 10 * 6 * 5
    assert grid[5:15, 7:13, 0:5].all()


def test_execute_with_a_hole_matches_the_executor():
    from cadflash.core.dsl import Action
    from cadflash.track_a.executor import VoxelExecutor

    body = one_extrude()
    body["program"].append({"op": "hole", "params": {"plane": "XY", "cx": 10, "cy": 10, "r": 2}})
    p = client().post("/api/execute", json=body).json()
    ref = VoxelExecutor((20, 20, 20), (0, 0, 0), 1.0).execute([Action.from_dict(a) for a in body["program"]])
    assert np.array_equal(decode_voxels(p), ref)


@pytest.mark.parametrize("mutate, word", [
    (lambda b: b["program"][0]["params"].update(z0=9, z1=1), "z0"),
    (lambda b: b["program"][0]["params"]["profile"].update(w=-1), "w and h"),
    (lambda b: b["program"].append({"op": "teleport", "params": {}}), "teleport"),
    (lambda b: b["program"].append("extrude"), "action"),
    (lambda b: b.update(shape=[20, 20]), "shape"),
    (lambda b: b.update(shape=[20, 20, 5000]), "shape"),
    (lambda b: b.update(pitch=0), "pitch"),
    (lambda b: b.update(origin=[0, "x", 0]), "origin"),
    (lambda b: b.update(program="nope"), "program"),
])
def test_execute_rejects_invalid_programs(mutate, word):
    body = one_extrude()
    mutate(body)
    r = client().post("/api/execute", json=body)
    assert r.status_code == 400
    assert word in r.json()["error"]


def test_execute_rejects_non_json():
    r = client().post("/api/execute", content=b"{nope", headers={"content-type": "application/json"})
    assert r.status_code == 400


# ---------------------------------------------------------------- /api/file

@pytest.mark.parametrize("run, name", [
    ("..", "trace.jsonl"), ("x/../..", "a"), ("ok", "../secret.txt"), ("ok", "..\\secret.txt"), ("ok", ".."), ("ok", ""),
    ("ok", "C:secret.txt"),
])
def test_file_rejects_traversal(tmp_path, run, name):
    (tmp_path / "secret.txt").write_text("no")
    (tmp_path / "ui-runs" / "ok").mkdir(parents=True)
    (tmp_path / "ui-runs" / "secret.txt").write_text("no")
    r = client(out_dir=tmp_path).get("/api/file", params={"run": run, "name": name})
    assert r.status_code in (400, 404)
    assert r.content != b"no"


# ---------------------------------------------------------------- mesh codec

def test_mesh_payload_round_trip_and_injection(tmp_path):
    import base64

    import trimesh

    from cadflash.ui.meshcodec import inject_final_mesh, load_final_mesh, mesh_payload

    box = trimesh.creation.box()
    p = mesh_payload(box.vertices, box.faces)
    assert (p["n_vertices"], p["n_faces"]) == (8, 12)
    v = np.frombuffer(base64.b64decode(p["vertices"]), "<f4").reshape(-1, 3)
    f = np.frombuffer(base64.b64decode(p["faces"]), "<u4").reshape(-1, 3)
    assert np.allclose(v, box.vertices) and np.array_equal(f, box.faces)
    with pytest.raises(ValueError):
        mesh_payload(box.vertices, box.faces + 100)

    t = small_trace(tmp_path / "trace.jsonl")
    assert load_final_mesh(t) is None
    box.export(str(tmp_path / "model.stl"))
    assert load_final_mesh(t)["n_faces"] == 12
    assert load_final_mesh(t, max_triangles=11) is None  # too large: skipped silently
    (tmp_path / "model.stl").write_bytes(b"garbage")
    assert load_final_mesh(t) is None
    text = inject_final_mesh(t.read_text(encoding="utf-8"), p)
    evs = ndjson(text)
    assert evs[-1]["data"]["final_mesh"]["n_faces"] == 12 and "final_mesh" not in evs[0]["data"]
