import pytest

from cadflash.core.events import TraceWriter

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def test_index_static_and_trace(tmp_path):
    from fastapi.testclient import TestClient

    from cadflash.ui.server import create_app

    p = tmp_path / "trace.jsonl"
    with TraceWriter(p, track="a", run_id="a-x") as tw:
        tw.emit("run.start", {"input": {}, "config": {}, "policy": "p", "target": {}, "units": "mm"})
        tw.emit("run.end", {"status": "stopped", "steps": 0, "metrics": {}, "timing": {}, "program": [],
                            "outputs": {}})
    c = TestClient(create_app(p))
    r = c.get("/")
    assert r.status_code == 200 and "cadflash" in r.text and "importmap" in r.text
    assert c.get("/app.js").status_code == 200 and c.get("/style.css").status_code == 200
    r = c.get("/api/trace")
    assert r.status_code == 200 and r.text.count("\n") == 2 and '"run.start"' in r.text
    assert TestClient(create_app(None)).get("/api/trace").status_code == 404


def test_static_files_are_packaged():
    from cadflash.ui.server import STATIC

    for name in ("index.html", "app.js", "style.css"):
        assert (STATIC / name).exists()
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "three@0.170.0" in html
