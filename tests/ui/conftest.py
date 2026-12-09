"""Fixtures for the viewer tests: demo traces, a live local server, and a headless browser.

Browser tests use the Chrome or Edge that is already installed (Playwright ``channel=``), so no
browser is downloaded. They skip only when neither can be launched.
"""
from __future__ import annotations

import json
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # paramparts (helpers shared with tools/)

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

BROWSER_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class LiveServer:
    def __init__(self, app):
        import uvicorn

        self.port = free_port()
        self.origin = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        t = time.time()
        while not self.server.started:
            if time.time() - t > 15:
                raise RuntimeError("server did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


@pytest.fixture
def live_server():
    """``live_server(trace_path=None, out_dir=...)`` -> started LiveServer (stopped at teardown)."""
    from cadflash.ui.server import create_app

    started = []

    def make(trace_path=None, out_dir="cadflash_out"):
        srv = LiveServer(create_app(trace_path, out_dir=out_dir)).__enter__()
        started.append(srv)
        return srv

    yield make
    for s in started:
        s.__exit__()


@pytest.fixture(scope="session")
def demo_runs(tmp_path_factory):
    """Track A and Track B demo runs (seed 0) written once per session; values are trace paths."""
    from cadflash.cli import available_tracks

    root = tmp_path_factory.mktemp("demo")
    tracks = available_tracks()
    out = {}
    for t in ("a", "b"):
        if t in tracks:
            tracks[t].run_demo(0, root / f"{t}-0", "search")
            out[t] = root / f"{t}-0" / "trace.jsonl"
    return out


@pytest.fixture(scope="session")
def trace_a(demo_runs):
    if "a" not in demo_runs:
        pytest.skip("track A is not available")
    return demo_runs["a"]


@pytest.fixture(scope="session")
def trace_b(demo_runs):
    if "b" not in demo_runs:
        pytest.skip("track B is not available")
    return demo_runs["b"]


@pytest.fixture(scope="session")
def mesh_trace(trace_a, tmp_path_factory):
    """A Track A trace whose run.start carries a ``target_mesh`` and whose folder has a model.stl."""
    import trimesh

    from cadflash.ui.meshcodec import mesh_payload

    d = tmp_path_factory.mktemp("meshtrace")
    box = trimesh.creation.box(extents=(40.0, 30.0, 10.0))
    box.apply_translation((0, 0, 5))
    lines = trace_a.read_text(encoding="utf-8").splitlines()
    ev = json.loads(lines[0])
    assert ev["type"] == "run.start"
    ev["data"]["target_mesh"] = mesh_payload(box.vertices, box.faces)
    lines[0] = json.dumps(ev, separators=(",", ":"))
    (d / "trace.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if (trace_a.parent / "model.stl").exists():
        shutil.copy(trace_a.parent / "model.stl", d / "model.stl")
    else:
        box.export(str(d / "model.stl"))
    return d / "trace.jsonl"


@pytest.fixture(scope="session")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    pw = sync_api.sync_playwright().start()
    b, errors = None, []
    for channel in ("chrome", "msedge"):
        try:
            b = pw.chromium.launch(channel=channel, headless=True, args=BROWSER_ARGS)
            break
        except Exception as e:  # not installed, or cannot start
            errors.append(f"{channel}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
    if b is None:
        pw.stop()
        pytest.skip("neither Chrome nor Edge could be launched: " + "; ".join(errors))
    yield b
    b.close()
    pw.stop()


class PageWatch:
    """A page with console errors, page errors and every request URL recorded."""

    def __init__(self, browser, **ctx):
        self.context = browser.new_context(viewport={"width": 1280, "height": 800}, **ctx)
        self.page = self.context.new_page()
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.requests: list[str] = []
        self.page.on("console", lambda m: self.console_errors.append(m.text) if m.type == "error" else None)
        self.page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        self.page.on("request", lambda r: self.requests.append(r.url))

    def wait_ready(self, timeout_ms: int = 20000):
        self.page.wait_for_function("() => window.__cadflash && (window.__cadflash.ready || window.__cadflash.error)",
                                    timeout=timeout_ms)
        err = self.page.evaluate("window.__cadflash.error")
        assert err is None, f"viewer error: {err}"
        assert self.page.evaluate("window.__cadflash.ready") is True

    def assert_clean(self):
        assert self.page_errors == [], self.page_errors
        assert self.console_errors == [], self.console_errors

    def close(self):
        self.context.close()


@pytest.fixture
def page_watch(browser):
    made = []

    def make(**ctx):
        w = PageWatch(browser, **ctx)
        made.append(w)
        return w

    yield make
    for w in made:
        w.close()


@pytest.fixture
def count_colours():
    """PNG bytes -> number of distinct RGB colours."""
    import io

    from PIL import Image

    def count(png_bytes: bytes) -> int:
        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        return len(im.getcolors(maxcolors=1 << 24) or [])

    return count


@pytest.fixture
def box_stl(tmp_path) -> Path:
    import trimesh

    p = tmp_path / "box.stl"
    trimesh.creation.box(extents=(30.0, 20.0, 10.0)).export(str(p))
    return p
