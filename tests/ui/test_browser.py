"""The viewer in a real browser (installed Chrome, else Edge; headless, software WebGL2).

Skipped only when neither browser can be launched (see conftest.browser).
"""
import time

import pytest

pytest.importorskip("playwright")

pytestmark = pytest.mark.browser

READY_MS = 20000
REBUILD = "#view-rebuild canvas.gl"


def replay_all_frames(w, count_colours):
    """Step through every frame with goto(); return (first, last) rebuild-canvas screenshots."""
    page = w.page
    n = page.evaluate("__cadflash.frames")
    assert n >= 3, "expected start, at least one step, and end"
    shots = []
    for i in range(n):
        page.evaluate(f"__cadflash.goto({i})")
        assert page.evaluate("__cadflash.frame") == i
        if i in (0, n - 1):
            shots.append(page.locator(REBUILD).screenshot())
    first, last = shots
    assert count_colours(first) > 50, "first frame of the rebuild pane looks blank"
    assert count_colours(last) > 50, "last frame of the rebuild pane looks blank"
    assert first != last, "first and last frame are identical"
    return first, last


def open_served(w, srv):
    t = time.time()
    w.page.goto(srv.origin + "/")
    w.wait_ready(READY_MS)
    return time.time() - t


@pytest.mark.parametrize("track", ["a", "b"])
def test_served_trace_replays_offline(request, track, live_server, page_watch, count_colours):
    trace = request.getfixturevalue(f"trace_{track}")
    srv = live_server(trace)
    w = page_watch()
    elapsed = open_served(w, srv)
    assert elapsed < READY_MS / 1000
    assert w.page.evaluate("__cadflash.track") == track
    assert w.page.evaluate("__cadflash.server") is True
    replay_all_frames(w, count_colours)
    # playback, keyboard and the slowed-down real-time counter
    w.page.evaluate("__cadflash.goto(0)")
    w.page.keyboard.press("End")
    assert w.page.evaluate("__cadflash.frame") == w.page.evaluate("__cadflash.frames") - 1
    w.page.keyboard.press("Home")
    w.page.keyboard.press("ArrowRight")
    assert w.page.evaluate("__cadflash.frame") == 1
    assert "real time" in w.page.inner_text("#realtime") and "slower" in w.page.inner_text("#realtime")
    w.page.evaluate("__cadflash.setSpeed(4); __cadflash.play()")
    w.page.wait_for_function("__cadflash.frame > 1", timeout=10000)
    w.page.evaluate("__cadflash.pause()")
    assert w.page.locator("#feed .step").count() >= 1
    w.assert_clean()
    assert w.requests, "no requests recorded"
    assert all(u.startswith(srv.origin + "/") for u in w.requests), [u for u in w.requests if not u.startswith(srv.origin)]


def test_target_mesh_and_final_mesh(mesh_trace, live_server, page_watch):
    srv = live_server(mesh_trace)
    w = page_watch()
    open_served(w, srv)
    info = w.page.evaluate("__cadflash.info()")
    assert info["targetMesh"] is True and info["finalMesh"] is True
    w.page.evaluate("__cadflash.goto(__cadflash.frames - 1)")
    assert "model.stl" in w.page.inner_text("#badge")
    assert "triangles" in w.page.inner_text("#target-sub")
    w.assert_clean()


def test_shared_replay_opens_from_file_url(tmp_path, demo_runs, page_watch, count_colours):
    from cadflash.ui.share import write_share_html

    for track, trace in demo_runs.items():
        html = tmp_path / f"replay-{track}.html"
        write_share_html(trace, html)
        url = html.resolve().as_uri()
        w = page_watch()
        w.page.goto(url)
        w.wait_ready(READY_MS)
        assert w.page.evaluate("__cadflash.embedded") is True
        assert w.page.evaluate("__cadflash.server") is False
        assert w.page.evaluate("__cadflash.track") == track
        replay_all_frames(w, count_colours)
        assert w.page.locator("#program input").count() == 0  # editing needs the server
        w.assert_clean()
        assert w.requests == [url], w.requests


def test_upload_stl_through_the_page(tmp_path, box_stl, live_server, page_watch):
    srv = live_server(None, out_dir=tmp_path / "out")
    w = page_watch()
    w.page.goto(srv.origin + "/")
    w.page.wait_for_function("window.__cadflash && window.__cadflash.server === true", timeout=READY_MS)
    assert w.page.evaluate("__cadflash.frames") == 0
    w.page.set_input_files("#file", str(box_stl))
    w.page.wait_for_function("__cadflash.ready && __cadflash.info().runId !== null", timeout=60000)
    assert w.page.evaluate("__cadflash.error") is None
    assert w.page.evaluate("__cadflash.track") == "a" and w.page.evaluate("__cadflash.frames") >= 3
    rid = w.page.evaluate("__cadflash.info().runId")
    assert (tmp_path / "out" / "ui-runs" / rid / "trace.jsonl").is_file()
    w.page.evaluate("__cadflash.goto(__cadflash.frames - 1)")
    links = w.page.locator("#program .outputs a[href^='/api/file']")
    assert links.count() >= 1
    w.assert_clean()


def test_edit_a_parameter_reruns_the_executor(trace_a, live_server, page_watch):
    srv = live_server(trace_a)
    w = page_watch()
    open_served(w, srv)
    w.page.evaluate("__cadflash.goto(__cadflash.frames - 1)")
    if w.page.locator("#raw").get_attribute("open") is None:  # the run has a parameter table: open 'all numbers'
        w.page.click("#raw > summary")
    inputs = w.page.locator("#program .raw input")
    assert inputs.count() > 0
    first = inputs.first
    first.fill(str(float(first.input_value()) + 3.0))
    w.page.wait_for_function("document.querySelector('#edit-status') && /IoU/.test(document.querySelector('#edit-status').textContent)",
                             timeout=10000)
    assert "edited program" in w.page.inner_text("#badge")
    w.assert_clean()


def test_dropping_an_unsupported_file_shows_a_message(trace_a, live_server, page_watch, tmp_path):
    srv = live_server(trace_a)
    w = page_watch()
    open_served(w, srv)
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    w.page.set_input_files("#file", str(p))
    w.page.wait_for_selector("#toast:not([hidden])", timeout=5000)
    assert "notes.txt" in w.page.inner_text("#toast")
    assert w.page.evaluate("__cadflash.ready") is True
