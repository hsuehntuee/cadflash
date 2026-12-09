"""The Parameters panel, the exact live preview, 'Export edited' and the result card in a real browser."""
import io
import zipfile

import pytest

pytest.importorskip("playwright")

from paramparts import SUMMARY, apply_by_hand, flange_program, flange_table, write_flange_run  # noqa: E402

pytestmark = pytest.mark.browser
READY_MS = 20000


@pytest.fixture
def flange_run(tmp_path):
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing: no exact preview")
    return write_flange_run(tmp_path / "run", summary=SUMMARY)


def open_end(w, url):
    w.page.goto(url)
    w.wait_ready(READY_MS)
    w.page.evaluate("__cadflash.goto(__cadflash.frames - 1)")


def row(w, name):
    return w.page.locator(f"#params-panel .prow[data-name='{name}']")


def test_parameter_edit_shows_the_exact_part(flange_run, live_server, page_watch):
    from cadflash.track_a.mesh_kernel import program_to_manifold

    srv = live_server(flange_run)
    w = page_watch()
    open_end(w, srv.origin + "/")
    info = w.page.evaluate("__cadflash.params()")
    assert info["source"] == "trace" and info["editable"] is True
    assert info["names"] == [p["name"] for p in flange_table()["params"]]
    assert w.page.locator("#params-panel .prow").count() == 9
    assert "drives 4 features" in row(w, "mount_hole_d").inner_text()
    assert w.page.locator("#raw").get_attribute("open") is None  # the raw grid waits under 'all numbers'
    # result card: exact IoU, the summary's status, cleanliness with the defect named, clean-up, unexplained
    card = " ".join(w.page.inner_text("#result").split())
    assert "exact IoU" in card and "0.9612" in card and "loop's voxel IoU" in card
    assert "approximate" in card and "loop said converged" in card
    assert "clean: no (redundant #10)" in card
    assert "13 → 12" in card and "hole r 0.3" in card
    assert w.page.locator("#unexplained-list li").count() == 2
    assert w.page.inner_text("#run-status") == "approximate"
    assert w.page.evaluate("!!__cadflash.internals.views.a.rebuild.layers.get('unexp-missing')")
    # hovering a row highlights the operations it drives
    row(w, "mount_hole_d").hover()
    assert w.page.locator("#program .act.hl").count() == 4
    assert w.page.evaluate("!!__cadflash.internals.views.a.rebuild.layers.get('highlight')")
    w.page.mouse.move(5, 5)
    # edit: the shared hole diameter
    row(w, "mount_hole_d").locator("input[type=number]").fill("7")
    w.page.wait_for_function("__cadflash.params().previews >= 1", timeout=15000)
    w.page.wait_for_selector("#edit-volume", timeout=5000)
    edited = apply_by_hand(flange_program(), flange_table(), {"mount_hole_d": 7.0})
    expect = float(program_to_manifold(edited).volume())
    assert w.page.inner_text("#edit-volume") == f"{round(expect, 1):g}" or abs(float(w.page.inner_text("#edit-volume")) - expect) < 0.051
    p = w.page.evaluate("__cadflash.params()")
    assert p["values"]["mount_hole_d"] == 7.0 and p["errors"] == 0
    assert abs(p["last"]["volume"] - expect) <= 1e-6 * expect
    assert p["last"]["faces"] > 100
    assert w.page.evaluate("__cadflash.internals.editGeo.pos.length") > 0
    layer = w.page.evaluate("(() => { const L = __cadflash.internals.views.a.rebuild.layers.get('edit'); return L ? !L.hidden : false; })()")
    assert layer is True
    assert "edited part (exact)" in w.page.inner_text("#badge")
    assert "round trip" in w.page.inner_text("#param-status")
    # the slider followed the field
    assert float(row(w, "mount_hole_d").locator("input[type=range]").input_value()) == 7.0
    # ghost toggle
    w.page.uncheck("#ghost-toggle")
    assert w.page.evaluate("__cadflash.internals.views.a.rebuild.layers.get('ghost') ? __cadflash.internals.views.a.rebuild.layers.get('ghost').hidden : true")
    # reset restores the recovered values and the original part
    w.page.click("#param-reset")
    p = w.page.evaluate("__cadflash.params()")
    assert p["values"] == p["recovered"] and p["values"]["mount_hole_d"] == 5.0
    assert w.page.evaluate("__cadflash.internals.editGeo") is None
    assert row(w, "mount_hole_d").locator("input[type=number]").input_value() == "5"
    w.page.wait_for_timeout(600)  # let a pending cleanliness request finish
    w.assert_clean()
    assert all(u.startswith(srv.origin + "/") for u in w.requests)


def test_value_outside_its_limits_is_previewed_with_a_warning(flange_run, live_server, page_watch):
    srv = live_server(flange_run)
    w = page_watch()
    open_end(w, srv.origin + "/")
    row(w, "bolt_circle_d").locator("input[type=number]").fill("140")
    w.page.wait_for_function("__cadflash.params().previews >= 1", timeout=15000)
    assert "outside its limits" in w.page.inner_text("#param-status")  # the fast preview already says so
    w.page.wait_for_function("__cadflash.params().checks >= 1", timeout=15000)  # then the settled checks
    status = w.page.inner_text("#param-status")
    assert "outside its limits" in status and "no longer changes the solid" in status
    assert "out" in (row(w, "bolt_circle_d").get_attribute("class") or "")
    w.page.wait_for_timeout(600)
    w.assert_clean()


def test_export_edited_downloads_a_zip(flange_run, live_server, page_watch):
    srv = live_server(flange_run)
    w = page_watch()
    open_end(w, srv.origin + "/")
    row(w, "plate_thickness").locator("input[type=number]").fill("8")
    w.page.wait_for_function("__cadflash.params().previews >= 1", timeout=15000)
    with w.page.expect_download(timeout=60000) as dl:
        w.page.click("#param-export")
    d = dl.value
    assert d.suggested_filename == "cadflash-edited.zip"
    data = open(d.path(), "rb").read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        import json

        table = json.loads(z.read("params.json"))
    assert {"program.json", "params.json", "model.py", "model.scad", "model.stl"} <= names
    assert {p["name"]: p["value"] for p in table["params"]}["plate_thickness"] == 8.0
    w.page.wait_for_timeout(600)
    w.assert_clean()


def test_shared_replay_shows_the_table_read_only_offline(flange_run, tmp_path, page_watch):
    from cadflash.ui.share import write_share_html

    html = tmp_path / "replay.html"
    write_share_html(flange_run, html)
    url = html.resolve().as_uri()
    w = page_watch()
    open_end(w, url)
    assert w.page.evaluate("__cadflash.embedded") is True
    assert w.page.locator("#params-panel.ro .prow").count() == 9
    assert w.page.locator("#params-panel input").count() == 0
    assert "cadflash ui trace.jsonl" in w.page.inner_text("#param-status")
    assert w.page.locator("#param-export").count() == 0 and w.page.locator("#param-reset").count() == 0
    assert "0.9612" in w.page.inner_text("#result")
    info = w.page.evaluate("__cadflash.params()")
    assert info["editable"] is False and info["values"]["mount_hole_d"] == 5.0
    w.assert_clean()
    assert w.requests == [url], w.requests


def test_trace_without_a_table_keeps_the_raw_grid(tmp_path, live_server, page_watch):
    pytest.importorskip("cadflash.track_a.mesh_kernel")
    trace = write_flange_run(tmp_path / "run", with_params=False)
    srv = live_server(trace)
    w = page_watch()
    open_end(w, srv.origin + "/")
    if w.page.evaluate("__cadflash.params()") is None:  # no table builder installed: the M1 grid
        assert w.page.locator("#raw").get_attribute("open") is not None
        inputs = w.page.locator("#program .raw input")
        assert inputs.count() > 0 and w.page.locator("#param-export").count() == 1
        # no voxel target in this run: a raw edit is previewed by the exact kernel
        inputs.first.fill(str(float(inputs.first.input_value()) + 2.0))
        w.page.wait_for_function("/volume/.test(document.querySelector('#edit-status').textContent)", timeout=15000)
        assert "edited part (exact)" in w.page.inner_text("#badge")
        with w.page.expect_download(timeout=60000) as dl:
            w.page.click("#param-export")
        with zipfile.ZipFile(dl.value.path()) as z:
            assert "params.json" not in z.namelist() and "model.stl" in z.namelist()
    else:  # the server built a table (package E installed)
        assert w.page.evaluate("__cadflash.params().source") == "server"
    w.assert_clean()
