"""M3 viewer additions in a real browser: residual kinds, bodies, status partial, the budget
notice, unlink of a shared parameter; and an M2 summary that has none of these keys."""
import pytest

pytest.importorskip("playwright")

from paramparts import SUMMARY, SUMMARY_M3, write_flange_run  # noqa: E402

pytestmark = pytest.mark.browser
READY_MS = 20000
KINDS = ["prismatic", "cone", "curved", "small_features", "thin_wall", "extra_body", "unknown"]


def open_end(w, url):
    w.page.goto(url)
    w.wait_ready(READY_MS)
    w.page.evaluate("__cadflash.goto(__cadflash.frames - 1)")


def layer_shown(w, name):
    return w.page.evaluate(f"(() => {{ const L = __cadflash.internals.views.a.rebuild.layers.get('{name}'); "
                           "return L ? !L.hidden : false; })()")


def test_m3_summary_shows_kinds_bodies_partial_and_budget(tmp_path, live_server, page_watch):
    pytest.importorskip("cadflash.track_a.mesh_kernel")
    srv = live_server(write_flange_run(tmp_path / "run", summary=SUMMARY_M3))
    w = page_watch()
    open_end(w, srv.origin + "/")
    card = " ".join(w.page.inner_text("#result").split())
    assert "the 20 s time budget ran out at residual kinds" in w.page.inner_text("#budget-notice")
    assert w.page.inner_text("#run-status") == "partial"
    assert "partial" in w.page.get_attribute("#run-status", "class")
    assert "partial" in (w.page.get_attribute("#result .st", "class") or "")
    assert "2 of 3 bodies converted (largest body)" in card and "1 body left out" in card
    assert w.page.locator("#bodies-list li").count() == 3 and w.page.locator("#bodies-list li.left").count() == 1
    assert "converted bodies only" in card and "0.9874" in card
    items = w.page.locator("#unexplained-list li")
    assert items.count() == 8
    assert [items.nth(i).get_attribute("data-kind") for i in range(8)] == KINDS + ["unknown"]
    assert "small features" in card and "extra body" in card and "thin wall" in card
    # one colour per kind, in the list and on the canvas
    colours = w.page.evaluate("[...document.querySelectorAll('#unexplained-kinds .sw')].map((e) => getComputedStyle(e).backgroundColor)")
    assert len(colours) == 7 and len(set(colours)) == 7
    for k in KINDS:
        assert layer_shown(w, f"unexp-kind-{k}"), k
    assert not layer_shown(w, "unexp-missing")  # the regions replace the M2 boxes
    w.assert_clean()


def test_m2_summary_still_loads_without_the_new_keys(tmp_path, live_server, page_watch):
    pytest.importorskip("cadflash.track_a.mesh_kernel")
    srv = live_server(write_flange_run(tmp_path / "run", summary=SUMMARY))
    w = page_watch()
    open_end(w, srv.origin + "/")
    assert w.page.locator("#budget-notice").count() == 0 and w.page.locator("#bodies-line").count() == 0
    assert w.page.locator("#unexplained-kinds").count() == 0
    assert w.page.locator("#unexplained-list li").count() == 2
    assert layer_shown(w, "unexp-missing") and not layer_shown(w, "unexp-kind-prismatic")
    w.assert_clean()


def test_unlink_a_shared_parameter_in_the_page(tmp_path, live_server, page_watch):
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    pytest.importorskip("cadflash.track_a.params")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing: no exact preview")
    srv = live_server(write_flange_run(tmp_path / "run", summary=SUMMARY))
    w = page_watch()
    open_end(w, srv.origin + "/")
    before = w.page.evaluate("__cadflash.params()")
    assert w.page.locator("#params-panel button[data-unlink]").count() == 3  # the three shared parameters
    # edit the shared value first: unlinking keeps it on every new parameter
    w.page.locator("#params-panel .prow[data-name='mount_hole_d'] input[type=number]").fill("6")
    w.page.wait_for_function("__cadflash.params().previews >= 1", timeout=15000)
    w.page.click("#params-panel button[data-unlink='mount_hole_d']")
    w.page.wait_for_function("__cadflash.params().unlinked === 1", timeout=15000)
    p = w.page.evaluate("__cadflash.params()")
    new = [n for n in p["names"] if n not in before["names"]]
    assert "mount_hole_d" not in p["names"] and len(new) == 4
    assert all(p["values"][n] == 6.0 and p["recovered"][n] == 5.0 for n in new)
    assert w.page.locator("#params-panel .prow").count() == len(before["names"]) + 3
    assert w.page.locator("#params-panel button[data-unlink='mount_hole_d']").count() == 0
    # each new parameter now edits one hole
    w.page.locator(f"#params-panel .prow[data-name='{new[0]}'] input[type=number]").fill("8")
    w.page.wait_for_function("__cadflash.params().previews >= 2", timeout=15000)
    p = w.page.evaluate("__cadflash.params()")
    assert p["values"][new[0]] == 8.0 and all(p["values"][n] == 6.0 for n in new[1:]) and p["errors"] == 0
    w.page.wait_for_timeout(600)  # let a pending cleanliness request finish
    w.assert_clean()
    assert all(u.startswith(srv.origin + "/") for u in w.requests)
