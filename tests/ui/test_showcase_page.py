"""The showcase page (package B: shell, heads-up display, mesh stage) in a real browser.

Installed Chrome (else Edge) through Playwright, headless, software WebGL2; skipped only when no
browser can be launched (conftest.browser). The reel is the SYNTHETIC fixture of
``showcase_fixture.py``; tests that need package A's writer or server routes skip without them.
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("playwright")
pytest.importorskip("manifold3d")

from showcase_fixture import (  # noqa: E402
    FIXTURE_CREDIT,
    build_fixture_reel,
    expected_timeline,
    fixture_variant,
    write_test_page,
)

pytestmark = pytest.mark.browser

READY_MS = 30000
VIEW = {"width": 1280, "height": 720}
HOST = {"x": 16, "y": 56, "width": 984, "height": 620}       # both views, design pixels
REBUILD = {"x": 516, "y": 56, "width": 484, "height": 620}   # the right view
API = ["ready", "error", "capture", "live", "reels", "index", "load", "duration", "segments", "time", "playing",
       "seek", "play", "pause", "hud", "setParam"]
STATIC_FILES = ["showcase.html", "showcase.css", "showcase.js", "showcase_stage3d.js", "showcase_fx.js"]

VISIBLE_JS = """
(el) => {
  for (let e = el; e && e !== document.documentElement; e = e.parentElement) {
    const cs = getComputedStyle(e);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) < 0.05) return false;
  }
  return true;
}"""

TEXT_REPORT_JS = """
() => {
  const vis = %s;
  const stage = document.getElementById('sc-stage');
  const sr = stage.getBoundingClientRect();
  const texts = [];
  for (const el of stage.querySelectorAll('*')) {
    const own = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
    if (!own || !vis(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) continue;
    texts.push({ id: el.id || el.className, size: parseFloat(getComputedStyle(el).fontSize), text: el.textContent.trim().slice(0, 40),
                 inside: r.left >= sr.left - 1 && r.right <= sr.right + 1 && r.top >= sr.top - 1 && r.bottom <= sr.bottom + 1 });
  }
  const boxes = [];
  for (const el of stage.querySelectorAll('[data-hud]')) {
    if (!vis(el) || !el.textContent.trim()) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 0.5 || r.height < 0.5) continue;
    boxes.push({ id: el.id || el.className, text: el.textContent.trim().slice(0, 30), l: r.left, t: r.top, r: r.right, b: r.bottom });
  }
  return { texts, boxes };
}""" % VISIBLE_JS


# ---------------------------------------------------------------- helpers and fixtures

def pixels(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


class Show:
    """A page with the showcase open, its console errors and page errors recorded."""

    def __init__(self, browser, url: str, viewport=VIEW):
        self.context = browser.new_context(viewport=viewport, device_scale_factor=1)
        self.page = self.context.new_page()
        self.errors: list[str] = []
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.goto(url)

    def wait(self, ok=True):
        self.page.wait_for_function("() => window.__showcase && (window.__showcase.ready || window.__showcase.error)", timeout=READY_MS)
        if ok:
            assert self.page.evaluate("__showcase.error") is None, self.page.evaluate("__showcase.error")
            assert self.page.evaluate("__showcase.ready") is True
        return self

    def seek(self, t: float):
        self.page.evaluate(f"__showcase.seek({t!r})")

    def hud_at(self, t: float) -> dict:
        return self.page.evaluate(f"__showcase.hudAt({t!r})")

    def shot(self, clip=None) -> np.ndarray:
        return pixels(self.page.screenshot(clip=clip))

    def close(self):
        self.context.close()


@pytest.fixture(scope="module")
def reel():
    return build_fixture_reel()


@pytest.fixture(scope="module")
def page_file(reel, tmp_path_factory):
    return write_test_page(tmp_path_factory.mktemp("showcase"), [reel])


@pytest.fixture(scope="module")
def show(browser, page_file):
    s = Show(browser, page_file.as_uri() + "?capture=1").wait()
    yield s
    s.close()


@pytest.fixture
def open_show(browser):
    made = []

    def make(url, viewport=VIEW):
        s = Show(browser, url, viewport)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def segments(show) -> dict:
    return {s["id"]: s for s in show.page.evaluate("__showcase.segments")}


def sample_times(show) -> dict:
    """One instant per segment, chosen where that segment's text is on screen."""
    S = segments(show)
    b0 = S["build"]["t0"]
    return {"intro": 0.8, "scan": S["scan"]["t0"] + 0.6, "build": b0 + 0.9 * 0.56, "cleanup": S["cleanup"]["t0"] + 0.9,
            "edit": S["edit"]["t0"] + 0.9, "export": S["export"]["t0"] + 0.6, "end": S["end"]["t0"] + 0.4}


# ---------------------------------------------------------------- static rules (no browser)

def test_page_has_exactly_the_three_tags():
    from cadflash.ui.server import STATIC

    page = (STATIC / "showcase.html").read_text(encoding="utf-8")
    for tag in ('<link rel="stylesheet" href="showcase.css">', '<script type="module" src="showcase_sketch.js"></script>',
                '<script type="module" src="showcase.js"></script>'):
        assert page.count(tag) == 1, tag
    assert page.index("showcase_sketch.js") < page.index('src="showcase.js"')
    assert "<title>cadflash showcase</title>" in page
    assert len(re.findall(r"<script\b", page)) == 2 and len(re.findall(r"<link\b", page)) == 1


def test_static_files_are_clock_free_and_local():
    from cadflash.ui.server import STATIC

    for name in STATIC_FILES:
        text = (STATIC / name).read_text(encoding="utf-8")
        assert not re.findall(r"https?://", text), name
        assert not re.search(r"[A-Za-z]:[\\/]|/Users/|/home/", text), name   # no absolute local path
    for name in ("showcase.css", "showcase_stage3d.js", "showcase_fx.js"):
        text = (STATIC / name).read_text(encoding="utf-8")
        hits = re.findall(r"transition|animation|@keyframes|setTimeout|setInterval|Math\.random|Date\.now|performance\.now", text)
        assert hits == [], (name, hits)
    shell = (STATIC / "showcase.js").read_text(encoding="utf-8")
    assert not re.findall(r"setTimeout|setInterval|Math\.random|Date\.now|transition|animation", shell)


def test_shell_bundles_with_the_share_bundler():
    from cadflash.ui.server import STATIC
    from cadflash.ui.share import bundle_modules

    js = bundle_modules(STATIC, "showcase.js")
    assert len(js) > 10000
    assert "__showcaseStages.mesh = createMeshStage" in js
    assert "import " not in "\n".join(line for line in js.splitlines() if line.startswith("import"))


def test_fixture_is_marked_synthetic(reel):
    assert reel["source"]["generated"] is True and reel["source"]["credit"] == FIXTURE_CREDIT
    assert reel["reel"] == 1 and reel["kind"] == "mesh"
    n = reel["target"]["mesh"]["n_vertices"]
    import base64
    assert len(base64.b64decode(reel["target"]["heat0"])) == n
    for s in reel["steps"]:
        assert len(base64.b64decode(s["heat"])) == n
        assert 1 <= len(s["candidates"]) <= 6 and sum(c["chosen"] for c in s["candidates"]) == 1
        scores = [c["score"] for c in s["candidates"]]
        assert scores == sorted(scores, reverse=True)
    sw = reel["edit"]["sweeps"][0]
    assert len(sw["values"]) == len(sw["meshes"]) == len(sw["ms"]) == 16


def test_fixture_passes_package_a_validator(reel):
    mod = pytest.importorskip("cadflash.ui.reel")
    if not hasattr(mod, "validate_reel"):
        pytest.skip("package A has no validate_reel yet")
    mod.validate_reel(reel)


# ---------------------------------------------------------------- the page from file://

def test_ready_from_file_without_console_errors(show, reel):
    p = show.page
    for key in API:
        assert p.evaluate(f"'{key}' in window.__showcase"), key
    assert p.evaluate("__showcase.capture") is True
    assert p.evaluate("__showcase.live") is False
    assert p.evaluate("__showcase.reels") == [{"name": reel["name"], "title": reel["title"], "kind": "mesh"}]
    assert p.evaluate("__showcase.index") == 0
    assert p.evaluate("__showcase.playing") is False
    assert p.evaluate("document.querySelectorAll('#sc-host canvas').length") == 1
    assert p.evaluate("getComputedStyle(document.getElementById('sc-play')).display") == "none"   # capture hides transport
    assert show.errors == []


def test_duration_and_segments_follow_the_timeline_rule(show, reel):
    segs = show.page.evaluate("__showcase.segments")
    want = expected_timeline(reel)
    assert [s["id"] for s in segs] == [w[0] for w in want]
    for s, (sid, t0, t1) in zip(segs, want):
        assert s["t0"] == pytest.approx(t0, abs=1e-6) and s["t1"] == pytest.approx(t1, abs=1e-6), sid
    assert show.page.evaluate("__showcase.duration") == pytest.approx(want[-1][2], abs=1e-6)
    # five steps: 0.9 s for the first three, 0.5 s for the rest
    S = {s["id"]: s for s in segs}
    assert S["build"]["t1"] - S["build"]["t0"] == pytest.approx(3 * 0.9 + 2 * 0.5)


def test_timeline_rule_shrinks_long_builds(open_show, tmp_path):
    reels = []
    for n in (16, 40):
        r = fixture_variant(name=f"steps{n}", sweeps=(n == 16))
        r["steps"] = [dict(r["steps"][k % 5], i=k) for k in range(n)]
        reels.append(r)
    page = write_test_page(tmp_path, reels)
    s = open_show(page.as_uri() + "?capture=1").wait()
    for k, (r, build) in enumerate(zip(reels, (9.0, 2.7 + 37 * 0.3))):   # 0.3 s is the floor of a later step
        s.page.evaluate(f"__showcase.load({k})")
        segs = s.page.evaluate("__showcase.segments")
        want = expected_timeline(r)
        assert [(x["id"], round(x["t0"], 6), round(x["t1"], 6)) for x in segs] == [(a, round(b, 6), round(c, 6)) for a, b, c in want]
        S = {x["id"]: x for x in segs}
        assert S["build"]["t1"] - S["build"]["t0"] == pytest.approx(build)
        assert len(s.page.locator("#sc-timeline .ticks i.step").all()) == len(r["steps"])
    assert s.errors == []


def test_seek_is_deterministic(show):
    times = list(sample_times(show).values())
    for t in times:
        show.seek(t)
        a = show.shot()
        show.seek(t)
        b = show.shot()
        assert np.array_equal(a, b), f"two seeks to t={t} differ"
    ta, tb = times[2], times[4]
    show.seek(ta)
    a = show.shot()
    show.seek(tb)
    b = show.shot()
    show.seek(ta)
    c = show.shot()
    assert not np.array_equal(a, b)
    assert np.array_equal(a, c), "seek(a), seek(b), seek(a) does not return to the same image"


def test_honesty_line_program_and_metric_through_the_run(show, reel):
    S = segments(show)
    b0, b1 = S["build"]["t0"], S["build"]["t1"]
    build_s = b1 - b0
    want = build_s * 1000 / reel["timing"]["loop_ms"]
    counts, reals = [], []
    for k in range(80):
        t = b0 + (b1 - b0) * k / 80
        h = show.hud_at(t)
        assert h["segment"] == "build"
        text = h["clock"]["text"]
        m = re.fullmatch(r"real time ([\d,]+) ms of ([\d,]+) ms, shown ([\d.]+) x (slower|faster)", text)
        assert m, text
        shown = float(m.group(3))
        assert h["clock"]["slowdown"] == pytest.approx(want, rel=1e-9)
        assert shown == pytest.approx(want if m.group(4) == "slower" else 1 / want, abs=0.051)
        assert (m.group(4) == "slower") == (want > 1)
        assert int(m.group(2).replace(",", "")) == round(reel["timing"]["loop_ms"])
        reals.append(h["clock"]["realMs"])
        counts.append(len(h["program"]))
        assert h["metric"]["name"] == "IoU (loop)"
        assert h["credit"] == FIXTURE_CREDIT
    assert counts == sorted(counts), "program lines must only grow during the build"
    assert reals == sorted(reals), "the real-time clock must only run forward"
    assert counts[-1] == len(reel["steps"])
    after = show.hud_at(S["cleanup"]["t1"] - 0.05)
    assert after["metric"]["name"] == "exact IoU"
    assert after["metric"]["value"] == pytest.approx(reel["final"]["exact_iou"], abs=5e-4)
    assert len(after["program"]) == reel["final"]["ops"] and after["ops"] == reel["final"]["ops"]
    assert after["status"] == "converged"
    mid = show.hud_at(S["cleanup"]["t0"] + 0.4)   # the removed step is being struck
    assert [line["state"] for line in mid["program"]].count("struck") == len(reel["final"]["removed"])
    end = show.hud_at(S["end"]["t0"] + 0.4)
    assert end["endcard"]["command"] == "cadflash convert part.stl"
    assert end["endcard"]["lines"][0] == "no LLM, no cloud, laptop CPU"
    assert "4 operations, exact IoU 0.981, 0.9 s end to end" in end["endcard"]["lines"][1]
    exp = show.hud_at(S["export"]["t0"] + 0.7)
    assert [b["text"] for b in exp["badges"]] == [o["name"] for o in reel["final"]["outputs"]]
    assert exp["code"]["lines"][0] == reel["final"]["script_head"][0]


def test_text_is_large_enough_and_never_overlaps(show):
    for name, t in sample_times(show).items():
        show.seek(t)
        rep = show.page.evaluate(TEXT_REPORT_JS)
        assert rep["texts"], name
        small = [x for x in rep["texts"] if x["size"] < 15 - 1e-6]
        assert small == [], (name, small)
        outside = [x for x in rep["texts"] if not x["inside"]]
        assert outside == [], (name, outside)
        boxes = rep["boxes"]
        assert len(boxes) >= 4, (name, boxes)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                w = min(a["r"], b["r"]) - max(a["l"], b["l"])
                h = min(a["b"], b["b"]) - max(a["t"], b["t"])
                assert not (w > 0.5 and h > 0.5), (name, a, b)


def test_canvas_is_not_blank(show):
    for name, t in sample_times(show).items():
        show.seek(t)
        img = show.shot(clip=HOST).astype(float)
        lum = img @ np.array([0.299, 0.587, 0.114])
        assert lum.std() > 4, (name, lum.std())
        right = show.shot(clip=REBUILD).astype(float) @ np.array([0.299, 0.587, 0.114])
        if name not in ("intro", "scan"):
            assert right.std() > 4, (name, right.std())


def test_heat_cools_through_the_build(show):
    S = segments(show)
    b0 = S["build"]["t0"]
    left = {"x": 16, "y": 120, "width": 484, "height": 480}

    def warmth(t):
        show.seek(t)
        img = show.shot(clip=left).astype(int)
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        return float(((r > 180) & (b < 140)).mean() + ((r > 150) & (g < 110) & (b > 120)).mean())   # yellow-orange + magenta

    early, late = warmth(b0 + 0.3), warmth(S["build"]["t1"] - 0.05)
    assert early > 0.05 and late < early / 3, (early, late)


def test_recorded_edit_moves_the_rebuild(show, reel):
    S = segments(show)
    e0 = S["edit"]["t0"]
    show.seek(e0 + 0.2)
    a = show.shot(clip=REBUILD)
    h = show.page.evaluate("__showcase.hud()")
    assert h["edit"]["source"] == "recorded" and h["edit"]["param"] == "hole_1_d"
    assert h["clock"]["text"].startswith("recorded edit, rebuilt in ") and h["clock"]["text"].endswith(" ms when recorded")
    show.seek(e0 + 0.95)
    b = show.shot(clip=REBUILD)
    h2 = show.page.evaluate("__showcase.hud()")
    assert h2["edit"]["value"] > h["edit"]["value"]
    assert h2["edit"]["value"] == pytest.approx(reel["edit"]["sweeps"][0]["values"][-1])
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 0.05, "the solid did not follow the slider"
    assert h2["edit"]["pointer"]["down"] is True


# ---------------------------------------------------------------- variants and interaction

def test_missing_optional_data_degrades_without_errors(browser, open_show, tmp_path):
    reel = fixture_variant(sweeps=False, empty_candidates=(1,), null_ghosts=True)
    page = write_test_page(tmp_path, [reel])
    s = open_show(page.as_uri() + "?capture=1").wait()
    ids = [x["id"] for x in s.page.evaluate("__showcase.segments")]
    assert "edit" not in ids and ids[-1] == "end"
    d = s.page.evaluate("__showcase.duration")
    for k in range(12):
        s.seek(d * (k + 0.5) / 12)
        assert s.page.evaluate("__showcase.error") is None
    S = segments(s)
    h = s.hud_at(S["build"]["t0"] + 0.9 + 0.9 * 0.4)   # step with no candidates, in its candidate beat
    assert h["chips"] == [] and h["step"]["candidatesShown"] == 0
    assert s.errors == []


def test_unsupported_reel_version_is_an_error(open_show, tmp_path):
    reel = fixture_variant(steps=1)
    reel["reel"] = 2
    page = write_test_page(tmp_path, [reel])
    s = open_show(page.as_uri()).wait(ok=False)
    assert "version 2" in s.page.evaluate("__showcase.error")
    assert s.page.evaluate("__showcase.ready") is False


def test_drop_target_then_a_dropped_reel(open_show, tmp_path):
    page = write_test_page(tmp_path, [])
    s = open_show(page.as_uri())
    s.page.wait_for_function("() => window.__showcase && !document.getElementById('sc-drop').hidden")
    assert s.page.evaluate("__showcase.ready") is False and s.page.evaluate("__showcase.error") is None
    f = tmp_path / "small.reel.json"
    f.write_text(json.dumps(fixture_variant(steps=2, sweeps=False)), encoding="utf-8")
    s.page.set_input_files("#sc-file", str(f))
    s.wait()
    assert s.page.evaluate("document.getElementById('sc-drop').hidden") is True
    assert s.errors == []


def test_several_reels_picker_about_and_url(open_show, tmp_path):
    first = fixture_variant(steps=2, sweeps=False, name="first", title="First part")
    second = fixture_variant(steps=3, name="second", title="Second part")
    about = {"heading": "About these parts", "lines": ["Every frame comes from one run."], "links": [{"text": "report", "href": "report.md"}]}
    page = write_test_page(tmp_path, [first, second], about=about, encodings=["gzip-b64", "json"])
    s = open_show(page.as_uri() + "?reel=second&t=3.1").wait()
    p = s.page
    assert p.evaluate("__showcase.index") == 1
    assert p.evaluate("__showcase.time") == pytest.approx(3.1)
    assert [r["name"] for r in p.evaluate("__showcase.reels")] == ["first", "second"]
    assert p.is_visible("#sc-picker") and p.is_visible("#sc-about-btn") and p.is_visible("#sc-play")
    p.click("#sc-about-btn")
    assert p.is_visible("#sc-about") and "About these parts" in p.inner_text("#sc-about")
    p.click("#sc-about-close")
    p.select_option("#sc-picker", "0")
    p.wait_for_function("() => window.__showcase.index === 0 && window.__showcase.time === 0")
    assert p.evaluate("__showcase.segments").__len__() == 6   # no sweep: no edit segment
    p.evaluate("__showcase.load(1)")
    assert p.evaluate("__showcase.index") == 1 and p.evaluate("document.title") == "cadflash showcase: Second part"
    assert s.errors == []


def test_interactive_play_scrub_and_orbit(open_show, page_file):
    s = open_show(page_file.as_uri()).wait()
    p = s.page
    p.keyboard.press("Space")
    assert p.evaluate("__showcase.playing") is True
    p.wait_for_function("() => window.__showcase.time > 0.3", timeout=10000)
    p.keyboard.press("Space")
    assert p.evaluate("__showcase.playing") is False
    assert p.evaluate("__showcase.frames") > 0
    box = p.locator("#sc-timeline").bounding_box()
    p.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] / 2)
    p.wait_for_function("() => Math.abs(window.__showcase.time - window.__showcase.duration * 0.5) < 0.2")
    s.seek(2.9)
    before = s.shot(clip=REBUILD)
    p.mouse.move(700, 300)
    p.mouse.down()
    p.mouse.move(780, 320, steps=4)
    p.mouse.up()
    s.seek(2.9)
    after = s.shot(clip=REBUILD)
    assert not np.array_equal(before, after), "dragging on the canvas did not orbit"
    assert s.errors == []


def test_narrow_window_puts_the_program_below(open_show, page_file):
    s = open_show(page_file.as_uri() + "?capture=1", viewport={"width": 800, "height": 600}).wait()
    host = s.page.locator("#sc-host").bounding_box()
    prog = s.page.locator("#h-program").bounding_box()
    assert prog["y"] >= host["y"] + host["height"] - 1
    assert host["width"] > 700
    assert s.errors == []


def test_set_param_outside_the_script(show):
    S = segments(show)
    show.seek(S["export"]["t0"] + 0.5)
    a = show.shot(clip=REBUILD)
    r = show.page.evaluate("__showcase.setParam('hole_1_d', 12)")
    assert r["source"] == "recorded" and r["ms"] > 0
    b = show.shot(clip=REBUILD)
    assert not np.array_equal(a, b)
    with pytest.raises(Exception, match="no recorded stops"):
        show.page.evaluate("__showcase.setParam('nope', 1)")
    show.seek(S["export"]["t0"] + 0.5)   # a seek returns to the script
    assert np.array_equal(show.shot(clip=REBUILD), a)


# ---------------------------------------------------------------- live edit through the local server

def _serve_with_reel(live_server, reel):
    """The local server of the viewer with a /api/reel route in front (package A's own route, if
    present, answers 404 without a trace)."""
    from fastapi.responses import JSONResponse
    from starlette.routing import Route

    srv = live_server(None)
    app = srv.server.config.app

    async def reel_route(request):
        return JSONResponse(reel)

    app.router.routes.insert(0, Route("/api/reel", reel_route, methods=["GET"]))
    return srv


def test_live_edit_asks_the_server(open_show, live_server, reel):
    pytest.importorskip("cadflash.track_a.mesh_kernel")
    srv = _serve_with_reel(live_server, reel)
    s = open_show(srv.origin + "/showcase.html?capture=1").wait()
    p = s.page
    assert p.evaluate("__showcase.live") is True
    S = segments(s)
    s.seek(S["edit"]["t0"] + 0.95)
    h = p.evaluate("__showcase.hud()")
    assert h["edit"]["source"] == "live", h["edit"]
    assert h["edit"]["ms"] > 0
    assert h["clock"]["text"].startswith("live edit, exact rebuild ")
    big = s.shot(clip=REBUILD)
    s.seek(S["edit"]["t0"] + 0.2)
    assert not np.array_equal(big, s.shot(clip=REBUILD))
    # only the sketch stage of another package may be missing (a 404 for showcase_sketch.js)
    others = [e for e in s.errors if "404" not in e]
    assert others == [], s.errors


def test_live_edit_with_package_a_route(open_show, live_server, trace_a):
    reel_mod = pytest.importorskip("cadflash.ui.reel")
    srv = live_server(trace_a)
    import httpx

    r = httpx.get(srv.origin + "/api/reel", timeout=120)
    if r.status_code != 200:
        pytest.skip(f"package A's /api/reel answered {r.status_code}")
    reel = r.json()
    if not reel.get("edit", {}).get("sweeps"):
        pytest.skip("the demo run's reel has no edit sweep")
    assert reel["reel"] == reel_mod.REEL_VERSION
    s = open_show(srv.origin + "/showcase.html?capture=1").wait()
    assert s.page.evaluate("__showcase.live") is True
    S = segments(s)
    s.seek(S["edit"]["t0"] + 0.95)
    assert s.page.evaluate("__showcase.hud().edit.source") == "live"


def test_page_from_package_a_writer(open_show, tmp_path, reel):
    mod = pytest.importorskip("cadflash.ui.showcase")
    out = tmp_path / "showcase.html"
    mod.write_showcase_html([reel], out)
    s = open_show(out.as_uri() + "?capture=1").wait()
    assert s.page.evaluate("__showcase.reels")[0]["name"] == reel["name"]
    s.seek(5.0)
    assert s.errors == []
