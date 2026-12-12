"""Replay gallery (decision 0051): docs/gallery/index.html against gallery.json, licences, NOTICE
section 4, and the page in a browser from file://."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GALLERY = ROOT / "docs" / "gallery"
INDEX = GALLERY / "index.html"
META = GALLERY / "gallery.json"
DRIVE_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")
URL = re.compile(r"https?://[^\s\"'<>)]+")


def _meta():
    if not META.is_file() or not INDEX.is_file():
        pytest.skip("the gallery is not built (python tools/build_gallery.py)")
    return json.loads(META.read_text(encoding="utf-8"))


def test_gallery_json_matches_the_page():
    meta = _meta()
    page = INDEX.read_text(encoding="utf-8")
    names = re.findall(r'class="showcase-reel" data-encoding="gzip-b64" data-name="([a-z0-9_]+)"', page)
    assert names == [r["name"] for r in meta["reels"]]
    assert INDEX.stat().st_size <= 6_000_000
    assert set(meta) == {"reels"}
    allowed = {"kind", "name", "title", "credit", "file", "source_name", "author", "license", "url"}
    assert all(set(r) <= allowed for r in meta["reels"])
    assert 'id="showcase-about"' in page


def test_gallery_page_references_nothing_outside_itself():
    _meta()
    page = INDEX.read_text(encoding="utf-8")
    assert [u for u in URL.findall(page) if not u.startswith("http://www.w3.org/2000/svg")] == []
    assert not DRIVE_PATH.search(page)
    assert not re.search(r'(src|href)="/', page)  # no root-absolute path
    assert not DRIVE_PATH.search(META.read_text(encoding="utf-8"))


def test_gallery_contents_follow_decision_0051():
    meta = _meta()
    rows = meta["reels"]
    real = [r for r in rows if r["kind"] == "real"]
    assert all(r["license"] in ("CC0", "CC BY", "Public Domain") for r in real)
    import base64
    import gzip

    page = INDEX.read_text(encoding="utf-8")
    clips = re.findall(r'data-encoding="gzip-b64" data-name="[^"]+">([^<]+)</script>', page)
    embedded = [json.loads(gzip.decompress(base64.b64decode(clip))) for clip in clips]
    assert any(r["final"]["status"] == "approximate" for r in embedded if r["kind"] == "mesh")
    assert sum(r["kind"] == "generated" for r in rows) >= 1 and sum(r["kind"] == "sketch" for r in rows) >= 1
    assert rows[0]["name"] == "thingi_65004"
    for r in real:
        assert r["credit"].startswith(f'"{r["source_name"]}" by {r["author"]}')


def test_notice_section_4_lists_every_embedded_file():
    meta = _meta()
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "4. Replay gallery docs/gallery/index.html" in notice
    sec = notice.split("4. Replay gallery", 1)[1]
    for r in (x for x in meta["reels"] if x["kind"] == "real"):
        assert r["file"] in sec and r["url"] in sec and r["author"] in sec, r["file"]
    assert '"href":"../../NOTICE"' in INDEX.read_text(encoding="utf-8")


def test_make_notice_writes_section_4_from_gallery_json():
    sys.path.insert(0, str(ROOT / "bench"))
    import make_notice

    gal = {"reels": [{"kind": "real", "file": "x_1.stl", "license": "CC BY", "url": "https://example.org/1",
                      "source_name": "Thing", "author": "Someone"}, {"kind": "sketch"}]}
    text = make_notice.build_notice({}, gal)
    assert "4. Replay gallery" in text and '"Thing" by Someone, licensed CC BY' in text
    assert "4. Replay gallery" not in make_notice.build_notice({}, None)


def test_gallery_plays_every_reel_from_file(browser):
    meta = _meta()
    ctx = browser.new_context(viewport={"width": 1280, "height": 720})
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    try:
        page.goto(INDEX.as_uri() + "?capture=1")
        page.wait_for_function("() => window.__showcase && (window.__showcase.ready || window.__showcase.error)",
                               timeout=120_000)
        assert page.evaluate("() => __showcase.error") is None
        assert page.evaluate("() => __showcase.reels.length") == len(meta["reels"])
        for selector in ("#h-metrics", "#h-clock", "#st-conf", "#pa-ms", "#h-endcard .lines"):
            assert page.locator(selector).is_hidden()
        for i, r in enumerate(meta["reels"]):
            page.evaluate("(i) => __showcase.load(i)", i)
            dur = page.evaluate("() => __showcase.duration")
            assert dur > 3
            page.evaluate("(t) => __showcase.seek(t)", dur * 0.6)
            page.evaluate("(t) => __showcase.seek(t)", dur)
            hud = page.evaluate("() => __showcase.hud()")
            assert hud and hud["credit"] == r["credit"], (r["name"], hud and hud["credit"])
        assert errors == []
    finally:
        ctx.close()
