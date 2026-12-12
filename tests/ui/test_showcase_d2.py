"""Package D2-demo (docs/plan-m4.md section D2-demo, decision 0054 items 9 and 10).

The last third of the hero clip and the gallery on a phone held sideways, in a real browser
(installed Chrome through Playwright, headless, software WebGL2 as the recorder uses):

- the edit camera: in stills at the two ends of each drag the changed feature covers at least 5%
  of the rebuild view and the two stills differ in at least 2% of its pixels; the camera is a
  function of t;
- the slider's ends are the sweep's first and last value; the step card and the chip say
  ``margin``; the About drawer says what the number is;
- at 844 x 390 and 932 x 430 the player fits the window;
- the recording layout (1280 x 720, ``capture=1``) is pixel-identical at build instants to the
  reference frames saved under ``cadflash_out/demoD2/ref/`` before the package changed anything;
- one export badge per written file.

The hero reel is the kept run of the demo milestone (``cadflash_out/demo/hero``); without it the
tests that need it run on the synthetic fixture and say so.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
REF_DIR = ROOT / "cadflash_out" / "demoD2" / "ref"
# the kept hero run; CADFLASH_D2_HERO names another reel file (a missing one runs the fixture)
HERO_REEL = Path(os.environ.get("CADFLASH_D2_HERO") or ROOT / "cadflash_out" / "demo" / "hero" / "thingi_65004.reel.json")
DESIGN = {"width": 1280, "height": 720}
READY_MS = 60000
# build instants of the reference frames: (step, share of the step). They lie in the observe
# beat (share < 0.18): the decide beat shows the score margin, whose wording this package changes
# on purpose (item 3), so it cannot be pixel-identical there.
REF_INSTANTS = ((0, 0.04), (0, 0.15), (1, 0.08), (2, 0.12), (3, 0.05), (4, 0.15))


def pixels(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def hero_reel() -> dict | None:
    if not HERO_REEL.is_file():
        return None
    return json.loads(HERO_REEL.read_text(encoding="utf-8"))


def write_pages(out_dir: Path) -> dict[str, Path]:
    """The pages the reference frames are taken from: the fixture (test page writer) and, when
    the kept hero run exists, the hero reel (the showcase writer, no server: a recorded edit)."""
    from showcase_fixture import build_fixture_reel, write_test_page

    out_dir = Path(out_dir)
    pages = {"fixture": write_test_page(out_dir, [build_fixture_reel()], name="fixture.html")}
    reel = hero_reel()
    if reel is not None:
        from cadflash.ui.showcase import write_showcase_html

        p = out_dir / "hero.html"
        write_showcase_html([reel], p, title="cadflash")
        pages["hero"] = p
    return pages


def build_instants(page) -> list[float]:
    """Times of REF_INSTANTS on the page's own timeline (steps beyond the reel wrap around)."""
    segs = {s["id"]: s for s in page.evaluate("__showcase.segments")}
    b0, b1 = segs["build"]["t0"], segs["build"]["t1"]
    n = page.evaluate("__showcase.hudAt(%r).step.count" % (b0 + 0.01))
    lens = [0.9 if i < 3 else 0.5 for i in range(n)]
    if sum(lens) > 9.0 and n > 3:
        each = max(0.3, (9.0 - 2.7) / (n - 3))
        lens = lens[:3] + [each] * (n - 3)
    starts = [b0 + sum(lens[:i]) for i in range(n)]
    out = []
    for i, u in REF_INSTANTS:
        k = i % n
        out.append(round(starts[k] + u * lens[k], 6))
    assert all(b0 <= t < b1 for t in out)
    return out


def open_page(browser, url: str, viewport=DESIGN, scale: float = 1):
    ctx = browser.new_context(viewport=viewport, device_scale_factor=scale)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.wait_for_function("() => window.__showcase && (window.__showcase.ready || window.__showcase.error)",
                           timeout=READY_MS)
    assert page.evaluate("__showcase.error") is None, page.evaluate("__showcase.error")
    return ctx, page, errors


def recording_frames(browser, page_path: Path) -> list[tuple[float, bytes]]:
    """PNG frames of the recording layout (1280 x 720, capture=1) at the build instants."""
    ctx, page, errors = open_page(browser, page_path.as_uri() + "?capture=1")
    try:
        out = []
        for t in build_instants(page):
            page.evaluate(f"__showcase.seek({t!r})")
            out.append((t, page.screenshot()))
        assert errors == [], errors
        return out
    finally:
        ctx.close()


def hero_reel_id() -> str | None:
    """sha256 of the kept hero reel file: the reference frames of the hero belong to one reel."""
    import hashlib

    return hashlib.sha256(HERO_REEL.read_bytes()).hexdigest() if HERO_REEL.is_file() else None


def save_reference_frames(browser, out_dir: Path = REF_DIR) -> list[Path]:
    """Write the reference frames (run once, before the package changes the player)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if hero_reel_id():
        (out_dir / "hero.source.sha256").write_text(hero_reel_id(), encoding="ascii")
    for name, p in write_pages(out_dir / "pages").items():
        for k, (t, png) in enumerate(recording_frames(browser, p)):
            dst = out_dir / f"{name}_build{k}_t{t:.3f}.png"
            dst.write_bytes(png)
            written.append(dst)
    return written



# ---------------------------------------------------------------- the tests

pytestmark = pytest.mark.browser
PHONES = ({"width": 844, "height": 390}, {"width": 932, "height": 430})
DIFF_LEVEL = 8   # a pixel differs when a channel moves by more than this (of 255)


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    pytest.importorskip("playwright")
    pytest.importorskip("manifold3d")
    return write_pages(tmp_path_factory.mktemp("d2pages"))


@pytest.fixture(scope="module")
def main_reel(pages):
    """(name, reel, page path): the hero reel, or the fixture when the kept hero run is absent."""
    if "hero" in pages:
        return "hero", hero_reel(), pages["hero"]
    from showcase_fixture import build_fixture_reel

    print(f"no hero reel at {HERO_REEL.name}: the edit camera is measured on the synthetic fixture")
    return "fixture", build_fixture_reel(), pages["fixture"]


@pytest.fixture(scope="module")
def recording(browser, main_reel):
    ctx, page, errors = open_page(browser, main_reel[2].as_uri() + "?capture=1")
    yield page, errors
    assert errors == [], errors
    ctx.close()


def _mesh(payload):
    from cadflash.ui.reel import decode_mesh

    v, f = decode_mesh(payload)
    return v.astype(np.float64), f.astype(np.int64)


def changed_faces(va, fa, vb, fb, tol):
    """Faces of mesh a whose centroid does not lie on mesh b's surface (within tol): what an edit
    changed, seen from stop a (a face only cut into other triangles is not a change)."""
    A, B = va[fa], vb[fb]
    cen = A.mean(axis=1)
    n = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0])
    ok = np.linalg.norm(n, axis=1) > 1e-12
    B, n = B[ok], n[ok] / np.linalg.norm(n[ok], axis=1, keepdims=True)
    on = np.zeros(len(cen), bool)
    for s0 in range(0, len(cen), 256):
        c = cen[s0:s0 + 256, None, :]
        inside = np.abs(np.einsum("ijk,jk->ij", c - B[None, :, 0, :], n)) <= tol
        for e in range(3):
            a, b = B[:, e], B[:, (e + 1) % 3]
            en = np.cross(n, b - a)
            en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-30)
            inside &= np.einsum("ijk,jk->ij", c - a[None], en) >= -tol
        on[s0:s0 + 256] = inside.any(axis=1)
    return ~on


def visible_mask(v, f, mark, vp, w, h, depth_out=None):
    """Pixels of the w x h view whose nearest surface is a marked face, the mesh projected with the
    page's own view-projection matrix (column-major) and a depth buffer. ``depth_out`` (a list)
    receives the eye depth (mm) of the nearest surface per pixel, inf where there is none."""
    M = np.asarray(vp, np.float64).reshape(4, 4).T
    clip = np.c_[v, np.ones(len(v))] @ M.T
    ndc = clip[:, :3] / clip[:, 3:4]
    X, Y, Z = (ndc[:, 0] * 0.5 + 0.5) * w, (0.5 - ndc[:, 1] * 0.5) * h, ndc[:, 2]
    W, H = int(round(w)), int(round(h))
    depth = np.full((H, W), np.inf)
    eye = np.full((H, W), np.inf)
    owner = np.zeros((H, W), bool)
    for i, (a, b, c) in enumerate(f):
        if min(clip[a, 3], clip[b, 3], clip[c, 3]) <= 0:
            continue
        x0, x1 = max(0, int(np.floor(min(X[a], X[b], X[c])))), min(W - 1, int(np.ceil(max(X[a], X[b], X[c]))))
        y0, y1 = max(0, int(np.floor(min(Y[a], Y[b], Y[c])))), min(H - 1, int(np.ceil(max(Y[a], Y[b], Y[c]))))
        if x0 > x1 or y0 > y1:
            continue
        area = (X[b] - X[a]) * (Y[c] - Y[a]) - (Y[b] - Y[a]) * (X[c] - X[a])
        if abs(area) < 1e-12:
            continue
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((X[b] - px) * (Y[c] - py) - (Y[b] - py) * (X[c] - px)) / area
        w1 = ((X[c] - px) * (Y[a] - py) - (Y[c] - py) * (X[a] - px)) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        z = w0 * Z[a] + w1 * Z[b] + w2 * Z[c]
        sub = depth[y0:y1 + 1, x0:x1 + 1]
        nearer = inside & (z < sub)
        sub[nearer] = z[nearer]
        owner[y0:y1 + 1, x0:x1 + 1][nearer] = mark[i]
        # eye depth: 1/w is linear in screen space
        iw = w0 / clip[a, 3] + w1 / clip[b, 3] + w2 / clip[c, 3]
        eye[y0:y1 + 1, x0:x1 + 1][nearer] = 1.0 / iw[nearer]
    if depth_out is not None:
        depth_out.append(eye)
    return owner


def test_recording_layout_is_unchanged_at_build_instants(browser, pages):
    """Item 4: the 1280 x 720 recording layout (capture=1) gives the same pixels as the reference
    frames saved before the package changed anything (0 differing pixels)."""
    refs = sorted(REF_DIR.glob("*_build*_t*.png"))
    if not refs:
        pytest.skip(f"no reference frames under {REF_DIR.relative_to(ROOT)} (saved once, before the change)")
    compared = 0
    src = REF_DIR / "hero.source.sha256"
    for name, page_path in pages.items():
        mine = [p for p in refs if p.name.startswith(name + "_build")]
        if not mine:
            continue
        if name == "hero" and src.is_file() and src.read_text(encoding="ascii").strip() != hero_reel_id():
            # the kept hero run was recorded again (another program, other numbers on screen):
            # its reference frames show the old run, so only the fixture is compared
            print("hero reference frames belong to another reel; comparing the fixture only")
            continue
        frames = recording_frames(browser, page_path)
        assert len(frames) == len(mine) == len(REF_INSTANTS)
        for (t, png), ref in zip(frames, sorted(mine, key=lambda p: int(p.name.split("_build")[1].split("_")[0]))):
            assert f"_t{t:.3f}.png" in ref.name, (t, ref.name)
            a, b = pixels(png), pixels(ref.read_bytes())
            assert a.shape == b.shape
            n = int((np.abs(a.astype(int) - b.astype(int)).sum(axis=2) > 0).sum())
            assert n == 0, f"{ref.name}: {n} pixels differ"
            compared += 1
    assert compared >= len(REF_INSTANTS)


def test_edit_camera_frames_the_changed_feature(recording, main_reel):
    """Item 1: at both ends of each drag the changed triangles cover at least 5% of the rebuild
    view and the two stills differ in at least 2% of its pixels; one t, one camera."""
    page, _ = recording
    name, reel, _ = main_reel
    marks = page.evaluate("__showcase.probe().marks")
    sweeps = reel["edit"]["sweeps"]
    assert marks and len(marks) == len(sweeps)
    diag = float(np.linalg.norm(np.subtract(reel["bounds"][1], reel["bounds"][0])))
    report = []
    for k, (m, sw) in enumerate(zip(marks, sweeps)):
        assert m["param"] == sw["param"]
        shots, cams, cover = [], [], []
        for t in (m["start"] - 0.01, m["end"] + 0.05):
            page.evaluate(f"__showcase.seek({t!r})")
            pr = page.evaluate("__showcase.probe()")
            h = page.evaluate("__showcase.hud()")
            view = pr["views"][1]
            clip = {"x": pr["host"]["x"] + view["x"], "y": pr["host"]["y"] + view["y"], "width": view["w"], "height": view["h"]}
            shots.append(pixels(page.screenshot(clip=clip)).astype(int))
            cams.append(pr["cams"][1])
            vals = np.asarray(sw["values"])
            cover.append((int(np.argmin(np.abs(vals - h["edit"]["value"]))), pr["cams"][1]["vp"], view))
        assert cover[0][0] != cover[1][0], "the drag did not change the stop shown"
        ia, ib = cover[0][0], cover[1][0]
        va, fa = _mesh(sw["meshes"][ia])
        vb, fb = _mesh(sw["meshes"][ib])
        ca, cb = changed_faces(va, fa, vb, fb, diag * 1e-4), changed_faces(vb, fb, va, fa, diag * 1e-4)
        # the changed feature at an end: the material that differs between the two stops, in either
        # stop, where it is the nearest surface under that end's camera (a widened notch is the wall
        # it removes; a grown hole is the ring of face it removes and its new wall)
        # Measured two ways per end: the pixels where the two stops' nearest surfaces differ (eye
        # depth by more than diag/1000, or one has none: the change itself, whatever the
        # triangulation), which the criterion uses, and the changed faces of either stop that are
        # the nearest surface (depends on how the faces are cut; reported)
        shares, faces = [], []
        for _, vp, view in cover:
            da, db = [], []
            ma = visible_mask(va, fa, ca, vp, view["w"], view["h"], da)
            mb = visible_mask(vb, fb, cb, vp, view["w"], view["h"], db)
            za, zb = da[0], db[0]
            change = np.isfinite(za) != np.isfinite(zb)
            both = np.isfinite(za) & np.isfinite(zb)
            change[both] = np.abs(za[both] - zb[both]) > diag * 1e-3
            shares.append(float(change.mean()))
            faces.append(round(float((ma | mb).mean()), 4))
        differ = float((np.abs(shots[0] - shots[1]).max(axis=2) > DIFF_LEVEL).mean())
        report.append({"reel": name, "param": sw["param"], "change": [round(x, 4) for x in shares], "faces": faces,
                       "stills_differ": round(differ, 4)})
        assert min(shares) >= 0.05, report[-1]
        assert differ >= 0.02, report[-1]
        # the camera is a function of t: the same pose after seeking away and back
        t = m["end"] + 0.05
        page.evaluate(f"__showcase.seek({m['start'] - 0.3!r})")
        page.evaluate(f"__showcase.seek({t!r})")
        again = page.evaluate("__showcase.probe()")["cams"][1]
        assert again["vp"] == cams[1]["vp"] and again["eye"] == cams[1]["eye"]
    print("edit camera:", report)


def test_camera_eases_in_and_back_out(recording):
    """Item 1: the camera reaches the feature 0.4 s into an edit window and is back on the
    scripted orbit 0.4 s into the export."""
    page, _ = recording
    segs = {s["id"]: s for s in page.evaluate("__showcase.segments")}
    marks = page.evaluate("__showcase.probe().marks")

    def eye(t):
        page.evaluate(f"__showcase.seek({t!r})")
        return np.asarray(page.evaluate("__showcase.probe()")["cams"][1]["eye"])

    e0 = segs["edit"]["t0"]
    assert np.allclose(eye(e0 + 0.41), eye(marks[0]["start"] - 0.01))   # settled before the drag
    assert not np.allclose(eye(e0 + 0.1), eye(e0 + 0.3))                 # moving while it eases
    x0 = segs["export"]["t0"]
    assert not np.allclose(eye(x0 + 0.1), eye(x0 + 0.3))


def test_slider_ends_are_the_sweep_ends(recording, main_reel):
    """Item 2: the slider's ends are the sweep's first and last value, for every sweep."""
    page, _ = recording
    _, reel, _ = main_reel
    for m, sw in zip(page.evaluate("__showcase.probe().marks"), reel["edit"]["sweeps"]):
        for t in (m["start"] - 0.01, m["end"] + 0.05):
            page.evaluate(f"__showcase.seek({t!r})")
            e = page.evaluate("__showcase.hud().edit")
            assert e["param"] == sw["param"]
            assert e["min"] == sw["values"][0] and e["max"] == sw["values"][-1]
            assert page.inner_text("#pa-min") == e["minText"] and page.inner_text("#pa-max") == e["maxText"]
            assert float(e["minText"]) == pytest.approx(sw["values"][0], abs=0.006)
            assert float(e["maxText"]) == pytest.approx(sw["values"][-1], abs=0.006)
        page.evaluate(f"__showcase.seek({m['end'] + 0.05!r})")
        assert page.evaluate("__showcase.hud().edit.pos") == pytest.approx(1.0)


def test_margin_wording_and_about(browser, main_reel):
    """Item 3: 'margin' on the step card and the chip, no element says 'conf', and the About
    drawer says the number compares scores and is not a probability."""
    import re

    ctx, page, errors = open_page(browser, main_reel[2].as_uri())
    try:
        segs = {s["id"]: s for s in page.evaluate("__showcase.segments")}
        b0 = segs["build"]["t0"]
        seen_card = seen_chip = False
        conf = re.compile(r"\bconf\b", re.I)
        for t in np.linspace(b0, segs["build"]["t1"], 40):
            page.evaluate(f"__showcase.seek({float(t)!r})")
            owns = page.evaluate("""() => [...document.querySelectorAll('#sc-stage *')].filter(e =>
                [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())).map(e => e.textContent.trim())""")
            assert not [x for x in owns if conf.search(x)], [x for x in owns if conf.search(x)]
            seen_card |= page.inner_text("#st-conf").startswith("margin ")
            seen_chip |= any(x.startswith("margin ") for x in page.evaluate(
                "[...document.querySelectorAll('#h-chips .chip')].filter(c => getComputedStyle(c).visibility !== 'hidden').map(c => c.textContent)"))
        assert seen_card and seen_chip
        page.click("#sc-about-btn")
        about = page.inner_text("#sc-about")
        assert "margin" in about and "score" in about and "not a probability" in about
        sentence = next(x for x in re.split(r"(?<=\.)\s", about) if "not a probability" in x)
        assert "score" in about[: about.index(sentence) + len(sentence)]
        assert errors == []
    finally:
        ctx.close()


VISIBLE_TEXT_JS = """() => {
  const vis = (el) => { for (let e = el; e && e !== document.documentElement; e = e.parentElement) {
    const cs = getComputedStyle(e); if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) < 0.05) return false; } return true; };
  const out = [];
  for (const el of document.querySelectorAll('body *')) {
    const own = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
    if (!own || !vis(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) continue;
    out.push({ id: el.id || el.className, size: parseFloat(getComputedStyle(el).fontSize), text: el.textContent.trim().slice(0, 30) });
  }
  return out;
}"""


def _box(page, sel):
    return page.evaluate(f"(() => {{ const r = document.querySelector('{sel}').getBoundingClientRect(); return {{l: r.left, t: r.top, r: r.right, b: r.bottom}}; }})()")


@pytest.mark.parametrize("vp", PHONES, ids=lambda v: f"{v['width']}x{v['height']}")
def test_phone_held_sideways_fits_the_window(browser, main_reel, vp):
    """Item 4: the whole player in the window without scrolling, the header on one line of at most
    40 px, the two views side by side, the program column behind its button, text >= 11 px."""
    ctx, page, errors = open_page(browser, main_reel[2].as_uri(), vp)
    try:
        assert page.evaluate("__showcase.probe().layout") == "phone"
        segs = {s["id"]: s for s in page.evaluate("__showcase.segments")}
        times = [segs["build"]["t0"] + 0.62 * 0.9, segs["cleanup"]["t1"] - 0.2, segs["export"]["t1"] - 0.1]
        if "edit" in segs:
            times.append(page.evaluate("__showcase.probe().marks")[0]["end"] + 0.05)
        smallest = []
        for t in times:
            page.evaluate(f"__showcase.seek({t!r})")
            sc = page.evaluate("({h: document.scrollingElement.scrollHeight, w: document.scrollingElement.scrollWidth, ih: innerHeight, iw: innerWidth})")
            assert sc["h"] <= sc["ih"] and sc["w"] <= sc["iw"], sc
            head = [_box(page, s) for s in ("#h-brand", "#h-file", "#h-metrics")]
            top, bottom = min(b["t"] for b in head), max(b["b"] for b in head)
            assert bottom - top <= 40, head
            assert head[0]["r"] <= head[1]["l"] + 1 and head[1]["r"] <= head[2]["l"] + 1, head   # one line, in order
            tt, tr = _box(page, "#h-title-target"), _box(page, "#h-title-rebuild")
            assert abs(tt["t"] - tr["t"]) <= 2 and tr["l"] > tt["r"], (tt, tr)
            host = _box(page, "#sc-host")
            assert host["l"] >= 0 and host["t"] >= bottom - 1 and host["r"] <= vp["width"] and host["b"] <= vp["height"], host
            views = page.evaluate("__showcase.probe().views")
            assert len(views) == 2 and views[1]["x"] >= views[0]["x"] + views[0]["w"] and views[0]["w"] > 0.4 * (host["r"] - host["l"])
            texts = page.evaluate(VISIBLE_TEXT_JS)
            smallest.append(min(texts, key=lambda x: x["size"]))
            assert smallest[-1]["size"] >= 11, smallest[-1]
        # the program column: hidden until its button is pressed
        page.evaluate(f"__showcase.seek({segs['build']['t1'] - 0.05!r})")
        assert page.is_hidden("#h-program") and page.is_visible("#sc-program-btn")
        page.click("#sc-program-btn")
        assert page.is_visible("#h-program") and "PROGRAM" in page.inner_text("#h-program").upper()
        page.click("#sc-program-btn")
        assert page.is_hidden("#h-program")
        assert errors == []
        print(vp, "smallest text:", min(smallest, key=lambda x: x["size"]))
    finally:
        ctx.close()


def test_export_shows_one_badge_per_written_file(recording, main_reel):
    """Item 5: one badge per file in final.outputs, model.py included; the code card stays."""
    page, _ = recording
    _, reel, _ = main_reel
    outs = [o["name"] for o in reel["final"]["outputs"]]
    assert "model.py" in outs
    segs = {s["id"]: s for s in page.evaluate("__showcase.segments")}
    for t in (segs["export"]["t0"] + 0.6, segs["export"]["t1"] - 0.05):
        page.evaluate(f"__showcase.seek({t!r})")
        h = page.evaluate("__showcase.hud()")
        assert [b["text"] for b in h["badges"]] == outs
        assert all(b["alpha"] > 0.99 for b in h["badges"]), h["badges"]
        shown = page.evaluate("[...document.querySelectorAll('#h-badges .badge')].filter(b => getComputedStyle(b).visibility !== 'hidden').map(b => b.querySelector('.name').textContent)")
        assert shown == outs and len(shown) == len(reel["final"]["outputs"])
        assert h["code"] and h["code"]["alpha"] > 0.99 and page.is_visible("#h-code")


# ---------------------------------------------------------------- stills for the review (item 9)

STILL_SIZES = ((1280, 720), (844, 390))
GALLERY_PAGE = ROOT / "docs" / "gallery" / "index.html"


def gallery_reels() -> tuple[list[dict], dict | None]:
    """The reels and the About text embedded in the committed gallery page (read, never written)."""
    import base64
    import gzip
    import re

    if not GALLERY_PAGE.is_file():
        return [], None
    page = GALLERY_PAGE.read_text(encoding="utf-8")
    reels = [json.loads(gzip.decompress(base64.b64decode(m.group(1))))
             for m in re.finditer(r'class="showcase-reel" data-encoding="gzip-b64" data-name="[a-z0-9_]+">\n(.*?)\n</script>',
                                  page, re.S)]
    m = re.search(r'<script type="application/json" id="showcase-about">(.*?)</script>', page, re.S)
    return reels, (json.loads(m.group(1)) if m else None)


def hero_instants(page) -> dict[str, float]:
    """Twelve instants of the hero clip: one per beat a viewer should be able to read."""
    segs = {s["id"]: s for s in page.evaluate("__showcase.segments")}
    marks = page.evaluate("__showcase.probe().marks || null")
    b = segs["build"]
    out = {"a_intro": segs["intro"]["t1"] - 0.3, "b_scan": (segs["scan"]["t0"] + segs["scan"]["t1"]) / 2,
           "c_step1_decide": b["t0"] + 0.62 * 0.9, "d_step3_apply": b["t0"] + 1.8 + 0.8 * 0.9,
           "e_build_end": b["t1"] - 0.04, "f_cleanup": segs["cleanup"]["t1"] - 0.2}
    for k, m in enumerate((marks or [])[:2]):
        out[f"{'gi'[k]}_edit{k + 1}_start"] = m["start"] - 0.01
        out[f"{'hj'[k]}_edit{k + 1}_end"] = m["end"] + 0.05
    if "export" in segs:
        out["k_export"] = segs["export"]["t1"] - 0.1
    out["l_end"] = (segs["end"]["t0"] + segs["end"]["t1"]) / 2
    return dict(sorted(out.items()))


def gallery_instants(page, kind: str) -> dict[str, float]:
    segs = {s["id"]: s for s in page.evaluate("__showcase.segments")}
    mid = lambda i: (segs[i]["t0"] + segs[i]["t1"]) / 2  # noqa: E731
    if kind == "sketch":
        out = {"a_fit": mid("fit"), "b_fit_end": segs["fit"]["t1"] - 0.05}
        out["c_constraints"] = mid("constraints") if "constraints" in segs else segs["export"]["t0"] + 0.2
        out["d_export"] = segs["export"]["t1"] - 0.1
        return out
    marks = page.evaluate("__showcase.probe().marks || null") or []
    out = {"a_build": segs["build"]["t0"] + 0.62 * 0.9, "b_cleanup": segs["cleanup"]["t1"] - 0.2}
    out["c_edit"] = marks[0]["end"] + 0.05 if marks else segs["export"]["t0"] + 0.3
    out["d_export"] = segs["export"]["t1"] - 0.1
    return out


def write_stills(browser, out_dir: Path) -> list[Path]:
    """Stills of the hero reel (12 instants) and of every gallery reel (4 instants) at 1280 x 720
    (recording layout, capture=1) and 844 x 390 (a phone held sideways, transport shown)."""
    from cadflash.ui.showcase import write_showcase_html

    out_dir = Path(out_dir).resolve()
    pages = write_pages(out_dir / "pages")
    reels, about = gallery_reels()
    jobs = []
    if "hero" in pages:
        jobs.append(("hero", pages["hero"], 0, "hero"))
    if reels:
        gp = out_dir / "pages" / "gallery.html"
        write_showcase_html(reels, gp, title="cadflash gallery", about=about)
        jobs += [(f"gallery_{r['name']}", gp, k, r["kind"]) for k, r in enumerate(reels)]
    written = []
    for w, h in STILL_SIZES:
        cap = "?capture=1" if (w, h) == (1280, 720) else "?"
        for name, page_path, idx, kind in jobs:
            ctx, page, errors = open_page(browser, page_path.as_uri() + cap + f"&reel={idx}", {"width": w, "height": h})
            try:
                times = hero_instants(page) if kind == "hero" else gallery_instants(page, kind)
                for label, t in times.items():
                    page.evaluate(f"__showcase.seek({t!r})")
                    dst = out_dir / "stills" / f"{name}_{label}_{w}x{h}.png"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(page.screenshot())
                    written.append(dst)
                assert errors == [], (name, errors)
            finally:
                ctx.close()
    return written


if __name__ == "__main__":  # python tests/ui/test_showcase_d2.py [OUT_DIR]: write the review stills
    from playwright.sync_api import sync_playwright

    sys.path.insert(0, str(ROOT / "src"))
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cadflash_out" / "demoD2"
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        files = write_stills(b, out)
        b.close()
    print(f"{len(files)} stills under {out.name}/stills")
