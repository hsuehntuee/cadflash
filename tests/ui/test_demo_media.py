"""Demo media (plan-demo section 7, decisions 0049, 0050, 0052): the frame check, the recorder's
helpers, docs/media/hero.json against the files and the README caption."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import check_frames as cf  # noqa: E402

MEDIA = ROOT / "docs" / "media"
HERO_JSON = MEDIA / "hero.json"
README = ROOT / "README.md"
DRIVE_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")


def _plan(**kw):
    p = {"fps": 25, "design": [1280, 720], "motion": ["build"], "text_regions": {},
         "segments": [{"id": "intro", "t0": 0.0, "t1": 0.4}, {"id": "build", "t0": 0.4, "t1": 1.6},
                      {"id": "end", "t0": 1.6, "t1": 2.0}]}
    p.update(kw)
    return p


def _frames(n=50, h=72, w=128):
    """A clip that passes: dark first and last frame, a moving bright bar in between."""
    out = []
    for k in range(n):
        f = np.full((h, w), 10.0, np.float32)
        if 0 < k < n - 1:
            x = (k * 2) % (w - 10)
            f[10:60, x:x + 10] = 200.0
            f[20:30, 5:40] = 120.0 + k  # changes every frame
        out.append(f)
    return out


# ---------------------------------------------------------------- frame check

def test_frame_check_passes_a_clean_clip():
    res = cf.check_arrays(_frames(), _plan())
    assert res["ok"], res["failures"]
    assert res["stats"]["frames"] == 50


def test_frame_check_finds_a_blank_frame():
    fr = _frames()
    fr[25] = np.full_like(fr[25], 90.0)
    res = cf.check_arrays(fr, _plan())
    assert any(f.startswith("blank") for f in res["failures"])


def test_frame_check_finds_a_frozen_frame_in_a_motion_segment_but_not_in_a_hold():
    fr = _frames()
    fr[20] = fr[19].copy()
    res = cf.check_arrays(fr, _plan())
    assert any("identical" in f for f in res["failures"])
    res = cf.check_arrays(fr, _plan(holds=[[0.75, 0.85]]))
    assert not any("identical" in f for f in res["failures"])


def test_frame_check_finds_a_flash_and_a_bad_loop():
    fr = _frames()
    fr[30] = fr[30] + 80.0
    fr[-1] = np.full_like(fr[-1], 120.0)
    res = cf.check_arrays(fr, _plan())
    assert any(f.startswith("flash") for f in res["failures"])
    assert any(f.startswith("loop") for f in res["failures"])


def test_frame_check_finds_empty_text_regions_after_the_intro():
    fr = _frames()
    res = cf.check_arrays(fr, _plan(text_regions={"strip": [0, 0, 1280, 60]}))
    assert any(f.startswith("text") for f in res["failures"])
    for f in fr:
        f[0:4, :] = np.where(np.arange(f.shape[1]) % 2, 250.0, 0.0)  # a "text" pattern in the strip
    res = cf.check_arrays(fr, _plan(text_regions={"strip": [0, 0, 1280, 60]}))
    assert not any(f.startswith("text") for f in res["failures"])


def test_segment_at():
    p = _plan()
    assert cf.segment_at(p, 0.1) == "intro" and cf.segment_at(p, 1.0) == "build" and cf.segment_at(p, 5.0) == "end"


def test_media_info_reads_a_gif(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    ims = [Image.new("RGB", (96, 54), (i * 40, 255 - i * 40, 0)) for i in range(5)]
    p = tmp_path / "x.gif"
    ims[0].save(p, save_all=True, append_images=ims[1:], duration=80, loop=0)
    info = cf.media_info(p)
    assert (info["width"], info["height"], info["frames"]) == (96, 54, 5)
    assert abs(info["fps"] - 12.5) < 1e-6 and abs(info["seconds"] - 0.4) < 1e-6


# ---------------------------------------------------------------- recorder helpers

def test_recorder_credit_and_stills():
    import record_demo as rd

    c = rd.credit_for("thingi_65004")
    assert c["credit"] == '"Arduino Cases" by variador, CC0' and c["license"] == "CC0"
    info = {"segments": [{"id": "intro", "t0": 0, "t1": 1.2}, {"id": "scan", "t0": 1.2, "t1": 2.5},
                         {"id": "build", "t0": 2.5, "t1": 9.0}, {"id": "cleanup", "t0": 9.0, "t1": 10.2},
                         {"id": "edit", "t0": 10.2, "t1": 13.2}, {"id": "export", "t0": 13.2, "t1": 14.0},
                         {"id": "end", "t0": 14.0, "t1": 14.8}],
            "steps": [{"i": 0, "t0": 2.5, "t1": 3.4}, {"i": 1, "t0": 3.4, "t1": 4.3}, {"i": 2, "t0": 4.3, "t1": 5.2}]}
    st = rd.hero_stills(info)
    assert set(st) >= {"b_scan", "c_step1", "d_step3", "e_build_end", "g_edit", "i_end"}
    assert all(0 <= t <= 14.8 for t in st.values())
    assert st["c_step1"] < st["d_step3"] < st["e_build_end"]


def test_recorder_refuses_unknown_credit(monkeypatch):
    import record_demo as rd

    monkeypatch.setenv("CADFLASH_REAL_STL", str(ROOT / "no-such-folder"))
    with pytest.raises(rd.RecordError):
        rd.credit_for("thingi_99999999")


def test_demo_command_takes_family_and_level():
    from cadflash.cli import build_parser

    a = build_parser().parse_args(["demo", "b", "--seed", "1", "--family", "rounded_rect_plate_holes", "--level", "3"])
    assert (a.track, a.seed, a.family, a.level) == ("b", 1, "rounded_rect_plate_holes", 3)
    a = build_parser().parse_args(["demo", "a"])
    assert a.family is None and a.level is None


# ---------------------------------------------------------------- the recorded media

def _hero():
    if not HERO_JSON.is_file():
        pytest.skip("docs/media/hero.json not recorded yet (python tools/record_demo.py all)")
    return json.loads(HERO_JSON.read_text(encoding="utf-8"))


def test_hero_json_has_the_provenance_of_decision_0049():
    data = _hero()
    h = data["hero"]
    for k in ("input", "command", "cadflash", "commit", "date", "cpu", "os", "attempts", "run", "clip", "edit",
              "media", "pointer", "frame_check"):
        assert k in h, k
    assert h["input"]["license"] == "CC0" and h["input"]["credit"]
    assert h["run"]["status"] in ("converged", "approximate")
    assert isinstance(h["clip"]["build_slowdown"], (int, float)) and h["clip"]["build_slowdown"] > 0
    assert "live" in h["edit"]["sources"] and h["pointer"] == "scripted"
    assert h["frame_check"]["ok"] is True
    assert all(s["clock_first"] for s in h["clip"]["segments"] if s["id"] == "build")
    assert not DRIVE_PATH.search(HERO_JSON.read_text(encoding="utf-8"))
    if "sketch" in data:
        assert data["sketch"]["frame_check"]["ok"] is True


def test_media_files_match_hero_json_and_budgets():
    pytest.importorskip("PIL")
    data = _hero()
    budgets = {"hero.gif": 8_000_000, "hero.mp4": 6_000_000, "hero.webm": 5_000_000, "hero.png": 600_000,
               "sketch.gif": 2_500_000, "sketch.mp4": 2_000_000}
    for entry in ("hero", "sketch"):
        for name, m in (data.get(entry) or {}).get("media", {}).items():
            p = MEDIA / name
            assert p.is_file(), name
            assert p.stat().st_size == m["bytes"], name
            assert m["bytes"] <= budgets[name], name
    info = cf.media_info(MEDIA / "hero.gif")
    assert info["width"] == data["hero"]["media"]["hero.gif"]["width"]
    assert 14.0 <= info["seconds"] <= 18.0
    png = cf.media_info(MEDIA / "hero.png")
    assert (png["width"], png["height"]) == (1920, 1080)


def _top_section() -> str:
    text = README.read_text(encoding="utf-8")
    return text.split("\n## ", 1)[0]


def test_readme_top_section_opens_with_the_hero():
    top = _top_section()
    lines = [x for x in top.splitlines() if x.strip()]
    assert lines[0] == '<div align="center">'
    assert lines[1] == "# cadflash"
    assert lines[2] == "### STL in. Editable CAD out. Watch every decision."
    hero = next(x for x in lines if "docs/media/hero.gif" in x)
    assert "docs/media/hero.mp4" in hero
    assert "Playback is slowed; the clock in the clip is the real one." in top
    assert "docs/media/sketch.gif" in top and "docs/gallery/index.html" in top
    assert "#measured-numbers-m4" in top
    assert "## Status and limits" in README.read_text(encoding="utf-8")


def test_readme_caption_numbers_come_from_hero_json():
    """Decision 0049 item 7: every number of the caption is in hero.json (formatted as shown)."""
    h = _hero()["hero"]
    cap = next(x for x in _top_section().splitlines() if "Playback is slowed" in x)
    run = h["run"]
    expect = {
        f"{len(h['clip']['steps_on_screen'] or []) or run['steps']} loop steps",
        f"{run['ops']} operations",
        f"exact IoU {run['exact_iou']:.3f}",
        f"{run['total_ms'] / 1000:.1f} s",
        f"{run['loop_ms'] / 1000:.1f} s",
        f"{h['input']['triangles']:,} triangles",
    }
    for e in expect:
        assert e in cap, (e, cap)
    assert h["input"]["credit"].split(",")[0] in cap


def test_recorder_media_option_leaves_docs_media_alone(tmp_path):
    import record_demo as rd

    assert rd.media_dir(None) == rd.ROOT / "docs" / "media"
    assert rd.media_dir("cadflash_out/demoD2/media") == rd.ROOT / "cadflash_out" / "demoD2" / "media"
    assert rd.media_dir(str(tmp_path)) == tmp_path
    old = rd.MEDIA
    try:
        rd.MEDIA = tmp_path
        p = rd.write_hero_json("hero", {"x": 1})
        assert p.parent == tmp_path and json.loads(p.read_text(encoding="utf-8"))["hero"] == {"x": 1}
    finally:
        rd.MEDIA = old
