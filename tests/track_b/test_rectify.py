"""Perspective rectification from a paper sheet (track_b/rectify.py) and the generator's
sheet option."""
import json

import numpy as np
import pytest

from cadflash.track_b._compat import Action, read_trace, validate_trace
from cadflash.track_b.cli import sketch2dxf
from cadflash.track_b.generator import FAMILIES, corner_displacement, generate
from cadflash.track_b.metrics import align_similarity, evaluate
from cadflash.track_b.rectify import PAPERS, find_sheet, order_corners, rectify, sheet_aspect


def _entities(out_dir):
    prog = json.loads((out_dir / "program.json").read_text())
    return [Action.from_dict(e) for e in prog["entities"]]


def test_sheet_option_keeps_default_outputs():
    a = generate(4, "stadium_slot", 1)
    b = generate(4, "stadium_slot", 1, sheet=None)
    assert np.array_equal(a.image, b.image)
    c = generate(4, "stadium_slot", 0, sheet="a4")
    assert c.image.shape[0] > 512 and c.meta["sheet"]["paper"] == "a4"
    assert corner_displacement(c) >= 0.08


@pytest.mark.parametrize("family", FAMILIES[:3])
def test_find_sheet_corners(family):
    s = generate(1, family, 0, sheet="a4")
    q = find_sheet(s.image)
    assert q is not None
    err = np.abs(q - np.array(s.meta["sheet"]["corners"])).max()
    assert err < 1.5, err  # sub-pixel line fits through the sheet edges


def test_no_sheet_on_plain_drawings_and_scans():
    for lv in range(4):
        for fam in FAMILIES:
            assert find_sheet(generate(0, fam, lv).image) is None, (fam, lv)
    blank = np.full((300, 400), 250, np.uint8)
    assert find_sheet(blank) is None
    img, info = rectify(blank)
    assert img is blank and info["applied"] is False


def test_order_corners():
    q = np.array([[10, 90], [90, 10], [10, 10], [90, 90]], float)
    assert order_corners(q).tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


def test_rectify_paper_scale_and_orientation():
    s = generate(2, "polygon_center_hole", 0, sheet="a4")
    out, info = rectify(s.image, paper="a4")
    assert info["applied"] and info["orientation"] == "portrait"
    W, H = info["size"]
    assert abs((W * info["mm_per_px"]) - 210.0) < 0.5 and abs((H * info["mm_per_px"]) - 297.0) < 0.5
    assert out.shape[:2] == (H, W)
    assert out[:3].min() == 255 and out[:, :3].min() == 255  # no dark desk edge left
    _, info2 = rectify(s.image)  # no paper: aspect from the camera model, snapped to A-series
    assert info2.get("aspect_snapped_to") in ("a4", "a5") and info2["mm_per_px"] is None
    assert abs(sheet_aspect(np.array(info["corners"]), s.image.shape[1], s.image.shape[0]) - 210 / 297) < 0.01
    with pytest.raises(ValueError):
        rectify(s.image, paper="b5")
    assert set(PAPERS) == {"a4", "a5", "letter"}


@pytest.mark.parametrize("family,seed", [("rounded_rect_plate_holes", 0), ("l_bracket_filleted", 3)])
def test_rectified_photo_rebuilds_the_part(tmp_path, family, seed):
    """Done criterion: level-0 drawing on a white sheet over a dark desk, seen in perspective
    (corner displacement >= 8% of the image): F1 >= 0.95 with --rectify auto; with --paper a4 the
    recovered scale is within 2%; with --rectify off the same image scores lower."""
    s = generate(seed, family, 0, sheet="a4")
    assert corner_displacement(s) >= 0.08
    res = sketch2dxf(s.image, tmp_path / "auto", verbose=False, rectify="auto", paper="a4")
    ents = _entities(tmp_path / "auto")
    f1_auto = evaluate(ents, s.entities)["f1"]
    assert f1_auto >= 0.95, f1_auto
    # scale: the output is in true mm (the ground truth is in sheet mm)
    _, al = align_similarity(ents, s.entities)
    assert abs(al["scale"] - 1.0) < 0.02, al
    assert res["rectify"]["applied"] and abs(res["rectify"]["mm_per_px"] * res["rectify"]["size"][0] - 210) < 0.5
    # the trace records what was done: run.start input info and a log event right after it
    ev = read_trace(tmp_path / "auto" / "trace.jsonl")
    validate_trace(ev)
    assert ev[0]["data"]["input"]["rectify"]["applied"] is True
    assert ev[1]["type"] == "log" and "rectified" in ev[1]["data"]["msg"]
    # without rectification the photo scores lower, even after the best similarity alignment
    sketch2dxf(s.image, tmp_path / "off", verbose=False, rectify="off", paper="a4")
    off = _entities(tmp_path / "off")
    f1_off = max(evaluate(off, s.entities)["f1"], evaluate(align_similarity(off, s.entities)[0], s.entities)["f1"])
    assert f1_off < f1_auto


def test_paper_without_sheet_warns(tmp_path):
    s = generate(1, "stadium_slot", 0)
    res = sketch2dxf(s.image, tmp_path, verbose=False, paper="a4")
    assert res["rectify"]["applied"] is False
    ev = read_trace(tmp_path / "trace.jsonl")
    validate_trace(ev)
    assert any(e["type"] == "log" and "no sheet" in e["data"]["msg"] for e in ev)
