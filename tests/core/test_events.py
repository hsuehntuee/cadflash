import json

import numpy as np
import pytest

from cadflash.core.events import (
    EVENT_TYPES, TraceWriter, decode_image, decode_voxels, entities2d_payload, image_payload, read_trace,
    validate_event, validate_trace, voxels_pair_payload, voxels_payload,
)


def good_trace(tmp_path=None):
    tw = TraceWriter(tmp_path / "t.jsonl" if tmp_path else None, track="a", run_id="a-test")
    tw.emit("run.start", {"input": {}, "config": {}, "policy": "p", "target": {}, "units": "mm"})
    tw.emit("log", {"level": "info", "msg": "hi"}, step=0)
    tw.emit("run.end", {"status": "stopped", "steps": 0, "metrics": {}, "timing": {}, "program": [], "outputs": {}})
    tw.close()
    return tw


def test_writer_envelope_seq_and_file(tmp_path):
    seen = []
    tw = TraceWriter(tmp_path / "t.jsonl", track="b", run_id="r1", subscribers=[seen.append])
    with tw:
        e0 = tw.emit("log", {"level": "info", "msg": "a"})
        e1 = tw.emit("log", {"level": "info", "msg": "b", "x": np.float32(1.5)}, step=3)
    assert set(e0) == {"v", "run_id", "seq", "t_ms", "track", "step", "type", "data"}
    assert (e0["seq"], e1["seq"], e1["step"], e0["step"], e0["track"], e0["v"]) == (0, 1, 3, -1, "b", 1)
    assert e1["t_ms"] >= e0["t_ms"] >= 0
    assert e1["data"]["x"] == 1.5 and type(e1["data"]["x"]) is float
    assert seen == tw.events
    assert read_trace(tmp_path / "t.jsonl") == tw.events
    with pytest.raises(ValueError):
        tw.emit("nope", {})


def test_validate_trace_accepts_good_and_rejects_bad(tmp_path):
    tw = good_trace(tmp_path)
    validate_trace(read_trace(tmp_path / "t.jsonl"))
    ev = [dict(e) for e in tw.events]
    with pytest.raises(ValueError, match="seq gap"):
        validate_trace([ev[0], ev[2]])
    with pytest.raises(ValueError, match="last event"):
        validate_trace(ev[:2])
    with pytest.raises(ValueError, match="first event"):
        validate_trace([dict(ev[1], seq=0), dict(ev[2], seq=1)])
    with pytest.raises(ValueError):
        validate_trace([])
    bad = dict(ev[1], data={"level": "info"})
    with pytest.raises(ValueError, match="msg"):
        validate_event(bad)
    with pytest.raises(ValueError, match="status"):
        validate_event(dict(ev[2], data=dict(ev[2]["data"], status="weird")))
    assert len(EVENT_TYPES) == 10


def test_voxel_payload_round_trip():
    rng = np.random.default_rng(0)
    g = rng.random((7, 5, 9)) > 0.5
    p = voxels_payload(g, (1, 2, 3), 0.5)
    assert p["kind"] == "voxels" and p["shape"] == [7, 5, 9] and p["encoding"] == "bitpack-b64"
    assert json.loads(json.dumps(p)) == p
    assert np.array_equal(decode_voxels(p), g)
    m, x = g, ~g
    pp = voxels_pair_payload(m, x, (0, 0, 0), 1.0)
    back = decode_voxels(pp)
    assert np.array_equal(back[0], m) and np.array_equal(back[1], x)


def test_image_payload_round_trip():
    rng = np.random.default_rng(1)
    for img in (rng.integers(0, 255, (13, 17), dtype=np.uint8), rng.integers(0, 255, (6, 4, 3), dtype=np.uint8)):
        p = image_payload(img)
        assert (p["w"], p["h"], p["encoding"]) == (img.shape[1], img.shape[0], "png-b64")
        assert np.array_equal(decode_image(p), img)
    try:
        import cv2
    except ImportError:
        return
    import base64
    arr = cv2.imdecode(np.frombuffer(base64.b64decode(p["data"]), np.uint8), cv2.IMREAD_COLOR)
    assert arr.shape == (6, 4, 3)


def test_entities2d_payload():
    p = entities2d_payload([{"op": "line", "params": {"x1": 0, "y1": 0, "x2": 1.123456, "y2": 0}}], [0, 0, 2, 2])
    assert p["kind"] == "entities2d" and p["entities"][0]["params"]["x2"] == 1.1235 and p["bounds"] == [0, 0, 2, 2]
