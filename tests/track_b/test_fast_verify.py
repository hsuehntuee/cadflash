"""Track B's own image payload and the incremental loop metrics."""
import numpy as np

from cadflash.track_b import geom
from cadflash.track_b.env import SketchToDxfEnv
from cadflash.track_b.generator import generate
from cadflash.track_b.metrics import ERROR_MAP_SIDE, loop_metrics, open_end_fraction
from cadflash.track_b.payload import decode_payload, encode_png, image_payload
from cadflash.track_b.preprocess import preprocess


def test_payload_format_and_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    p = image_payload(rgb)
    assert set(p) == {"kind", "w", "h", "encoding", "data"}
    assert (p["kind"], p["w"], p["h"], p["encoding"]) == ("image", 53, 37, "png-b64")
    assert np.array_equal(decode_payload(p), rgb)  # RGB order kept (OpenCV writes BGR)
    gray = rgb[:, :, 0].copy()
    assert np.array_equal(decode_payload(image_payload(gray)), gray)


def test_payload_decodes_with_the_core_decoder():
    """The shared decoder only accepts PNG filter type 0: Track B writes exactly that."""
    from cadflash.core.events import decode_image

    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    assert np.array_equal(decode_image(image_payload(rgb)), rgb)
    assert encode_png(rgb)[:8] == b"\x89PNG\r\n\x1a\n"


def _snapshot_entities(seed=101, family="plate_rect_window"):
    s = generate(seed, family, 1)
    env = SketchToDxfEnv(s.image, mm_per_px=s.mm_per_px)
    env.reset()
    return s, env


def test_scorer_matches_full_metrics_and_is_incremental():
    s, env = _snapshot_entities()
    sc = env.scorer
    ents = s.entities
    v_inc, buf = sc.evaluate(ents)
    v_full, _ = loop_metrics(env.target, ents, env.s)
    # same definitions; the scorer uses analytic distances instead of a 1-px rendering
    assert abs(v_inc["coverage"] - v_full["coverage"]) < 0.02
    assert abs(v_inc["spurious"] - v_full["spurious"]) < 0.02
    assert v_inc["coverage"] > 0.95 and v_inc["spurious"] < 0.05
    assert v_inc["open_ends"] == 0.0  # ground truth loops are closed
    # cached: evaluating a list that only adds one entity touches one new entity
    n0 = len(sc._cache)
    sc.evaluate(ents + [geom.line(0, 0, 1, 1)])
    assert len(sc._cache) == n0 + 1
    img = sc.error_image(buf)
    assert img.dtype == np.uint8 and img.ndim == 3 and max(img.shape[:2]) <= ERROR_MAP_SIDE


def test_scorer_empty_and_error_payload_size():
    s, env = _snapshot_entities(3, "stadium_slot")
    v, buf = env.scorer.evaluate([])
    assert v["coverage"] == 0.0 and v["spurious"] == 0.0
    m = env.metrics()
    assert m.error_payload["kind"] == "image" and max(m.error_payload["w"], m.error_payload["h"]) <= 256


def test_open_end_fraction():
    sq = [geom.line(0, 0, 10, 0), geom.line(10, 0, 10, 10), geom.line(10, 10, 0, 10), geom.line(0, 10, 0, 0)]
    assert open_end_fraction(sq, 1e-6) == 0.0
    gap = sq[:3] + [geom.line(0, 10, 0, 0.5)]
    assert abs(open_end_fraction(gap, 1e-6, join_tol=1.0) - 2 * 0.5 / 8) < 1e-12  # one joint 0.5 apart
    assert open_end_fraction(gap, 1e-6, join_tol=0.1) == 0.0  # too far apart: dangling, not counted
    assert open_end_fraction([geom.line(0, 0, 5, 0)], 1e-6, join_tol=1.0) == 0.0
    assert open_end_fraction([geom.circle(0, 0, 3)], 1e-6) == 0.0


def test_verify_step_is_fast(time_bound):
    """Generous bound (the benchmark reports the real median), scaled by the machine's load:
    verify must not encode the error map with the slow shared encoder or re-render every entity
    each step."""
    import time

    s, env = _snapshot_entities()
    env.metrics()
    ts = []
    for k in range(1, len(s.entities) + 1):
        env._hist.append({"ents": s.entities[:k], "program": [], "vals": None, "buf": None})
        t = time.perf_counter()
        env.metrics()
        ts.append((time.perf_counter() - t) * 1000)
    assert np.median(ts) < time_bound(25.0), (time_bound.scale, ts)


def test_preprocess_fields_cover_the_ink():
    s = generate(2, "l_bracket_filleted", 1)
    t = preprocess(s.image)
    assert t.centre.any() and not (t.centre & ~t.ink).any()
    assert float(t.dist_to_ink[t.ink].max()) == 0.0
    assert float(t.dist_to_ink.max()) > 10.0
