"""The Hough baseline accepts both HoughLinesP result shapes (decision 0036).

OpenCV 4 returns ``(N, 1, 4)``; the OpenCV 5 build on the first CI run returned ``(N, 4)`` and
``raw[:, 0, :]`` raised ``IndexError``. ``hough_segments`` takes either (and ``None``).
"""
import cv2
import numpy as np
import pytest

from cadflash.track_b import baseline
from cadflash.track_b.baseline import hough_baseline, hough_segments
from cadflash.track_b.generator import generate
from cadflash.track_b.preprocess import preprocess

SEGS = np.array([[1, 2, 30, 2], [5, 5, 5, 40], [0, 0, 9, 9]], dtype=np.int32)


@pytest.mark.parametrize("raw", [SEGS[:, None, :], SEGS], ids=["n_1_4", "n_4"])
def test_both_shapes_give_n_by_4(raw):
    out = hough_segments(raw)
    assert out.shape == (3, 4)
    assert np.array_equal(out, SEGS)


def test_none_and_empty_give_no_segments():
    assert hough_segments(None).shape == (0, 4)
    assert hough_segments(np.zeros((0, 1, 4), np.int32)).shape == (0, 4)
    assert hough_segments(np.zeros((0, 4), np.int32)).shape == (0, 4)


def test_baseline_is_the_same_with_a_flat_hough_result(monkeypatch):
    s = generate(0, "plate_rect_window", 0)
    t = preprocess(s.image)
    ref = hough_baseline(t, s.mm_per_px)
    real = cv2.HoughLinesP

    def flat(*a, **k):
        r = real(*a, **k)
        assert r is None or r.ndim == 3  # the pinned OpenCV 4 shape
        return None if r is None else r[:, 0, :]

    monkeypatch.setattr(baseline.cv2, "HoughLinesP", flat)
    got = hough_baseline(t, s.mm_per_px)
    assert [repr(e) for e in got] == [repr(e) for e in ref]
    assert any(e.op == "line" for e in got)
