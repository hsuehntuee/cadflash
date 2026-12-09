import numpy as np
import pytest

from cadflash.track_b import geom
from cadflash.track_b.generator import FAMILIES, generate


def test_families_exported():
    assert len(FAMILIES) >= 5


def test_deterministic():
    a, b = generate(5, "l_bracket_filleted", 2), generate(5, "l_bracket_filleted", 2)
    assert np.array_equal(a.image, b.image)
    assert [e.to_dict() for e in a.entities] == [e.to_dict() for e in b.entities]
    assert generate(5, None, 1).family == generate(5, None, 1).family


@pytest.mark.parametrize("family", FAMILIES)
def test_ground_truth_loops_closed_and_image_nonempty(family):
    for level in range(4):
        s = generate(1, family, level)
        assert s.image.dtype == np.uint8 and s.image.shape == (512, 512)
        assert (s.image < 128).sum() > 500, "no ink"
        x0, y0, x1, y1 = geom.bounds(s.entities)
        tol = 1e-6 * np.hypot(x1 - x0, y1 - y0)
        if level < 3:  # level 3 maps arcs through a perspective approximately
            loops = geom.chain_loops(s.entities, tol)
            assert len(loops) == len(s.loops)
            assert all(lp["closed"] for lp in loops)
