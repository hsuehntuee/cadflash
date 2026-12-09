"""Accuracy floors on the synthetic benchmark (every family, seeds 0..3)."""
import numpy as np
import pytest

from cadflash.track_b.cli import run_demo
from cadflash.track_b.generator import FAMILIES

SEEDS = range(4)


def _run(tmp_path, level):
    rows = []
    for fam in FAMILIES:
        for sd in SEEDS:
            r = run_demo(sd, tmp_path / f"{fam}_{level}_{sd}", family=fam, level=level)
            rows.append((fam, r["gt"]["f1"], r["gt"]["closed_loop_rate"], r["status"]))
    return rows


def _report(rows, level):
    for fam in FAMILIES:
        f1 = np.mean([r[1] for r in rows if r[0] == fam])
        print(f"level {level} {fam:26s} F1={f1:.3f}")


def test_level0_floor(tmp_path):
    rows = _run(tmp_path, 0)
    _report(rows, 0)
    assert np.mean([r[1] for r in rows]) >= 0.95
    assert all(r[2] == 1.0 for r in rows), [r for r in rows if r[2] != 1.0]
    assert all(r[3] != "failed" for r in rows)


def test_level1_floor(tmp_path):
    rows = _run(tmp_path, 1)
    _report(rows, 1)
    assert np.mean([r[1] for r in rows]) >= 0.85
    assert all(r[3] != "failed" for r in rows)


@pytest.mark.parametrize("level", [2])
def test_level2_reported(tmp_path, level):
    rows = _run(tmp_path, level)
    _report(rows, level)
    print(f"level {level} mean F1={np.mean([r[1] for r in rows]):.3f} (reported, not asserted)")
    assert all(r[3] != "failed" for r in rows)
