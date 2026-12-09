"""Accuracy floors on the synthetic benchmark (every family, seeds 0..3).

Floors sit below the M1 measurements on these seeds (bench_b.py, 2026-12-09: mean F1
1.000 / 1.000 / 0.968 / 0.958 and closed-loop rate 1.00 / 1.00 / 1.00 / 0.97 at levels
0 / 1 / 2 / 3) and well above M0 (F1 0.997 / 0.993 / 0.881 / 0.726 on seeds 0..7).
"""
import numpy as np
import pytest

from cadflash.track_b.cli import run_demo
from cadflash.track_b.generator import FAMILIES

SEEDS = range(4)


def _run(tmp_path, level):
    rows = []
    for fam in FAMILIES:
        for sd in SEEDS:
            r = run_demo(sd, tmp_path / f"{fam}_{level}_{sd}", family=fam, level=level, baselines=False)
            rows.append((fam, r["gt"]["f1"], r["gt"]["closed_loop_rate"], r["status"], r["dxf_audit"]))
    return rows


def _report(rows, level):
    for fam in FAMILIES:
        f1 = np.mean([r[1] for r in rows if r[0] == fam])
        print(f"level {level} {fam:26s} F1={f1:.3f}")


@pytest.mark.parametrize("level", [0, 1])
def test_clean_levels_exact_and_closed(tmp_path, level):
    rows = _run(tmp_path, level)
    _report(rows, level)
    assert np.mean([r[1] for r in rows]) >= 0.99
    assert all(r[2] == 1.0 for r in rows), [r[:3] for r in rows if r[2] != 1.0]
    assert all(r[3] != "failed" for r in rows)
    assert all(r[4]["all_closed"] for r in rows)  # the written DXF agrees


def test_level2_hand_drawn(tmp_path):
    rows = _run(tmp_path, 2)
    _report(rows, 2)
    assert np.mean([r[1] for r in rows]) >= 0.93
    assert np.mean([r[2] for r in rows]) >= 0.97
    assert all(r[3] != "failed" for r in rows)


def test_level3_photo_effects(tmp_path):
    rows = _run(tmp_path, 3)
    _report(rows, 3)
    assert np.mean([r[1] for r in rows]) >= 0.90
    assert np.mean([r[2] for r in rows]) >= 0.90
    assert all(r[3] != "failed" for r in rows)
