"""End-to-end floors for the search policy on generated parts.

Measured on 2026-12-09 (RTX 4050 laptop, Windows 11, CPU only path): over seeds 0..3 of every
family with the CLI default iou_done=0.998 and snapping, mean final IoU 0.9988, min 0.9944
(see the README table; M1 numbers for seeds 0..7 are in docs/results/m1-A-search.md). Floors
below leave a margin.
"""
import numpy as np
import pytest

from cadflash.core.events import TraceWriter, validate_trace
from cadflash.core.loop import run_loop
from cadflash.track_a.cli import DEFAULT_IOU_DONE
from cadflash.track_a.env import MeshToCadEnv
from cadflash.track_a.generator import FAMILIES, generate
from cadflash.track_a.search_policy import GreedyResidualPolicy

FLOOR_PER_RUN = 0.98
FLOOR_MEAN = 0.99
RESULTS = {}


@pytest.mark.parametrize("family", FAMILIES)
def test_search_policy_reaches_floor(family, tmp_path):
    ious = []
    for seed in range(4):
        smp = generate(seed, family)
        env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch, iou_done=DEFAULT_IOU_DONE)
        tw = TraceWriter(track="a")
        res = run_loop(env, GreedyResidualPolicy(), tw, max_steps=32, out_dir=tmp_path / f"{seed}")
        validate_trace(tw.events)
        assert res["status"] in ("converged", "stopped")
        ious.append(res["metrics"]["iou"])
        assert (tmp_path / f"{seed}" / "program.json").exists()
    RESULTS[family] = ious
    assert min(ious) >= FLOOR_PER_RUN, (family, ious)


def test_overall_mean_floor():
    if len(RESULTS) < len(FAMILIES):
        pytest.skip("needs the per-family runs in the same session")
    allv = [v for vs in RESULTS.values() for v in vs]
    assert np.mean(allv) >= FLOOR_MEAN, RESULTS


def test_env_basics():
    smp = generate(0, "plate_holes")
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch)
    obs = env.reset()
    assert obs.step == 0 and obs.program == [] and obs.missing.sum() == smp.target_grid.sum()
    m = env.metrics()
    assert m.primary == "iou" and m.values["iou"] == 0.0 and m.error_payload["kind"] == "voxels_pair"
    r = env.step(smp.program[0])
    assert r.ok and r.state_payload["kind"] == "voxels"
    m = env.metrics()
    assert m.delta["iou"] > 0.5
    env.undo()
    assert env.metrics().values["iou"] == 0.0
    # a no-op or invalid action fails cleanly and is undone by the loop
    from cadflash.core.dsl import Action
    bad = env.step(Action("fillet", {"step": 5, "r": 1.0}))
    assert not bad.ok and "reason" in bad.info
    env.undo()
    env.ban(smp.program[0])
    assert smp.program[0].key() in env.observe().banned


def test_mesh_input_path(tmp_path):
    from cadflash.track_a.voxelize import grid_to_blocky_mesh

    smp = generate(2, "stepped_block")
    path = tmp_path / "part.stl"
    grid_to_blocky_mesh(smp.target_grid, smp.origin, smp.pitch).export(str(path))
    env = MeshToCadEnv.from_mesh(path, res=64, iou_done=DEFAULT_IOU_DONE)
    assert env.input_info["triangles"] > 0 and env.input_info["voxelize_ms"] > 0
    tw = TraceWriter(track="a")
    res = run_loop(env, GreedyResidualPolicy(), tw, out_dir=tmp_path / "out")
    validate_trace(tw.events)
    assert res["metrics"]["iou"] >= 0.98


def test_beam_is_lookahead_not_an_error():
    """M1 (decision 0017): beam > 1 is a lookahead over the best verified candidates."""
    smp = generate(1, "l_bracket")
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch, iou_done=DEFAULT_IOU_DONE)
    tw = TraceWriter(track="a")
    res = run_loop(env, GreedyResidualPolicy(beam=2, depth=2), tw)
    validate_trace(tw.events)
    assert res["status"] in ("converged", "stopped") and res["metrics"]["iou"] >= 0.98
