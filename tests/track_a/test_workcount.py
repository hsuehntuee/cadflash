"""The voxel work counter (contract K24, decisions 0055 and 0057): off by default, changes no
result, counts the same work the same way twice; and the names moved to ``voxel_eval`` at the
start of M4 are still importable from ``search_policy``."""
import sys
from pathlib import Path

import pytest

from cadflash.track_a import search_policy, voxel_eval, workcount
from cadflash.track_a.env import MeshToCadEnv
from cadflash.track_a.search_policy import GreedyResidualPolicy

sys.path.insert(0, str(Path(__file__).parent))


def _program(count: bool):
    pytest.importorskip("manifold3d")
    import meshparts

    env = MeshToCadEnv.from_mesh(meshparts.build("bracket"), res=64, iou_done=0.998, align=False)
    pol = GreedyResidualPolicy()
    if count:
        workcount.start()
    try:
        obs = env.reset()
        for _ in range(12):
            d = pol.decide(obs)
            if d.chosen.action.op == "stop":
                break
            r = env.step(d.chosen.action)
            if not r.ok:
                env.undo()
                env.ban(d.chosen.action)
            obs = env.observe()
    finally:
        counts = workcount.stop() if count else None
    return [a.to_dict() for a in env.program()], counts


def test_counter_is_off_by_default_and_add_is_a_no_op():
    assert not workcount.running()
    workcount.add(10 ** 9)
    workcount.tick("decisions")
    assert workcount.stop() == {**{p: 0 for p in workcount.PHASES}, **{p + "_calls": 0 for p in workcount.PHASES},
                                "decisions": 0, "gain_evaluations": 0, "exact_judgements": 0}


def test_counting_changes_no_program_and_repeats():
    plain, none = _program(False)
    first, c1 = _program(True)
    second, c2 = _program(True)
    assert none is None and not workcount.running()
    assert plain and first == plain and second == plain
    assert c1 == c2
    assert c1["decisions"] >= len(plain)
    assert c1["scan"] > 0 and c1["verify"] > 0 and c1["gain_evaluations"] > 0
    assert all(isinstance(v, int) and v >= 0 for v in c1.values())


def test_phases_nest_and_lookahead_wins():
    @workcount.in_phase("lookahead")
    def outer():
        inner()

    @workcount.in_phase("refine")
    def inner():
        workcount.add(7)
        workcount.add(5, "scan")

    workcount.start()
    workcount.add(3)
    inner()
    outer()
    c = workcount.stop()
    assert (c["verify"], c["refine"], c["scan"], c["lookahead"]) == (3, 7, 5, 12)
    assert c["lookahead_calls"] == 2


def test_moved_names_are_the_same_objects():
    for name in ("GainEvaluator", "scan_slabs", "fill_holes_planar", "_fill_cached", "_scan_source",
                 "_group_layers", "_grid_key", "_plane_struct"):
        assert getattr(search_policy, name) is getattr(voxel_eval, name)


@pytest.mark.parametrize("states", [False, True])
def test_context_union_matches_grid_after_lookahead_step_and_undo(states):
    import numpy as np

    from cadflash.core.dsl import Action

    target = np.zeros((16, 16, 16), dtype=bool)
    target[:6, :6, :6] = True
    env = MeshToCadEnv(target, np.zeros(3), 1.0)
    pol = GreedyResidualPolicy(exact=False)
    obs = env.reset()
    action = Action("extrude", {"plane": "XY", "mode": "add", "z0": 0, "z1": 8,
                                "profile": {"type": "rect", "cx": 4, "cy": 4, "w": 8, "h": 8}})
    grid = env.executor.apply(obs.current, action)
    child = search_policy._make_obs(obs, [action], grid, states=states)
    assert bool(getattr(child, "lazy_residuals", False)) == states
    assert env.step(action).ok
    after = env.observe()
    env.undo()
    for view in (obs, child, after, env.observe()):
        expected = np.count_nonzero(view.target | view.current)
        assert view.union_voxels == pol._context(view).union == expected
    after.union_voxels = None
    assert pol._context(after).union == 8 ** 3
