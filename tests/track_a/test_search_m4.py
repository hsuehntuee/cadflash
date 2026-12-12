"""M4 search (package W): the work limit of contract K16 (``max_judgements``), thin walls read from
the mesh's section (``wall_sections``), and the switches that give the phase 0 decisions back.

Generated parts are seeds 100 and above (tuning seeds); constructed parts are built with
manifold3d here and in ``tests/track_a/meshparts.py``.
"""
import sys
import time
from pathlib import Path

import pytest

from cadflash.track_a.env import MeshToCadEnv
from cadflash.track_a.search_policy import GreedyResidualPolicy

sys.path.insert(0, str(Path(__file__).parent))

NEW_OFF = {"wall_sections": False, "max_judgements": None}


def _mesh_env(mesh, res=64, **kw):
    return MeshToCadEnv.from_mesh(mesh, res=res, iou_done=0.998, **kw)


def _run(env, policy, max_steps=32):
    """The loop without a trace: (program, decisions)."""
    obs = env.reset()
    decisions = []
    for _ in range(max_steps):
        d = policy.decide(obs)
        decisions.append(d)
        if d.chosen.action.op == "stop":
            break
        r = env.step(d.chosen.action)
        m = env.metrics()
        if not r.ok or float(m.delta.get("iou", 0.0)) < -1e-4:
            env.undo()
            env.ban(d.chosen.action)
        elif env.done(m):
            break
        obs = env.observe()
    return env.program(), decisions


def _bracket_env(res=64):
    pytest.importorskip("manifold3d")
    import meshparts

    return _mesh_env(meshparts.build("bracket"), res=res, align=False)


# ---------------------------------------------------------------- switches off = phase 0

@pytest.mark.parametrize("family", ["plate_holes", "l_bracket", "flange", "stepped_block", "plate_slot_rounded",
                                    "block_pocket_boss"])
def test_new_switches_off_decide_as_a_policy_without_the_new_keywords(family):
    pytest.importorskip("manifold3d")
    from cadflash.track_a.meshgen import make_mesh_sample

    smp = make_mesh_sample(100, family, "clean")
    a, _ = _run(_mesh_env(smp.mesh), GreedyResidualPolicy(**NEW_OFF))
    b, _ = _run(_mesh_env(smp.mesh), GreedyResidualPolicy())
    assert [x.key() for x in a] == [x.key() for x in b]


def test_bad_work_limit_is_an_error():
    with pytest.raises(ValueError):
        GreedyResidualPolicy(max_judgements=-1)


# ---------------------------------------------------------------- work limit (contract K16)

def test_work_limit_stops_after_at_most_n_judgements_and_repeats():
    n = 12
    progs = []
    for _ in range(2):
        pol = GreedyResidualPolicy(max_judgements=n)
        prog, dec = _run(_bracket_env(), pol)
        assert pol.judgements <= n
        last = dec[-1]
        assert last.chosen.action.op == "stop"
        assert last.info["budget_exhausted"] is True and last.info["budget_by"] == "work"
        assert last.chosen.meta["budget_exhausted"] is True and last.chosen.meta["budget_by"] == "work"
        assert pol.last_stats["budget_by"] == "work"
        progs.append([a.key() for a in prog])
    assert progs[0] == progs[1]
    full, _ = _run(_bracket_env(), GreedyResidualPolicy())
    assert len(progs[0]) <= len(full)


def test_the_work_count_is_the_judges_booleans():
    """The unit of the limit is what the trace and the pass recorder count: the exact judgements
    of each decision (``last_stats["exact_calls"]``)."""
    pol = GreedyResidualPolicy()
    env = _bracket_env()
    obs = env.reset()
    total = 0
    for _ in range(3):
        d = pol.decide(obs)
        total += pol.last_stats["exact_calls"]
        if d.chosen.action.op == "stop":
            break
        env.step(d.chosen.action)
        obs = env.observe()
    assert pol.judgements == total > 0


def test_a_large_work_limit_changes_nothing():
    a, _ = _run(_bracket_env(), GreedyResidualPolicy())
    b, dec = _run(_bracket_env(), GreedyResidualPolicy(max_judgements=100_000))
    assert [x.key() for x in a] == [x.key() for x in b]
    assert all(d.info["budget_exhausted"] is False for d in dec)


def test_clock_stop_says_clock():
    env = _bracket_env()
    d = GreedyResidualPolicy(deadline=time.perf_counter() - 1.0).decide(env.reset())
    assert d.chosen.action.op == "stop" and d.info["budget_by"] == "clock"
    assert d.chosen.meta["budget_by"] == "clock"


# ---------------------------------------------------------------- thin walls from the mesh

def _thin_wall_mesh(t: float = 0.3):
    """A 60 x 40 x 2 plate with a wall of thickness ``t`` standing on it: an outline with a
    sloped top on YZ, from x = 10.3 to 10.3 + t."""
    pytest.importorskip("manifold3d")
    import manifold3d as m
    import meshparts

    plate = m.Manifold.cube((60, 40, 2)).translate((-30, -20, 0))
    wall = meshparts._poly_extrude([[-20, 2], [20, 2], [20, 24], [0, 32], [-20, 28]], 10.3, 10.3 + t, plane="YZ")
    return meshparts.to_trimesh(plate + wall)


def test_thin_wall_comes_from_the_section_as_one_operation_on_mesh_planes():
    """The wall is thinner than two voxels at resolution 64 (pitch 1 mm) and thinner than
    min_feature (0.4 mm): a voxel proposal may not make it (decision 0026); the wall read from the
    mesh, both faces on its planes, may."""
    from cadflash.track_a.mesh_hints import extract_hints
    from cadflash.track_a.mesh_kernel import volume_iou

    mesh = _thin_wall_mesh(0.3)
    env = _mesh_env(mesh, align=False)
    assert 0.3 < 2 * env.pitch
    prog, dec = _run(env, GreedyResidualPolicy())
    iou = volume_iou(prog, env.mesh)
    assert iou >= 0.97
    walls = [a for a in prog if a.op == "extrude" and a.params["plane"] == "YZ"
             and abs(abs(a.params["z1"] - a.params["z0"]) - 0.3) < 1e-6]
    assert len(walls) == 1
    planes = extract_hints(env.mesh)["planes"][0]
    for z in (walls[0].params["z0"], walls[0].params["z1"]):
        assert min(abs(z - p) for p in planes) < 1e-6
    assert any(d.chosen.meta.get("section") and "wall" in d.chosen.meta for d in dec)
    # without the switch the wall is missing and the part stays below the success level
    off, _ = _run(_mesh_env(mesh, align=False), GreedyResidualPolicy(wall_sections=False))
    assert volume_iou(off, env.mesh) < 0.97
