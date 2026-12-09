"""Recording policy and oracle study."""
import json

import pytest

from cadflash.model.gate import summarize
from cadflash.model.oracle import RANK_BINS, main, part_metrics, prior_rank, variant_summary
from cadflash.model.record import RecordingPolicy, run_episode
from cadflash.track_a.meshgen import make_mesh_sample
from cadflash.track_a.search_policy import GreedyResidualPolicy

pytest.importorskip("manifold3d")


def test_recording_changes_no_decision():
    mesh = make_mesh_sample(1004, "flange", "clean").mesh
    rec = run_episode(mesh)
    plain = run_episode(mesh, policy=GreedyResidualPolicy())
    assert [a.to_dict() for a in rec.program] == [a.to_dict() for a in plain.program]
    assert rec.decisions and all(d.source == "verify" for d in rec.decisions)
    for d in rec.decisions:
        assert all(c["verify_ms"] >= 0 and "prior" in c["meta"] for c in d.candidates)
        if d.stage == "add/cut":
            assert d.chosen is not None
            assert d.candidates[d.chosen]["gain"] > 0
    m = part_metrics(rec)
    assert 0 <= m["wasted_verify_ms"] <= m["verify_ms"] <= m["loop_ms"]
    assert m["oracle_end_to_end_ms"] <= m["end_to_end_ms"]
    assert m["oracle_end_to_end_ms"] <= m["k7_oracle_end_to_end_ms"] <= m["end_to_end_ms"] + 1e-6
    assert len(m["chosen_ranks"]) == sum(d.chosen is not None for d in rec.decisions)


def test_prior_rank():
    cands = [{"meta": {"prior": p}} for p in (5.0, 9.0, 1.0, 9.0)]
    assert [prior_rank(cands, i) for i in range(4)] == [3, 1, 4, 2]


def test_pool_recording_through_the_ranker_hook():
    from cadflash.model.dataset import decisions_from_episode
    from cadflash.model.ranker import prior_ranker
    from cadflash.model.record import policy_accepts

    if not policy_accepts("ranker"):
        pytest.skip("the installed search policy has no ranker hook (contract K7)")
    mesh = make_mesh_sample(1000, "plate_holes", "clean").mesh
    rec = run_episode(mesh, pool=True)
    # the recorder ranker returns the priors: the same program as the policy with the prior as ranker
    plain = run_episode(mesh, policy=GreedyResidualPolicy(ranker=prior_ranker))
    assert [a.to_dict() for a in rec.program] == [a.to_dict() for a in plain.program]
    seen_choice = False
    for d in rec.decisions:
        assert d.pool is not None and len(d.pool) >= len({c["src"] for c in d.candidates})
        if d.chosen is not None:
            seen_choice = True
            assert d.pool_chosen is not None
            assert d.pool[d.pool_chosen]["action"].key() == d.candidates[d.chosen]["src"]
        # verified pool candidates carry their gain, the others NaN
        assert any(c["gain"] == c["gain"] for c in d.pool)
    assert seen_choice
    rows = decisions_from_episode(rec)
    assert rows and all(X.shape[0] == len(g) == len(p) for X, g, p, _ in rows)


def test_no_recording_id_leaks_into_the_decision():
    from cadflash.model.record import RecordingPolicy
    from cadflash.track_a.env import MeshToCadEnv
    from cadflash.track_a.generator import generate

    smp = generate(1005)
    obs = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch).observe()
    pol = RecordingPolicy()
    d = pol.decide(obs)
    assert all("_cadflash_rec_id" not in c.meta for c in [d.chosen] + list(d.candidates))
    rec = pol.records[-1]
    assert rec.stage == "add/cut" and rec.chosen is not None and rec.candidates[rec.chosen]["gain"] > 0


def test_gate_summary():
    rows = [{"search": {"success": True, "ops": 3, "loop_ms": 100, "total_ms": 200},
             "ranker": {"success": True, "ops": 3, "loop_ms": 60, "total_ms": 160}},
            {"search": {"success": False, "ops": 5, "loop_ms": 300, "total_ms": 400},
             "ranker": {"success": False, "ops": 5, "loop_ms": 200, "total_ms": 300}}]
    s = summarize(rows, ("search", "ranker"))
    assert s["search"]["end_to_end_ms_median"] == 300 and s["ranker"]["end_to_end_ms_median"] == 230
    assert s["ranker"]["saving_share"] == round(70 / 300, 4) and s["ranker"]["gate_met"]
    rows[0]["ranker"]["success"] = False
    assert not summarize(rows, ("search", "ranker"))["ranker"]["gate_met"]


def test_oracle_cli_json(tmp_path, capsys):
    out = tmp_path / "oracle.json"
    assert main(["--seeds", "1", "--variants", "clean", "--no-real", "--json", str(out)]) == 0
    study = json.loads(out.read_text(encoding="utf-8"))
    v = study["variants"]["generated_clean"]
    assert v["n_parts"] == 6
    for k in ("loop_ms_median", "wasted_verify_ms_median", "chosen_rank", "oracle_end_to_end_ms_median",
              "oracle_saving_share_of_end_to_end_median", "end_to_end_ms_median", "wasted_share_of_loop_total"):
        assert v[k] is not None, k
    assert list(v["chosen_rank"]) == list(RANK_BINS)
    assert sum(v["chosen_rank"].values()) == v["n_decisions_with_choice"]
    assert 0 <= v["oracle_saving_share_of_end_to_end_median"] < 1
    assert v["oracle_end_to_end_ms_median"] <= v["end_to_end_ms_median"]
    assert "| generated_clean | 6 |" in capsys.readouterr().out
    assert variant_summary(study["parts"]["generated_clean"]) == v
