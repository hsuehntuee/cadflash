"""Candidate ranker: features, training on CPU, .npz export, numpy-only inference."""
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from cadflash.model.dataset import DecisionSet, collect, generated_programs, check_program_mesh
from cadflash.model.ranker import FEATURE_NAMES, N_FEATURES, candidate_features, load_ranker, prior_ranker
from cadflash.track_a.env import MeshToCadEnv
from cadflash.track_a.generator import generate
from cadflash.track_a.search_policy import GreedyResidualPolicy

pytest.importorskip("manifold3d")

SRC = str(Path(__file__).resolve().parents[2] / "src")


@pytest.fixture(scope="module")
def tiny_set():
    items = []
    for name, prog in generated_programs(range(1000, 1004)):
        mesh, _ = check_program_mesh(prog)
        items.append((name, mesh))
    return collect(items)


def _obs_and_candidates():
    smp = generate(1005)
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch)
    obs = env.observe()
    d = GreedyResidualPolicy().decide(obs)
    return obs, d.candidates


def test_features_shape_and_leak_free():
    obs, cands = _obs_and_candidates()
    X = candidate_features(obs, cands)
    assert X.shape == (len(cands), N_FEATURES) == (len(cands), len(FEATURE_NAMES))
    assert np.isfinite(X).all()
    # verification results must not change the features (they are not known before verifying)
    from cadflash.core.policy import Candidate

    stripped = [Candidate(c.action, 0.0, 0.0, {k: v for k, v in c.meta.items()
                                               if k not in ("verified_gain", "precision", "clean", "net_precision")})
                for c in cands]
    assert np.array_equal(candidate_features(obs, stripped), X)
    assert prior_ranker(obs, cands) == [float(c.meta.get("prior", 0.0)) for c in cands]


def test_decision_set_round_trip(tiny_set, tmp_path):
    ds = tiny_set
    assert ds.n_decisions >= 8 and ds.n_candidates >= 4 * ds.n_decisions
    assert ds.X.shape == (ds.n_candidates, N_FEATURES)
    assert ((ds.chosen >= -1) & (ds.chosen < np.diff(ds.offsets))).all()
    back = DecisionSet.load(ds.save(tmp_path / "d.npz"))
    assert np.array_equal(back.X, ds.X) and back.parts == ds.parts and np.array_equal(back.chosen, ds.chosen)
    sub = ds.subset([0, 2])
    assert sub.n_decisions == 2 and np.array_equal(sub.decision(1)[0], ds.decision(2)[0])


def test_train_export_load_numpy_only(tiny_set, tmp_path):
    pytest.importorskip("torch")
    from cadflash.model.ranker import save_ranker_npz
    from cadflash.model.train import MAX_PARAMS, build_mlp, count_params, hit_rates, prior_score, ranker_score, train_ranker

    assert count_params(build_mlp()) < MAX_PARAMS
    t = time.perf_counter()
    r, info = train_ranker(tiny_set, epochs=5, device="cpu")
    assert time.perf_counter() - t < 60
    assert info["device"] == "cpu" and info["n_params"] == r.n_params < 200_000
    path = save_ranker_npz(tmp_path / "r.npz", r.layers, r.mu, r.sd)
    ranker = load_ranker(path)
    obs, cands = _obs_and_candidates()
    s = ranker(obs, cands)
    assert len(s) == len(cands) and all(isinstance(v, float) and math.isfinite(v) for v in s)
    assert ranker(obs, []) == []
    # numpy inference equals the trained network
    assert np.allclose(ranker.score_features(tiny_set.X[:5]), r.score_features(tiny_set.X[:5]))
    hr, hp = hit_rates(tiny_set, ranker_score(ranker)), hit_rates(tiny_set, prior_score)
    assert 0 <= hr["top1"] <= hr["top4"] <= 1 and hp["decisions"] == hr["decisions"] > 0
    # fine-tuning starts from the weights and keeps their normalisation
    r2, info2 = train_ranker(tiny_set, epochs=1, device="cpu", init=path, lr=1e-4)
    assert info2["fine_tuned"] and np.array_equal(r2.mu, ranker.mu)

    code = ("import sys; import cadflash.model.ranker as m; r = m.load_ranker(sys.argv[1]); "
            "import numpy as np; r.score_features(np.zeros((3, m.N_FEATURES), np.float32)); "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=120,
                         env={**__import__("os").environ, "PYTHONPATH": SRC})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_load_ranker_rejects_other_features(tmp_path):
    from cadflash.model.ranker import save_ranker_npz

    layers = [(np.zeros((N_FEATURES, 4)), np.zeros(4)), (np.zeros((4, 2)), np.zeros(2))]
    p = save_ranker_npz(tmp_path / "ok.npz", layers, np.zeros(N_FEATURES), np.ones(N_FEATURES))
    assert load_ranker(p).n_params == N_FEATURES * 4 + 4 + 10
    z = dict(np.load(p))
    z["feature_names"] = np.array(list(FEATURE_NAMES[:-1]) + ["other"])
    bad = tmp_path / "bad.npz"
    np.savez(bad, **z)
    with pytest.raises(ValueError):
        load_ranker(bad)


def test_model_modules_import_nothing_heavy():
    root = Path(SRC) / "cadflash" / "model"
    for f in root.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        for bad in ("potrace", "mesh2cad", "urllib", "requests", "huggingface"):
            assert f"import {bad}" not in text and f"from {bad}" not in text, (f.name, bad)


def test_split_by_part_keeps_variants_together():
    pytest.importorskip("torch")
    from cadflash.model.dataset import _Builder
    from cadflash.model.train import split_by_part

    b = _Builder()
    for part in ("a_s1000", "a_s1000_aug0", "a_s1000_aug1", "b_s1001", "b_s1001_aug0", "c_s1002", "d_s1003",
                 "e_s1004"):
        b.add(part, np.zeros((3, N_FEATURES)), [0.1, np.nan, 0.0], [3, 2, 1], 0)
    ds = b.build()
    tr, ho = split_by_part(ds, 0.4, seed=1)
    assert tr.n_decisions + ho.n_decisions == ds.n_decisions and ho.n_decisions > 0
    base = lambda p: p.split("_aug")[0]  # noqa: E731
    assert not {base(p) for p in tr.parts} & {base(p) for p in ho.parts}
    assert np.isnan(ds.gain).sum() == ds.n_decisions  # unverified gains stay NaN through the set
