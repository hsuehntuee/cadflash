import numpy as np
import pytest

from cadflash.core.dsl import Action
from cadflash.model.codec import N_NUM, ActionCodec
from cadflash.track_a.generator import FAMILIES, generate


def _close(a, b, tol):
    if isinstance(a, dict):
        return all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) <= tol
    return a == b


def test_codec_round_trip_within_one_bin():
    n = 0
    for fam in FAMILIES:
        for seed in range(3):
            smp = generate(seed, fam)
            codec = ActionCodec(smp.origin, smp.pitch, smp.target_grid.shape)
            tol = max(codec.bin_width("coord", a) for a in range(3))
            tol = max(tol, codec.bin_width("len"))
            for a in smp.program:
                prof = a.params.get("profile", {})
                if prof.get("type") == "polygon" and len(prof["points"]) > 5:
                    with pytest.raises(ValueError):  # documented codec limit
                        codec.encode(a)
                    continue
                enc = codec.encode(a)
                assert enc["num"].shape == (N_NUM,) and enc["mask"].dtype == bool
                b = codec.decode(enc["op"], enc["cat"], enc["num"], enc["mask"])
                assert b.op == a.op
                assert _close(a.params, {k: b.params[k] for k in a.params}, tol), (a.to_dict(), b.to_dict())
                n += 1
    assert n > 50


def test_codec_rect_rotation_and_limits():
    codec = ActionCodec((-50, -50, -50), 100 / 64)
    a = Action("extrude", {"plane": "YZ", "profile": {"type": "rect", "cx": 3, "cy": -4, "w": 20, "h": 7, "rot": 30,
                                                      "corner_r": 2}, "z0": -5, "z1": 9, "mode": "cut"})
    e = codec.encode(a)
    b = codec.decode(e["op"], e["cat"], e["num"], e["mask"])
    assert abs(b.params["profile"]["rot"] - 30) <= codec.bin_width("angle")
    assert b.params["mode"] == "cut" and b.params["plane"] == "YZ"
    big = Action("extrude", {"plane": "XY", "profile": {"type": "polygon", "points": [[0, 0], [1, 0], [2, 1], [1, 2],
                                                                                    [0, 2], [-1, 1]]},
                             "z0": 0, "z1": 1, "mode": "add"})
    with pytest.raises(ValueError):
        codec.encode(big)
    assert codec.decode(9, [0, 0, 0], np.zeros(N_NUM)) is None


def test_tiny_forward_shapes_cpu():
    torch = pytest.importorskip("torch")
    from cadflash.model.tiny import build_tiny, count_params

    m = build_tiny().eval()
    n = count_params(m)
    assert 500_000 <= n <= 2_500_000
    with torch.no_grad():
        out = m(torch.zeros(2, 4, 64, 64, 64))
    assert out["op"].shape == (2, 16, 5)
    assert [c.shape[-1] for c in out["cat"]] == [3, 3, 2]
    assert out["num"].shape == (2, 16, 12, 256)
    assert out["gain"].shape == out["conf"].shape == (2, 16)
    assert out["value"].shape == out["stop"].shape == (2,)


def test_neural_policy_completes_demo_via_fallback(tmp_path):
    pytest.importorskip("torch")
    from cadflash.core.events import TraceWriter, validate_trace
    from cadflash.core.loop import run_loop
    from cadflash.model.neural_policy import NeuralPolicy
    from cadflash.track_a.env import MeshToCadEnv

    smp = generate(0, "plate_holes")
    env = MeshToCadEnv(smp.target_grid, smp.origin, smp.pitch)
    pol = NeuralPolicy(device="cpu")
    tw = TraceWriter(track="a")
    res = run_loop(env, pol, tw, max_steps=16, out_dir=tmp_path)
    validate_trace(tw.events)
    assert res["status"] in ("converged", "stopped")
    assert res["metrics"]["iou"] >= 0.98
    chosen = [e["data"] for e in tw.events if e["type"] == "decision.chosen"]
    assert chosen and pol.stats["steps"] == len(chosen)
    fell_back = [c for c in chosen if c["meta"].get("fallback")]
    assert len(fell_back) == pol.stats["fallbacks"]
    assert all(c["policy"] == "search-fallback" for c in fell_back)
