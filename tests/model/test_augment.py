"""Jittered programs rebuilt with the exact kernel (decision 0028 augmentation)."""
import numpy as np
import pytest

from cadflash.model.dataset import _drop, augment_program, check_program_mesh, jitter_program
from cadflash.track_a.generator import generate

pytest.importorskip("manifold3d")


def test_jitters_give_valid_watertight_meshes():
    rng = np.random.default_rng(7)
    ok = 0
    n = 50
    changed = 0
    for i in range(n):
        prog = generate(1000 + i % 12).program
        jit = jitter_program(prog, rng)  # one attempt, no retry
        changed += [a.to_dict() for a in jit] != [a.to_dict() for a in prog]
        mesh, why = check_program_mesh(jit)
        if mesh is not None:
            assert len(mesh.faces) > 0 and mesh.is_watertight and mesh.volume > 0
            ok += 1
    assert ok >= 0.9 * n, ok
    assert changed == n


def test_jitter_stays_within_limits():
    rng = np.random.default_rng(3)
    prog = generate(1004, "flange").program  # circles and holes
    for _ in range(20):
        jit = jitter_program(prog, rng, drop_p=0.0)
        assert len(jit) == len(prog)
        for a, b in zip(prog, jit):
            if a.op == "hole":
                assert 0.79 * a.params["r"] <= b.params["r"] <= 1.21 * a.params["r"]
                assert abs(b.params["cx"] - a.params["cx"]) <= 0.1 * 1.2 * a.params["r"] + 0.01


def test_drop_renumbers_fillets():
    prog = generate(1001, "plate_slot_rounded").program  # extrude, fillet 0, cut, fillet 2, holes
    assert prog[1].op == "fillet" and prog[3].op == "fillet"
    out = _drop(prog, 2)  # the slot and its fillet go
    assert all(a.op != "fillet" or a.params["step"] == 0 for a in out)
    assert len(out) == len(prog) - 2
    mesh, why = check_program_mesh(out)
    assert mesh is not None, why


def test_augment_program_returns_valid_variant():
    rng = np.random.default_rng(0)
    r = augment_program(generate(1003).program, rng)
    assert r is not None
    prog, mesh = r
    assert mesh.is_watertight and len(prog) >= 1
