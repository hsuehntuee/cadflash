"""Personal profile (contract K8)."""
import json
from collections import Counter

import pytest

from cadflash.core.dsl import Action
from cadflash.model.profile import (KINDS, ProfileError, build_profile, cluster_values, extract_values,
                                    load_profile, save_profile)
from cadflash.track_a.generator import generate

SEEDS = range(1000, 1020)


def _programs():
    return [generate(s).program for s in SEEDS]


def test_profile_from_20_generated_parts_round_trip(tmp_path):
    progs = _programs()
    prof = build_profile(progs)
    path = save_profile(prof, tmp_path / "profile.json")
    back = load_profile(path)
    assert back == json.loads(path.read_text(encoding="utf-8"))
    assert back["version"] == 1 and back["n_parts"] == 20 and back["ranker"] is None
    assert set(back["preferred"]) >= set(KINDS)
    for k in KINDS:
        vals = back["preferred"][k]
        assert isinstance(vals, list) and all(isinstance(v, float) for v in vals)
        counts = back["counts"][k]
        # sorted by count, most used first
        cs = [counts[repr(v)] for v in vals]
        assert cs == sorted(cs, reverse=True)
    assert back["preferred"]["diameter"] and back["preferred"]["length"]
    assert back["counts"]["ops"]["hole"] > 0
    # the most frequent hole diameter of the inputs is first
    holes = Counter(round(2 * a.params["r"], 4) for p in progs for a in p if a.op == "hole")
    top = max(holes.values())
    tied = [d for d, c in holes.items() if c == top]
    assert any(abs(back["preferred"]["diameter"][0] - d) <= 0.02 for d in tied), (holes.most_common(3),
                                                                                    back["preferred"]["diameter"][:3])


def test_cluster_within_002_mm():
    out = cluster_values([6.0, 6.01, 6.0, 6.35, 6.36, 10.0, 6.019])
    assert out[0] == (6.0, 4)  # 6.0, 6.01, 6.0, 6.019 are one value
    assert (6.35, 2) in out and (10.0, 1) in out
    assert cluster_values([]) == []


def test_extract_values_kinds():
    prog = [
        Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 0, "cy": 0, "w": 40, "h": 20},
                           "z0": 0, "z1": 10, "mode": "add"}),
        Action("hole", {"plane": "XY", "cx": 5, "cy": 0, "r": 3}),
        Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": -10, "cy": 0, "w": 8, "h": 8},
                           "z0": 6, "z1": 11, "mode": "cut"}),
        Action("fillet", {"step": 0, "r": 2}),
    ]
    vals, ops, profs = extract_values(prog)
    assert vals["diameter"] == [6.0]
    assert vals["depth"] == [4.0]  # the pocket goes from 6 to the top face at 10
    assert vals["fillet_r"] == [2.0]
    assert sorted(vals["length"]) == [8.0, 8.0, 10.0, 20.0, 40.0]
    assert ops == {"extrude_add": 1, "hole": 1, "extrude_cut": 1, "fillet": 1}
    assert profs == {"rect": 2}


def test_load_profile_validates(tmp_path):
    good = build_profile(_programs()[:3])
    p = tmp_path / "p.json"
    for bad in ({**good, "version": 2}, {**good, "n_parts": -1}, {**good, "ranker": 3},
                {**good, "preferred": {**good["preferred"], "diameter": ["6"]}}, [1, 2]):
        p.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ProfileError):
            load_profile(p)
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(p)
    with pytest.raises(ProfileError):
        save_profile({**good, "version": 0}, tmp_path / "q.json")
