"""Parameter table (decision 0027, contract K5)."""
from __future__ import annotations

import json
import math

import pytest

from cadflash.core.dsl import Action
from cadflash.track_a.annotate import annotate
from cadflash.track_a.generator import FAMILIES, generate
from cadflash.track_a.ops import REGISTRY
from cadflash.track_a.params import (ParamError, apply_params, build_param_table, evaluate_ref, table_values,
                                     unlink)

KINDS = {"length", "depth", "diameter", "radius", "position", "angle"}


def numbers(x, path=()):
    if isinstance(x, dict):
        for k in sorted(x):
            yield from numbers(x[k], path + (k,))
    elif isinstance(x, (list, tuple)):
        for k, v in enumerate(x):
            yield from numbers(v, path + (k,))
    else:
        yield path, x


def assert_same(p, q, tol=1e-6):
    assert len(p) == len(q)
    for a, b in zip(p, q):
        assert a.op == b.op
        na, nb = dict(numbers(a.params)), dict(numbers(b.params))
        assert na.keys() == nb.keys()
        for k, v in na.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert abs(float(v) - float(nb[k])) <= tol, (a.op, k, v, nb[k])
            else:
                assert v == nb[k]


def ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def hole(cx, cy, r, z0=None, z1=None, plane="XY"):
    p = {"plane": plane, "cx": cx, "cy": cy, "r": r}
    if z0 is not None:
        p["z0"], p["z1"] = z0, z1
    return Action("hole", p)


ALL = [(f, s) for f in FAMILIES for s in range(8)]


@pytest.mark.parametrize("family,seed", ALL)
def test_table_reproduces_the_program(family, seed):
    prog = generate(seed, family).program
    table = build_param_table(prog, annotate(prog))
    assert table["version"] == 1
    assert_same(prog, apply_params(prog, table))
    names = [p["name"] for p in table["params"]]
    assert len(names) == len(set(names))
    for p in table["params"]:
        assert p["kind"] in KINDS
        assert p["min"] <= p["value"] <= p["max"]
        assert p["unit"] in ("mm", "deg") and p["label"]
    json.dumps(table)


@pytest.mark.parametrize("family", FAMILIES)
def test_five_percent_edits_are_valid_or_reported(family):
    from cadflash.track_a import mesh_kernel as mk

    for seed in range(8):
        prog = generate(seed, family).program
        table = build_param_table(prog, annotate(prog))
        for p in table["params"]:
            for f in (1.05, 0.95):
                v = p["value"] * f if p["value"] else (0.05 if f > 1 else -0.05)
                v = min(max(v, p["min"]), p["max"])
                try:
                    out = apply_params(prog, table, {p["name"]: v})
                except ParamError as e:
                    assert e.name is not None
                    continue
                for a in out:
                    REGISTRY.validate(a)
                if mk.HAVE_MANIFOLD:
                    assert not mk.program_to_manifold(out).is_empty(), (family, seed, p["name"], v)


@pytest.mark.parametrize("seed", range(8))
def test_flange_shares_bolt_circle(seed):
    prog = generate(seed, "flange").program
    table = build_param_table(prog, annotate(prog))
    bolt = [i for i, a in enumerate(prog) if a.op == "hole" and (a.params["cx"] or a.params["cy"])]
    by_name = {p["name"]: p for p in table["params"]}
    d_refs = [r for r in table["refs"] if r["step"] in bolt and r["path"] == ["r"]]
    assert len({r["terms"][0][0] for r in d_refs}) == 1 and len(d_refs) == len(bolt)
    hole_d = d_refs[0]["terms"][0][0]
    assert by_name[hole_d]["shared"] and by_name[hole_d]["kind"] == "diameter"
    pos_refs = [r for r in table["refs"] if r["step"] in bolt and r["path"] in (["cx"], ["cy"])]
    assert len(pos_refs) == 2 * len(bolt)
    bc_names = {t[0] for r in pos_refs for t in r["terms"]}
    assert len(bc_names) == 1
    bc = by_name[bc_names.pop()]
    assert bc["shared"] and bc["kind"] == "diameter"
    assert any(g["kind"] == "bolt_circle" and bc["name"] in g["params"] for g in table["groups"])
    # a new bolt circle diameter moves every hole onto the new circle (radial spread kept)
    new_d = min(bc["max"], bc["value"] * 1.1)
    out = apply_params(prog, table, {bc["name"]: new_d})
    old_r = [math.hypot(prog[i].params["cx"], prog[i].params["cy"]) for i in bolt]
    new_r = [math.hypot(out[i].params["cx"], out[i].params["cy"]) for i in bolt]
    for o, n in zip(old_r, new_r):
        assert n == pytest.approx(o * new_d / bc["value"], rel=1e-9)
        assert abs(n - new_d / 2) <= 0.02 * new_d / 2  # on the new circle within the original spread
    for i in bolt:  # angles unchanged
        a0 = math.atan2(prog[i].params["cy"], prog[i].params["cx"])
        a1 = math.atan2(out[i].params["cy"], out[i].params["cx"])
        assert a1 == pytest.approx(a0, abs=1e-9)
    out = apply_params(prog, table, {hole_d: by_name[hole_d]["value"] * 0.9})
    assert {out[i].params["r"] for i in bolt} == {by_name[hole_d]["value"] * 0.45}


def test_evaluate_ref_terms():
    vals = {"a": 10.0, "b": 4.0}
    assert evaluate_ref({"step": 0, "path": ["z1"], "const": 1.5, "terms": [["a", 1.0]]}, vals) == 11.5
    assert evaluate_ref({"step": 0, "path": ["r"], "const": 0.0, "terms": [["b", 0.5]]}, vals) == 2.0
    assert evaluate_ref({"step": 0, "path": ["cx"], "const": 1.0,
                         "terms": [["a", 0.5, "cos", 60.0]]}, vals) == pytest.approx(3.5)
    assert evaluate_ref({"step": 0, "path": ["cy"], "const": 0.0,
                         "terms": [["a", 0.5, "sin", 30.0], ["b", -1.0]]}, vals) == pytest.approx(-1.5)
    assert evaluate_ref({"step": 0, "path": ["z0"], "const": 2.0, "terms": []}, vals) == 2.0


def test_thickness_drives_what_stands_on_it():
    prog = [ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 80, "h": 50}, 0, 6),
            ext("XY", {"type": "circle", "cx": 20, "cy": 0, "r": 8}, 6, 16),
            ext("XY", {"type": "rect", "cx": -20, "cy": 0, "w": 20, "h": 20}, 2, 7, "cut"),
            hole(20, 0, 3)]
    table = build_param_table(prog)
    names = [p["name"] for p in table["params"]]
    assert "plate_thickness" in names and "boss_1_height" in names and "pocket_1_depth" in names
    assert "boss_1_d" in names and "hole_1_d" in names
    out = apply_params(prog, table, {"plate_thickness": 8.0})
    assert out[0].params["z1"] == 8.0
    assert (out[1].params["z0"], out[1].params["z1"]) == (8.0, 18.0)  # the boss stands on the plate
    assert (out[2].params["z0"], out[2].params["z1"]) == (4.0, 9.0)  # the pocket keeps its depth
    out = apply_params(prog, table, {"pocket_1_depth": 3.0})
    assert out[2].params["z0"] == pytest.approx(3.0)
    out = apply_params(prog, table, {"hole_1_d": 4.0})
    assert out[3].params["r"] == 2.0


def test_errors_name_the_parameter():
    prog = generate(0, "plate_holes").program
    table = build_param_table(prog)
    with pytest.raises(ParamError) as e:
        apply_params(prog, table, {"no_such_param": 1.0})
    assert e.value.name == "no_such_param"
    p = table["params"][0]
    with pytest.raises(ParamError) as e:
        apply_params(prog, table, {p["name"]: p["max"] * 2 + 1})
    assert e.value.name == p["name"] and "limits" in str(e.value)
    with pytest.raises(ParamError) as e:
        apply_params(prog, table, {p["name"]: float("nan")})
    assert e.value.name == p["name"]
    # a value inside the limits that breaks an operation is reported by name too
    loose = json.loads(json.dumps(table))
    thick = next(q for q in loose["params"] if q["name"] == "plate_thickness")
    thick["min"] = -100.0
    with pytest.raises(ParamError) as e:
        apply_params(prog, loose, {"plate_thickness": -1.0})
    assert e.value.name == "plate_thickness"


def test_apply_is_pure():
    prog = generate(1, "flange").program
    before = [a.to_dict() for a in prog]
    table = build_param_table(prog)
    tb = json.dumps(table, sort_keys=True)
    apply_params(prog, table, {table["params"][0]["name"]: table["params"][0]["value"] * 1.01})
    assert [a.to_dict() for a in prog] == before
    assert json.dumps(table, sort_keys=True) == tb


def test_names_unique_and_deterministic():
    for fam in FAMILIES:
        prog = generate(3, fam).program
        t1 = build_param_table(prog, annotate(prog))
        t2 = build_param_table([a.to_dict() for a in prog], annotate(prog))
        assert [p["name"] for p in t1["params"]] == [p["name"] for p in t2["params"]]
        assert t1 == t2
        assert len({p["name"] for p in t1["params"]}) == len(t1["params"])


def test_unlink_splits_shared_parameter():
    prog = generate(0, "flange").program
    table = build_param_table(prog)
    shared = [p for p in table["params"] if p["shared"]]
    assert shared
    for p in shared:
        t2 = unlink(table, p["name"])
        assert p["name"] not in {q["name"] for q in t2["params"]}
        new = [q for q in t2["params"] if q["name"].startswith(p["name"] + "_")]
        steps = {r["step"] for r in table["refs"] if any(t[0] == p["name"] for t in r["terms"])}
        assert len(new) == len(steps)
        assert all(q["value"] == p["value"] and not q["shared"] for q in new)
        assert_same(apply_params(prog, t2), prog)
        assert len({q["name"] for q in t2["params"]}) == len(t2["params"])
        # the split parameters now move one feature each
        q = new[0]
        v = q["value"] * 1.02 if q["value"] else q["value"] + 0.1  # a shared position may be 0 (concentric)
        out = apply_params(prog, t2, {q["name"]: min(q["max"], v)})
        changed = [i for i, (a, b) in enumerate(zip(prog, out)) if a.to_dict() != b.to_dict()]
        assert len(changed) == 1
    with pytest.raises(ParamError):
        unlink(table, "nope")


def test_table_values_and_groups():
    prog = [ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 100, "h": 60}, 0, 5)] + \
        [hole(sx * 40, sy * 20, 3) for sx in (-1, 1) for sy in (-1, 1)]
    table = build_param_table(prog)
    vals = table_values(table)
    assert vals["hole_d"] == 6.0
    assert vals["hole_spacing_x"] == 80.0 and vals["hole_spacing_y"] == 40.0
    out = apply_params(prog, table, {"hole_spacing_x": 70.0, "hole_d": 8.0})
    xs = sorted(a.params["cx"] for a in out[1:])
    assert xs == [-35.0, -35.0, 35.0, 35.0]
    assert all(a.params["r"] == 4.0 for a in out[1:])
    # shrinking the plate is limited so the holes stay inside it
    p = next(q for q in table["params"] if q["name"] == "plate_size_x")
    assert p["min"] >= 86.0


def test_sharing_that_would_not_reproduce_is_not_made():
    prog = [ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 100, "h": 60}, 0, 5), hole(-20, 0, 3), hole(20, 0, 3.2)]
    fake = {"groups": [{"kind": "equal_radius", "members": [1, 2], "values": {"r": 3.0}}]}
    table = build_param_table(prog, fake)
    assert_same(apply_params(prog, table), prog)
    assert not any(p["shared"] and p["kind"] == "diameter" for p in table["params"])
