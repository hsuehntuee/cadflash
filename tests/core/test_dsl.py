import json

import pytest

from cadflash.core.dsl import Action, OpRegistry, OpSpec, ParamSpec, program_from_json, program_to_json


def make_registry():
    reg = OpRegistry("t")
    reg.register(OpSpec("move", (
        ParamSpec("x", "float", lo=-10, hi=10),
        ParamSpec("n", "int", lo=0),
        ParamSpec("mode", "enum", choices=("a", "b")),
        ParamSpec("pts", "points", lo=3, hi=4, optional=True),
        ParamSpec("ids", "ids", optional=True),
        ParamSpec("prof", "profile", choices=("rect",), optional=True),
    )))
    reg.register(OpSpec("stop", ()))
    return reg


def test_action_round_trip_and_rounding():
    a = Action("move", {"x": 1.234567891, "n": 3, "mode": "a", "pts": [(0, 0), (1, 0), (1, 1)]})
    d = a.to_dict()
    assert d == {"op": "move", "params": {"x": 1.2346, "n": 3, "mode": "a", "pts": [[0, 0], [1, 0], [1, 1]]}}
    assert json.loads(json.dumps(d)) == d
    b = Action.from_dict(d)
    assert b.to_dict() == d
    assert b.key() == Action.from_dict(json.loads(json.dumps(d))).key()
    assert hash(a) == hash(Action("move", dict(a.params)))


def test_numpy_values_become_plain_python():
    np = pytest.importorskip("numpy")
    a = Action("move", {"x": np.float64(2.5), "n": np.int64(4), "mode": "b"})
    d = a.to_dict()
    assert type(d["params"]["x"]) is float and type(d["params"]["n"]) is int


def test_program_json_round_trip():
    prog = [Action("move", {"x": 1.0, "n": 0, "mode": "b"}), Action("stop", {})]
    s = program_to_json(prog)
    back = program_from_json(s)
    assert [a.to_dict() for a in back] == [a.to_dict() for a in prog]
    with pytest.raises(ValueError):
        program_from_json('{"op": "stop"}')


@pytest.mark.parametrize("params, msg", [
    ({"n": 1, "mode": "a"}, "missing"),
    ({"x": 11.0, "n": 1, "mode": "a"}, ">"),
    ({"x": 1.0, "n": 1.5, "mode": "a"}, "int"),
    ({"x": 1.0, "n": 1, "mode": "c"}, "not in"),
    ({"x": 1.0, "n": 1, "mode": "a", "zzz": 1}, "unknown"),
    ({"x": float("nan"), "n": 1, "mode": "a"}, "finite"),
    ({"x": 1.0, "n": 1, "mode": "a", "pts": [[0, 0], [1, 1]]}, "points"),
    ({"x": 1.0, "n": 1, "mode": "a", "ids": [1, "a"]}, "ints"),
    ({"x": 1.0, "n": 1, "mode": "a", "prof": {"type": "circle"}}, "profile type"),
])
def test_registry_validation_errors(params, msg):
    reg = make_registry()
    with pytest.raises(ValueError, match=msg):
        reg.validate(Action("move", params))


def test_registry_basics():
    reg = make_registry()
    reg.validate(Action("move", {"x": 0.0, "n": 2, "mode": "a"}))
    reg.validate(Action("stop", {}))
    assert reg.names() == ["move", "stop"]
    with pytest.raises(ValueError, match="unknown op"):
        reg.validate(Action("fly", {}))
    with pytest.raises(ValueError, match="already registered"):
        reg.register(OpSpec("stop", ()))
    reg.add_check("stop", lambda a: (_ for _ in ()).throw(ValueError("custom check")))
    with pytest.raises(ValueError, match="custom check"):
        reg.validate(Action("stop", {}))
