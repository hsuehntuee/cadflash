from cadflash.core.dsl import Action
from cadflash.core.env import Metrics, StepResult
from cadflash.core.events import TraceWriter, validate_trace
from cadflash.core.loop import run_loop
from cadflash.core.policy import Candidate, Decision


class FakeObs:
    def __init__(self, env):
        self.target, self.current, self.program = 1.0, env.v, env.program()
        self.step, self.banned = env.n, set(env.banned)


class FakeEnv:
    track = "a"

    def __init__(self):
        self.reset()
        self.finished = None

    def reset(self):
        self.stack, self.banned, self.n = [(0.0, [])], set(), 0
        return FakeObs(self)

    @property
    def v(self):
        return self.stack[-1][0]

    def observe(self):
        return FakeObs(self)

    def step(self, a):
        self.n += 1
        ok = a.params.get("ok", True)
        v, prog = self.stack[-1]
        self.stack.append((v + (a.params["d"] if ok else 0.0), prog + [a]))
        return StepResult(ok, {"kind": "fake", "v": self.v})

    def undo(self):
        self.stack.pop()

    def ban(self, a):
        self.banned.add(a.key())

    def metrics(self):
        prev = self.stack[-2][0] if len(self.stack) > 1 else self.v
        return Metrics({"score": self.v}, {"score": self.v - prev}, {"kind": "fake"}, "score")

    def done(self, m):
        return m.values["score"] >= 1.0

    def start_payload(self):
        return {"input": {"kind": "fake"}, "config": {}, "target": {}, "units": "mm"}

    def program(self):
        return list(self.stack[-1][1])

    def finish(self, out_dir):
        self.finished = out_dir
        return {"x": "out.txt"}


class ScriptPolicy:
    name = "script"

    def __init__(self, actions):
        self.actions = list(actions)
        self.seen_banned = []

    def decide(self, obs):
        self.seen_banned.append(set(obs.banned))
        a = self.actions.pop(0) if self.actions else Action("inc", {"d": 0.01})
        c = Candidate(a, 0.5, 0.9, {})
        return Decision(c, [c], [{"id": "r0", "kind": "x", "bbox": [0, 0, 1, 1]}], [], {"observe": 0.1, "decide": 0.2},
                        label=a.op)


def run(actions, max_steps=10, out_dir=None):
    env, pol = FakeEnv(), ScriptPolicy(actions)
    tw = TraceWriter(track="a")
    res = run_loop(env, pol, tw, max_steps=max_steps, out_dir=out_dir)
    validate_trace(tw.events)
    return res, tw.events, env, pol


def types(events):
    return [e["type"] for e in events]


def test_stop():
    res, ev, env, _ = run([Action("inc", {"d": 0.3}), Action("stop", {})])
    assert res["status"] == "stopped" and res["steps"] == 1
    assert res["metrics"]["score"] == 0.3
    assert types(ev)[:2] == ["run.start", "verify.metrics"]
    assert "exec.applied" not in [e["type"] for e in ev if e["step"] == 1]
    assert ev[-1]["data"]["program"] == [{"op": "inc", "params": {"d": 0.3}}]


def test_converge_and_finish(tmp_path):
    res, ev, env, _ = run([Action("inc", {"d": 0.6}), Action("inc", {"d": 0.6})], out_dir=tmp_path)
    assert res["status"] == "converged" and res["steps"] == 2
    assert env.finished == tmp_path and res["outputs"] == {"x": "out.txt"}
    t = res["timing"]
    assert set(t) == {"observe_ms", "decide_ms", "exec_ms", "verify_ms", "total_ms"}
    assert t["decide_ms"]["sum"] == 0.4 and t["decide_ms"]["mean"] == 0.2
    step0 = types([e for e in ev if e["step"] == 0])
    assert step0 == ["observe.scan", "feature.detected", "decision.candidates", "decision.chosen", "exec.applied",
                     "verify.metrics"]


def test_revert_and_ban():
    bad = Action("inc", {"d": -0.2})
    fail = Action("inc", {"d": 0.5, "ok": False})
    res, ev, env, pol = run([Action("inc", {"d": 0.5}), bad, fail, Action("inc", {"d": 0.6})])
    rev = [e for e in ev if e["type"] == "exec.reverted"]
    assert [e["step"] for e in rev] == [1, 2]
    assert "dropped" in rev[0]["data"]["reason"] and rev[1]["data"]["reason"] == "exec_failed"
    assert bad.key() in pol.seen_banned[2] and fail.key() in pol.seen_banned[3]
    assert res["status"] == "converged" and res["steps"] == 4  # reverted steps count
    assert [a["params"]["d"] for a in res["program"]] == [0.5, 0.6]


def test_max_steps():
    res, ev, env, _ = run([], max_steps=3)
    assert res["status"] == "max_steps" and res["steps"] == 3
    assert ev[-1]["type"] == "run.end"


def test_policy_exception_gives_failed_trace():
    class Boom:
        name = "boom"

        def decide(self, obs):
            raise RuntimeError("kaput")

    tw = TraceWriter(track="a")
    res = run_loop(FakeEnv(), Boom(), tw)
    validate_trace(tw.events)
    assert res["status"] == "failed" and "kaput" in res["error"]
