"""M4 package R: the same input gives the same program (contract K21).

Choices inside a run (which pass is kept, whether a higher pass runs, how far the snap and the
clean-up go) are made on counted work; the clock is only the outer limit of contract K18, and a
run it stopped says so with ``budget.by == "clock"``. These tests convert generated parts twice
with a CPU-burning thread beside them, with a clock that runs three times faster and three times
slower, and in two processes with different ``PYTHONHASHSEED``; and they check what a work stop
and a clock stop write."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("manifold3d")
pytest.importorskip("trimesh")

from cadflash.track_a import cli as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# three generated parts (seeds of the tuning range, decision 0029): short programs, quick runs
PARTS = (("plate_holes", 101), ("stepped_block", 102), ("l_bracket", 103))


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    from cadflash.track_a.meshgen import make_mesh_sample

    d = tmp_path_factory.mktemp("repeat_in")
    out = {}
    for fam, seed in PARTS:
        p = d / f"{fam}_{seed}.stl"
        make_mesh_sample(seed, fam, "clean").mesh.export(str(p))
        out[f"{fam}_{seed}"] = p
    return out


def _convert(path, out, **kw):
    kw.setdefault("step", False)
    return A.run_mesh2cad(path, out, **kw)


def _program(out: Path) -> bytes:
    return (out / "program.json").read_bytes()


def _budget(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))["budget"]


class _Burner:
    """A thread that keeps the interpreter busy about half the time (it takes the GIL from the
    conversion, which then runs about twice as slowly)."""

    def __enter__(self):
        self._stop = threading.Event()

        def burn():
            x = 0
            while not self._stop.is_set():
                for _ in range(2_000):
                    x = (x * 1103515245 + 12345) % 2147483648
                time.sleep(0.0005)

        self._t = threading.Thread(target=burn, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=10)


def test_three_parts_twice_with_a_cpu_burning_thread(parts, tmp_path):
    for name, path in parts.items():
        a = tmp_path / f"{name}_quiet"
        _convert(path, a)
        with _Burner():
            b = tmp_path / f"{name}_busy"
            _convert(path, b)
        assert _budget(a).get("by") != "clock" and _budget(b).get("by") != "clock", name
        assert _program(a) == _program(b), name


def test_a_scaled_clock_gives_the_same_program(parts, tmp_path, monkeypatch):
    path = parts["stepped_block_102"]
    real = time.perf_counter
    outs = {}
    for label, factor in (("real", 1.0), ("fast", 1.0 / 3.0), ("slow", 3.0)):
        t0 = real()
        monkeypatch.setattr(time, "perf_counter", lambda f=factor, t0=t0: t0 + f * (real() - t0))
        try:
            out = tmp_path / label
            _convert(path, out)
        finally:
            monkeypatch.setattr(time, "perf_counter", real)
        outs[label] = out
    ref = outs["real"]
    assert _budget(ref).get("by") != "clock"
    for label in ("fast", "slow"):
        if _budget(outs[label]).get("by") == "clock":  # K21: a clock stop may change the program
            continue
        assert _program(outs[label]) == _program(ref), label


_CHILD = """
import sys
sys.modules["cadquery"] = None
from cadflash.track_a.cli import run_mesh2cad
run_mesh2cad(sys.argv[1], sys.argv[2], step=False)
"""


def test_hash_seed_does_not_change_the_program(parts, tmp_path):
    path = parts["l_bracket_103"]
    outs = []
    for seed in ("1", "4242"):
        out = tmp_path / f"seed{seed}"
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(ROOT / "src"))
        p = subprocess.run([sys.executable, "-c", _CHILD, str(path), str(out)], env=env, cwd=str(ROOT),
                           capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-2000:]
        outs.append(out)
    assert _budget(outs[0]).get("by") != "clock" and _budget(outs[1]).get("by") != "clock"
    assert _program(outs[0]) == _program(outs[1])


def test_work_stop_and_clock_stop_are_reported_and_write_the_outputs(parts, tmp_path):
    path = parts["plate_holes_101"]
    work = tmp_path / "work"
    r = _convert(path, work, max_judgements=1, time_budget=0)
    b = _budget(work)
    assert b["exhausted"] is True and b["by"] == "work" and b["stage"] == "loop"
    assert r["budget"]["by"] == "work"
    for f in ("program.json", "model.stl", "summary.json"):
        assert (work / f).exists(), f
    # the same work limit gives the same program again
    again = tmp_path / "work2"
    _convert(path, again, max_judgements=1, time_budget=0)
    assert _program(again) == _program(work)

    clock = tmp_path / "clock"
    r = _convert(path, clock, time_budget=1e-6)  # the deadline is in the past once loading is done
    b = _budget(clock)
    assert b["exhausted"] is True and b["by"] == "clock"
    assert r["budget"]["by"] == "clock"
    for f in ("program.json", "model.stl", "summary.json"):
        assert (clock / f).exists(), f
    assert isinstance(json.loads((clock / "program.json").read_text(encoding="utf-8")), list)


def test_budget_by_is_null_when_nothing_was_cut(parts, tmp_path):
    out = tmp_path / "free"
    _convert(parts["plate_holes_101"], out)
    b = _budget(out)
    assert b["exhausted"] is False and b["by"] is None and b["stage"] is None


# ---------------------------------------------------------------- the pieces, without a conversion


def test_next_pass_is_decided_on_counted_work_not_on_time():
    w = {"exact_judgements": 20, "gain_evaluations": 400, "cells": 64 ** 3}
    units = A.pass_work_units(w)
    assert units == pytest.approx(A.WORK_PER_JUDGEMENT * 20 + A.WORK_PER_GAIN_MCELL * 400 * 64 ** 3 / 1e6)
    for ms in (1.0, 1e6):  # the measured time of the pass does not matter while the loop has time left
        b, skipped = A._Budget(0, 0.0), []
        passes = [{"res": 64, "work": w}]
        assert A._next_pass(passes, 64, ms, 1e12, float("inf"), skipped, b) == 96 and not skipped
        assert A._next_pass(passes, 64, ms, units, float("inf"), skipped, b) is None
        assert skipped and "work" in skipped[-1]["reason"] and not b.exhausted
    # the clock is the outer limit only: a pass that cannot finish is not started, and it is a clock cut
    b, skipped = A._Budget(20, 0.0), []
    assert A._next_pass([{"res": 64, "work": w}], 64, 5000.0, 1e12, 100.0, skipped, b) is None
    assert b.as_dict()["by"] == "clock" and b.as_dict()["stage"] == "passes"


def test_budget_by_records_the_first_cause_and_clock_wins():
    b = A._Budget(20, 0.0)
    assert b.as_dict() == {"seconds": 20.0, "exhausted": False, "stage": None, "by": None}
    b.cut("loop", by="work")
    assert b.as_dict()["by"] == "work" and b.as_dict()["stage"] == "loop"
    b.cut("cleanliness", by="clock")
    d = b.as_dict()
    assert d["by"] == "clock" and d["stages"] == ["loop", "cleanliness"] and d["exhausted"] is True


def test_recorder_work_limits_stop_between_decisions():
    class P:
        name = "p"
        judgements = 0

        def __init__(self):
            self.last_stats = {}

        def decide(self, obs):
            self.judgements += 3
            self.last_stats = {"exact_calls": 2, "executor_calls": 10}
            return "decision"

    class Obs:
        program = [1]

    rec = A._Recorder(P(), max_judgements=5)
    assert rec.decide(Obs()) == "decision" and rec.decide(Obs()) == "decision"
    d = rec.decide(Obs())  # 6 judgements in the policy's own count (K16): stop
    assert d.chosen.action.op == "stop" and rec.stop_by == "work" and rec.budget_stop
    assert d.chosen.meta["budget_by"] == "work"
    assert rec.work == {"decisions": 2, "exact_judgements": 4, "gain_evaluations": 20, "judgements_asked": 6}

    rec = A._Recorder(P(), max_units=A.WORK_PER_JUDGEMENT * 2 + 1e-9, cells=0)
    rec.decide(Obs())
    assert rec.decide(Obs()) == "decision"  # 2 judgements: just under the units
    assert rec.decide(Obs()).chosen.action.op == "stop" and rec.stop_by == "work"

    rec = A._Recorder(P(), deadline=time.perf_counter() - 1.0, max_judgements=1000)
    assert rec.decide(Obs()).chosen.action.op == "stop" and rec.stop_by == "clock"


def test_snap_is_bounded_by_counted_tries():
    from cadflash.core.dsl import Action
    from cadflash.track_a.env import snap_program

    prog = [Action("extrude", {"plane": "XY", "profile": {"type": "rect", "cx": 10.03, "cy": 5.02, "w": 20.04,
                                                            "h": 10.01}, "z0": 0.0, "z1": 3.02, "mode": "add"}),
            Action("hole", {"plane": "XY", "cx": 4.02, "cy": 5.01, "r": 1.49})]
    calls = []

    def score(p):
        calls.append(1)
        return 1.0

    st: dict = {}
    out = snap_program(prog, None, None, score=score, max_tries=1, stats=st)
    assert st == {"tries": 1, "by": "work"} and len(calls) == 2  # the base program and one try
    assert out[1] == prog[1]  # the second action kept its values
    st2: dict = {}
    snap_program(prog, None, None, score=score, stats=st2)
    assert st2["by"] is None and st2["tries"] == 2


# ---------------------------------------------------------------- bench/bench_repeat.py (contract K21)


def _bench_repeat():
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_repeat", ROOT / "bench" / "bench_repeat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_repeat_refuses_the_held_out_splits():
    for split in ("test", "all"):
        p = subprocess.run([sys.executable, str(ROOT / "bench" / "bench_repeat.py"), "real", "--split", split],
                           capture_output=True, text=True, cwd=str(ROOT), timeout=120)
        assert p.returncode != 0 and "refused" in p.stderr and "run 1" not in p.stdout


def test_bench_repeat_compares_programs_byte_for_byte(tmp_path):
    br = _bench_repeat()

    def part(run, name, program, by=None):
        d = tmp_path / run / name
        d.mkdir(parents=True)
        (d / "program.json").write_bytes(program)
        (d / "summary.json").write_text(json.dumps({"budget": {"by": by}}), encoding="utf-8")

    part("r1", "a", b"[1]")
    part("r2", "a", b"[1]")
    part("r1", "b", b"[1]")
    part("r2", "b", b"[2]", by="clock")  # differs, but the clock stopped it: explained (K21)
    part("r1", "c", b"[3]")
    part("r2", "c", b"[3] ")  # differs without a clock stop
    res = br.compare([br.run_dirs(tmp_path / "r1"), br.run_dirs(tmp_path / "r2")])
    assert res["identical"] == ["a"] and res["differ"] == ["b", "c"] and res["differ_unexplained"] == ["c"]
    assert res["clock"] == [(2, "b")]


def test_finish_allowance_is_a_count(parts, tmp_path, monkeypatch):
    """Snap, face landing and clean-up are left out on the loop's counted work (exact judgements
    times the judge's target triangles), not on the time left: budget.by is "work" and the outputs
    are written."""
    path = parts["stepped_block_102"]
    monkeypatch.setattr(A, "FINISH_JUDGE_TRIANGLES", -1.0)
    outs = []
    for k in range(2):
        out = tmp_path / f"fin{k}"
        r = _convert(path, out, time_budget=0)
        b = _budget(out)
        assert b["exhausted"] is True and b["by"] == "work" and b["stage"] == "finish"
        assert r["budget"]["by"] == "work"
        s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert "cleanup" not in s or not (s["cleanup"] or {}).get("changes")
        for f in ("program.json", "model.stl", "summary.json"):
            assert (out / f).exists(), f
        outs.append(out)
    assert _program(outs[0]) == _program(outs[1])
