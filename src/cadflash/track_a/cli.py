"""Track A commands: ``convert`` (alias ``mesh2cad``), batch conversion of a folder, and the ``demo a``
runner.

``run_mesh2cad`` is the pipeline around the loop (plans M2 and M3, package C): load (numpy STL
reader), repair, choose the bodies (the whole file is one target, decision 0038), align and put the
part in its canonical pose, choose the voxel resolution from the part (``--res auto``), run the loop
(one or more passes, each judged by the exact IoU of its program), then the finish stages once, on
the kept pass: snap, clean-up, parameter table, export, acceptance of the written ``model.stl``
against the whole file (decision 0024), cleanliness report and unexplained regions; STEP outside the
timed path (decision 0031); ``summary.json``. Everything up to ``summary.json`` (STEP excluded) runs
under a time budget (decision 0039). Heavy modules (trimesh, CadQuery) are imported only where they
are needed.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

__all__ = ["register", "run_demo", "run_mesh2cad", "convert_folder", "make_policy", "format_timings",
           "load_profile", "DEFAULT_IOU_DONE", "AUTO_MAX_PASSES", "AUTO_PASS_WORK", "GAP_TRIGGER",
           "DEFAULT_TIME_BUDGET", "BODY_MODES", "MAX_JUDGEMENTS", "MAX_PASS_WORK", "pass_work_units"]

# The env's own default is 0.985 (SPEC 2.3). The CLI asks for more: at 0.985 small holes are often
# left out because the remaining gain is below the threshold, which reads as a wrong part. The loop
# still stops earlier when no candidate gains more than eps.
DEFAULT_IOU_DONE = 0.998
AUTO_MAX_PASSES = 3  # --res auto: at most this many passes ...
# ... and no new pass when the counted work of the passes so far plus the next pass's expected work
# (this pass's work scaled by (res / r) ** 2) exceeds this many work units (M4, contract K21: a count,
# so the same input gets the same passes on any machine). The unit (``pass_work_units``) weighs the
# exact judgements and the gain evaluations times the grid's cells; one unit took about 1 ms on the
# reference laptop on the day of the M4 phase-0 baselines [E], so the budget replaces M3's 6 s.
AUTO_PASS_WORK = 6000.0
WORK_PER_JUDGEMENT = 38.0  # units per exact judgement
WORK_PER_GAIN_MCELL = 0.58  # units per gain evaluation and million cells of the pass's grid
# exact judgements one pass may make before it stops (contract K16, in the policy's own unit: the
# distinct judgements it asked for; passed to the policy when it takes ``max_judgements``, else
# enforced between decisions on the sum of its ``exact_calls``): the most a dev file of real_v0 asked
# for in M4 was 419 [measured on the M4 tree of 2026-12-12], and 500 keep a pass under half the
# 20 s budget on the reference laptop [E]
MAX_JUDGEMENTS = 500
# work units (``pass_work_units``) one pass may spend before it stops: on the dev files of real_v0
# only thingi_145331 needed more in M4 (about 11,000 units, 8 operations at 160^3, a failure at IoU
# 0.82 either way); the rest needed at most about 8,000 [measured]. Under load that file otherwise
# ran into the clock
MAX_PASS_WORK = 9000.0
GAP_TRIGGER = 0.01  # a pass whose voxel IoU exceeds its exact IoU by more than this is rerun higher
TIE_IOU = 1e-4  # passes whose exact IoU differ by at most this are a tie (fewer operations wins)
FILE_GAP = 1e-3  # model.stl and the program disagree by more than this: say so in the summary
UNIT_NOTE_MIN, UNIT_NOTE_MAX = 5.0, 2000.0  # decision 0034: outside this box size, warn about units
DEFAULT_TIME_BUDGET = 20.0  # seconds, load to summary.json, STEP excluded (decision 0039, contract K18)
# the loop stops this long before the deadline so the finish stages fit: max(MIN, FRAC * budget)
# plus FINISH_BOOLEANS times this run's measured cost of one boolean against the target (the
# conversion of the target to a solid, timed before the loop), at most 60 % of the budget (K18)
LOOP_RESERVE_MIN_S, LOOP_RESERVE_FRAC = 0.5, 0.15
# (the reports after the export are not reserved: they are skipped first, POST_COST. On dense
# generated targets the finish stages took 1 to 3.6 conversions in M4 [measured, quiet]; 12 left
# a dense part of 303k triangles under load 0.7 s of loop and stopped it by the clock)
FINISH_BOOLEANS = 4.0
# the finish stages that judge the program again (snap, face landing, clean-up) run only while the
# loop's exact judgements times the triangles of the judge's target stay within this (a count, K21).
# On the dev files of real_v0 the most was 0.84 million in M4; on noisy generated flanges 2.8 and 4.1
# million, and there the loop alone took 10 s of the 20 s budget on the quiet reference laptop, so
# the stages were cut by the clock at a point that depended on the load [measured, M4]
FINISH_JUDGE_TRIANGLES = 2.5e6
# the stages after the acceptance, in units of one boolean against the target (the read-back's
# time): each is started only when the budget still holds its cost (outer limit, K18; M4: the
# largest ratios measured on the 23 dev files under load were 13.1, 3.6 and 12.5)
POST_COST = {"cleanliness": 14.0, "unexplained": 4.0, "residual_kinds": 13.0}
BODY_MODES = ("whole", "largest", "each")  # contract K17; "all" is an alias of "each"

_SEARCH_DEFAULTS = {"beam": 1, "depth": 2, "hints": None, "min_feature": None, "ranker": None, "deadline": None,
                    "max_judgements": None}


def _accepts(cls, name: str) -> bool:
    import inspect

    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def make_policy(name: str = "search", **kw):
    """Policy factory (contracts C2, K7). ``"search"`` -> ``GreedyResidualPolicy(**kw)``; keyword
    arguments equal to the contract defaults (``beam=1``, ``depth=2``, ``hints=None``,
    ``min_feature=None``, ``ranker=None``, ``deadline=None``, ``max_judgements=None``) are not
    passed, and ``min_feature`` / ``ranker`` / ``deadline`` / ``max_judgements`` (contract K16) are
    dropped when the installed policy does not take them, so the call also works with an older
    policy (the deadline and the work limit are then enforced between decisions by the caller,
    :class:`_Recorder`).
    Any other name is looked up in ``cadflash.model.neural_policy`` (``make_policy(name, **kw)``
    there if it exists, else a class whose ``name`` attribute matches)."""
    if name == "search":
        from .search_policy import GreedyResidualPolicy

        kw = {k: v for k, v in kw.items() if not (k in _SEARCH_DEFAULTS and v == _SEARCH_DEFAULTS[k])}
        for k in ("min_feature", "ranker", "deadline", "max_judgements"):
            if k in kw and not _accepts(GreedyResidualPolicy, k):
                kw.pop(k)
        return GreedyResidualPolicy(**kw)
    kw = {k: v for k, v in kw.items() if not (k in ("min_feature", "ranker") and v is None)}
    kw.pop("deadline", None)  # other policies: enforced between decisions by the caller
    kw.pop("max_judgements", None)
    try:
        from ..model import neural_policy as npol
    except ImportError as e:
        raise ValueError(f"unknown policy {name!r}: only 'search' is available ({e})") from e
    factory = getattr(npol, "make_policy", None)
    if callable(factory):
        return factory(name, **kw)
    for obj in vars(npol).values():
        if isinstance(obj, type) and getattr(obj, "name", None) == name:
            return obj(**kw)
    names = sorted({getattr(o, "name") for o in vars(npol).values() if isinstance(o, type) and hasattr(o, "name")})
    raise ValueError(f"unknown policy {name!r} (choose search or one of {names})")


class _Recorder:
    """Policy proxy that keeps the last decision (for the policy's ``unexplained``, contract K6),
    counts the work of the pass (decisions, exact judgements and gain evaluations as the policy
    reports them in ``last_stats``, contract K16) and stops the pass on two limits, checked between
    decisions, once the program has at least one step:

    - ``max_judgements`` (work, deterministic): once the policy has made that many exact
      judgements in this pass, the next decision is ``stop`` (``stop_by == "work"``). A policy that
      takes ``max_judgements`` itself (K16) stops at the same count and says so in its info;
    - ``max_units`` (work): once the pass's work units (:func:`pass_work_units` of its counts on a
      grid of ``cells``) reach it, the next decision is ``stop`` (``stop_by == "work"``);
    - ``deadline`` (absolute ``time.perf_counter()``, the outer limit of contract K18): past it, or
      (``predict=True``, for a policy that does not watch the deadline itself) when the last
      decision's time would take the next one past it, the next decision is ``stop``
      (``stop_by == "clock"``).

    A policy that honours a limit itself reports ``budget_exhausted`` (and ``budget_by``) in its
    step info; either way ``budget_stop`` is set."""

    def __init__(self, policy, deadline: float | None = None, max_judgements: int | None = None,
                 max_units: float | None = None, cells: int = 0, predict: bool = True):
        self._policy = policy
        self.last = None
        self.deadline = deadline
        self.max_judgements = None if max_judgements is None else max(1, int(max_judgements))
        self.max_units = None if max_units is None else float(max_units)
        self.cells = int(cells)
        self.predict = bool(predict)
        self.budget_stop = False
        self.stop_by: str | None = None  # "work" or "clock" once a limit stopped the pass
        self.work = {"decisions": 0, "exact_judgements": 0, "gain_evaluations": 0}
        self._last_s = 0.0  # how long the last decision took: the next one is not started if it would end late

    def _stop(self, by: str):
        from ..core.dsl import Action
        from ..core.policy import Candidate, Decision

        self.budget_stop = True
        self.stop_by = self.stop_by or by
        why = "work limit reached" if by == "work" else "time budget used up"
        c = Candidate(Action("stop", {}), 0.0, 1.0, {"reason": why, "budget_exhausted": True, "budget_by": by})
        return Decision(c, [c], [], [], {"observe": 0.0, "decide": 0.0}, label=f"stop: {why}")

    def _judged(self) -> int:
        """Exact judgements of the pass in the unit of contract K16: the policy's own count when it
        keeps one (``judgements``), else the sum of ``exact_calls`` of its decisions."""
        return int(self.work.get("judgements_asked", self.work["exact_judgements"]))

    def decide(self, obs):
        if getattr(obs, "program", None):
            if self.max_judgements is not None and self._judged() >= self.max_judgements:
                return self._stop("work")
            if self.max_units is not None and pass_work_units(dict(self.work, cells=self.cells)) >= self.max_units:
                return self._stop("work")
            # outer limit (K18): the only clock check of the loop in this module
            if self.deadline is not None and time.perf_counter() + (
                    self._last_s if self.predict else 0.0) >= self.deadline:
                return self._stop("clock")
        t = time.perf_counter()
        d = self._policy.decide(obs)
        self._last_s = time.perf_counter() - t
        stats = getattr(self._policy, "last_stats", None)
        meta = getattr(getattr(d, "chosen", None), "meta", None)
        if not isinstance(stats, dict) or not stats:
            stats = meta if isinstance(meta, dict) else {}
        self.work["decisions"] += 1
        self.work["exact_judgements"] += int(stats.get("exact_calls") or 0)
        self.work["gain_evaluations"] += int(stats.get("executor_calls") or 0)
        asked = getattr(self._policy, "judgements", None)  # the policy's own K16 count, when it keeps one
        if isinstance(asked, int):
            self.work["judgements_asked"] = asked
        info = getattr(d, "info", None)
        for src in (info, meta):
            if isinstance(src, dict) and src.get("budget_exhausted"):
                self.budget_stop = True
                by = src.get("budget_by")
                self.stop_by = self.stop_by or (by if by in ("work", "clock") else "clock")
        self.last = d
        return d

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._policy, name)


def _policy_unexplained(rec) -> dict | None:
    d = getattr(rec, "last", None)
    if d is None:
        return None
    info = getattr(d, "info", None)
    if isinstance(info, dict) and isinstance(info.get("unexplained"), dict):
        return info["unexplained"]
    meta = getattr(getattr(d, "chosen", None), "meta", None) or {}
    u = meta.get("unexplained")
    return u if isinstance(u, dict) else None


def _run(env, policy, out_dir: Path, max_steps: int) -> dict:
    from ..core.events import TraceWriter
    from ..core.loop import run_loop

    out_dir.mkdir(parents=True, exist_ok=True)
    policy = make_policy(policy) if isinstance(policy, str) else policy
    with TraceWriter(out_dir / "trace.jsonl", track="a") as tw:
        env.log = lambda level, msg: tw.emit("log", {"level": level, "msg": msg})
        t = time.perf_counter()
        res = run_loop(env, policy, tw, max_steps=max_steps, out_dir=out_dir)
        res = dict(res)
        res["wall_ms"] = (time.perf_counter() - t) * 1000.0
    res["trace"] = str(out_dir / "trace.jsonl")
    res["executor_op_ms"] = env.executor.op_ms()
    return res


def run_demo(seed: int, out_dir, policy: str = "search", family: str | None = None, max_steps: int = 32,
             iou_done: float = DEFAULT_IOU_DONE) -> dict:
    from .env import MeshToCadEnv
    from .generator import generate

    t = time.perf_counter()
    smp = generate(seed, family)
    gen_ms = (time.perf_counter() - t) * 1000.0
    env = MeshToCadEnv(
        smp.target_grid, smp.origin, smp.pitch,
        input_info={"kind": "generated", "family": smp.family, "seed": int(seed), "gen_ms": round(gen_ms, 3),
                    "ground_truth_ops": len(smp.program)},
        config={"family": smp.family}, iou_done=iou_done,
    )
    res = _run(env, policy, Path(out_dir), max_steps)
    res["family"] = smp.family
    return res


def _preload() -> None:
    """Import the modules the mesh pipeline needs, so ``total_ms`` measures the work and not the
    one-off Python imports (reported separately as ``import_ms``). Neither trimesh nor CadQuery is
    among them (cold start, plan M2)."""
    from ..core import events, loop  # noqa: F401
    from . import align, env, export, search_policy, stl_io, voxelize  # noqa: F401

    for name in ("mesh_hints", "mesh_kernel", "simplify", "annotate", "params", "cleanliness"):
        try:
            __import__(f"{__package__}.{name}")
        except ImportError:
            pass


# ---------------------------------------------------------------- profile (contract K8)

def load_profile(path) -> dict:
    """A personal profile (``cadflash learn``): ``cadflash.model.profile.load_profile`` when it
    exists, else the JSON file. ``ranker`` is resolved against the profile's folder."""
    p = Path(path)
    try:
        from ..model.profile import load_profile as _lp
    except ImportError:
        _lp = None
    prof = dict(_lp(p)) if _lp is not None else json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(prof, dict):
        raise ValueError(f"{p.name}: a profile is a JSON object")
    pref = prof.get("preferred") or {}
    if not isinstance(pref, dict):
        raise ValueError(f"{p.name}: 'preferred' must be an object")
    prof["preferred"] = {k: [float(x) for x in (pref.get(k) or []) if isinstance(x, (int, float))]
                         for k in ("diameter", "depth", "fillet_r", "length")}
    rk = prof.get("ranker")
    if rk:
        rp = Path(rk)
        prof["_ranker_path"] = str(rp if rp.is_absolute() else p.parent / rp)
    return prof


def _load_ranker(path: str | None, notes: list):
    if not path:
        return None
    try:
        from ..model.ranker import load_ranker
    except ImportError:
        notes.append("profile names a ranker but cadflash.model.ranker is not available: ranker not used")
        return None
    try:
        return load_ranker(path)
    except Exception as e:
        notes.append(f"ranker not loaded ({type(e).__name__}: {e})")
        return None


# ---------------------------------------------------------------- resolution from the part

def _thinnest_wall(prep) -> tuple[float | None, str]:
    """``mesh_hints.thinnest_wall`` (package B, contract K13) when it exists, else our own estimate
    from the mesh's axis-aligned faces."""
    bounds = prep.info["bounds"]
    try:
        from .mesh_hints import thinnest_wall
    except ImportError:
        thinnest_wall = None
    if thinnest_wall is not None and prep.hints is not None:
        try:
            w = thinnest_wall(prep.hints, bounds)
            return (None if w is None else float(w)), "mesh_hints"
        except Exception:
            pass
    from .voxelize import thinnest_wall_estimate

    try:
        return thinnest_wall_estimate(prep.mesh), "estimate"
    except Exception:
        return None, "none"


def _next_res(r: int):
    from .voxelize import RES_LADDER

    higher = [x for x in RES_LADDER if x > r]
    return higher[0] if higher else None


class _Budget:
    """The run's time budget (decision 0039, contract K18): an absolute deadline, the stages that
    were cut, and the deadline the loop works to (the finish stages need a reserve)."""

    def __init__(self, seconds, t0: float):
        s = float(seconds or 0.0)
        self.seconds = s if s > 0 and math.isfinite(s) else 0.0
        self.deadline = t0 + self.seconds if self.seconds else None
        self.cuts: list[str] = []
        self.by: str | None = None  # "work" or "clock": what stopped the run first ("clock" wins)

    def left(self) -> float:
        return math.inf if self.deadline is None else self.deadline - time.perf_counter()

    def loop_deadline(self, deadline: float | None = None, boolean_s: float = 0.0) -> float | None:
        """The loop's deadline: the finish stages and the reports reserve their time before the loop
        starts (contract K18, hard): ``max(LOOP_RESERVE_MIN_S, LOOP_RESERVE_FRAC * budget)`` (at most
        half the budget) plus ``FINISH_BOOLEANS`` times ``boolean_s``, this run's measured cost of
        one boolean against the target, the whole reserve at most 60 % of the budget."""
        d = self.deadline if deadline is None else deadline
        if d is None:
            return None
        reserve = min(max(LOOP_RESERVE_MIN_S, LOOP_RESERVE_FRAC * self.seconds), 0.5 * self.seconds)
        reserve = min(reserve + FINISH_BOOLEANS * max(float(boolean_s), 0.0), 0.6 * self.seconds)
        return d - reserve

    def cut(self, stage: str, by: str = "clock") -> None:
        """Record that ``stage`` was stopped or skipped, ``by`` the work limit (``"work"``) or the
        clock (``"clock"``). ``by`` of the budget is the first cause; a clock stop anywhere in the
        run makes it ``"clock"`` (contract K21: only such runs may differ between two runs)."""
        if stage not in self.cuts:
            self.cuts.append(stage)
        if by == "clock" or self.by is None:
            self.by = "clock" if by == "clock" else "work"

    @property
    def exhausted(self) -> bool:
        return bool(self.cuts)

    def as_dict(self) -> dict:
        return {"seconds": self.seconds, "exhausted": self.exhausted, "stage": self.cuts[0] if self.cuts else None,
                "by": self.by if self.cuts else None,
                **({"stages": list(self.cuts)} if len(self.cuts) > 1 else {})}


def _move_pass(src: Path, dst: Path) -> None:
    import os
    import shutil

    for f in src.iterdir():
        if f.is_file():
            os.replace(f, dst / f.name)
    shutil.rmtree(src, ignore_errors=True)


def _patch_trace(path: Path, logs: list, update: dict, extra_ms: float) -> None:
    """Rewrite the last event (``run.end``) of a closed trace: insert ``logs`` (``(level, msg)``)
    before it and merge ``update`` into its data. Only the tail of the file is read. Used after the
    finish stages ran outside the loop (they belong to the kept pass's run)."""
    from ..core.dsl import jsonable

    with open(path, "rb+") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        chunk = 4096
        while True:
            start = max(0, size - chunk)
            fh.seek(start)
            tail = fh.read(size - start)
            body = tail.rstrip(b"\n")
            cut = body.rfind(b"\n")
            if cut >= 0 or start == 0:
                break
            chunk *= 4
        pos = start + cut + 1  # start of the last line (0 when the trace has one line)
        last = json.loads(tail[cut + 1:].decode("utf-8"))
        seq, t_ms = int(last["seq"]), float(last["t_ms"])
        lines = []
        for i, (level, msg) in enumerate(logs):
            ev = dict(last, seq=seq + i, type="log", step=-1, t_ms=round(t_ms + extra_ms * (i + 1) / (len(logs) + 1), 3),
                      data={"level": level, "msg": str(msg)})
            lines.append(ev)
        end = dict(last, seq=seq + len(logs), t_ms=round(t_ms + extra_ms, 3),
                   data=jsonable({**last["data"], **update}))
        lines.append(end)
        fh.seek(pos)
        fh.truncate()
        fh.write(b"".join((json.dumps(ev, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
                          for ev in lines))


def pass_work_units(work: dict) -> float:
    """Counted work of one pass in work units (M4): ``WORK_PER_JUDGEMENT`` per exact judgement
    plus ``WORK_PER_GAIN_MCELL`` per gain evaluation and million cells of the pass's grid. Made of
    counts only, so it is the same on every machine."""
    w = work or {}
    return (WORK_PER_JUDGEMENT * float(w.get("exact_judgements") or 0)
            + WORK_PER_GAIN_MCELL * float(w.get("gain_evaluations") or 0) * float(w.get("cells") or 0) / 1e6)


def _next_pass(passes, r: int, ms: float, pass_work: float, loop_left_ms: float, skipped: list,
               budget: _Budget):
    """The resolution of the next ``--res auto`` pass, or None. One step up the ladder from the
    highest resolution tried. Decided on counted work (contract K21): a pass is started only when
    the work units of the passes so far plus this pass's units scaled by ``(res / r) ** 2`` stay
    within ``pass_work``. The clock is the outer limit only (K18): a pass whose expected time
    (this pass's ``ms`` scaled the same way) does not fit before the loop's deadline is not started,
    and that is recorded as a cut by the clock."""
    c = _next_res(max(q["res"] for q in passes))
    if c is None:
        return None
    done = sum(pass_work_units(q.get("work")) for q in passes)
    est = pass_work_units(passes[-1].get("work")) * (c / r) ** 2
    if done + est > pass_work:
        skipped.append({"res": int(c), "reason": f"expected work {done + est:.0f} units with it, the passes may "
                                                 f"spend {pass_work:.0f}"})
        return None
    est_ms = ms * (c / r) ** 2
    if est_ms > loop_left_ms:  # outer limit (K18): reported as a clock cut
        skipped.append({"res": int(c), "reason": f"the time budget leaves {max(loop_left_ms, 0.0):.0f} ms for the "
                                                 f"loop, the pass needs about {est_ms:.0f} ms"})
        budget.cut("passes", by="clock")
        return None
    return c


def _target_solids(prep) -> float:
    """Build the exact target solids of the run (the converted bodies, and the whole file when
    bodies were left out) into ``prep.cache``, where the passes, the acceptance and the reports
    take them, and return the seconds the slower conversion took: this run's cost of one boolean
    against the target, from which the finish stages reserve their time (contract K18). 0 when
    the exact kernel is missing."""
    try:
        from . import mesh_kernel as mk
    except ImportError:
        return 0.0
    if not getattr(mk, "HAVE_MANIFOLD", False):
        return 0.0
    cost = 0.0
    for key, mesh in (("target_solid", prep.mesh), ("score_solid", prep.score_mesh)):
        if mesh is None or key in prep.cache:
            continue
        t = time.perf_counter()
        try:
            prep.cache[key] = mk.mesh_to_manifold(mesh)
        except Exception:
            prep.cache[key] = None
        cost = max(cost, time.perf_counter() - t)
    return cost


def _takes_deadline(policy) -> bool:
    """True when ``policy`` is the search policy built with the run's deadline (contract K16)."""
    return getattr(policy, "deadline", None) is not None and getattr(policy, "name", None) == "search"


def _judge_triangles(prep) -> int:
    """Triangles of the exact judge's target (the converted mesh): the size of one judgement."""
    f = getattr(getattr(prep, "mesh", None), "faces", None)
    return 0 if f is None else int(len(f))


def _cells(env) -> int:
    """Voxel cells of a pass's grid (its size in the units of contract K24)."""
    return int(getattr(env.target, "size", 0) or 0)


def _readback_iou(result_mesh, mesh, cache: dict, key: str) -> tuple[float | None, str | None]:
    """IoU of a read-back STL (see :func:`_read_result_mesh`) against ``mesh``, as
    ``metrics.mesh_volume_iou`` measures it; the target solid is kept in ``cache[key]``."""
    if result_mesh is None or mesh is None:
        return None, None
    try:
        from . import mesh_kernel as mk

        if not getattr(mk, "HAVE_MANIFOLD", False):
            return None, None
        if key not in cache:
            cache[key] = mk.mesh_to_manifold(mesh)
        got = mk.mesh_to_manifold(result_mesh)
        if got is not None and cache[key] is not None:
            return float(mk.volume_iou(got, cache[key])), "exact"
        from .metrics import mesh_volume_iou

        iou, method = mesh_volume_iou(result_mesh, mesh, res=128)
        return float(iou), "exact" if method == "exact" else "voxel128"
    except Exception:
        return None, None


def _stl_readback_iou(result_mesh, env) -> tuple[float | None, str | None]:
    """IoU of the written STL file (float32 as stored, see :func:`_read_result_mesh`) against the
    whole file as loaded (``env.score_mesh`` when bodies were left out of the target, else
    ``env.mesh``; decision 0038), measured as ``metrics.mesh_volume_iou`` measures it: exact booleans
    when both are valid manifolds (``"exact"``), else both voxelised at 128^3 in one frame
    (``"voxel128"``). ``(None, None)`` when there is no file, no target or no manifold3d."""
    whole = getattr(env, "score_mesh", None)
    if whole is not None:
        return _readback_iou(result_mesh, whole, env.target_cache, "score_solid")
    return _readback_iou(result_mesh, env.mesh, env.target_cache, "target_solid")


def _status(loop_status, exact, partial: bool) -> str:
    """Contract K14: ``failed`` (the loop failed), ``partial`` (bodies of the file were left out),
    ``converged`` (exact IoU of model.stl against the whole file >= 0.97), else ``approximate``."""
    from .env import SUCCESS_IOU

    if loop_status == "failed":
        return "failed"
    if partial:
        return "partial"
    if exact is not None and exact >= SUCCESS_IOU:
        return "converged"
    return "approximate"


def _bodies_record(prep, mode: str) -> dict:
    b = dict(prep.info.get("bodies") or {"n": 1, "converted": 1, "dropped_small": 0})
    b["mode"] = mode
    b.setdefault("converted", 1)
    b.setdefault("dropped_small", 0)
    return {k: b[k] for k in ("n", "converted", "mode", "dropped_small", "selected", "volumes_mm3", "triangles")
            if k in b}


def _residual_kinds(program, env, budget: _Budget, notes: list, boolean_ms: float) -> tuple[list | None, float]:
    """Contract K15 (package A) when importable and the budget allows: the residual regions with
    their kinds, against the whole file. ``(regions or None, ms)``."""
    try:
        from .residual_kinds import classify_residual
    except ImportError:
        return None, 0.0
    if not program:
        return None, 0.0
    if budget.left() * 1000.0 < POST_COST["residual_kinds"] * boolean_ms:  # outer limit (K18)
        budget.cut("residual_kinds", by="clock")
        return None, 0.0
    t = time.perf_counter()
    kw = {"hints": env.mesh_hints, "max_regions": 8}
    if budget.deadline is not None and _accepts(classify_residual, "deadline"):
        kw["deadline"] = budget.deadline
    try:
        from .env import jsonable_tree

        target = env.score_mesh if env.score_mesh is not None else env.mesh
        regions = jsonable_tree(classify_residual(program, target, **kw))
    except Exception as e:
        notes.append(f"residual kinds failed ({type(e).__name__}: {e})")
        regions = None
    if "deadline" in kw and time.perf_counter() >= budget.deadline:  # outer limit (K18): it may have acted
        budget.cut("residual_kinds", by="clock")
    return regions, (time.perf_counter() - t) * 1000.0


def _convert_prepared(prep, out_dir: Path, *, res, max_steps, policy, iou_done, beam, depth, step, cleanup,
                      min_feature, simplify_budget, preferred, ranker, pass_work, budget, t0, import_ms, notes,
                      config_extra, body_mode="whole", partial=False, deadline=None, max_judgements=None,
                      max_pass_work=None) -> dict:
    """Passes at one or more resolutions, then the finish stages once on the kept pass, STEP,
    cleanliness and summary.json for one prepared part. ``deadline`` (default the budget's) is the
    absolute time this part must be done by."""
    from .env import SUCCESS_IOU, MeshToCadEnv, default_min_feature
    from .voxelize import resolution_for_wall

    out_dir.mkdir(parents=True, exist_ok=True)
    deadline = budget.deadline if deadline is None else deadline
    # (not when the budget is nearly gone already: then the loop stops at once and a conversion the
    # run may not need would only add to the overrun)
    boolean_s = 0.0
    if deadline is not None:
        if deadline - time.perf_counter() > LOOP_RESERVE_MIN_S + LOOP_RESERVE_FRAC * budget.seconds:  # outer (K18)
            boolean_s = _target_solids(prep)
        else:
            budget.cut("reserve", by="clock")
    loop_deadline = budget.loop_deadline(deadline, boolean_s)
    bounds = prep.info["bounds"]
    mf = float(min_feature) if min_feature is not None else default_min_feature(bounds)
    finish_opts = {"cleanup": bool(cleanup), "min_feature": mf, "simplify_budget": float(simplify_budget),
                   "preferred": preferred, "defer": True}
    auto = isinstance(res, str)
    wall, wall_src = (None, "n/a")
    if auto:
        wall, wall_src = _thinnest_wall(prep)
        r = resolution_for_wall(wall, bounds)
    else:
        r = int(res)

    def new_policy():
        if not isinstance(policy, str):
            return policy
        return make_policy(policy, beam=beam, depth=depth, min_feature=mf, ranker=ranker, deadline=loop_deadline,
                           max_judgements=max_judgements)

    passes, runs = [], []
    skipped: list = []
    while True:
        pdir = out_dir if not runs else out_dir / f".pass-{r}"
        if pdir.exists() and pdir != out_dir:
            import shutil

            shutil.rmtree(pdir, ignore_errors=True)
        tp = time.perf_counter()
        env = MeshToCadEnv.from_prepared(prep, res=r, iou_done=iou_done, finish_options=finish_opts)
        pol = new_policy()
        # a policy that takes the deadline (K16) stops itself before an exact judgement past it, so
        # the recorder does not also guess from the last decision's time (one slow first decision
        # under load would stop the pass early)
        rec = _Recorder(pol, deadline=loop_deadline, max_judgements=max_judgements, max_units=max_pass_work,
                        cells=_cells(env), predict=not (loop_deadline is not None and _takes_deadline(pol)))
        out = _run(env, rec, pdir, max_steps)
        if rec.budget_stop:
            budget.cut("loop", by=rec.stop_by or "clock")
        exact = env.final_info.get("exact_iou")  # the loop's program, before snap and clean-up
        ms = (time.perf_counter() - tp) * 1000.0
        vox = float((out.get("metrics") or {}).get("iou", 0.0))
        p = {"res": int(r), "exact_iou": exact, "voxel_iou": round(vox, 6),
             "iou_method": env.final_info.get("iou_method"), "ops": len(out.get("program") or []),
             "loop_status": out.get("status"), "ms": round(ms, 1), "work": dict(rec.work, cells=_cells(env)),
             **({"stopped_by": rec.stop_by} if rec.budget_stop else {})}
        passes.append(p)
        runs.append((env, out, pdir, rec, ms))
        if not auto or len(runs) >= AUTO_MAX_PASSES:
            break
        if not (exact is None or exact < SUCCESS_IOU or (vox - exact) > GAP_TRIGGER):
            break
        if rec.budget_stop:
            break
        loop_left = math.inf if loop_deadline is None else (loop_deadline - time.perf_counter()) * 1000.0
        nxt = _next_pass(passes, r, ms, pass_work, loop_left, skipped, budget)
        if nxt is None:
            break
        r = nxt
        env.release()  # the previous pass's grids and prefix cache are not needed while the next one runs

    def key(i):
        p = passes[i]
        e = p["exact_iou"] if p["exact_iou"] is not None and p["loop_status"] != "failed" else -1.0
        return e, p["ops"]

    best = 0
    for i in range(1, len(passes)):
        eb, ob = key(best)
        ei, oi = key(i)
        if ei > eb + TIE_IOU or (abs(ei - eb) <= TIE_IOU and oi < ob):
            best = i
    for i, run in enumerate(runs):
        if i == best or run[2] == out_dir:
            continue
        import shutil

        shutil.rmtree(run[2], ignore_errors=True)
    if runs[best][2] != out_dir:
        _move_pass(runs[best][2], out_dir)
    env, out, _, rec, pass_ms = runs[best]
    runs = None  # the other passes' envs (grids, caches) can go
    for i, p in enumerate(passes):
        p["kept"] = i == best
    loop_status = out.get("status")

    # ---- finish stages, once, on the kept pass (snap, clean-up, parameters, export, acceptance)
    # A counted allowance (K21): when the loop's exact judgements times the judge's target triangles
    # passed FINISH_JUDGE_TRIANGLES, the stages that judge the program again on that target (snap,
    # face landing, clean-up) are left out, decided on the count and not on the time left
    finish_work = sum(int(q["work"].get("exact_judgements") or 0) for q in passes) * _judge_triangles(prep)
    if finish_work > FINISH_JUDGE_TRIANGLES and loop_status != "failed":
        env.snap = False
        env.finish_options = dict(env.finish_options, face_land=False, cleanup=False)
        budget.cut("finish", by="work")
        notes.append(f"snap, face landing and clean-up left out: the loop judged {finish_work / 1e6:.1f} million "
                     f"judgement-triangles (allowance {FINISH_JUDGE_TRIANGLES / 1e6:.1f} million)")
    tf = time.perf_counter()
    logs: list = []
    env.log = lambda level, msg: logs.append((level, msg))
    fi = {"timings": {}}
    if loop_status != "failed":
        try:
            outputs_fin = env.complete_finish(out_dir, deadline=deadline)
        except Exception as e:  # as the loop does: the run fails, the trace stays valid
            outputs_fin = {}
            loop_status = "failed"
            out["error"] = f"finish failed: {type(e).__name__}: {e}"
            logs.append(("error", out["error"]))
        fi = env.finish_info
        for c in fi.get("budget_cut") or ():  # the finish stages' cuts are all the clock's (K18)
            budget.cut(c, by="clock")
    else:
        outputs_fin = {}
    prog_exact = env.final_info.get("exact_iou")
    program = env.program()
    # the written model.stl, read back as any reader sees it, is what is accepted (decision 0024):
    # it is the file the user gets and the one every benchmark scores; against the whole file
    t = time.perf_counter()
    result_mesh = _read_result_mesh(out_dir / "model.stl") if loop_status != "failed" else None
    file_exact, file_method = _stl_readback_iou(result_mesh, env)
    conv_exact = None
    if env.score_mesh is not None and result_mesh is not None:
        conv_exact = _readback_iou(result_mesh, env.mesh, env.target_cache, "target_solid")[0]
    readback_ms = (time.perf_counter() - t) * 1000.0
    # the read-back is one boolean of the result against this target on this machine now: the
    # optional stages after it are started only when the budget holds their cost in such units
    boolean_ms = max(readback_ms / (2.0 if conv_exact is not None else 1.0), 1.0)
    if file_exact is not None:
        exact = round(file_exact, 6)
    elif env.score_mesh is None:
        exact = prog_exact
    else:
        exact = None
    if conv_exact is not None:
        conv_exact = round(conv_exact, 6)
    # the program's own IoU, against the same target as the file's when the two can differ
    file_vs_prog = conv_exact if env.score_mesh is not None else exact
    try:
        metrics = dict(env.metrics().values)
    except Exception:
        metrics = dict(out.get("metrics") or {})
    finish_ms = (time.perf_counter() - tf) * 1000.0
    update = {"outputs": {k: str(v) for k, v in outputs_fin.items()}, "metrics": metrics,
              "program": [a.to_dict() for a in program]}
    if loop_status == "failed":
        update["status"] = "failed"
        if out.get("error"):
            update["error"] = out["error"]
    try:
        _patch_trace(out_dir / "trace.jsonl", logs, update, finish_ms)
    except Exception as e:  # the outputs matter more than the trace's last event
        notes.append(f"trace not updated after the finish stages ({type(e).__name__}: {e})")
    out.update(update)
    passes[best]["final_exact_iou"] = exact
    if prog_exact is not None and file_vs_prog is not None and abs(file_vs_prog - prog_exact) > FILE_GAP:
        passes[best]["program_exact_iou"] = prog_exact
    if file_method:
        passes[best]["iou_method"] = file_method

    status = _status(loop_status, exact, partial)

    # ---- the written model.stl read back (float32, vertices merged, as any reader sees it). Faces of
    # different operations closer than float32 resolution, or bodies that only touch, become one
    # non-manifold surface on reading, so the file can score lower than the program; the accepted
    # IoU is the file's and the summary says when the two differ.
    if prog_exact is not None and file_vs_prog is not None and abs(file_vs_prog - prog_exact) > FILE_GAP:
        notes.append(f"model.stl as written scores IoU {file_vs_prog:.4f} against the input, the program itself "
                     f"{prog_exact:.4f}: faces that nearly coincide or bodies that only touch become one "
                     f"surface when the file is read; the file's IoU is the result")

    # ---- cleanliness report (package A, contract K1). The faces, bodies and sliver triangles are read
    # from model.stl as written (``result_mesh``), which also keeps trimesh (about 1.5 s to import) out
    # of the command. Bodies are counted against the bodies of the target (decision 0038 item 5).
    clean, clean_line, clean_ms = None, None, None
    n_target_bodies = int((prep.info.get("bodies") or {}).get("converted", 1) or 1)
    if program:
        try:
            from .cleanliness import cleanliness_report, format_cleanliness
        except ImportError:
            cleanliness_report = format_cleanliness = None
        if cleanliness_report is not None and budget.left() * 1000.0 < POST_COST["cleanliness"] * boolean_ms:
            budget.cut("cleanliness", by="clock")  # outer limit (K18)
            notes.append("cleanliness report skipped: the time budget is used up")
        elif cleanliness_report is not None:
            t = time.perf_counter()
            try:
                from .env import jsonable_tree

                ckw = {"min_feature": mf, "input_bodies": n_target_bodies}
                if result_mesh is not None and _accepts(cleanliness_report, "result_mesh"):
                    ckw["result_mesh"] = result_mesh
                if deadline is not None and _accepts(cleanliness_report, "deadline"):
                    ckw["deadline"] = deadline
                clean = jsonable_tree(cleanliness_report(program, env.mesh, **ckw))
                clean_line = format_cleanliness(clean)
                if "deadline" in ckw and time.perf_counter() >= deadline:  # outer limit (K18): it may have acted
                    budget.cut("cleanliness", by="clock")
            except Exception as e:
                notes.append(f"cleanliness report failed ({type(e).__name__}: {e})")
                clean = None
            clean_ms = (time.perf_counter() - t) * 1000.0

    # ---- unexplained (contracts K6, K15): exact boxes > the policy's > our voxel estimate; kinds
    t = time.perf_counter()
    from .env import jsonable_tree, residual_regions

    unexplained = None
    if program:
        if budget.left() * 1000.0 >= POST_COST["unexplained"] * boolean_ms:
            unexplained = residual_regions(env, program)
        else:  # exact booleans against the target: past the budget only the voxel estimate (K18)
            budget.cut("unexplained", by="clock")
            unexplained = residual_regions(env, program, exact=False)
    if unexplained is None or unexplained.get("method") != "exact":
        pu = _policy_unexplained(rec)
        if pu:
            unexplained = dict(jsonable_tree(pu), method=pu.get("method", "policy"))
    residual_ms = (time.perf_counter() - t) * 1000.0
    kinds, kinds_ms = _residual_kinds(program, env, budget, notes, boolean_ms)
    if kinds is not None:
        unexplained = dict(unexplained or {}, regions=kinds)
    total_ms = (time.perf_counter() - t0) * 1000.0  # load to summary.json; STEP is not in it

    # ---- STEP, outside the timed path (decision 0031)
    outputs = dict(out.get("outputs") or {})
    step_ms, step_note = None, None
    if step and status != "failed" and program:
        t = time.perf_counter()
        step_note = _write_step(program, out_dir, fi.get("params_table"))
        step_ms = (time.perf_counter() - t) * 1000.0
        if (out_dir / "model.step").exists():
            outputs["step"] = "model.step"

    tm = env.input_info["timings"]
    ft = fi.get("timings", {})
    out["status"] = status
    out["loop_status"] = loop_status
    out["exact_iou"] = exact
    out["voxel_iou"] = fi.get("voxel_iou", passes[best]["voxel_iou"])
    out["iou_method"] = file_method or env.final_info.get("iou_method")
    out["res_used"] = passes[best]["res"]
    out["passes"] = passes
    out["load_ms"] = tm["load_ms"] + tm["repair_ms"]
    out["repair_ms"] = tm["repair_ms"]
    out["align_ms"] = tm["align_ms"]
    out["voxelize_ms"] = tm["voxelize_ms"]
    out["hints_ms"] = tm["hints_ms"]
    out["cleanup_ms"] = float(ft.get("cleanup_ms", 0.0))
    # the finish stages other than the clean-up: snap, parameter table, export, the program's exact
    # IoU and the read-back of model.stl (once per run, on the kept pass)
    out["export_ms"] = sum(float(ft.get(k, 0.0)) for k in ("snap_ms", "params_ms", "export_ms", "exact_ms")) \
        + readback_ms
    out["loop_ms"] = float(sum(p["ms"] for p in passes))  # every pass's loop (and its exact measure)
    out["passes_ms"] = out["loop_ms"]
    out["total_ms"] = total_ms
    out["import_ms"] = import_ms
    if step_ms is not None:
        out["step_ms"] = step_ms
    out["frame"] = env.frame()
    out["outputs"] = outputs
    out["input"] = {k: env.input_info.get(k) for k in ("path", "triangles", "watertight", "repair", "align", "bounds",
                                                       "scale") if k in env.input_info}
    out["bodies"] = _bodies_record(prep, body_mode)
    out["budget"] = budget.as_dict()
    out["program_exact_iou"] = prog_exact

    summary = {k: out.get(k) for k in ("status", "loop_status", "steps", "metrics", "outputs", "frame", "input")}
    summary.update(exact_iou=exact, voxel_iou=out["voxel_iou"], iou_method=out["iou_method"],
                   program_exact_iou=prog_exact, res_used=out["res_used"], passes=passes)
    summary["bodies"] = out["bodies"]
    if env.score_mesh is not None:
        summary["exact_iou_converted"] = conv_exact
        out["exact_iou_converted"] = conv_exact
    summary["budget"] = out["budget"]
    if auto:
        summary["res_auto"] = {"thinnest_wall_mm": None if wall is None else round(float(wall), 4),
                               "wall_source": wall_src, "first_res": passes[0]["res"]}
        if skipped:
            summary["res_auto"]["skipped"] = skipped
    timings = {k: round(float(out[k]), 3) for k in _STAGE_KEYS + ("repair_ms", "import_ms", "cleanup_ms",
                                                                     "passes_ms")}
    for k in ("snap_ms", "params_ms", "exact_ms", "face_land_ms"):
        if k in ft:
            timings[k] = round(float(ft[k]), 3)
    timings["readback_ms"] = round(readback_ms, 3)
    timings["target_solid_ms"] = round(boolean_s * 1000.0, 3)  # the reserve of K18 is made from it
    timings["finish_ms"] = round(finish_ms, 3)
    if step_ms is not None:
        timings["step_ms"] = round(step_ms, 3)
    if clean_ms is not None:
        timings["cleanliness_ms"] = round(clean_ms, 3)
    timings["unexplained_ms"] = round(residual_ms, 3)
    if kinds_ms:
        timings["residual_kinds_ms"] = round(kinds_ms, 3)
    summary["timings"] = timings
    summary.update({k: timings[k] for k in _STAGE_KEYS})
    if clean is not None:
        summary["cleanliness"] = clean
    if fi.get("snap") is not None:
        summary["snap"] = fi["snap"]  # counted tries of the snap and what stopped it
    if isinstance(fi.get("face_land"), dict):  # contract K23: judgements, moves, what stopped it
        summary["face_land"] = {k: fi["face_land"].get(k) for k in ("judgements", "max_judgements", "stopped",
                                                                     "iou_before", "iou_after", "candidates")
                                if k in fi["face_land"]}
        summary["face_land"]["moved"] = len(fi["face_land"].get("moved") or [])
    if fi.get("cleanup") is not None:
        summary["cleanup"] = fi["cleanup"]
        summary["removed_small"] = fi["cleanup"].get("removed_small", []) if isinstance(fi["cleanup"], dict) else []
    elif fi.get("cleanup_note") or fi.get("cleanup_error"):
        summary["cleanup"] = {"note": fi.get("cleanup_note") or fi.get("cleanup_error")}
    if unexplained is not None:
        summary["unexplained"] = unexplained
    if "params" in outputs:
        summary["params"] = outputs["params"]
    if step_note:
        summary["step_note"] = step_note
    summary["config"] = {"res": res if auto else int(res), "max_steps": max_steps,
                         "policy": getattr(rec, "name", str(policy)), "iou_done": iou_done,
                         "align": bool(env.aligned), "beam": beam, "depth": depth, "min_feature": round(mf, 4),
                         "simplify_budget": simplify_budget, "cleanup": bool(cleanup), "step": bool(step),
                         "time_budget": budget.seconds, **config_extra}
    if notes:
        summary["notes"] = list(notes)
    if out.get("error"):
        summary["error"] = out["error"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    out["summary"] = str(out_dir / "summary.json")
    out["cleanliness"] = clean
    out["cleanliness_line"] = clean_line
    out["notes"] = list(notes)
    out["trace"] = str(out_dir / "trace.jsonl")
    return out


def _read_result_mesh(path: Path):
    """The written model.stl as a light :class:`stl_io.Mesh` with merged vertices, or None."""
    try:
        from .env import _merge_vertices
        from .stl_io import Mesh, read_stl

        if not path.exists():
            return None
        v, f = read_stl(path)
        if len(f) == 0:
            return None
        return Mesh(*_merge_vertices(v, f))
    except Exception:
        return None


def _write_step(program, out_dir: Path, table) -> str | None:
    """model.step through ``export.export_step`` (package D, contract K3) or, with the M1 export
    module, through the generated CadQuery script. Returns a note when nothing was written."""
    import inspect

    notes: list[str] = []

    def log(level, msg):
        if level in ("warning", "error"):
            notes.append(msg)

    try:
        from .export import export_step
    except ImportError:
        export_step = None
    if export_step is not None:
        kw = {"log": log}
        if table is not None and "params" in inspect.signature(export_step).parameters:
            kw["params"] = table
        try:
            export_step(program, out_dir, **kw)
        except Exception as e:
            notes.append(f"STEP export failed ({type(e).__name__}: {e})")
        return "; ".join(notes) or None
    try:
        import cadquery as cq
    except ImportError:
        return "cadquery is not installed: STEP export skipped (pip install cadflash[cad] for STEP)"
    try:
        from .codegen_cq import program_to_cadquery
        from .export import run_cadquery_script

        result = run_cadquery_script(program_to_cadquery(program))
        cq.exporters.export(result, str(out_dir / "model.step"))
    except Exception as e:
        return f"STEP export failed ({type(e).__name__}: {e})"
    return None


def _units_note(bounds) -> str | None:
    import numpy as np

    b = np.asarray(bounds, dtype=float)
    size = float(np.max(b[1] - b[0]))
    if size < UNIT_NOTE_MIN or size > UNIT_NOTE_MAX:
        return (f"note: the part is {size:.4g} units across; cadflash reads STL units as millimetres. "
                f"If the file is in another unit, rerun with --scale (e.g. --scale 25.4 for inches).")
    return None


def _whole_iou_of_bodies(dirs, whole_mesh) -> float | None:
    """``--body each``: IoU of the union of the bodies' model.stl files, moved back into the input
    frame with their frame.json, against the whole file (scaled as the runs were). None when it
    cannot be measured exactly."""
    import numpy as np

    try:
        from . import mesh_kernel as mk
        from .stl_io import Mesh

        if not getattr(mk, "HAVE_MANIFOLD", False):
            return None
        target = mk.mesh_to_manifold(whole_mesh)
        union = None
        for d in dirs:
            rm = _read_result_mesh(d / "model.stl")
            if rm is None:
                continue
            R = np.asarray(json.loads((d / "frame.json").read_text(encoding="utf-8"))["rotation"], dtype=np.float64)
            solid = mk.mesh_to_manifold(Mesh(np.asarray(rm.vertices) @ R, np.asarray(rm.faces)))  # R^T p
            if solid is None:
                return None
            union = solid if union is None else union + solid
        if target is None or union is None:
            return None
        return round(float(mk.volume_iou(union, target)), 6)
    except Exception:
        return None


def _run_each(path, out_dir: Path, loaded, *, align, canonical, scale, notes, budget, t0, kw) -> dict:
    """``--body each`` (the M2 ``all``): every body into ``out_dir/body_<k>``; a top summary.json
    with the bodies, the whole-file IoU of their union and the budget. Bodies that the time budget
    no longer reaches are not converted (the top status is then ``partial``)."""
    from .env import Mesh, prepare_mesh, split_bodies

    mesh0, _ = loaded
    if scale != 1.0:
        import numpy as np

        mesh0 = Mesh(np.asarray(mesh0.vertices, dtype=np.float64) * float(scale), np.asarray(mesh0.faces))
    n_bodies = len(split_bodies(mesh0))
    results, dirs = [], []
    for k in range(n_bodies):
        if k and budget.left() <= 0:  # outer limit (K18)
            budget.cut("bodies", by="clock")
            break
        tb = time.perf_counter()
        prep = prepare_mesh(path, align=align, canonical=canonical, scale=scale, body=k, loaded=loaded)
        prep.info["bodies"]["converted"] = 1
        prep.score_mesh = None  # a body's folder is scored against that body; the top summary has the file
        bnotes = list(notes)
        un = _units_note(prep.info["bounds"])
        if un:
            bnotes.append(un)
        # each remaining body gets an equal share of what is left
        dl = None if budget.deadline is None else tb + max(budget.left(), 0.0) / (n_bodies - k)
        d = out_dir / f"body_{k + 1}"
        results.append(_convert_prepared(prep, d, t0=tb, notes=bnotes, body_mode="each", deadline=dl,
                                         budget=budget, **kw))
        dirs.append(d)
    whole = _whole_iou_of_bodies(dirs, mesh0)
    first = dict(results[0])
    first.pop("exact_iou_converted", None)
    first["bodies_list"] = [{"body": k + 1, "dir": f"body_{k + 1}", "status": r["status"], "exact_iou": r["exact_iou"],
                             "ops": len(r.get("program") or [])} for k, r in enumerate(results)]
    first["bodies"] = {"n": n_bodies, "converted": len(results), "mode": "each", "dropped_small": 0}
    first["exact_iou_bodies"] = [r["exact_iou"] for r in results]
    first["exact_iou"] = whole
    first["budget"] = budget.as_dict()
    first["total_ms"] = (time.perf_counter() - t0) * 1000.0
    if all(r["status"] == "failed" for r in results):
        status = "failed"
    elif len(results) < n_bodies:
        status = "partial"
    elif whole is not None:
        status = _status(None, whole, False)
    else:
        status = "converged" if all(r["status"] == "converged" for r in results) else "approximate"
    first["status"] = status
    top = {"input": {"path": Path(path).name if isinstance(path, (str, Path)) else None},
           "status": status, "exact_iou": whole, "bodies": first["bodies"], "bodies_list": first["bodies_list"],
           "n_bodies": n_bodies, "budget": first["budget"], "total_ms": round(first["total_ms"], 3)}
    (out_dir / "summary.json").write_text(json.dumps(top, indent=1, default=str), encoding="utf-8")
    first["summary"] = str(out_dir / "summary.json")
    return first


def run_mesh2cad(path, out_dir, res="auto", max_steps: int = 32, policy="search",
                 iou_done: float = DEFAULT_IOU_DONE, align: bool = True, beam: int = 1, depth: int = 2, *,
                 step: bool = True, cleanup: bool = True, min_feature: float | None = None,
                 simplify_budget: float = 1e-3, body: str = "whole", profile=None, scale: float = 1.0,
                 canonical: bool = True, time_budget: float | None = DEFAULT_TIME_BUDGET,
                 pass_work: float = AUTO_PASS_WORK, max_judgements: int | None = MAX_JUDGEMENTS,
                 max_pass_work: float | None = MAX_PASS_WORK) -> dict:
    """Mesh file -> editable program (contracts C7, K9, K14, K17, K18). Writes trace.jsonl,
    program.json, program_raw.json, model.py, model.scad, model.stl, frame.json, params.json (when
    the parameter table exists), model.step (``step=True`` and CadQuery installed, after the timed
    part) and summary.json into ``out_dir``.

    ``res`` is ``"auto"`` (from the part's thinnest wall, with up to ``AUTO_MAX_PASSES`` passes when
    the exact and voxel IoU disagree; ``pass_work`` bounds the passes in counted work units) or an
    int (one pass). ``max_judgements`` (contract K16): exact judgements one pass may make, and
    ``max_pass_work``: work units one pass may spend; a pass that reaches either stops
    (``budget.by == "work"``); ``None`` = no limit.
    Each pass is judged by the exact IoU of its program; the finish stages (snap, clean-up,
    parameter table, export, acceptance) run once, on the kept pass. Returns the ``run.end`` data of
    the kept pass with ``status`` replaced by the accepted status (``converged`` only at an exact IoU
    of model.stl >= 0.97 against the whole file as loaded; ``partial`` when bodies of the file were
    left out; else ``approximate``, or ``failed``; the loop's own word is ``loop_status``) plus
    ``exact_iou``, ``voxel_iou``, ``iou_method``, ``res_used``, ``passes``, ``bodies``, ``budget``,
    the stage timings ``load_ms, align_ms, voxelize_ms, hints_ms, loop_ms, cleanup_ms, export_ms,
    total_ms`` (``total_ms``: load to summary.json after the one-off imports, STEP excluded;
    ``step_ms`` alone) and ``frame``.

    ``body`` (contract K17): ``"whole"`` (default) converts the whole file as one target (at most
    ``env.MAX_BODIES`` bodies, the largest; more -> ``partial``), ``"largest"`` the largest body
    (``partial`` when there are more), ``"each"`` (alias ``"all"``) each body into
    ``out_dir/body_<k>``. ``time_budget`` (seconds; 0 or None = none, contract K18) is a deadline,
    not a kill: the loop stops at its next decision, a pass that cannot finish is not started, the
    snap and then the clean-up are skipped, and the outputs are always written; ``budget`` in the
    summary says what was cut and ``budget.by`` what cut it first (``"work"``: the work limit,
    ``"clock"``: the time budget; contract K21: only a run with ``by == "clock"`` may give another
    program on another run). ``profile``: a profile file or dict (contract K8). ``scale``
    multiplies the input. ``policy`` is a name for :func:`make_policy` or a policy object."""
    ti = time.perf_counter()
    _preload()
    import_ms = (time.perf_counter() - ti) * 1000.0
    from .env import load_mesh, prepare_mesh

    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    notes: list[str] = []
    if body == "all":
        body = "each"
    if body not in BODY_MODES:
        raise ValueError(f"body must be one of {', '.join(BODY_MODES)} (or all), got {body!r}")
    if time_budget is not None and (not isinstance(time_budget, (int, float)) or time_budget < 0):
        raise ValueError(f"time budget must be >= 0 seconds (0 = none), got {time_budget!r}")
    budget = _Budget(time_budget, t0)
    preferred, ranker, cfg = None, None, {}
    if profile is not None:
        prof = profile if isinstance(profile, dict) else load_profile(profile)
        preferred = prof.get("preferred") or None
        ranker = _load_ranker(prof.get("_ranker_path"), notes)
        cfg["profile"] = Path(profile).name if isinstance(profile, (str, Path)) else prof.get("_name", "dict")
        cfg["ranker"] = ranker is not None
    if not (isinstance(res, str) and res == "auto"):
        res = int(res)
    cfg["body"] = body
    if scale != 1.0:
        cfg["scale"] = float(scale)
    loaded = load_mesh(path)
    kw = dict(res=res, max_steps=max_steps, policy=policy, iou_done=iou_done, beam=beam, depth=depth, step=step,
              cleanup=cleanup, min_feature=min_feature, simplify_budget=simplify_budget, preferred=preferred,
              ranker=ranker, pass_work=pass_work, import_ms=import_ms, config_extra=cfg,
              max_judgements=max_judgements, max_pass_work=max_pass_work)
    if body == "each":
        from .env import split_bodies

        if len(split_bodies(loaded[0])) > 1:
            return _run_each(path, out_dir, loaded, align=align, canonical=canonical, scale=scale, notes=notes,
                             budget=budget, t0=t0, kw=kw)
    prep = prepare_mesh(path, align=align, canonical=canonical, scale=scale,
                        body="largest" if body == "largest" else "whole", loaded=loaded, min_feature=min_feature)
    b = prep.info.get("bodies") or {}
    n, conv, dropped = int(b.get("n", 1)), int(b.get("converted", 1)), int(b.get("dropped_small", 0))
    partial = n - dropped > conv
    if body == "largest" and n > 1:
        notes.append(f"the input has {n} separate bodies; converted the largest, the result is partial "
                     f"(--body whole converts the whole file)")
    elif partial:
        notes.append(f"the input has {n} separate bodies; converted the {conv} largest as one part, the result "
                     f"is partial (--body each converts every body into its own folder)")
    if dropped:
        from .env import DEBRIS_FRAC

        notes.append(f"{dropped} tiny bodies (under {DEBRIS_FRAC:g} x the smallest feature size) were left out of "
                     f"the search; the IoU still counts them")
    un = _units_note(prep.info["bounds"])
    if un:
        notes.append(un)
    return _convert_prepared(prep, out_dir, t0=t0, notes=notes, budget=budget, partial=partial,
                             body_mode=body, **kw)


_STAGE_KEYS = ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "export_ms", "total_ms")


def format_timings(res: dict) -> str:
    """One line with the stage timings and the total (STEP shown next to it, not in it)."""
    keys = ("load_ms", "align_ms", "voxelize_ms", "hints_ms", "loop_ms", "cleanup_ms", "export_ms", "total_ms")
    line = "timings: " + ", ".join(f"{k[:-3]} {res[k]:.1f} ms" for k in keys if k in res)
    if "import_ms" in res:
        line += f" (one-off imports {res['import_ms']:.0f} ms not included)"
    if "step_ms" in res:
        line += f"; STEP {res['step_ms']:.0f} ms (not in total)"
    return line


def format_result(res: dict) -> str:
    """The result line: the exact IoU first (decision 0024)."""
    ex = res.get("exact_iou")
    passes = res.get("passes") or []
    pr = ""
    if len(passes) > 1:
        pr = f", {len(passes)} passes (" + ", ".join(str(p["res"]) for p in passes) + f"; kept {res.get('res_used')})"
    elif passes:
        pr = f", resolution {res.get('res_used')}"
    vox = res.get("voxel_iou")
    vtxt = f"; the loop's voxel IoU at {res.get('res_used')}^3 was {vox:.4f}" if isinstance(vox, (int, float)) else ""
    method = {"exact": "exact kernel", "voxel128": "128^3 voxels: the input is not a closed manifold"}.get(
        res.get("iou_method"), res.get("iou_method"))
    etxt = f"IoU {ex:.4f} ({method})" if isinstance(ex, (int, float)) else "IoU not measured"
    b = res.get("bodies") if isinstance(res.get("bodies"), dict) else {}
    if b.get("n", 1) > 1:
        etxt += f" against the whole file ({b.get('converted')} of {b['n']} bodies converted)"
        if isinstance(res.get("exact_iou_converted"), (int, float)):
            etxt += f", {res['exact_iou_converted']:.4f} against the converted bodies"
    return (f"result: {res.get('status')}, {etxt}{vtxt}; {len(res.get('program') or [])} operations{pr} "
            f"(loop status {res.get('loop_status')})")


def format_budget(res: dict) -> str | None:
    """The one line printed when the time budget ran out (decision 0039), else None."""
    b = res.get("budget") or {}
    if not b.get("exhausted"):
        return None
    stages = b.get("stages") or [b.get("stage")]
    return (f"time budget: {b.get('seconds'):g} s used up (cut: {', '.join(str(s) for s in stages)}); the outputs "
            f"were written; --time-budget 0 removes the limit")


def _print_one(res: dict, args_path: str, verbose: bool = True) -> None:
    from ..cli import print_run

    inp = res.get("input") or {}
    al = inp.get("align") or {}
    rep = inp.get("repair") or {}
    note = ""
    if rep.get("faces_added") or rep.get("loops_capped"):
        note = f"; repaired holes (+{rep.get('faces_added', 0)} faces)"
    print(f"loaded {Path(args_path).name}: {inp.get('triangles')} triangles{note}; "
          + (f"aligned ({al.get('method')}, rotated {al.get('angle_deg', 0.0):.2f} deg)" if res["frame"]["aligned"]
             else "alignment off"))
    if al.get("warning"):
        print(f"warning: {al['warning']}")
    for n in res.get("notes") or []:
        print(n if n.startswith("note:") else f"note: {n}")
    if verbose:
        view = dict(res)
        if isinstance(res.get("exact_iou"), (int, float)):
            view["metrics"] = {"iou": res["exact_iou"]}  # the final line shows the exact IoU, not the voxel one
        print_run(view)
    print(format_result(res))
    if res.get("cleanliness_line"):
        print(res["cleanliness_line"])
    line = format_budget(res)
    if line:
        print(line)
    print(format_timings(res))


def _parse_res(value: str):
    if str(value).lower() == "auto":
        return "auto"
    try:
        r = int(value)
    except ValueError:
        raise ValueError(f"--res must be 'auto' or an integer between 32 and 160 (got {value})") from None
    if not 32 <= r <= 160:
        raise ValueError(f"--res must be between 32 and 160 (got {r})")
    return r


def _options(args) -> dict:
    return dict(res=args.res, max_steps=args.max_steps, policy=args._policy, iou_done=args.iou_done,
                align=not args.no_align, beam=args.beam, depth=args.depth, step=not args.no_step,
                cleanup=not args.no_cleanup, min_feature=args.min_feature, simplify_budget=args.simplify_budget,
                body=args.body, profile=args._profile, scale=args.scale, time_budget=args.time_budget)


def convert_folder(folder, out, **opts) -> dict:
    """Convert every mesh file of ``folder`` in this process into ``out/<stem>/`` and write
    ``out/summary.json`` and ``out/summary.md`` (one row per file). Returns the summary."""
    from .stl_io import MESH_SUFFIXES

    folder, out = Path(folder), Path(out)
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in MESH_SUFFIXES)
    stems = [p.stem for p in files]
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for p in files:
        name = p.stem if stems.count(p.stem) == 1 else f"{p.stem}_{p.suffix.lstrip('.').lower()}"
        row = {"file": p.name, "dir": name}
        try:
            r = run_mesh2cad(p, out / name, **opts)
            row.update(status=r["status"], loop_status=r.get("loop_status"), exact_iou=r.get("exact_iou"),
                       voxel_iou=r.get("voxel_iou"), iou_method=r.get("iou_method"), res_used=r.get("res_used"),
                       passes=len(r.get("passes") or []), ops=len(r.get("program") or []),
                       clean=(r.get("cleanliness") or {}).get("clean"), total_ms=round(r["total_ms"], 1),
                       step_ms=None if r.get("step_ms") is None else round(r["step_ms"], 1),
                       budget_exhausted=bool((r.get("budget") or {}).get("exhausted")))
        except Exception as e:  # one bad file does not stop the batch
            row.update(status="failed", error=f"{type(e).__name__}: {e}")
        rows.append(row)
        ex = row.get("exact_iou")
        print(f"{p.name}: {row['status']}" + (f", exact IoU {ex:.4f}" if isinstance(ex, (int, float)) else "")
              + (f", {row['ops']} operations, res {row['res_used']}, {row['total_ms']:.0f} ms" if "ops" in row else "")
              + (", time budget used up" if row.get("budget_exhausted") else "")
              + (f" ({row['error']})" if row.get("error") else ""))
    summary = {"folder": folder.name, "n": len(rows), "converged": sum(r["status"] == "converged" for r in rows),
               "approximate": sum(r["status"] == "approximate" for r in rows),
               "partial": sum(r["status"] == "partial" for r in rows),
               "failed": sum(r["status"] == "failed" for r in rows),
               "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1), "files": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    cols = ("file", "status", "exact_iou", "voxel_iou", "ops", "clean", "res_used", "passes", "total_ms", "step_ms")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append(f"{v:.4f}" if isinstance(v, float) and c.endswith("iou") else ("" if v is None else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(table, encoding="utf-8")
    print(table, end="")
    print(f"{summary['converged']}/{summary['n']} converged (exact IoU >= 0.97), {summary['approximate']} approximate, "
          f"{summary['partial']} partial, {summary['failed']} failed; {summary['wall_ms'] / 1000.0:.1f} s; summary: {out / 'summary.json'}")
    return summary


def _cmd_convert(args) -> int:
    import sys

    try:
        args.res = _parse_res(args.res)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for name, v, lo in (("--scale", args.scale, None), ("--min-feature", args.min_feature, 0.0),
                        ("--simplify-budget", args.simplify_budget, 0.0), ("--time-budget", args.time_budget, 0.0)):
        if v is not None and (v < 0 if lo is not None else v <= 0):
            print(f"error: {name} must be {'>= 0' if lo is not None else '> 0'} (got {v})", file=sys.stderr)
            return 2
    try:
        args._policy = make_policy(args.policy, beam=args.beam, depth=args.depth)
        if args.policy == "search":
            args._policy = "search"  # a fresh policy per pass, with the part's min_feature
    except NotImplementedError as e:
        print(f"error: {e}. The installed search policy does not support --beam {args.beam}; "
              f"run with --beam 1.", file=sys.stderr)
        return 2
    except TypeError as e:  # a policy without the beam/depth keywords
        print(f"error: policy {args.policy!r} does not accept --beam/--depth ({e}); "
              f"use the defaults (--beam 1 --depth 2).", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args._profile = None
    if args.profile:
        try:
            args._profile = load_profile(args.profile)
            args._profile.setdefault("_name", Path(args.profile).name)
        except (OSError, ValueError) as e:
            print(f"error: --profile {Path(args.profile).name}: {e}", file=sys.stderr)
            return 2
    src = Path(args.path)
    if src.is_dir():
        summ = convert_folder(src, args.out, **_options(args))
        return 0 if summ["n"] and summ["failed"] == 0 else 1
    if not src.is_file():
        print(f"error: {args.path}: no such file or folder", file=sys.stderr)
        return 2
    try:
        res = run_mesh2cad(args.path, args.out, **_options(args))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if res.get("bodies_list"):
        for b in res["bodies_list"]:
            ex = b.get("exact_iou")
            print(f"body {b['body']}: {b['status']}" + (f", exact IoU {ex:.4f}" if isinstance(ex, (int, float)) else "")
                  + f", {b['ops']} operations -> {b['dir']}/")
    _print_one(res, args.path)
    return 0 if res["status"] != "failed" else 1


_cmd_mesh2cad = _cmd_convert  # M1 name


def _add_convert_args(p) -> None:
    p.add_argument("path", help="input mesh file (STL/OBJ/PLY/...) or a folder of them (batch)")
    p.add_argument("-o", "--out", default="cadflash_out/convert", help="output directory")
    p.add_argument("--res", default="auto",
                   help="voxel resolution: auto (default: from the part's thinnest wall, rerun higher when the "
                        "exact check disagrees) or an integer 32..160 (one pass)")
    p.add_argument("--no-step", action="store_true", help="do not write model.step (CadQuery is not imported)")
    p.add_argument("--no-cleanup", action="store_true", help="skip the clean-up pass (program as the loop left it)")
    p.add_argument("--min-feature", type=float, default=None, metavar="MM",
                   help="smallest feature size in mm (default max(0.4, 0.4%% of the diagonal); 0 keeps small features)")
    p.add_argument("--simplify-budget", type=float, default=1e-3, metavar="F",
                   help="exact IoU the clean-up may spend on removing small features (default 0.001)")
    p.add_argument("--body", choices=BODY_MODES + ("all",), default="whole", metavar="{whole,largest,each}",
                   help="multi-body files: whole (default: the whole file is one part, up to 8 bodies), largest "
                        "(the largest body only; the result is partial) or each (every body into its own "
                        "folder; 'all' is an alias)")
    p.add_argument("--time-budget", type=float, default=DEFAULT_TIME_BUDGET, metavar="SECONDS",
                   help="time limit from loading to summary.json, STEP excluded (default 20; 0 = none). The "
                        "search stops early and the finish stages are shortened; the outputs are always written")
    p.add_argument("--profile", default=None, metavar="FILE", help="personal profile from 'cadflash learn'")
    p.add_argument("--scale", type=float, default=1.0, metavar="F",
                   help="multiply the input coordinates (e.g. 25.4 for a file in inches)")
    p.add_argument("--max-steps", type=int, default=32)
    p.add_argument("--policy", default="search", help="policy name (default search; e.g. neural-stub)")
    p.add_argument("--iou-done", type=float, default=DEFAULT_IOU_DONE, help="stop when IoU reaches this")
    p.add_argument("--no-align", action="store_true", help="do not straighten the mesh (keep its pose)")
    p.add_argument("--beam", type=int, default=1, help="search beam width (default 1)")
    p.add_argument("--depth", type=int, default=2, help="search lookahead depth (default 2)")
    p.set_defaults(func=_cmd_convert)


def register(subparsers) -> None:
    import argparse

    p = subparsers.add_parser("convert", help="Track A: mesh (STL/OBJ/PLY) or a folder of meshes -> editable CAD "
                                              "program, STEP, STL, OpenSCAD")
    _add_convert_args(p)
    p = subparsers.add_parser("mesh2cad", help=argparse.SUPPRESS)  # M1 name, kept as an alias (decision 0032)
    _add_convert_args(p)
    for mod in ("cadflash.track_a.edit_cli", "cadflash.model.learn_cli"):
        try:
            import importlib

            reg = getattr(importlib.import_module(mod), "register", None)
        except ImportError:
            continue
        if reg is not None:
            try:
                reg(subparsers)
            except Exception as e:  # a broken optional command must not take the CLI down
                import sys

                print(f"warning: {mod}.register failed: {type(e).__name__}: {e}", file=sys.stderr)
