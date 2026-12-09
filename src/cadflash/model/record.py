"""Record what the search does at every decision: which candidates it verified, how long each
verification took, which one it chose, and the observation it decided on.

This is the measuring instrument of the oracle study (``cadflash.model.oracle``), of the gate
(``cadflash.model.gate``) and the data source of the candidate ranker (``cadflash.model.dataset``).
It never changes a decision:

- :func:`RecordingPolicy` subclasses the search policy. It times every call of the policy's
  one-candidate verification step (``_measure``) during a decision, and tags the verified
  candidate's ``meta`` with a private id that travels with it through refinement, the exact
  judge and the lookahead (every later stage copies ``meta``), so the candidate the search finally
  chose is traced back to the verified candidate it came from. The exact re-scoring
  (``_exact_choice``) and each exact landing (``_land``) are timed too. The id is removed again
  before the decision is returned. Verification inside lookahead rollouts is not recorded.
- With ``pool=True`` the recorder also passes a *recorder ranker* through the policy's ranker
  hook (contract K7, ``GreedyResidualPolicy(ranker=...)``): it sees every candidate the policy
  would score, verified or not, and returns their priors (or the scores of ``ranker=`` when one is
  given), so the full candidate list of each decision is recorded. That runs the search in its K7
  regime (verification in prior order, ``verify_chunk`` at a time), the regime a learned ranker
  runs in.
- When the installed policy has no ``_measure`` method, the recorder falls back to the candidates
  every ``Decision`` carries (``meta["verified_gain"]``) and records no per-candidate times.

``run_episode(mesh_or_path, ...)`` drives the env directly (load, align, voxelize, hints, loop;
no export) and returns one :class:`EpisodeRecord`. numpy/stdlib plus the Track A modules; torch
is never imported.
"""
from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field

import numpy as np

__all__ = ["RecordingPolicy", "EpisodeRecord", "DecisionRecord", "run_episode", "policy_accepts",
           "obs_summary", "action_key"]

_RID = "_cadflash_rec_id"


def _now() -> float:
    return time.perf_counter()


def action_key(action) -> str:
    return action.key()


def obs_summary(obs) -> dict:
    """The few numbers of an observation the ranker features use (cheap: counts and a bbox)."""
    from .ranker import obs_context

    return obs_context(obs)


@dataclass
class DecisionRecord:
    step: int
    stage: str  # "add/cut", "fillet", "stop"
    obs: dict  # obs_summary
    candidates: list  # verified add/cut candidates in verification order:
    #                   {"action", "meta", "gain", "verify_ms", "src"} (src: key of the pool candidate)
    chosen: int | None  # index into candidates of the verified candidate the chosen action came from
    verify_ms: float  # time spent verifying add/cut candidates (sum over ``candidates``)
    fillet_verify_ms: float  # time spent verifying fillet candidates (fillet stage only)
    fillet_chosen_ms: float  # verification time of the chosen fillet (0 if none)
    decide_ms: float
    observe_ms: float
    source: str = "verify"  # "verify" (all verified candidates) or "decision" (top-k of the Decision)
    pool: list | None = None  # every candidate the ranker hook saw: {"action", "meta", "gain"} (gain NaN
    #                           when not verified); None when not recorded through the hook
    pool_chosen: int | None = None  # index into pool of the chosen candidate's origin
    rank_ms: float = 0.0  # time of the ranker call (the recorder's or the user's)
    exact_ms: float = 0.0  # time of the exact re-scoring of the leading candidates (``_exact_choice``)
    exact_chosen_ms: float = 0.0  # the part of ``exact_ms`` spent landing the chosen candidate


@dataclass
class EpisodeRecord:
    decisions: list
    status: str
    steps: int
    iou: float  # voxel IoU at the end of the loop
    program: list  # Actions
    timings: dict  # load_ms, align_ms, voxelize_ms, hints_ms, loop_ms, end_to_end_ms
    env: object = field(default=None, repr=False)


def _base_policy_class():
    from ..track_a.search_policy import GreedyResidualPolicy

    return GreedyResidualPolicy


def policy_accepts(name: str) -> bool:
    """Whether the installed search policy's constructor accepts keyword ``name`` (e.g. ``ranker``)."""
    try:
        return name in inspect.signature(_base_policy_class().__init__).parameters
    except (TypeError, ValueError):
        return False


class _TimedEvaluator:
    """Proxy around a GainEvaluator that times each verification call."""

    def __init__(self, ev, log: list):
        self._ev = ev
        self._log = log

    def detail_counts(self, action):
        t = _now()
        r = self._ev.detail_counts(action)
        self._log.append((action_key(action), (_now() - t) * 1000.0))
        return r

    def __getattr__(self, name):
        return getattr(self._ev, name)


def _make_recording_class():
    Base = _base_policy_class()
    has_measure = callable(getattr(Base, "_measure", None))
    takes_ranker = policy_accepts("ranker")

    class _RecordingPolicy(Base):
        """The search policy plus a per-decision record in ``self.records``."""

        name = getattr(Base, "name", "search")

        def __init__(self, *a, pool: bool = False, **kw):
            user = kw.pop("ranker", None)
            self._user_ranker = user
            self.pool = bool((pool or user is not None) and takes_ranker)
            if self.pool:
                kw["ranker"] = self._hook
            elif user is not None:
                kw["ranker"] = user
            super().__init__(*a, **kw)
            self.records: list[DecisionRecord] = []
            self._cur: dict | None = None
            self._depth = 0  # > 0 inside a lookahead rollout
            self._measuring = False

        # --- K7 hook: sees the full candidate list, returns the priors (or the user's scores)
        def _hook(self, obs, cands):
            t = _now()
            if self._user_ranker is not None:
                scores = [float(s) for s in self._user_ranker(obs, cands)]
            else:
                scores = [float((c.meta or {}).get("prior", c.score)) for c in cands]
            ms = (_now() - t) * 1000.0
            cur = self._cur
            if cur is not None and self._depth == 0:
                cur["rank_ms"] += ms
                if "pool" not in cur:
                    cur["pool"] = [{"action": c.action, "meta": dict(c.meta or {})} for c in cands]
            return scores

        def _recording(self) -> bool:
            return self._cur is not None and self._depth == 0

        def _measure(self, ev, item):
            if not (self._measuring and self._recording()):
                return super()._measure(ev, item)
            t = _now()
            out = super()._measure(ev, item)
            ms = (_now() - t) * 1000.0
            c = out[0]
            cur = self._cur
            rid = len(cur["measured"])
            meta = dict(c.meta)
            c.meta[_RID] = rid
            try:
                src = (item[4] or {}).get("twin") or action_key(item[1])
            except Exception:
                src = action_key(c.action)
            cur["measured"].append({"action": c.action, "meta": meta, "gain": float(c.score), "verify_ms": ms,
                                    "src": src})
            return out

        def _verify(self, *a, **kw):
            if not self._recording():
                return super()._verify(*a, **kw)
            self._measuring = True
            try:
                return super()._verify(*a, **kw)
            finally:
                self._measuring = False

        def _rollout(self, *a, **kw):
            self._depth += 1
            try:
                return super()._rollout(*a, **kw)
            finally:
                self._depth -= 1

        def _exact_choice(self, *a, **kw):
            if not self._recording():
                return super()._exact_choice(*a, **kw)
            t = _now()
            try:
                return super()._exact_choice(*a, **kw)
            finally:
                self._cur["exact_ms"] += (_now() - t) * 1000.0

        def _land(self, *a, **kw):
            if not self._recording():
                return super()._land(*a, **kw)
            cand = a[3] if len(a) >= 4 else kw.get("cand")
            rid = (getattr(cand, "meta", None) or {}).get(_RID)
            t = _now()
            try:
                return super()._land(*a, **kw)
            finally:
                land = self._cur.setdefault("land_ms", {})
                land[rid] = land.get(rid, 0.0) + (_now() - t) * 1000.0

        def _fillet_candidates(self, *a, **kw):
            cur = self._cur
            if not self._recording() or "fillet_ms" in cur:
                return super()._fillet_candidates(*a, **kw)
            log: list = []
            a = list(a)
            if len(a) >= 2:
                a[1] = _TimedEvaluator(a[1], log)
            elif "ev" in kw:
                kw["ev"] = _TimedEvaluator(kw["ev"], log)
            t = _now()
            try:
                return super()._fillet_candidates(*a, **kw)
            finally:
                cur["fillet_ms"] = (_now() - t) * 1000.0
                cur["fillet_log"] = log

        def decide(self, obs):
            self._cur = {"measured": [], "rank_ms": 0.0, "exact_ms": 0.0}
            try:
                d = super().decide(obs)
            finally:
                cur, self._cur = self._cur, None
            try:
                rec = _decision_record(obs, d, cur) if has_measure else _fallback_record(obs, d)
                self.records.append(rec)
            except Exception:  # recording must never break the run
                pass
            for c in [d.chosen] + list(d.candidates):
                if c.meta:
                    c.meta.pop(_RID, None)
            return d

    return _RecordingPolicy


_REC_CLS = None


def RecordingPolicy(**kw):  # noqa: N802 - a factory that looks like a class
    """A search policy (``GreedyResidualPolicy(**kw)``) that records its decisions; ``pool=True``
    records the full candidate list through the ranker hook, ``ranker=`` is passed through it."""
    global _REC_CLS
    if _REC_CLS is None:
        _REC_CLS = _make_recording_class()
    return _REC_CLS(**kw)


def _stage(d) -> str:
    if d.chosen.action.op == "stop":
        return "stop"
    return str(d.chosen.meta.get("stage", "add/cut"))


def _decision_record(obs, d, cur: dict) -> DecisionRecord:
    stage = _stage(d)
    osum = obs_summary(obs)
    measured = cur["measured"]
    cands = [m for m in measured if m["action"].op != "fillet"]
    rid = d.chosen.meta.get(_RID) if d.chosen.meta else None
    chosen = None
    if stage == "add/cut" and rid is not None and 0 <= rid < len(measured):
        src = measured[rid]
        chosen = next((i for i, c in enumerate(cands) if c is src), None)
    fil_chosen = 0.0
    if stage == "fillet" and d.chosen.action.op == "fillet":
        ck = action_key(d.chosen.action)
        fil_chosen = sum(ms for k, ms in cur.get("fillet_log", []) if k == ck)
    rec = DecisionRecord(int(osum["step"]), stage, osum, cands, chosen,
                         float(sum(c["verify_ms"] for c in cands)), float(cur.get("fillet_ms", 0.0)), fil_chosen,
                         float(d.timings_ms.get("decide", 0.0)), float(d.timings_ms.get("observe", 0.0)), "verify",
                         rank_ms=float(cur["rank_ms"]), exact_ms=float(cur["exact_ms"]),
                         exact_chosen_ms=float(cur.get("land_ms", {}).get(rid, 0.0)) if chosen is not None else 0.0)
    if "pool" in cur:
        gains: dict = {}
        for c in cands:
            if c["src"] == action_key(c["action"]):  # the raw candidate itself (not a snapped twin)
                gains[c["src"]] = c["gain"]
        pool = []
        index = {}
        for p in cur["pool"]:
            k = action_key(p["action"])
            index.setdefault(k, len(pool))
            pool.append({"action": p["action"], "meta": p["meta"], "gain": gains.get(k, math.nan)})
        rec.pool = pool
        if chosen is not None:
            rec.pool_chosen = index.get(cands[chosen]["src"])
    return rec


def _fallback_record(obs, d) -> DecisionRecord:
    """The top-k candidates of the Decision (verified gains, no per-candidate times)."""
    stage = _stage(d)
    osum = obs_summary(obs)
    cands = []
    chosen = None
    for c in d.candidates:
        if c.action.op in ("stop", "fillet"):
            continue
        m = {k: v for k, v in (c.meta or {}).items() if k != _RID}
        if "prior" not in m:
            continue
        g = float(m.get("gain_before_refine", m.get("verified_gain", c.score)))
        cands.append({"action": c.action, "meta": m, "gain": g, "verify_ms": math.nan,
                      "src": action_key(c.action)})
        if c is d.chosen and stage == "add/cut":
            chosen = len(cands) - 1
    return DecisionRecord(int(osum["step"]), stage, osum, cands, chosen, math.nan, math.nan, math.nan,
                          float(d.timings_ms.get("decide", 0.0)), float(d.timings_ms.get("observe", 0.0)),
                          "decision")


def run_episode(mesh, *, res: int = 64, max_steps: int = 32, iou_done: float | None = None, align: bool = True,
                policy=None, policy_kw: dict | None = None, record: bool = True, pool: bool = False) -> EpisodeRecord:
    """Run the search on one mesh (a ``trimesh.Trimesh`` or a file path) without export.

    ``policy``: a ready policy object (then nothing is recorded unless it is a RecordingPolicy);
    otherwise a :func:`RecordingPolicy` (``record=True``; ``pool`` as there) or a plain search
    policy is built from ``policy_kw``. ``timings["end_to_end_ms"]`` = load + align + voxelize +
    hints + loop."""
    from ..core.events import TraceWriter
    from ..core.loop import run_loop
    from ..track_a.cli import DEFAULT_IOU_DONE
    from ..track_a.env import MeshToCadEnv

    iou_done = DEFAULT_IOU_DONE if iou_done is None else iou_done
    if policy is None:
        kw = dict(policy_kw or {})
        if record:
            policy = RecordingPolicy(pool=pool, **kw)
        else:
            from ..track_a.cli import make_policy

            policy = make_policy("search", **kw)
    env = MeshToCadEnv.from_mesh(mesh, res=res, align=align, iou_done=iou_done)
    tw = TraceWriter(None, track="a")
    env.log = lambda level, msg: None
    t = _now()
    res_d = run_loop(env, policy, tw, max_steps=max_steps, out_dir=None)
    loop_ms = (_now() - t) * 1000.0
    tm = env.input_info["timings"]
    timings = {"load_ms": float(tm["load_ms"] + tm.get("repair_ms", 0.0)), "align_ms": float(tm["align_ms"]),
               "voxelize_ms": float(tm["voxelize_ms"]), "hints_ms": float(tm.get("hints_ms", 0.0)),
               "loop_ms": loop_ms}
    timings["end_to_end_ms"] = sum(timings.values())
    return EpisodeRecord(list(getattr(policy, "records", [])), str(res_d.get("status")), int(res_d.get("steps", 0)),
                         float((res_d.get("metrics") or {}).get("iou", 0.0)), env.program(), timings, env)
