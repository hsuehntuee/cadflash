"""The closed loop: observe -> decide -> execute -> verify -> (revert) -> next."""
from __future__ import annotations

import time
import traceback

from .events import TraceWriter
from .timing import summarize

__all__ = ["run_loop"]


def _ms_since(t: float) -> float:
    return (time.perf_counter() - t) * 1000.0


def run_loop(env, policy, trace: TraceWriter, max_steps: int = 32, out_dir=None, tol: float = 1e-4) -> dict:
    """Run one episode and return the ``run.end`` data.

    Only this function emits events (tracks may add ``log`` events). A step whose
    execution fails or whose primary metric drops by more than ``tol`` is undone and
    banned; it still counts toward ``max_steps``.
    """
    times = {"observe_ms": [], "decide_ms": [], "exec_ms": [], "verify_ms": [], "total_ms": []}
    status = "max_steps"
    steps = 0
    error_msg = None

    obs = env.reset()
    start = dict(env.start_payload())
    start["policy"] = getattr(policy, "name", type(policy).__name__)
    start.setdefault("units", "mm")
    start.setdefault("input", {})
    start.setdefault("config", {})
    start.setdefault("target", {})
    start["config"] = dict(start["config"], max_steps=max_steps, tol=tol)
    trace.emit("run.start", start)

    try:
        t = time.perf_counter()
        m0 = env.metrics()
        trace.emit(
            "verify.metrics",
            {"metrics": m0.values, "delta": m0.delta, "error": m0.error_payload, "ms": _ms_since(t)},
        )
        for step in range(max_steps):
            t_step = time.perf_counter()
            decision = policy.decide(obs)
            obs_ms = float(decision.timings_ms.get("observe", 0.0))
            dec_ms = float(decision.timings_ms.get("decide", 0.0))
            chosen = decision.chosen
            action = chosen.action
            trace.emit("observe.scan", {"regions": decision.regions, "ms": obs_ms}, step)
            trace.emit("feature.detected", {"features": decision.features}, step)
            trace.emit(
                "decision.candidates",
                {"candidates": [c.to_dict() for c in decision.candidates], "ms": dec_ms},
                step,
            )
            trace.emit(
                "decision.chosen",
                {
                    "action": action.to_dict(),
                    "confidence": chosen.confidence,
                    "score": chosen.score,
                    "policy": chosen.meta.get("policy", start["policy"]),
                    "ms": dec_ms,
                    "label": decision.label or action.op,
                    "meta": chosen.meta,
                },
                step,
            )
            times["observe_ms"].append(obs_ms)
            times["decide_ms"].append(dec_ms)
            if action.op == "stop":
                times["exec_ms"].append(0.0)
                times["verify_ms"].append(0.0)
                times["total_ms"].append(_ms_since(t_step))
                status = "stopped"
                break
            steps += 1

            t = time.perf_counter()
            result = env.step(action)
            exec_ms = _ms_since(t)
            trace.emit(
                "exec.applied",
                {"action": action.to_dict(), "ok": bool(result.ok), "ms": exec_ms, "state": result.state_payload,
                 "info": result.info},
                step,
            )

            t = time.perf_counter()
            m = env.metrics()
            verify_ms = _ms_since(t)
            trace.emit(
                "verify.metrics",
                {"metrics": m.values, "delta": m.delta, "error": m.error_payload, "ms": verify_ms},
                step,
            )
            times["exec_ms"].append(exec_ms)
            times["verify_ms"].append(verify_ms)

            drop = float(m.delta.get(m.primary, 0.0))
            if not result.ok or drop < -tol:
                reason = "exec_failed" if not result.ok else f"{m.primary} dropped by {-drop:.4f}"
                env.undo()
                env.ban(action)
                trace.emit("exec.reverted", {"action": action.to_dict(), "reason": reason}, step)
                times["total_ms"].append(_ms_since(t_step))
                obs = env.observe()
                continue
            times["total_ms"].append(_ms_since(t_step))
            if env.done(m):
                status = "converged"
                break
            obs = env.observe()
    except Exception as e:  # keep the trace valid, report the failure in run.end
        status = "failed"
        error_msg = f"{type(e).__name__}: {e}"
        trace.emit("log", {"level": "error", "msg": error_msg + "\n" + traceback.format_exc(limit=6)})

    outputs = {}
    if out_dir is not None and status != "failed":
        try:
            outputs = env.finish(out_dir) or {}
        except Exception as e:
            error_msg = f"finish failed: {type(e).__name__}: {e}"
            trace.emit("log", {"level": "error", "msg": error_msg})
            status = "failed"
    try:
        final = env.metrics().values
    except Exception:
        final = {}
    data = {
        "status": status,
        "steps": steps,
        "metrics": final,
        "timing": {k: summarize(v) for k, v in times.items()},
        "program": [a.to_dict() for a in env.program()],
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    if error_msg:
        data["error"] = error_msg
    ev = trace.emit("run.end", data)
    return ev["data"]
