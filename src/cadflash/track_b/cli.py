"""Track B command line.

    python -m cadflash.track_b demo --seed 0 --out DIR
    python -m cadflash.track_b sketch2dxf IMAGE -o OUT [--mm-per-px F | --width-mm F] [--polyline]
                                          [--rectify auto|off] [--paper a4|a5|letter]
    python -m cadflash.track_b bench --seeds 4 --levels 0 1 2 [--json FILE]

``register(subparsers)`` adds ``sketch2dxf`` to another argparse CLI.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

LOOP_TOL = 0.003   # a step that lowers coverage - spurious by more than this is reverted
DEFAULT_MAX_STEPS = 200


def make_policy(name: str = "search"):
    if name in ("search", "fit", "fit_and_choose"):
        from .search_policy import FitAndChoosePolicy

        return FitAndChoosePolicy()
    raise ValueError(f"unknown policy {name!r} (available: search)")


class _LogTap:
    """Trace writer proxy: right after ``run.start`` it emits the environment's own log
    events (what rectification did, warnings), so they follow the schema's first event."""

    def __init__(self, tr, env):
        self._tr, self._env = tr, env

    def emit(self, typ, data, step=-1):
        ev = self._tr.emit(typ, data, step)
        if typ == "run.start":
            for w in getattr(self._env, "warnings", []):
                self._tr.emit("log", {"level": "warning", "msg": w})
            for lg in getattr(self._env, "logs", []):
                self._tr.emit("log", dict(lg))
        return ev

    def __getattr__(self, name):
        return getattr(self._tr, name)


def _run(env, policy, out_dir: Path, max_steps: int, run_id: str | None = None):
    from ._compat import TraceWriter, run_loop

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "trace.jsonl"
    with TraceWriter(trace_path, track="b", run_id=run_id) as tr:
        end = run_loop(env, policy, _LogTap(tr, env), max_steps=max_steps, out_dir=out_dir, tol=LOOP_TOL)
        events = list(tr.events)
    end = dict(end)
    end.setdefault("outputs", {})
    end["outputs"] = dict(end["outputs"], trace=str(trace_path))
    return end, events


def latency_summary(events: list[dict], preprocess_ms: float, rectify_ms: float = 0.0) -> dict:
    """Per-phase times of one run (ms). ``total_ms`` = rectify + preprocess + every loop step
    (scan/detect, decide, execute, verify and the trace events they emit); the per-step verify
    times are listed so a benchmark can report their median."""
    t = next(e for e in events if e["type"] == "run.end")["data"]["timing"]
    steps = [e for e in events if e["type"] == "exec.applied"]
    verify_steps = [e["data"]["ms"] for e in events if e["type"] == "verify.metrics" and e["step"] >= 0]
    return {
        "rectify_ms": rectify_ms, "preprocess_ms": preprocess_ms,
        "scan_detect_ms": t["observe_ms"]["sum"],
        "decide_ms_mean": t["decide_ms"]["mean"], "exec_ms_mean": t["exec_ms"]["mean"],
        "verify_ms_mean": t["verify_ms"]["mean"],
        "decide_ms_sum": t["decide_ms"]["sum"], "exec_ms_sum": t["exec_ms"]["sum"],
        "verify_ms_sum": t["verify_ms"]["sum"], "verify_ms_steps": [round(float(v), 3) for v in verify_steps],
        "loop_total_ms": t["total_ms"]["sum"], "steps": len(steps),
        "total_ms": rectify_ms + preprocess_ms + t["total_ms"]["sum"],
    }


def _audit(outputs: dict) -> dict | None:
    from .dxf_io import audit_dxf

    p = outputs.get("dxf")
    if not p or not Path(p).exists():
        return None
    try:
        return audit_dxf(p)
    except Exception as e:  # noqa: BLE001 - the audit must not fail a finished run
        return {"error": f"{type(e).__name__}: {e}"}


def step_table(events: list[dict]) -> str:
    rows = ["step  action                           conf   score   d_score  exec_ms verify_ms"]
    cur = {}
    for e in events:
        d, st = e["data"], e["step"]
        if e["type"] == "decision.chosen":
            cur = {"label": d["label"], "conf": d["confidence"]}
        elif e["type"] == "exec.applied":
            cur["exec"] = d["ms"]
        elif e["type"] == "verify.metrics" and st >= 0:
            rows.append(f"{st:4d}  {cur.get('label', '')[:32]:32s} {cur.get('conf', 0):5.2f} "
                        f"{d['metrics']['score']:7.4f} {d['delta']['score']:+8.4f} "
                        f"{cur.get('exec', 0):7.2f} {d['ms']:9.2f}")
        elif e["type"] == "exec.reverted":
            rows[-1] += "  REVERTED"
    return "\n".join(rows)


def run_demo(seed: int, out_dir, policy: str = "search", family: str | None = None, level: int = 1,
             size: int = 512, polyline: bool = False, max_steps: int = DEFAULT_MAX_STEPS,
             verbose: bool = False, rectify: str = "auto", sheet: str | None = None,
             baselines: bool = True) -> dict:
    """Generate a sample, run the closed loop, write part.dxf, program.json, overlay.png,
    input.png, trace.jsonl and summary.json into out_dir; return run.end data plus
    ground-truth metrics, baselines, latency and the DXF audit.

    ``sheet`` (a paper name) photographs the drawing on a sheet in perspective (generator
    option); the run then uses that paper size for rectification and scale."""
    import cv2

    from .env import SketchToDxfEnv
    from .generator import generate
    from .metrics import evaluate, part_diagonal

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample = generate(seed, family=family, level=level, size=size, sheet=sheet)
    ok, buf = cv2.imencode(".png", sample.image)
    buf.tofile(str(out / "input.png"))
    info = {"kind": "synthetic", "path": str(out / "input.png"), "family": sample.family, "seed": seed,
            "level": level}
    if sheet:
        info["sheet"] = sheet
    env = SketchToDxfEnv(sample.image, mm_per_px=None if sheet else sample.mm_per_px, polyline=polyline,
                         input_info=info, rectify=rectify, paper=sheet)
    end, events = _run(env, make_policy(policy), out, max_steps)
    end["outputs"]["input"] = str(out / "input.png")
    diag = part_diagonal(sample.entities)
    gt = evaluate(env.entities, sample.entities, diag)
    res = dict(end)
    res.update({"family": sample.family, "level": level, "seed": seed, "gt": gt,
                "latency": latency_summary(events, env.target.ms, env.rectify_ms),
                "rectify": env.rect_info, "dxf_audit": _audit(end["outputs"])})
    if baselines:
        from .baseline import potrace_available, run_hough_baseline, run_polyline_baseline

        res["baseline"] = run_polyline_baseline(env.target, env.s, sample.entities, diag)
        res["baseline_hough"] = run_hough_baseline(env.target, env.s, sample.entities, diag)
        res["potrace"] = "available (not scored)" if potrace_available() else "not installed: skipped"
    _write_summary(out, res)
    if verbose:
        print(step_table(events))
        print(summary_text(res))
    return res


def _write_summary(out: Path, res: dict) -> None:
    (out / "summary.json").write_text(json.dumps({k: v for k, v in res.items() if k != "program"}, indent=1,
                                                 default=float), encoding="utf-8")


def summary_text(res: dict) -> str:
    gt, lat, b = res.get("gt", {}), res["latency"], res.get("baseline", {})
    lines = [f"status={res['status']} steps={res['steps']} metrics: "
             + " ".join(f"{k}={v:.4f}" for k, v in res["metrics"].items() if k in ("coverage", "spurious", "score"))]
    if gt:
        lines.append(f"ground truth: F1={gt['f1']:.3f} (P={gt['precision']:.3f} R={gt['recall']:.3f}) "
                     f"entities={gt['entities']} vs gt={gt['gt_entities']} closed loops={gt['closed_loops']}/"
                     f"{gt['loops']} chamfer={gt['chamfer_mm']:.3f} mm")
    if b:
        lines.append(f"polyline baseline: entities={b['entities']} F1={b.get('gt_f1', float('nan')):.3f}")
    hb = res.get("baseline_hough") or {}
    if hb:
        lines.append(f"hough baseline: entities={hb['entities']} F1={hb.get('gt_f1', float('nan')):.3f}")
    rect = res.get("rectify") or {}
    if rect.get("applied"):
        sc = rect.get("mm_per_px")
        lines.append(f"rectified: {rect.get('paper') or 'sheet'} -> {rect['size'][0]}x{rect['size'][1]} px"
                     + (f", {sc:.5f} mm/px from the paper size" if sc else ""))
    au = res.get("dxf_audit") or {}
    if au and "error" not in au:
        lines.append(f"dxf audit: {au['entities']} layers={au['layers']} closed loops "
                     f"{au['closed_loops']}/{au['loops']}")
    lines.append(f"latency ms: rectify={lat.get('rectify_ms', 0.0):.1f} preprocess={lat['preprocess_ms']:.1f} "
                 f"scan+detect={lat['scan_detect_ms']:.1f} "
                 f"decide={lat['decide_ms_sum']:.1f} (mean {lat['decide_ms_mean']:.2f}/step) "
                 f"exec={lat['exec_ms_sum']:.1f} (mean {lat['exec_ms_mean']:.2f}) "
                 f"verify={lat['verify_ms_sum']:.1f} (mean {lat['verify_ms_mean']:.2f}) "
                 f"total={lat['total_ms']:.1f}")
    lines.append("outputs: " + ", ".join(f"{k}={v}" for k, v in res.get("outputs", {}).items()))
    return "\n".join(lines)


def sketch2dxf(image, out, mm_per_px=None, width_mm=None, polyline=False, max_steps=DEFAULT_MAX_STEPS,
               policy="search", verbose=True, rectify="auto", paper=None) -> dict:
    """Photo or sketch (path or array) -> DXF. Writes <name>.dxf, program.json, overlay.png,
    trace.jsonl and summary.json (with the DXF audit) into the output directory."""
    from .env import SketchToDxfEnv
    from .preprocess import load_image

    out = Path(out)
    if out.suffix.lower() == ".dxf":
        out_dir, name = out.parent, out.stem
    else:
        out_dir, name = out, "part"
    if isinstance(image, np.ndarray):
        img, src = image, "<array>"
    else:
        img, src = load_image(image), str(image)
    env = SketchToDxfEnv(img, mm_per_px=mm_per_px, width_mm=width_mm, polyline=polyline, name=name,
                         input_info={"kind": "image", "path": src}, rectify=rectify, paper=paper)
    end, events = _run(env, make_policy(policy), out_dir, max_steps)
    res = dict(end, latency=latency_summary(events, env.target.ms, env.rectify_ms), rectify=env.rect_info,
               dxf_audit=_audit(end["outputs"]))
    _write_summary(Path(out_dir), res)
    if verbose:
        for w in env.warnings:
            print("warning:", w)
        print(step_table(events))
        print(summary_text(res))
    return res


def bench(seeds=4, levels=(0, 1, 2), families=None, size=512, out_dir=None, seed0: int = 0,
          keep: bool = False) -> dict:
    """F1 per family and level on fixed seeds seed0..seed0+seeds-1, with the polyline and
    Hough baselines and per-phase latency. Run directories go to a temporary folder that is
    deleted afterwards unless ``out_dir`` is given or ``keep``."""
    import platform
    import shutil
    import tempfile
    from datetime import datetime

    from .baseline import potrace_available
    from .generator import FAMILIES

    fams = families or FAMILIES
    rows = []
    tmp = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="cadflash_b_bench_"))
    for lv in levels:
        for f in fams:
            for sd in range(seed0, seed0 + seeds):
                r = run_demo(sd, tmp / f"{f}_l{lv}_s{sd}", family=f, level=lv, size=size)
                g, b, h = r["gt"], r["baseline"], r["baseline_hough"]
                rows.append({"family": f, "level": lv, "seed": sd, "f1": g["f1"], "precision": g["precision"],
                             "recall": g["recall"], "closed": g["closed_loop_rate"], "n": g["entities"],
                             "n_gt": g["gt_entities"], "n_base": b["entities"], "f1_base": b["gt_f1"],
                             "n_hough": h["entities"], "f1_hough": h["gt_f1"], "status": r["status"],
                             "chamfer": g["chamfer_mm"], "dxf_all_closed": (r.get("dxf_audit") or {}).get("all_closed"),
                             **r["latency"]})
    if not out_dir and not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    meta = {"date": datetime.now().isoformat(timespec="seconds"), "machine": platform.platform(),
            "processor": platform.processor(), "python": platform.python_version(),
            "seeds": [seed0, seed0 + seeds - 1], "levels": list(levels), "families": list(fams), "size": size,
            "potrace": "available" if potrace_available() else "not installed: Potrace baseline skipped"}
    try:
        import subprocess

        meta["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                            timeout=10, cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:  # noqa: BLE001
        meta["git_commit"] = None
    return {"rows": rows, "dir": str(tmp), "meta": meta, "summary": bench_summary(rows)}


def bench_summary(rows) -> dict:
    """Per level: means of F1 / precision / recall / closed-loop rate / baselines, entity
    counts, and median / p90 of total_ms plus per-phase medians and the median per-step
    verify time."""
    import numpy as np

    out = {}
    for lv in sorted({r["level"] for r in rows}):
        rr = [r for r in rows if r["level"] == lv]
        tot = np.array([r["total_ms"] for r in rr])
        vsteps = [v for r in rr for v in r.get("verify_ms_steps", [])]
        out[str(lv)] = {
            "n": len(rr),
            "f1": float(np.mean([r["f1"] for r in rr])),
            "precision": float(np.mean([r["precision"] for r in rr])) if "precision" in rr[0] else None,
            "recall": float(np.mean([r["recall"] for r in rr])) if "recall" in rr[0] else None,
            "closed_loop_rate": float(np.mean([r["closed"] for r in rr])),
            "entities": float(np.mean([r["n"] for r in rr])), "gt_entities": float(np.mean([r["n_gt"] for r in rr])),
            "polyline_f1": float(np.mean([r["f1_base"] for r in rr])),
            "hough_f1": float(np.mean([r["f1_hough"] for r in rr])) if "f1_hough" in rr[0] else None,
            "total_ms_median": float(np.median(tot)), "total_ms_p90": float(np.percentile(tot, 90)),
            "total_ms_mean": float(np.mean(tot)),
            "phase_ms_median": {k: float(np.median([r.get(k, 0.0) for r in rr]))
                                for k in ("rectify_ms", "preprocess_ms", "scan_detect_ms", "decide_ms_sum",
                                          "exec_ms_sum", "verify_ms_sum")},
            "verify_ms_per_step_median": float(np.median(vsteps)) if vsteps else None,
            "steps_median": float(np.median([r["steps"] for r in rr])),
        }
    return out


def _fmt_bench(rows) -> str:
    import numpy as np

    has_h = "f1_hough" in rows[0]
    out = ["level family                      F1    closed  ents/gt  poly_F1 hough_F1  total_ms(med)"]

    def line(lv, name, rr):
        h = f"{np.mean([r['f1_hough'] for r in rr]):8.3f}" if has_h else "       -"
        return (f"{lv:5d} {name:26s} {np.mean([r['f1'] for r in rr]):6.3f} {np.mean([r['closed'] for r in rr]):6.2f}"
                f"  {np.mean([r['n'] for r in rr]):4.1f}/{np.mean([r['n_gt'] for r in rr]):4.1f}"
                f"  {np.mean([r['f1_base'] for r in rr]):7.3f} {h}  {np.median([r['total_ms'] for r in rr]):8.1f}")

    for lv in sorted({r["level"] for r in rows}):
        for f in dict.fromkeys(r["family"] for r in rows):
            rr = [r for r in rows if r["level"] == lv and r["family"] == f]
            if rr:
                out.append(line(lv, f, rr))
        out.append(line(lv, "ALL", [r for r in rows if r["level"] == lv]))
    return "\n".join(out)


# ------------------------------------------------------------------ argparse

def _add_sketch2dxf(sub):
    p = sub.add_parser("sketch2dxf", help="photo or sketch of a flat part -> clean DXF")
    p.add_argument("image")
    p.add_argument("-o", "--out", required=True, help="output .dxf path or directory")
    p.add_argument("--mm-per-px", type=float, default=None)
    p.add_argument("--width-mm", type=float, default=None, help="real width of the part (sets the scale)")
    p.add_argument("--polyline", action="store_true", help="one closed LWPOLYLINE per loop (for nestcut)")
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    p.add_argument("--policy", default="search")
    p.add_argument("--rectify", choices=("auto", "off"), default="auto",
                   help="auto: find a paper sheet seen in perspective and warp it flat first (default)")
    p.add_argument("--paper", choices=("a4", "a5", "letter"), default=None,
                   help="paper size of the sheet: sets the scale (mm per px) after rectification")
    p.set_defaults(func=_cmd_sketch2dxf)
    return p


def register(subparsers):
    """Add the ``sketch2dxf`` command to another argparse CLI (``args.func(args)`` runs it)."""
    return _add_sketch2dxf(subparsers)


def _cmd_sketch2dxf(a) -> int:
    res = sketch2dxf(a.image, a.out, a.mm_per_px, a.width_mm, a.polyline, a.max_steps, a.policy,
                     rectify=getattr(a, "rectify", "auto"), paper=getattr(a, "paper", None))
    return 0 if res["status"] != "failed" else 1


def _cmd_demo(a) -> int:
    t = time.perf_counter()
    res = run_demo(a.seed, a.out, a.policy, a.family, a.level, a.size, a.polyline, a.max_steps, verbose=True,
                   rectify=a.rectify, sheet=a.sheet)
    print(f"wall time incl. generation and file output: {(time.perf_counter() - t) * 1000:.0f} ms")
    return 0 if res["status"] != "failed" else 1


def _cmd_bench(a) -> int:
    r = bench(a.seeds, tuple(a.levels), a.families, a.size, a.out, seed0=a.seed0)
    print(_fmt_bench(r["rows"]))
    print(f"potrace baseline: {r['meta']['potrace']}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cadflash.track_b", description="cadflash Track B: sketch -> DXF")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add_sketch2dxf(sub)
    d = sub.add_parser("demo", help="generate a synthetic sketch and rebuild it")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", default="out/demo_b")
    d.add_argument("--family", default=None)
    d.add_argument("--level", type=int, default=1)
    d.add_argument("--size", type=int, default=512)
    d.add_argument("--policy", default="search")
    d.add_argument("--polyline", action="store_true")
    d.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    d.add_argument("--rectify", choices=("auto", "off"), default="auto")
    d.add_argument("--sheet", choices=("a4", "a5", "letter"), default=None,
                   help="photograph the drawing on a paper sheet in perspective (and rectify it)")
    d.set_defaults(func=_cmd_demo)
    b = sub.add_parser("bench", help="F1 per family and degradation level")
    b.add_argument("--seeds", type=int, default=4)
    b.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2])
    b.add_argument("--families", nargs="+", default=None)
    b.add_argument("--size", type=int, default=512)
    b.add_argument("--out", default=None)
    b.add_argument("--json", default=None)
    b.add_argument("--seed0", type=int, default=0, help="first seed (report on 0, develop on >= 100)")
    b.set_defaults(func=_cmd_bench)
    a = ap.parse_args(argv)
    return int(a.func(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
