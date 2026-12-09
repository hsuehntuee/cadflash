"""Gate measurement of the personal layers (decision 0028): is median end-to-end time at least 15%
lower at equal success?

Every part runs through the whole pipeline (``track_a.cli.run_mesh2cad``, STEP export off, in this
process) once per arm:

- ``search``: the default search (``make_policy("search")``);
- ``search_again``: the same, a second time (the timing noise between two identical runs);
- ``prior_k7``: ``make_policy("search", ranker=prior_ranker)``: the K7 regime (verification in
  descending score, ``verify_chunk`` at a time, early stop) with the prior itself as the score, so
  the effect of the regime is separated from the effect of the learned scores;
- ``ranker``: ``make_policy("search", ranker=load_ranker(path))`` (contract K7);
- ``profile`` (with ``--profile``): the default search with a personal profile (contract K8).

The arms run back to back on each part, in an order that alternates from part to part. Success is
the pipeline's own status ``converged`` (exact IoU >= 0.97). Per variant the report gives the
success count, the median number of operations, the median loop time and the median end-to-end
time (``total_ms``: load to export, STEP excluded) of every arm, the saving of each arm against
``search`` as a share of the ``search`` median, and whether the gate is met: saving >= 15% and no
fewer successes, on every variant.

Rows are appended to ``<json>.rows.jsonl`` as they are measured and the work runs in a child
process per variant: a native crash in one part is recorded as that part's failure and the run
resumes after it.

Usage::

    python -m cadflash.model.gate --ranker cadflash_out/model/ranker_base.npz \\
        --profile cadflash_out/model/profile_gen20.json --seeds 8 --json cadflash_out/bench/gate_m2.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .oracle import real_dev_files

__all__ = ["GATE", "summarize", "gate_met", "run_part", "main"]

GATE = 0.15
ARMS = ("search", "search_again", "prior_k7", "ranker", "profile")


def _med(xs):
    xs = [float(x) for x in xs if x is not None and x == x]
    return round(float(statistics.median(xs)), 3) if xs else None


def _variants(seeds: int, real: bool):
    """``[(variant, [(part name, source)])]``: the six families x seeds 0..seeds-1, clean and noisy
    (meshes from ``track_a.meshgen``), and the real dev files."""
    from ..track_a.generator import FAMILIES

    out = [(f"generated_{v}", [(f"{fam}_s{s}_{v}", ("gen", (fam, s, v))) for s in range(seeds) for fam in FAMILIES])
           for v in ("clean", "noisy")]
    if real:
        files = real_dev_files()
        if files:
            out.append(("real_dev", [(f.stem, ("file", str(f))) for f in files]))
    return out


def _mesh_path(src, tmp: Path) -> str:
    kind, ref = src
    if kind == "file":
        return ref
    from ..track_a.meshgen import make_mesh_sample

    fam, s, v = ref
    p = tmp / f"{fam}_s{s}_{v}.stl"
    if not p.is_file():
        make_mesh_sample(int(s), fam, v).mesh.export(str(p))
    return str(p)


def run_part(path: str, arm: str, out_dir: Path, ranker=None, profile=None) -> dict:
    """One pipeline run of ``arm``; returns ``{success, status, exact_iou, ops, loop_ms, total_ms}``."""
    from ..track_a.cli import make_policy, run_mesh2cad

    kw = {"step": False}
    if arm == "ranker":
        policy = make_policy("search", ranker=ranker)
    elif arm == "prior_k7":
        from .ranker import prior_ranker

        policy = make_policy("search", ranker=prior_ranker)
    else:
        policy = make_policy("search")
    if arm == "profile":
        kw["profile"] = profile
    r = run_mesh2cad(path, str(out_dir), policy=policy, **kw)
    return {"success": r.get("status") == "converged", "status": r.get("status"), "exact_iou": r.get("exact_iou"),
            "ops": len(r.get("program") or []), "loop_ms": r.get("loop_ms"), "total_ms": r.get("total_ms")}


def summarize(rows: list, arms) -> dict:
    s = {"n_parts": len(rows)}
    for arm in arms:
        rs = [r[arm] for r in rows if arm in r]
        s[arm] = {"success": sum(bool(x.get("success")) for x in rs),
                  "ops_median": _med(x.get("ops") for x in rs),
                  "loop_ms_median": _med(x.get("loop_ms") for x in rs),
                  "end_to_end_ms_median": _med(x.get("total_ms") for x in rs)}
    base = s.get("search", {}).get("end_to_end_ms_median")
    for arm in arms:
        if arm == "search" or arm not in s:
            continue
        v = s[arm]["end_to_end_ms_median"]
        s[arm]["saving_share"] = round((base - v) / base, 4) if base and v is not None else None
        s[arm]["equal_success"] = s[arm]["success"] >= s["search"]["success"]
        s[arm]["gate_met"] = bool(s[arm]["equal_success"] and (s[arm]["saving_share"] or 0.0) >= GATE)
    return s


def gate_met(variants: dict, arm: str):
    vs = [v[arm] for v in variants.values() if arm in v]
    return bool(vs) and all(x["gate_met"] for x in vs)


def _worker(a) -> int:
    """Measure the parts of one variant not yet in the rows file (child process)."""
    from .ranker import load_ranker

    ranker = load_ranker(a.ranker) if a.ranker else None
    rows_path = Path(a.rows)
    done = set()
    if rows_path.is_file():
        for ln in rows_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("variant") == a.variant:
                    done.add(r["name"])
    items = dict(_variants(a.seeds, a.variant == "real_dev"))[a.variant]
    arms = [x for x in ARMS if x not in ("ranker", "prior_k7") or ranker is not None]
    arms = [x for x in arms if x != "profile" or a.profile]
    with tempfile.TemporaryDirectory(prefix="cadflash_gate_") as tmp:
        tmp = Path(tmp)
        warm = _mesh_path(("gen", ("flange", 999, "clean")), tmp)  # first-call costs belong to no part
        for arm in arms:
            run_part(warm, arm, tmp / f"warm_{arm}", ranker, a.profile)
        for i, (name, src) in enumerate(items):
            if name in done:
                continue
            # mark the part as started: a native crash leaves this line and the parent skips the part
            with open(rows_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"variant": a.variant, "name": name, "started": True}) + "\n")
            path = _mesh_path(src, tmp)
            order = arms if i % 2 == 0 else arms[::-1]
            row = {"variant": a.variant, "name": name}
            for arm in order:
                try:
                    row[arm] = run_part(path, arm, tmp / f"{i}_{arm}", ranker, a.profile)
                except Exception as e:
                    row[arm] = {"success": False, "status": "error", "error": f"{type(e).__name__}: {e}"}
            with open(rows_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"  {name}: " + ", ".join(f"{k} {row[k].get('status')} {row[k].get('total_ms') or 0:.0f} ms"
                                           for k in arms), flush=True)
    return 0


def _read_rows(path: Path) -> dict:
    """``{variant: {name: row}}``; a part that started and never finished is a crash."""
    out: dict = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        v = out.setdefault(r["variant"], {})
        if r.get("started"):
            v.setdefault(r["name"], {"variant": r["variant"], "name": r["name"], "crashed": True})
        else:
            v[r["name"]] = r
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cadflash.model.gate", description="ranker and profile gate (0028)")
    ap.add_argument("--ranker", default=None, help="ranker weights (.npz)")
    ap.add_argument("--profile", default=None, help="profile (.json) for the profile arm")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--json", required=True)
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--rows", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        a.variant = a.worker
        return _worker(a)
    out_p = Path(a.json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows_p = out_p.with_suffix(".rows.jsonl")
    variants = _variants(a.seeds, not a.no_real)
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.perf_counter()
    for name, items in variants:
        print(f"{name}: {len(items)} parts", flush=True)
        for _attempt in range(len(items) + 1):
            cmd = [sys.executable, "-m", "cadflash.model.gate", "--worker", name, "--rows", str(rows_p),
                   "--seeds", str(a.seeds), "--json", str(out_p)]
            if a.ranker:
                cmd += ["--ranker", a.ranker]
            if a.profile:
                cmd += ["--profile", a.profile]
            rc = subprocess.run(cmd, env=env).returncode
            got = _read_rows(rows_p).get(name, {})
            if rc == 0 or len(got) >= len(items):
                break
            print(f"  worker exited with {rc}; resuming after the part that crashed", flush=True)
    arms = [x for x in ARMS if (x not in ("ranker", "prior_k7") or a.ranker) and (x != "profile" or a.profile)]
    allrows = _read_rows(rows_p)
    rep = {"version": 1, "gate": GATE, "ranker": Path(a.ranker).name if a.ranker else None,
           "profile": Path(a.profile).name if a.profile else None, "arms": arms,
           "end_to_end": "run_mesh2cad total_ms (load to export, STEP off)", "variants": {}, "crashed": {},
           "parts": {}, "wall_s": round(time.perf_counter() - t0, 1)}
    for name, _items in variants:
        rows = list(allrows.get(name, {}).values())
        ok = [r for r in rows if not r.get("crashed")]
        rep["crashed"][name] = [r["name"] for r in rows if r.get("crashed")]
        rep["variants"][name] = summarize(ok, arms)
        rep["parts"][name] = rows
        print(f"{name}: " + json.dumps(rep["variants"][name]))
    for arm in arms:
        if arm != "search":
            rep[f"gate_met_{arm}"] = gate_met(rep["variants"], arm)
            print(f"gate ({arm}): {'met' if rep[f'gate_met_{arm}'] else 'not met'}")
    out_p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
