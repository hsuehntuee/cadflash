"""Oracle study (decisions 0019 and 0028): how much time could a perfect candidate ranker save?

For every part the default search (``GreedyResidualPolicy()``, no ranker) runs once with a
:class:`cadflash.model.record.RecordingPolicy`, which times the voxel verification of every
candidate (``_measure``), every exact landing of a candidate (``_land``) and the fillet stage.
Per part:

- ``loop_ms``: the closed loop (``run_loop``, in-memory trace);
- ``end_to_end_ms``: load + align + voxelize + hints + loop (export excluded: it does not depend
  on the ranker);
- ``verify_ms``: time spent verifying candidates in voxels (add/cut and fillet);
- ``wasted_verify_ms``: the part of it spent on candidates that were not chosen (all of it on a
  decision that stops);
- ``chosen_rank``: the rank of the chosen candidate in the prior order among the verified
  candidates (1 = the prior's first);
- ``oracle_end_to_end_ms``: ``end_to_end_ms - wasted_verify_ms``, i.e. a perfect ranker that
  verifies only the chosen candidate at every step. This is what a ranker in the K7 hook can
  reach: the hook orders voxel verification;
- ``exact_ms`` / ``wasted_exact_ms``: time of the exact re-scoring of the leading candidates
  (``_exact_choice``) and the part of it not spent on the chosen candidate; the
  ``oracle_exact_end_to_end_ms`` bound removes that too (a ranker would have to replace the
  exact judge's choice to get it, which the K7 hook does not allow);
- ``k7_oracle_end_to_end_ms``: the perfect ranker under contract K7 (an estimate: it verifies a
  chunk of ``verify_chunk`` candidates, the chosen one first and the others at their measured mean
  cost; a decision without an add/cut choice verifies everything).

Usage::

    python -m cadflash.model.oracle --seeds 8 --json cadflash_out/bench/oracle_m2.json

Variants: ``generated_clean`` and ``generated_noisy`` (the six generator families, seeds
``0..seeds-1``, meshes from ``track_a.meshgen``) and ``real_dev`` (the dev files of
``bench/real_split.json`` read from ``CADFLASH_REAL_STL`` or ``<repo>/../cadflash-data/real_stl``).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

__all__ = ["part_metrics", "variant_summary", "generated_meshes", "real_dev_files", "repo_root", "main"]

RANK_BINS = ("1", "2", "3", "4", "5-8", ">8")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def real_dev_files(limit: int | None = None) -> list[Path]:
    """Dev files of ``bench/real_split.json`` that exist on this machine (never the test files)."""
    split = repo_root() / "bench" / "real_split.json"
    if not split.is_file():
        return []
    folder = Path(os.environ.get("CADFLASH_REAL_STL") or (repo_root().parent / "cadflash-data" / "real_stl"))
    if not folder.is_dir():
        return []
    names = json.loads(split.read_text(encoding="utf-8")).get("dev", [])
    out = []
    for n in names:
        for ext in (".stl", ".STL", ".obj", ".ply", ".3mf"):
            f = folder / (n + ext)
            if f.is_file():
                out.append(f)
                break
    return out[:limit] if limit else out


def generated_meshes(seeds, variant: str):
    """Yield ``(name, mesh, truth_program)`` for the six families and the given seeds."""
    from ..track_a.generator import FAMILIES
    from ..track_a.meshgen import make_mesh_sample

    for seed in seeds:
        for fam in FAMILIES:
            s = make_mesh_sample(int(seed), fam, variant)
            yield f"{fam}_s{seed}_{variant}", s.mesh, s.program


def _med(xs):
    xs = [float(x) for x in xs if x is not None and x == x]
    return float(statistics.median(xs)) if xs else None


def _rank_bin(r: int) -> str:
    if r <= 4:
        return str(r)
    return "5-8" if r <= 8 else ">8"


def prior_rank(cands: list, idx: int) -> int:
    """1-based rank of candidate ``idx`` when the candidates are sorted by descending prior
    (ties keep the verification order)."""
    order = sorted(range(len(cands)), key=lambda i: (-float(cands[i]["meta"].get("prior", 0.0)), i))
    return order.index(idx) + 1


def part_metrics(ep, verify_chunk: int = 4) -> dict:
    """Oracle numbers of one :class:`EpisodeRecord`."""
    verify = wasted = k7_saved = exact = exact_wasted = 0.0
    ranks = []
    n_cands = 0
    for d in ep.decisions:
        n_cands += len(d.candidates)
        tot = (d.verify_ms or 0.0) + (d.fillet_verify_ms or 0.0)
        verify += tot
        chosen_ms = d.fillet_chosen_ms or 0.0
        exact += d.exact_ms
        exact_wasted += max(0.0, d.exact_ms - (d.exact_chosen_ms if d.chosen is not None else 0.0))
        if d.chosen is not None:
            c_ms = float(d.candidates[d.chosen]["verify_ms"])
            chosen_ms += c_ms
            ranks.append(prior_rank(d.candidates, d.chosen))
            others = [float(c["verify_ms"]) for i, c in enumerate(d.candidates) if i != d.chosen]
            if others:
                mean_o = sum(others) / len(others)
                k7_cost = c_ms + mean_o * min(verify_chunk - 1, len(others))
                k7_saved += max(0.0, (d.verify_ms or 0.0) - k7_cost)
        wasted += max(0.0, tot - chosen_ms)
    t = ep.timings
    e2e = float(t["end_to_end_ms"])
    loop = float(t["loop_ms"])
    return {
        "status": ep.status, "steps": ep.steps, "voxel_iou": round(ep.iou, 6),
        "decisions": len(ep.decisions), "candidates": n_cands,
        "loop_ms": round(loop, 3), "end_to_end_ms": round(e2e, 3),
        "verify_ms": round(verify, 3), "wasted_verify_ms": round(wasted, 3),
        "wasted_share_of_loop": round(wasted / loop, 4) if loop > 0 else None,
        "exact_ms": round(exact, 3), "wasted_exact_ms": round(exact_wasted, 3),
        "chosen_ranks": ranks,
        "oracle_end_to_end_ms": round(e2e - wasted, 3),
        "oracle_exact_end_to_end_ms": round(e2e - wasted - exact_wasted, 3),
        "k7_oracle_end_to_end_ms": round(e2e - k7_saved, 3),
        "source": ep.decisions[0].source if ep.decisions else "none",
    }


def variant_summary(rows: list) -> dict:
    """Medians and the rank histogram over the parts of one variant."""
    hist = {b: 0 for b in RANK_BINS}
    ranks = [r for row in rows for r in row["chosen_ranks"]]
    for r in ranks:
        hist[_rank_bin(r)] += 1
    n_dec = sum(row["decisions"] for row in rows)
    e2e_med = _med(r["end_to_end_ms"] for r in rows)
    or_med = _med(r["oracle_end_to_end_ms"] for r in rows)
    k7_med = _med(r["k7_oracle_end_to_end_ms"] for r in rows)
    ox_med = _med(r["oracle_exact_end_to_end_ms"] for r in rows)
    sum_loop = sum(r["loop_ms"] for r in rows)
    sum_wasted = sum(r["wasted_verify_ms"] for r in rows)
    out = {
        "n_parts": len(rows),
        "n_decisions": n_dec,
        "n_decisions_with_choice": len(ranks),
        "n_candidates": sum(r["candidates"] for r in rows),
        "loop_ms_median": _med(r["loop_ms"] for r in rows),
        "end_to_end_ms_median": e2e_med,
        "verify_ms_median": _med(r["verify_ms"] for r in rows),
        "wasted_verify_ms_median": _med(r["wasted_verify_ms"] for r in rows),
        "wasted_share_of_loop_median": _med(r["wasted_share_of_loop"] for r in rows),
        "wasted_share_of_loop_total": round(sum_wasted / sum_loop, 4) if sum_loop > 0 else None,
        "chosen_rank": hist,
        "prior_top1": round(sum(1 for r in ranks if r == 1) / len(ranks), 4) if ranks else None,
        "prior_top4": round(sum(1 for r in ranks if r <= 4) / len(ranks), 4) if ranks else None,
        "oracle_end_to_end_ms_median": or_med,
        "oracle_saving_ms": round(e2e_med - or_med, 3) if e2e_med is not None and or_med is not None else None,
        "oracle_saving_share_of_end_to_end_median": (round((e2e_med - or_med) / e2e_med, 4)
                                                     if e2e_med and or_med is not None else None),
        "oracle_saving_share_per_part_median": _med((r["end_to_end_ms"] - r["oracle_end_to_end_ms"]) / r["end_to_end_ms"]
                                                    for r in rows if r["end_to_end_ms"] > 0),
        "exact_ms_median": _med(r["exact_ms"] for r in rows),
        "wasted_exact_ms_median": _med(r["wasted_exact_ms"] for r in rows),
        "oracle_exact_end_to_end_ms_median": ox_med,
        "oracle_exact_saving_share_of_end_to_end_median": (round((e2e_med - ox_med) / e2e_med, 4)
                                                           if e2e_med and ox_med is not None else None),
        "k7_oracle_end_to_end_ms_median": k7_med,
        "k7_oracle_saving_share_of_end_to_end_median": (round((e2e_med - k7_med) / e2e_med, 4)
                                                        if e2e_med and k7_med is not None else None),
        "statuses": {s: sum(1 for r in rows if r["status"] == s) for s in sorted({r["status"] for r in rows})},
    }
    for k in ("loop_ms_median", "end_to_end_ms_median", "verify_ms_median", "wasted_verify_ms_median",
              "oracle_end_to_end_ms_median", "k7_oracle_end_to_end_ms_median", "wasted_share_of_loop_median",
              "exact_ms_median", "wasted_exact_ms_median", "oracle_exact_end_to_end_ms_median",
              "oracle_saving_share_per_part_median"):
        if out[k] is not None:
            out[k] = round(out[k], 4 if "share" in k else 3)
    return out


def _run_variant(items, res: int, max_steps: int, log) -> list:
    from .record import run_episode

    rows = []
    for name, mesh in items:
        t = time.perf_counter()
        try:
            ep = run_episode(mesh, res=res, max_steps=max_steps)
        except Exception as e:  # report and keep going
            log(f"  {name}: failed ({type(e).__name__}: {e})")
            continue
        row = {"name": name, **part_metrics(ep)}
        rows.append(row)
        log(f"  {name}: {row['status']} steps {row['steps']} loop {row['loop_ms']:.0f} ms, wasted verify "
            f"{row['wasted_verify_ms']:.1f} ms ({(time.perf_counter() - t):.1f} s)")
    return rows


def run_study(seeds: int = 8, res: int = 64, max_steps: int = 32, variants=("clean", "noisy"), real: bool = True,
              real_limit: int | None = None, log=print) -> dict:
    from .record import run_episode
    from ..track_a.meshgen import make_mesh_sample

    # warm-up: first-call costs (imports, caches) are not part of any part's time
    run_episode(make_mesh_sample(999, "flange", "clean").mesh, res=res, max_steps=4)
    out = {"version": 1, "config": {"seeds": list(range(seeds)), "res": res, "max_steps": max_steps,
                                    "end_to_end": "load + align + voxelize + hints + loop; export excluded"},
           "machine": {"python": platform.python_version(), "platform": platform.platform(terse=True),
                       "processor": platform.processor() or None},
           "variants": {}, "parts": {}}
    for v in variants:
        log(f"generated_{v}:")
        rows = _run_variant(((n, m) for n, m, _ in generated_meshes(range(seeds), v)), res, max_steps, log)
        out["variants"][f"generated_{v}"] = variant_summary(rows)
        out["parts"][f"generated_{v}"] = rows
    if real:
        files = real_dev_files(real_limit)
        if files:
            log(f"real_dev ({len(files)} files):")
            rows = _run_variant(((f.stem, str(f)) for f in files), res, max_steps, log)
            out["variants"]["real_dev"] = variant_summary(rows)
            out["parts"]["real_dev"] = rows
        else:
            log("real_dev: no files found (set CADFLASH_REAL_STL); skipped")
    return out


def format_table(study: dict) -> str:
    lines = ["| Variant | Parts | Decisions | Loop ms (median) | Wasted verify ms (median) | Wasted share of loop "
             "(total) | End-to-end ms (median) | Perfect ranker end-to-end ms (median) | Saving, share of "
             "end-to-end median | K7 perfect ranker saving share | Chosen rank 1/2/3/4/5-8/>8 | Exact re-scoring ms "
             "(median) | Perfect ranker incl. exact re-scoring: saving share |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in study["variants"].items():
        h = v["chosen_rank"]
        lines.append(
            f"| {name} | {v['n_parts']} | {v['n_decisions']} | {v['loop_ms_median']:.1f} | "
            f"{v['wasted_verify_ms_median']:.1f} | {v['wasted_share_of_loop_total']:.3f} | "
            f"{v['end_to_end_ms_median']:.1f} | {v['oracle_end_to_end_ms_median']:.1f} | "
            f"{v['oracle_saving_share_of_end_to_end_median']:.3f} | "
            f"{v['k7_oracle_saving_share_of_end_to_end_median']:.3f} | "
            + "/".join(str(h[b]) for b in RANK_BINS)
            + f" | {v['exact_ms_median']:.1f} | {v['oracle_exact_saving_share_of_end_to_end_median']:.3f} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cadflash.model.oracle", description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=8, help="generator seeds 0..N-1 per family (default 8)")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=32)
    ap.add_argument("--variants", default="clean,noisy")
    ap.add_argument("--no-real", action="store_true", help="skip the real dev files")
    ap.add_argument("--real-limit", type=int, default=None)
    ap.add_argument("--json", default=None, help="write the study here")
    a = ap.parse_args(argv)
    study = run_study(a.seeds, a.res, a.max_steps, tuple(v for v in a.variants.split(",") if v), not a.no_real,
                      a.real_limit)
    study["command"] = "python -m cadflash.model.oracle " + " ".join(argv if argv is not None else sys.argv[1:])
    print(format_table(study))
    if a.json:
        p = Path(a.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(study, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
