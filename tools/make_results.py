"""Write the README's result tables from the benchmark JSON files, so no number is typed by hand.

    python tools/make_results.py
    python tools/make_results.py --bench cadflash_out/bench --out cadflash_out/results/README_numbers.md

Reads the JSON files the benchmarks write under ``cadflash_out/bench/`` (the names are listed in
``SOURCES`` below, with the command that writes each) and writes one Markdown file with:

1. the headline of decision 0025 for every benchmark and code version found (success, clean
   success, exact where the truth is known, median operations, median time);
2. the honesty checks (self-reported IoU against the benchmark's own score);
3. ``real_v0`` per file, with the mesh2cad baseline next to it when its JSON exists;
4. the external baselines (decision 0030) next to cadflash on the same files;
5. cold-command times;
6. M3 (plan section 3): the headline with clean success, runs that exhausted their time budget and
   peak memory; the residual volume by kind per dev file and summed (contract K15); STEP and
   OpenSCAD checks of the real results; mesh2cad on all 40 real files; the multi-body row of
   ``a_mesh_v2``; and a short block of numbers for the README (between ``<!-- numbers -->``
   markers);
7. the source of every table (file, date, code) and the list of tables not measured yet.

Every number is copied or counted from a JSON file; nothing is estimated. A missing file is
listed as "not measured", not filled in. The output contains no absolute path.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (key, file name under --bench, label, command that writes it)
SOURCES = [
    ("real_dev_m1", "real_v0_dev_m1.json", "real_v0 dev, M1 code",
     "python bench/bench_real.py --split dev --src cadflash_out/m1_src/src --block-cadquery "
     "--json cadflash_out/bench/real_v0_dev_m1.json"),
    ("real_dev", "real_v0_dev.json", "real_v0 dev, this tree",
     "python bench/bench_real.py --split dev --json cadflash_out/bench/real_v0_dev.json"),
    ("real_all", "real_v0_all.json", "real_v0 all 40, this tree (lead)",
     "python bench/bench_real.py --split all --i-am-the-lead --json cadflash_out/bench/real_v0_all.json"),
    ("v2_m1", "a_mesh_v2_m1.json", "a_mesh_v2, M1 code",
     "python bench/bench_mesh.py --benchmark v2 --seeds 8 --src cadflash_out/m1_src/src "
     "--json cadflash_out/bench/a_mesh_v2_m1.json"),
    ("v2", "a_mesh_v2.json", "a_mesh_v2, this tree",
     "python bench/bench_mesh.py --benchmark v2 --seeds 8 --json cadflash_out/bench/a_mesh_v2.json"),
    ("v1_m1", "a_mesh_v1_m1.json", "a_mesh_v1, M1 code",
     "python bench/bench_mesh.py --seeds 8 --src cadflash_out/m1_src/src --json cadflash_out/bench/a_mesh_v1_m1.json"),
    ("v1", "a_mesh_v1_check.json", "a_mesh_v1, this tree",
     "python bench/bench_mesh.py --seeds 8 --variants clean rotated --json cadflash_out/bench/a_mesh_v1_check.json"),
    ("ood_dev", "a_ood_dev.json", "a_ood_v1 dev, this tree",
     "python bench/bench_ood.py --json cadflash_out/bench/a_ood_dev.json"),
    ("ood_test", "a_ood_test.json", "a_ood_v1 test, this tree (lead)",
     "python bench/bench_ood.py --set test --i-am-the-lead --json cadflash_out/bench/a_ood_test.json"),
    ("m2c_real", "mesh2cad_real_v0_dev.json", "mesh2cad on real_v0 dev",
     "python bench/baselines/run_mesh2cad.py --real dev --json cadflash_out/bench/mesh2cad_real_v0_dev.json"),
    ("m2c_gen", "mesh2cad_a_mesh_v2_clean.json", "mesh2cad on the 48 clean a_mesh_v2 parts",
     "python bench/baselines/run_mesh2cad.py --generated --seeds 8 "
     "--json cadflash_out/bench/mesh2cad_a_mesh_v2_clean.json"),
    ("cold_m1", "cold_m1.json", "cold command, M1 code",
     "python bench/bench_cold.py --src cadflash_out/m1_src/src --block-cadquery --json cadflash_out/bench/cold_m1.json"),
    ("cold", "cold_tree.json", "cold command, this tree",
     "python bench/bench_cold.py --json cadflash_out/bench/cold_tree.json"),
    ("potrace", "b_potrace.json", "Track B with the potrace baseline",
     "python bench/bench_b.py --seeds 8 --levels 0 1 2 --potrace --json cadflash_out/bench/b_potrace.json"),
    ("real_dev_m3", "m3_A_real_dev.json", "real_v0 dev, M3 tree",
     "python bench/bench_real.py --split dev --block-cadquery --check-exports "
     "--json cadflash_out/bench/m3_A_real_dev.json"),
    ("real_dev_m2_rescore", "m3_A_rescore_lead_m2_dev.json", "real_v0 dev, M2 programs rescored with the M3 columns",
     "python bench/bench_real.py --split dev --no-run --tag lead_m2_all --reference-json "
     "cadflash_out/bench/real_v0_all.json --json cadflash_out/bench/m3_A_rescore_lead_m2_dev.json"),
    ("m2c_all", "mesh2cad_real_v0_all.json", "mesh2cad on real_v0 all 40",
     "python bench/baselines/run_mesh2cad.py --real all --json cadflash_out/bench/mesh2cad_real_v0_all.json"),
    ("clean_dev", "m3_A_cleanliness_dev_after.json", "cleanliness report on the real dev results (warm)",
     "python bench/bench_cleanliness.py --real-dev --json cadflash_out/bench/m3_A_cleanliness_dev_after.json"),
    ("clean_dev_cold", "m3_A_cleanliness_dev_cold_after.json",
     "cleanliness report on the real dev results (first call in a fresh process)",
     "python bench/bench_cleanliness.py --real-dev --cold --json cadflash_out/bench/m3_A_cleanliness_dev_cold_after.json"),
]

# offset_skin (M4, package W) is a column of its own; the M3 kinds keep their order
KINDS = ("prismatic", "cone", "curved", "small_features", "thin_wall", "extra_body", "unknown", "offset_skin")


# ---------------------------------------------------------------- helpers

def load_sources(bench: Path) -> dict:
    out = {}
    for key, name, label, cmd in SOURCES:
        p = bench / name
        if not p.is_file():
            continue
        try:
            out[key] = {"doc": json.loads(p.read_text(encoding="utf-8")), "file": name, "label": label, "cmd": cmd}
        except (OSError, ValueError) as e:
            out[key] = {"error": f"{type(e).__name__}", "file": name, "label": label, "cmd": cmd}
    return out


def n_of(a, n) -> str:
    return "-" if a is None or n is None else f"{a}/{n}"


def num(x, spec=".0f", dash="-") -> str:
    if x is None:
        return dash
    try:
        return format(float(x), spec)
    except (TypeError, ValueError):
        return dash


def ms(x) -> str:
    return num(x, ",.0f")


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(st.median(xs)) if xs else None


def source_line(s: dict) -> str:
    d = s.get("doc") or {}
    bits = [f"`cadflash_out/bench/{s['file']}`"]
    if d.get("date"):
        bits.append(str(d["date"])[:10])
    if d.get("code"):
        bits.append(f"code: {d['code']}")
    if d.get("git_commit"):
        bits.append(f"commit {str(d['git_commit'])[:7]}")
    return ", ".join(bits)


# ---------------------------------------------------------------- headline rows

def headline_rows(src: dict) -> list[list[str]]:
    rows = []
    for key in ("real_dev_m1", "real_dev", "real_all"):
        s = src.get(key)
        if not s or "doc" not in s:
            continue
        d = s["doc"]
        for split, v in (d.get("summary_by_split") or {"": d.get("summary") or {}}).items():
            if not v:
                continue
            rows.append([f"real_v0 {split}".strip(), s["label"].split(", ", 1)[1], n_of(v.get("success"), v.get("n")),
                         n_of(v.get("clean_success"), v.get("n")), "n/a (no truth)", num(v.get("median_ops")), "-",
                         ms(v.get("median_time_ms")), num(v.get("median_exact_iou"), ".4f")])
    for key in ("v2_m1", "v2"):
        s = src.get(key)
        if not s or "doc" not in s:
            continue
        d = s["doc"]
        summ = dict(d.get("summary") or {})
        groups = [("clean+rotated", [r for r in d.get("rows", []) if r.get("variant") in ("clean", "rotated")])]
        for v, x in summ.items():
            rows.append([f"a_mesh_v2 {v}", s["label"].split(", ", 1)[1], n_of(x.get("success"), x.get("n")),
                         n_of(x.get("clean_success"), x.get("n")), n_of(x.get("exact"), x.get("n")),
                         num(x.get("median_ops")), num(x.get("median_ops_vs_ideal"), "+.0f"), ms(x.get("median_time_ms")),
                         num(x.get("median_primary_iou"), ".4f")])
        for name, rs in groups:
            if rs and len({r["variant"] for r in rs}) == 2:
                rows.append([f"a_mesh_v2 {name}", s["label"].split(", ", 1)[1],
                             n_of(sum(1 for r in rs if r.get("success")), len(rs)),
                             n_of(sum(1 for r in rs if r.get("clean_success")), len(rs)),
                             n_of(sum(1 for r in rs if r.get("exact")), len(rs)),
                             num(med([r.get("program_ops") for r in rs])),
                             num(med([r.get("ops_vs_ideal") for r in rs]), "+.0f"),
                             ms(med([r.get("time_ms") for r in rs])),
                             num(med([r.get("primary_iou") for r in rs]), ".4f")])
    for key in ("v1_m1", "v1"):
        s = src.get(key)
        if not s or "doc" not in s:
            continue
        for v, x in (s["doc"].get("summary") or {}).items():
            rows.append([f"a_mesh_v1 {v}", s["label"].split(", ", 1)[1], n_of(x.get("success"), x.get("n")), "-", "-",
                         "-", "-", ms(x.get("median_wall_ms")), num(x.get("median_volume_iou"), ".4f")])
    for key in ("ood_dev", "ood_test"):
        s = src.get(key)
        if not s or "doc" not in s:
            continue
        for g, x in (s["doc"].get("summary") or {}).items():
            if not x.get("n"):
                continue
            rows.append([f"{s['label'].split(',')[0]} {g}", s["label"].split(", ", 1)[1], n_of(x.get("success"), x.get("n")),
                         n_of(x.get("clean_success"), x.get("n")), "-", num(x.get("median_ops")), "-",
                         ms(x.get("median_wall_ms")), num(x.get("mean_volume_iou"), ".4f") + " (mean)"])
    return rows


def honesty_rows(src: dict) -> list[list[str]]:
    rows = []
    for key in ("real_dev_m1", "real_dev", "real_all", "v2_m1", "v2"):
        s = src.get(key)
        if not s or "doc" not in s:
            continue
        d = s["doc"]
        parts = d.get("summary_by_split") if key.startswith("real") else d.get("summary")
        for name, x in (parts or {}).items():
            bench = "real_v0" if key.startswith("real") else s["label"].split(",")[0]
            rows.append([f"{bench} {name}", s["label"].split(", ", 1)[1],
                         n_of(x.get("self_report_over_tol"), x.get("n")), num(x.get("self_report_max_error"), ".4f"),
                         str(x.get("converged_below_success", "-"))])
    return rows


# ---------------------------------------------------------------- sections

def section_real(src: dict) -> list[str]:
    key = next((k for k in ("real_all", "real_dev", "real_dev_m1") if k in src and "doc" in src[k]), None)
    if key is None:
        return []
    s = src[key]
    base = {}
    if "m2c_real" in src and "doc" in src["m2c_real"]:
        base = {r["name"]: r for r in src["m2c_real"]["doc"].get("rows", [])}
    hdr = ["File", "Category", "Licence", "Exact IoU", "Success", "Clean", "Operations", "Self-report error",
           "Status", "Time ms"]
    if base:
        hdr += ["mesh2cad IoU", "mesh2cad s (cold)", "mesh2cad script"]
    rows = []
    for r in s["doc"].get("rows", []):
        row = [f"`{r['name']}`", r.get("category") or "-", r.get("license") or "-", num(r.get("exact_iou"), ".4f"),
               "yes" if r.get("success") else "no", "yes" if r.get("clean") else "no", num(r.get("n_ops")),
               num(r.get("self_report_error"), ".3f"), str(r.get("status")), ms(r.get("time_ms"))]
        if base:
            b = base.get(r["name"])
            if b is None:
                row += ["not run", "-", "-"]
            else:
                row += [num(b.get("volume_iou"), ".4f") + ("" if b.get("iou_method") in (None, "exact") else " (voxel)"),
                        num((b.get("wall_ms") or 0) / 1000.0 if b.get("wall_ms") else None, ".1f"),
                        "yes" if b.get("script_ok") else "no"]
        rows.append(row)
    out = [f"## real_v0 per file ({s['label']})", "",
           "Forty mechanical meshes from Thingi10K, chosen by us (decision 0029); attribution in `NOTICE`. "
           "Exact IoU of the written model against the input; time is the in-process call without STEP.", ""]
    out += table(hdr, rows)
    out += ["", f"Source: {source_line(s)}" + (f"; baseline: {source_line(src['m2c_real'])}" if base else ""), ""]
    return out


def baseline_summary(rows: list[dict]) -> dict:
    ious = [r["volume_iou"] for r in rows if r.get("volume_iou") is not None]
    return {"n": len(rows), "output": sum(1 for r in rows if r.get("step_ok")),
            "success": sum(1 for x in ious if x >= 0.97), "median_iou": med(ious),
            "median_wall_ms": med([r.get("wall_ms") for r in rows]),
            "script_ok": sum(1 for r in rows if r.get("script_ok")),
            "median_params": med([r.get("script_params") for r in rows if r.get("script_params")]),
            "one_solid": sum(1 for r in rows if r.get("bodies") == 1)}


def section_baselines(src: dict) -> list[str]:
    out = ["## External baselines (decision 0030)", "",
           "mesh2cad is timed as one cold command per file; cadflash's time in the same table is the in-process "
           "call (its cold-command time is in the next table). Operations and parameters count what each tool "
           "writes as a script.", ""]
    rows = []
    pairs = (("m2c_real", "real_dev", "real_v0 dev"), ("m2c_gen", "v2", "a_mesh_v2 clean"))
    for bkey, ckey, bench in pairs:
        b = src.get(bkey)
        if b and "doc" in b:
            bs = baseline_summary(b["doc"].get("rows", []))
            rows.append([bench, f"mesh2cad {b['doc'].get('version', '?')}", n_of(bs["success"], bs["n"]),
                         num(bs["median_iou"], ".4f"), n_of(bs["output"], bs["n"]), n_of(bs["one_solid"], bs["n"]),
                         n_of(bs["script_ok"], bs["n"]), num(bs["median_params"]), ms(bs["median_wall_ms"]) + " (cold)"])
        for key in ((ckey, ckey + "_m1") if ckey != "v2" else ("v2", "v2_m1")):
            c = src.get(key)
            if not c or "doc" not in c:
                continue
            crs = c["doc"].get("rows", [])
            if bench.startswith("a_mesh"):
                crs = [r for r in crs if r.get("variant") == "clean"]
                iou_key, ops_key = "primary_iou", "program_ops"
            else:
                iou_key, ops_key = "exact_iou", "n_ops"
            if not crs:
                continue
            rows.append([bench, f"cadflash ({c['label'].split(', ', 1)[1]})",
                         n_of(sum(1 for r in crs if r.get("success")), len(crs)),
                         num(med([r.get(iou_key) for r in crs]), ".4f"), n_of(len(crs), len(crs)),
                         n_of(sum(1 for r in crs if (r.get("cleanliness") or {}).get("bodies") == 1), len(crs)),
                         (n_of(sum(1 for r in crs if r.get("script_written")), len(crs))
                          if any("script_written" in r for r in crs) else "-"),
                         num(med([r.get(ops_key) for r in crs])) + " ops",
                         ms(med([r.get("time_ms") for r in crs])) + " (in-process)"])
    if not rows:
        return out + ["Not measured yet.", ""]
    out += table(["Benchmark", "Tool", "Success (IoU >= 0.97)", "Median IoU", "Output written", "One solid",
                  "Script written", "Median parameters / operations", "Median time ms"], rows)
    srcs = [source_line(src[k]) for k in ("m2c_real", "m2c_gen") if k in src and "doc" in src[k]]
    out += ["", ("Sources: " + "; ".join(srcs)) if srcs else "mesh2cad: not measured yet.", ""]
    p = src.get("potrace")
    if p and "doc" in p and p["doc"].get("potrace_summary"):
        out += ["### Track B: potrace", ""]
        prow = []
        for lv, v in p["doc"]["potrace_summary"].items():
            prow.append([lv, "potrace", f"{num(v.get('potrace_entities'), '.1f')} / {num(v.get('gt_entities'), '.1f')}",
                         num(v.get("potrace_closed"), ".3f"), num(v.get("potrace_chamfer_mm"), ".3f")])
            prow.append([lv, "cadflash", f"{num(v.get('ours_entities'), '.1f')} / {num(v.get('gt_entities'), '.1f')}",
                         num(v.get("ours_closed"), ".3f"), num(v.get("ours_chamfer_mm"), ".3f")])
        out += table(["Level", "Tool", "Entities / truth", "Closed-loop rate", "Chamfer mm"], prow)
        out += ["", "potrace outlines the ink, so each stroke comes back as its two edges (its Chamfer distance "
                "includes about half the stroke width).", f"Source: {source_line(p)}", ""]
    return out


def section_cold(src: dict) -> list[str]:
    rows = []
    for key in ("cold_m1", "cold"):
        s = src.get(key)
        if s and "doc" in s:
            d = s["doc"]
            rows.append([s["label"].split(", ", 1)[1], f"`{d.get('command')}`", n_of(d.get("ok"), d.get("n")),
                         ms(d.get("median_ms")), f"{ms(d.get('min_ms'))} to {ms(d.get('max_ms'))}"])
    if not rows:
        return []
    out = ["## Cold command", "", "One fresh interpreter per part (12 clean generated parts), wall time.", ""]
    out += table(["Code", "Command", "Parts", "Median ms", "Range ms"], rows)
    out += ["", "Sources: " + "; ".join(source_line(src[k]) for k in ("cold_m1", "cold") if k in src and "doc" in src[k]), ""]
    return out


# ---------------------------------------------------------------- M3 sections

def _real_m3(src: dict):
    """The real result with the M3 columns: the lead's all-40 run when it has them, else the dev
    run of this tree."""
    for key in ("real_all", "real_dev_m3", "real_dev", "real_dev_m2_rescore"):
        s = src.get(key)
        if s and "doc" in s and any("peak_mb" in r or "residual_kind_volumes" in r for r in s["doc"].get("rows", [])):
            return s
    return None


def section_m3_headline(src: dict) -> list[str]:
    rows = []
    for key in ("real_all", "real_dev_m3", "real_dev"):
        s = src.get(key)
        if not s or "doc" not in s:
            continue
        for split, v in (s["doc"].get("summary_by_split") or {"": s["doc"].get("summary") or {}}).items():
            if not v:
                continue
            rows.append([f"real_v0 {split}".strip(), s["label"].split(", ", 1)[-1], n_of(v.get("success"), v.get("n")),
                         n_of(v.get("clean_success"), v.get("n")), num(v.get("median_exact_iou"), ".4f"),
                         n_of(v.get("budget_exhausted"), v.get("budget_reported")) if v.get("budget_reported") else "-",
                         ms(v.get("median_time_ms")), ms(v.get("p90_time_ms")), ms(v.get("max_time_ms")),
                         num(v.get("median_peak_mb")), num(v.get("max_peak_mb"))])
    out = ["## M3 headline (plan section 3)", ""]
    if not rows:
        return out + ["Not measured yet.", ""]
    out += table(["Benchmark", "Code", "Success", "Clean success", "Median exact IoU", "Budget exhausted",
                  "Median ms", "p90 ms", "Max ms", "Median peak MB", "Max peak MB"], rows)
    out += ["", "Budget exhausted: runs that stopped at their time budget, of the runs that report a budget. "
            "Peak MB: resident memory of the benchmark worker while the file ran.", ""]
    return out


def section_cleanliness_time(src: dict) -> list[str]:
    out = ["## Cleanliness report time on the real dev results", ""]
    rows = []
    for key, label in (("clean_dev", "warm (median of 3 calls per file)"), ("clean_dev_cold", "cold (first call)")):
        s = src.get(key)
        if not s or "doc" not in s:
            continue
        v = s["doc"].get("summary") or {}
        load = s["doc"].get("load_before") or {}
        rows.append([label, str(v.get("n", "-")), ms(v.get("median_ms")), ms(v.get("worst_ms")),
                     num(load.get("cpu_percent_1s"), ".0f") + "%" if load else "-"])
    if not rows:
        return out + ["Not measured yet.", ""]
    out += table(["Mode", "Files", "Median ms", "Worst ms", "CPU load before"], rows)
    out += ["", "Target (plan M3 A3): at most 300 ms median and 2 s worst.", ""]
    return out


def section_residual(src: dict) -> list[str]:
    s = _real_m3(src)
    out = ["## Residual volume by kind (contract K15)", ""]
    if s is None:
        return out + ["Not measured yet.", ""]
    rows_in = [r for r in s["doc"].get("rows", []) if isinstance(r.get("residual_kind_volumes"), dict)]
    if not rows_in:
        return out + ["Not measured yet.", ""]
    rows, tot = [], {k: 0.0 for k in KINDS}
    for r in rows_in:
        kv = r["residual_kind_volumes"]
        vt = r.get("residual_target_volume_mm3")
        for k in KINDS:
            tot[k] += float(kv.get(k, 0.0))
        rows.append([f"`{r['name']}`", num(r.get("exact_iou"), ".4f"), "yes" if r.get("success") else "no"]
                    + [num(kv.get(k), ".1f") if kv.get(k) else "-" for k in KINDS]
                    + [num(sum(kv.values()) / vt * 100.0, ".2f") if vt else "-", r.get("largest_residual_kind") or "-"])
    total = sum(tot.values())
    rows.append(["**sum**", "", ""] + [num(tot[k], ".1f") for k in KINDS] + ["", ""])
    rows.append(["**share of the residual volume**", "", ""]
                + [num(tot[k] / total * 100.0, ".1f") + "%" if total > 0 else "-" for k in KINDS] + ["", ""])
    summ = s["doc"].get("summary") or {}
    if summ.get("residual_kind_largest_files"):
        rows.append(["**files where it is the largest**", "", ""]
                    + [str(summ["residual_kind_largest_files"].get(k, 0)) for k in KINDS] + ["", ""])
    if summ.get("residual_kind_lifts_failing"):
        rows.append([f"**failing files lifted to 0.97 without it** (of {summ.get('residual_failing_files')})", "", ""]
                    + [str(summ["residual_kind_lifts_failing"].get(k, 0)) for k in KINDS] + ["", ""])
    out += [f"Residual regions of each program against its input ({s['label']}), mm^3. Kinds and rules: "
            "`src/cadflash/track_a/residual_kinds.py`.", ""]
    out += table(["File", "Exact IoU", "Success"] + list(KINDS) + ["Residual % of target", "Largest"], rows)
    out += ["", f"Source: {source_line(s)}", ""]
    return out


def section_exports(src: dict) -> list[str]:
    s = _real_m3(src)
    out = ["## STEP and OpenSCAD of the real results against the kernel", ""]
    rs = [] if s is None else [r for r in s["doc"].get("rows", []) if "step_rel_err" in r or "scad_rel_err" in r]
    if not rs:
        return out + ["Not measured yet (`--check-exports`).", ""]
    rows = [[f"`{r['name']}`", num(r.get("step_rel_err"), ".1e"), str(r.get("step_solids", "-")),
             {True: "yes", False: "no"}.get(r.get("step_valid"), "-"), num(r.get("scad_rel_err"), ".1e"),
             {True: "yes", False: "no"}.get(r.get("scad_watertight"), "-"),
             num(r.get("scad_open_edges")), num(r.get("scad_shared_edges"))] for r in rs]
    se = [r["step_rel_err"] for r in rs if r.get("step_rel_err") is not None]
    sc = [r["scad_rel_err"] for r in rs if r.get("scad_rel_err") is not None]
    rows.append(["**all**", f"max {num(max(se), '.1e')}" if se else "-",
                 n_of(sum(1 for r in rs if r.get("step_solids") == 1), len(rs)) + " one solid",
                 n_of(sum(1 for r in rs if r.get("step_valid")), len(rs)), f"max {num(max(sc), '.1e')}" if sc else "-",
                 n_of(sum(1 for r in rs if r.get("scad_watertight")), len(rs)),
                 n_of(sum(1 for r in rs if r.get("scad_open_edges") == 0), len(rs)) + " closed",
                 n_of(sum(1 for r in rs if (r.get("scad_shared_edges") or 0) > 0), len(rs)) + " touching"])
    out += ["Relative volume error against `program_to_manifold(program, segments=256)`; targets 0.1% (STEP, "
            "valid solids) and 0.5% (OpenSCAD). Open edges: edges of one triangle (holes). Shared edges: edges of "
            "more than two triangles, where two pieces of the solid touch along an edge (closed, but not watertight "
            "for trimesh).", ""]
    out += table(["File", "STEP rel. error", "STEP solids", "STEP valid", "OpenSCAD rel. error",
                  "OpenSCAD watertight", "Open edges", "Shared edges"], rows)
    out += ["", f"Source: {source_line(s)}", ""]
    return out


def section_mesh2cad_all(src: dict) -> list[str]:
    b = src.get("m2c_all")
    out = ["## mesh2cad on all 40 real files", ""]
    if not b or "doc" not in b:
        return out + ["Not measured yet.", ""]
    d = b["doc"]
    rows = []
    for r in sorted(d.get("rows", []), key=lambda r: (r.get("split") or "", r.get("name") or "")):
        rows.append([f"`{r.get('name')}`", r.get("split") or "-", str(r.get("status")),
                     num(r.get("volume_iou"), ".4f") + ("" if r.get("iou_method") in (None, "exact") else " (voxel)"),
                     "yes" if (r.get("volume_iou") or 0) >= 0.97 else "no",
                     num((r.get("wall_ms") or 0) / 1000.0 if r.get("wall_ms") else None, ".1f"),
                     "yes" if r.get("script_ok") else "no", num(r.get("script_params")), str(r.get("bodies", "-"))])
    for split, v in list((d.get("summary_by_split") or {}).items()) + [("all", d.get("summary") or {})]:
        rows.append([f"**{split}**", "", n_of(v.get("step_ok"), v.get("n")) + " STEP",
                     num(v.get("median_volume_iou"), ".4f") + " (median)", n_of(v.get("success"), v.get("n")),
                     ms(v.get("median_wall_ms")) + " ms (median)", n_of(v.get("script_ok"), v.get("n")),
                     num(v.get("median_script_params")), ""])
    out += [f"mesh2cad {d.get('version', '?')}, one cold command per file (default options); success at IoU >= 0.97.",
            ""]
    out += table(["File", "Split", "Status", "IoU", "Success", "STEP s (cold)", "Script", "Parameters", "Solids"],
                 rows)
    out += ["", f"Source: {source_line(b)}", ""]
    return out


def multi_body_rows(src: dict) -> list[list[str]]:
    rows = []
    for key in ("v2_m1", "v2"):
        s = src.get(key)
        if not s or "doc" not in s:
            continue
        x = (s["doc"].get("summary") or {}).get("multi")
        if x:
            rows.append(["a_mesh_v2 multi", s["label"].split(", ", 1)[1], n_of(x.get("success"), x.get("n")),
                         str(x.get("converged_below_success", "-")), num(x.get("median_primary_iou"), ".4f")])
    return rows


def numbers_block(src: dict) -> list[str]:
    """A short block of numbers for the README, each from a JSON file named next to it."""
    lines = []
    s = _real_m3(src) or next((src[k] for k in ("real_all", "real_dev") if k in src and "doc" in src[k]), None)
    if s:
        v = s["doc"].get("summary") or {}
        lines.append(f"- {s['label']}: success {n_of(v.get('success'), v.get('n'))}, clean success "
                     f"{n_of(v.get('clean_success'), v.get('n'))}, median exact IoU {num(v.get('median_exact_iou'), '.4f')}, "
                     f"median time {ms(v.get('median_time_ms'))} ms"
                     + (f", peak memory up to {num(v.get('max_peak_mb'))} MB" if v.get("max_peak_mb") else "")
                     + f" (`cadflash_out/bench/{s['file']}`)")
    b = src.get("m2c_all")
    if b and "doc" in b:
        v = b["doc"].get("summary") or {}
        lines.append(f"- mesh2cad {b['doc'].get('version', '?')} on the same {v.get('n')} files: success "
                     f"{n_of(v.get('success'), v.get('n'))}, median IoU {num(v.get('median_volume_iou'), '.4f')}, "
                     f"script written {n_of(v.get('script_ok'), v.get('n'))}, median {ms(v.get('median_wall_ms'))} ms "
                     f"per file (`cadflash_out/bench/{b['file']}`)")
    for r in multi_body_rows(src)[-1:]:
        lines.append(f"- a_mesh_v2 two-body parts ({r[1]}): success {r[2]}, 'converged' below 0.97: {r[3]}")
    if not lines:
        return []
    return ["## README numbers", "", "<!-- numbers:start (tools/make_results.py) -->", *lines,
            "<!-- numbers:end -->", ""]


def build(src: dict) -> str:
    out = ["# cadflash: result tables", "",
           "Generated by `python tools/make_results.py` from the benchmark JSON files; do not edit by hand. "
           "Timing figures depend on the machine and its load; each source says where it was measured.", ""]
    hl = headline_rows(src)
    out += ["## Headline (decision 0025)", ""]
    if hl:
        out += table(["Benchmark", "Code", "Success", "Clean success", "Exact", "Median operations", "vs ideal",
                      "Median time ms", "Median IoU"], hl)
    else:
        out += ["Not measured yet."]
    out += [""]
    hon = honesty_rows(src)
    if hon:
        out += ["## Honesty: the tool's own IoU against the benchmark's", ""]
        out += table(["Benchmark", "Code", "Self-report off by > 0.002", "Largest error",
                      "'converged' but not a success"], hon)
        out += [""]
    out += section_m3_headline(src)
    mb = multi_body_rows(src)
    if mb:
        out += ["## Multi-body files", ""]
        out += table(["Benchmark", "Code", "Success", "'converged' but not a success", "Median IoU"], mb)
        out += [""]
    out += section_residual(src)
    out += section_exports(src)
    out += section_cleanliness_time(src)
    out += section_real(src)
    out += section_baselines(src)
    out += section_mesh2cad_all(src)
    out += section_cold(src)
    out += numbers_block(src)
    out += ["## Sources", ""]
    for key, name, label, cmd in SOURCES:
        s = src.get(key)
        if s and "doc" in s:
            out.append(f"- {label}: {source_line(s)}. Command: `{cmd}`")
        elif s:
            out.append(f"- {label}: `cadflash_out/bench/{name}` could not be read ({s['error']}).")
    missing = [(label, cmd) for key, name, label, cmd in SOURCES if key not in src]
    if missing:
        out += ["", "Not measured yet (no JSON file):", ""]
        out += [f"- {label}: `{cmd}`" for label, cmd in missing]
    out.append("")
    text = "\n".join(out)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench", default=str(ROOT / "cadflash_out" / "bench"), help="folder of the benchmark JSON files")
    ap.add_argument("--out", default=str(ROOT / "cadflash_out" / "results" / "README_numbers.md"))
    args = ap.parse_args(argv)
    src = load_sources(Path(args.bench))
    text = build(src)
    for marker in (str(ROOT), str(Path.home()), str(ROOT).replace("\\", "/")):
        if marker and marker in text:
            raise SystemExit(f"refusing to write an absolute path into the results ({marker!r})")
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    found = [label for key, _n, label, _c in SOURCES if key in src]
    print(f"wrote {p} from {len(found)} of {len(SOURCES)} sources: {', '.join(found) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
