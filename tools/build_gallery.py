"""Build the one-file replay gallery ``docs/gallery/index.html`` (decision 0051).

    python tools/build_gallery.py [--reuse]

Runs every part of ``SLOTS`` with the released commands into ``cadflash_out/gallery/`` (not
committed), builds one reel per run, and writes:

- ``docs/gallery/index.html``: the showcase page with every reel embedded and a part picker;
  opens from ``file://``, references nothing outside itself;
- ``docs/gallery/gallery.json``: inputs, commands, numbers and sizes per reel, so the page can be
  rebuilt and checked;
- ``docs/gallery/README.md``: how it was built and the credits.

Real files are read in place from the benchmark folder (``CADFLASH_REAL_STL`` or
``../cadflash-data/real_stl``, with its ``MANIFEST.csv``). Only CC0, public-domain and CC BY files
are embedded (decision 0051 item 3); the builder refuses any other licence. The hero part reuses
the reel of ``tools/record_demo.py hero`` when it exists, so the gallery and the GIF show the
same run. The approximate slot takes the first candidate whose run ends ``approximate``
(decision 0049 item 6). Run ``python bench/make_notice.py`` afterwards: NOTICE section 4 lists
the embedded files from ``gallery.json``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools"))

OUT = ROOT / "docs" / "gallery"
WORK = ROOT / "cadflash_out" / "gallery"
HERO_REEL = ROOT / "cadflash_out" / "demo" / "hero" / "thingi_65004.reel.json"
BUDGET = 6_000_000  # decision 0051 item 1 (target 4 MB)
ALLOWED = ("CC0", "CC BY", "Public Domain")
GALLERY_VERTICES = 20_000  # display mesh of the target for the parts after the hero (size)

# (slot kind, spec). "real": candidates in order (the first that runs is used; for "approx" the
# first whose run ends approximate). "gen": a generated mesh from cadflash.track_a.meshgen.
# "sketch": a Track B demo sketch.
SLOTS = [
    ("real", {"files": ["thingi_65004"], "title": "Arduino case", "hero": True}),
    ("real", {"files": ["thingi_65002"], "title": "Arduino case, lid side"}),
    ("real", {"files": ["thingi_57854"], "title": "Bracket"}),
    ("real", {"files": ["thingi_69264"], "title": "Parts tray"}),
    ("approx", {"files": ["thingi_46529", "thingi_70921"], "title": None}),
    ("gen", {"family": "flange", "seed": 3, "title": "Flange (generated)"}),
    ("gen", {"family": "l_bracket", "seed": 2, "title": "L bracket (generated)"}),
    ("sketch", {"family": "rounded_rect_plate_holes", "level": 3, "seed": 1, "title": "Sketch: plate with holes"}),
    ("sketch", {"family": "l_bracket_filleted", "level": 3, "seed": 1, "title": "Sketch: filleted L bracket"}),
]
SHORT_TITLES = {"thingi_46529": "Necklace holder", "thingi_70921": "Cartridge housing"}


def log(msg: str) -> None:
    print(f"[gallery] {msg}", flush=True)


def manifest() -> dict:
    from bench_real import load_manifest, real_dir

    return load_manifest(real_dir()), real_dir()


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, "-m", "cadflash"] + cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode not in (0, 1):  # 1: a run that ends approximate or failed still writes its folder
        raise RuntimeError(f"cadflash {' '.join(cmd[:2])} failed (exit {r.returncode}): {r.stderr.strip()[-300:]}")
    return r


def convert(src: Path, out: Path, reuse: bool) -> dict:
    if not (reuse and (out / "summary.json").is_file()):
        if out.exists():
            shutil.rmtree(out)
        log(f"convert {src.name}")
        run(["convert", str(src), "-o", str(out), "--no-step"])
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


def real_entry(stem: str, row: dict, title: str | None) -> dict:
    lic = row["license"]
    if lic not in ALLOWED:
        raise ValueError(f"{stem} is licensed {lic}; the gallery embeds only {', '.join(ALLOWED)} files")
    return {"stem": stem, "file": row["file"], "name": row["name"], "author": row["author"], "license": lic,
            "url": row["source_url"], "title": title or SHORT_TITLES.get(stem) or row["name"],
            "credit": f'"{row["name"]}" by {row["author"]}, {lic}'}


def build(reuse: bool) -> dict:
    from cadflash import __version__
    from cadflash.ui.reel import build_reel, embedded_size, read_reel, validate_reel
    from cadflash.ui.showcase import write_showcase_html
    from record_demo import cpu_name, git_commit

    man, data_dir = manifest()
    if not man:
        raise SystemExit("no MANIFEST.csv in the real-mesh folder (set CADFLASH_REAL_STL)")
    WORK.mkdir(parents=True, exist_ok=True)
    reels, rows = [], []
    for kind, spec in SLOTS:
        if kind in ("real", "approx"):
            chosen = None
            for stem in spec["files"]:
                row = man.get(stem)
                if row is None:
                    continue
                ent = real_entry(stem, row, spec.get("title"))
                if spec.get("hero") and HERO_REEL.is_file():
                    reel = read_reel(HERO_REEL)
                    summ = {"status": reel["final"]["status"]}
                    cmd = f"cadflash convert {row['file']} -o run"
                    src_note = "the hero reel of tools/record_demo.py (same run as docs/media/hero.*)"
                else:
                    out = WORK / stem / "run"
                    summ = convert(data_dir / row["file"], out, reuse)
                    if kind == "approx" and summ.get("status") != "approximate":
                        log(f"{stem} ended {summ.get('status')}; the approximate slot needs another file")
                        continue
                    reel = build_reel(out, name=stem, title=ent["title"], credit=ent["credit"], license=ent["license"],
                                      url=ent["url"], generated=False, split="dev",
                                      max_target_vertices=GALLERY_VERTICES)
                    cmd = f"cadflash convert {row['file']} -o run --no-step"
                    src_note = None
                chosen = (ent, reel, summ, cmd, src_note)
                break
            if chosen is None:
                raise SystemExit(f"no usable file for slot {kind} {spec['files']}")
            ent, reel, summ, cmd, src_note = chosen
            row_out = {"kind": "real", "name": reel["name"], "title": reel["title"], "file": ent["file"],
                       "source_name": ent["name"], "author": ent["author"], "license": ent["license"],
                       "url": ent["url"], "credit": ent["credit"], "split": "dev", "command": cmd}
            if src_note:
                row_out["note"] = src_note
        elif kind == "gen":
            from cadflash.track_a.meshgen import make_mesh_sample

            fam, seed = spec["family"], spec["seed"]
            d = WORK / f"gen_{fam}_{seed}"
            stl = d / f"{fam}_{seed}.stl"
            if not (reuse and (d / "run" / "summary.json").is_file()):
                d.mkdir(parents=True, exist_ok=True)
                make_mesh_sample(seed, fam, "clean").mesh.export(str(stl))
            summ = convert(stl, d / "run", reuse)
            credit = f"generated by cadflash ({fam}, seed {seed})"
            reel = build_reel(d / "run", name=f"gen_{fam}_{seed}", title=spec["title"], credit=credit,
                              license="generated", generated=True, max_target_vertices=GALLERY_VERTICES)
            row_out = {"kind": "generated", "name": reel["name"], "title": reel["title"], "family": fam,
                       "seed": seed, "variant": "clean", "credit": credit,
                       "command": f"cadflash convert {stl.name} -o run --no-step (mesh from "
                                  f"cadflash.track_a.meshgen.make_mesh_sample({seed}, '{fam}', 'clean'))"}
        else:  # sketch
            fam, lvl, seed = spec["family"], spec["level"], spec["seed"]
            d = WORK / f"sketch_{fam}_{seed}"
            rd = d / f"b-{seed}"
            if not (reuse and (rd / "trace.jsonl").is_file()):
                if d.exists():
                    shutil.rmtree(d)
                log(f"demo b {fam} level {lvl} seed {seed}")
                run(["demo", "b", "--seed", str(seed), "--family", fam, "--level", str(lvl), "--out", str(d)])
            summ = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
            credit = f"generated by cadflash ({fam}, level {lvl}, seed {seed})"
            reel = build_reel(rd, name=f"sketch_{fam}_{seed}", title=spec["title"], credit=credit,
                              license="generated", generated=True)
            row_out = {"kind": "sketch", "name": reel["name"], "title": reel["title"], "family": fam, "level": lvl,
                       "seed": seed, "credit": credit,
                       "command": f"cadflash demo b --seed {seed} --family {fam} --level {lvl}"}
        validate_reel(reel)
        row_out["embedded_bytes"] = embedded_size(reel)
        row_out["status"] = summ.get("status")
        if reel["kind"] == "mesh":
            fin, tm = reel["final"], reel["timing"]
            row_out.update({"exact_iou": fin["exact_iou"], "loop_iou": fin["loop_iou"], "steps": len(reel["steps"]),
                            "ops": fin["ops"], "loop_ms": tm["loop_ms"], "total_ms": tm["total_ms"],
                            "sweeps": [s["param"] for s in reel["edit"]["sweeps"]],
                            "triangles": reel["source"]["triangles"]})
        else:
            met = summ.get("metrics") or {}
            row_out.update({"coverage": met.get("coverage"), "steps": summ.get("steps"),
                            "loop_ms": ((summ.get("timing") or {}).get("total_ms") or {}).get("sum")})
        log(f"{reel['name']}: {row_out['status']}, {row_out['embedded_bytes']:,} bytes embedded")
        reels.append(reel)
        rows.append(row_out)

    date = _dt.date.today().isoformat()
    machine = f"{cpu_name()}, {platform.system()} {platform.release()}"
    n_approx = sum(1 for r in rows if r.get("status") == "approximate")
    about = {
        "heading": "cadflash gallery: recorded runs",
        "lines": [
            f"Recorded runs of cadflash {__version__} on {date}, on a laptop CPU ({machine}). Each part is one run "
            "of the command listed in gallery.json next to this file, unedited.",
            "Every frame is computed from that run's trace. Playback is slowed; the clock on screen is the run's "
            "own, and the bottom line says how much slower it is shown.",
            "Edits are recorded stops: each stop was rebuilt by the exact kernel when the gallery was built, and "
            "the time shown is the time it took then. With the local server (cadflash ui RUN/trace.jsonl, then "
            "/showcase) the edit is live.",
            "Benchmark (M4, 2026-12-12): 28 of 40 real Thingi10K files reach exact IoU 0.97; the others come back "
            f"approximate. {n_approx} part here ends approximate and is shown as such.",
            "Credits: every real part shows its author and licence on screen; the list is in gallery.json and in "
            "the repository's NOTICE file, section 4.",
        ],
        "links": [{"text": "Run details and credits", "href": "gallery.json"},
                  {"text": "M4 report (benchmark)", "href": "../../README.md#measured-numbers-m4"}],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    size = write_showcase_html(reels, OUT / "index.html", title="cadflash gallery", about=about)
    log(f"index.html: {size:,} bytes, {len(reels)} reels")
    if size > BUDGET:
        raise SystemExit(f"docs/gallery/index.html is {size:,} bytes, over the {BUDGET:,} byte budget")
    meta = {"about": "Inputs, commands and numbers of every reel in index.html (decision 0051 item 6). Written by "
                     "tools/build_gallery.py; the run folders under cadflash_out/gallery/ are not committed.",
            "cadflash": __version__, "commit": git_commit(), "date": date, "machine": machine,
            "page_bytes": size, "reels": rows}
    (OUT / "gallery.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                      newline="\n")
    (OUT / "README.md").write_text(readme(meta), encoding="utf-8", newline="\n")
    return meta


def _fmt_ms(x) -> str:
    return f"{x:,.0f} ms" if isinstance(x, (int, float)) else "-"


def readme(meta: dict) -> str:
    lines = [
        "# cadflash replay gallery",
        "",
        "`index.html` is one self-contained page: open it in a browser after cloning (it works from `file://`,",
        "no server, nothing loaded from the network). Pick a part at the bottom, play, scrub the timeline,",
        "drag on the view to orbit. Every frame is computed from the run's trace; the clock on screen is the",
        "run's own and the bottom line says how much slower it is shown. Edits are recorded stops (each rebuilt",
        "by the exact kernel when the page was built); `cadflash ui RUN/trace.jsonl`, then `/showcase`, makes",
        "the edit live.",
        "",
        f"Built with `python tools/build_gallery.py` from cadflash {meta['cadflash']}"
        + (f" (commit {meta['commit']})" if meta.get("commit") else "")
        + f" on {meta['date']}, {meta['machine']}. One run per part, unedited. Numbers per reel are in",
        "`gallery.json`. Benchmark context: 28 of 40 real Thingi10K files reach exact IoU 0.97 in the M4 run",
        "(`README.md#measured-numbers-m4`); two runs of the same file give the same feature list.",
        "",
        "| # | Part | Command | Status | Exact IoU | Ops | Loop |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(meta["reels"], 1):
        iou = f"{r['exact_iou']:.4f}" if isinstance(r.get("exact_iou"), (int, float)) else (
            f"coverage {r['coverage']:.3f}" if isinstance(r.get("coverage"), (int, float)) else "-")
        ops = str(r.get("ops", "-")) if r["kind"] != "sketch" else f"{r.get('steps', '-')} steps"
        lines.append(f"| {i} | {r['title']} | `{r['command'].split(' (mesh from')[0]}` | {r['status']} | {iou} | "
                     f"{ops} | {_fmt_ms(r.get('loop_ms'))} |")
    lines += ["", "## Credits", "",
              "The real parts are files of Thingi10K (Q. Zhou and A. Jacobson, 2016) from Thingiverse, embedded in",
              "the page as re-encoded, re-oriented display meshes. Each keeps its licence; no CC BY-SA file is",
              "embedded. The same list is in `NOTICE`, section 4.", ""]
    for r in meta["reels"]:
        if r["kind"] == "real":
            lines.append(f"- {r['title']}: \"{r['source_name']}\" by {r['author']}, {r['license']}, {r['url']} "
                         f"(Thingi10K file `{r['file']}`)")
    lines += ["", "The generated parts and sketches are made by cadflash's own generators; they carry no third-party",
              "rights.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build docs/gallery/index.html (decision 0051).")
    ap.add_argument("--reuse", action="store_true", help="reuse run folders under cadflash_out/gallery/")
    args = ap.parse_args(argv)
    meta = build(args.reuse)
    log(f"wrote docs/gallery/index.html ({meta['page_bytes']:,} bytes), gallery.json, README.md; "
        "now run python bench/make_notice.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
