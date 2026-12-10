"""Record the README hero GIF from the real viewer (SPEC 1.4, limited to what the UI really does).

    python tools/record_hero.py --out docs/media/hero.gif [--seed N] [--width 960]

What it does:
1. Runs Track A on a mesh (``cadflash.track_a.meshgen`` when importable, otherwise ``demo a``) and
   Track B (``demo b``) with the installed package; outputs go to ``cadflash_out/hero/``.
2. Starts the viewer server on a free 127.0.0.1 port and opens the page in headless Chrome (Edge as a
   fallback) through Playwright, using the browsers already installed (nothing is downloaded).
3. Drives the page only through ``window.__cadflash`` and the program editor, captures screenshots,
   and writes a looping GIF with an adaptive palette (Pillow) plus ``hero.png`` (the last frame).
4. Copies one small trace per track to ``examples/`` with the run's ``summary.json`` fields added to
   its ``run.end`` event (exact IoU, status, residual kinds, bodies, time budget: what the viewer
   shows next to a run), and checks them with the schema validator.

Every number on screen comes from the traces of step 1; playback is slowed, and the page shows by
how much ("real time ... shown Nx slower").
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BROWSER_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
LAYOUT_W, LAYOUT_H = 1280, 720  # CSS pixels of the recorded page; scaled to --width by device pixel ratio
MAX_GIF_BYTES = 5 * 1000 * 1000  # README media budget (M3): under 5 MB
MAX_EXAMPLE_BYTES = 1024 * 1024


def log(msg: str) -> None:
    print(f"[hero] {msg}", flush=True)


# ---------------------------------------------------------------- runs

def run_track_a(seed: int, family: str, work: Path) -> tuple[Path, str]:
    from cadflash.track_a.cli import run_demo, run_mesh2cad

    out = work / "a"
    if out.exists():
        shutil.rmtree(out)
    try:
        from cadflash.track_a.meshgen import make_mesh_sample
    except ImportError:
        make_mesh_sample = None
    if make_mesh_sample is not None:
        smp = make_mesh_sample(seed, family=family, variant="clean")
        out.mkdir(parents=True)
        stl = out / f"{smp.family}.stl"
        smp.mesh.export(str(stl))
        res = run_mesh2cad(str(stl), str(out / "run"))
        log(f"track A: mesh2cad on {stl.name} ({len(smp.mesh.faces)} triangles): {res['status']}, {res['steps']} steps")
        return out / "run" / "trace.jsonl", f"mesh2cad {smp.family} seed {seed}"
    res = run_demo(seed, out)
    log(f"track A: meshgen not importable, used demo a: {res['status']}, {res['steps']} steps")
    return out / "trace.jsonl", f"demo a seed {seed}"


def run_track_b(seed: int, work: Path) -> tuple[Path, str]:
    from cadflash.track_b.cli import run_demo

    out = work / "b"
    if out.exists():
        shutil.rmtree(out)
    res = run_demo(seed, out, "search")
    log(f"track B: demo b: {res['status']}, {res['steps']} steps")
    return out / "trace.jsonl", f"demo b seed {seed}"


# ---------------------------------------------------------------- server and browser

def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_server(trace: Path, out_dir: Path):
    import uvicorn

    from cadflash.ui.server import create_app

    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(trace, out_dir=out_dir), host="127.0.0.1", port=port,
                                        log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    t = time.time()
    while not srv.started:
        if time.time() - t > 20:
            raise RuntimeError("viewer server did not start")
        time.sleep(0.02)
    return srv, th, f"http://127.0.0.1:{port}/"


def launch(pw):
    errors = []
    for channel in ("chrome", "msedge"):
        try:
            return pw.chromium.launch(channel=channel, headless=True, args=BROWSER_ARGS)
        except Exception as e:
            errors.append(f"{channel}: {e}")
    raise SystemExit("cannot launch Chrome or Edge:\n" + "\n".join(errors))


def ease(x: float) -> float:
    return x * x * (3 - 2 * x)


class Recorder:
    def __init__(self, page, fps: int):
        self.page = page
        self.fps = fps
        self.frames = []  # (PIL image, duration ms)

    def shot(self, n_frames: int = 1):
        from PIL import Image

        im = Image.open(io.BytesIO(self.page.screenshot(type="png"))).convert("RGB")
        self.frames.append([im, round(1000 * n_frames / self.fps)])

    def hold(self, seconds: float):
        self.frames[-1][1] += round(1000 * seconds)


# ---------------------------------------------------------------- storyboard

def storyboard(rec: Recorder, trace_b_text: str, b_name: str) -> dict:
    page, fps = rec.page, rec.fps
    ev = page.evaluate
    notes = {}

    # 0.0-1.0 s: the input mesh, both panes share one orbit camera; a quarter turn
    ev("__cadflash.goto(0)")
    view = ev("__cadflash.view()")
    az1, el = view["az"], view["el"]
    n = fps
    for k in range(n):
        ev(f"__cadflash.orbit({az1 - 90 * (1 - ease(k / (n - 1)))}, {el})")
        rec.shot()

    # 1.0-7.0 s: playback of every step, slowed; speed chosen so the steps fit about 6 s
    dur = ev("__cadflash.duration")
    speed = next((s for s in (1, 2, 4, 8) if dur / s <= 6.5), 8)
    ev(f"__cadflash.setSpeed({speed})")
    seconds = dur / speed
    n = max(2, round(seconds * fps))
    for k in range(n):
        ev(f"__cadflash.seek({dur * k / (n - 1)})")
        rec.shot()
    ev("__cadflash.goto(__cadflash.frames - 1)")
    rec.shot()
    notes["track_a_speed"] = speed
    notes["track_a_realtime_label"] = page.inner_text("#realtime")
    notes["track_a_summary"] = page.inner_text("#summary")

    # 7.0-8.5 s: the finished part, turned slowly
    n = round(1.4 * fps)
    for k in range(n):
        ev(f"__cadflash.orbit({az1 + 25 * ease((k + 1) / n)}, {el})")
        rec.shot()

    # 8.5-10.5 s: the edit scene (decision 0027): change a hole diameter in the Parameters panel and
    # the exact part updates; without a parameter table, edit one raw number of the program instead
    pick = page.evaluate("""() => {
        const rows = [...document.querySelectorAll('#params-panel:not(.ro) .prow')];
        const row = rows.find((r) => /hole/.test(r.dataset.name) && /_d$/.test(r.dataset.name))
                 || rows.find((r) => /_d$/.test(r.dataset.name)) || rows[0];
        if (row) {
            const inp = row.querySelector('input[type=number]');
            inp.id = 'hero-edit';
            row.scrollIntoView({block: 'nearest'});
            return {kind: 'param', name: row.dataset.name, value: Number(inp.value)};
        }
        const inputs = [...document.querySelectorAll('#program .raw input')];
        const raw = inputs.find((i) => i.dataset.path === 'r') || inputs.find((i) => i.dataset.path === 'profile.r')
                  || inputs.find((i) => i.dataset.path === 'z1');
        if (!raw) return null;
        raw.id = 'hero-edit';
        raw.scrollIntoView({block: 'nearest'});
        return {kind: 'raw', name: raw.dataset.path, value: Number(raw.value)};
    }""")
    if pick:
        new = round(pick["value"] * 1.4 + 0.5, 1)
        loc = page.locator("#hero-edit")
        loc.click()
        loc.press("Control+a")
        rec.shot(2)
        if pick["kind"] == "param":
            before = ev("__cadflash.params().previews")
            loc.type(str(new), delay=40)
            page.wait_for_function(f"__cadflash.params().previews > {before} && !!document.querySelector('#edit-volume')",
                                   timeout=15000)
            status_sel = "#param-status"
        else:
            loc.type(str(new), delay=40)
            page.wait_for_function("/IoU|volume/.test((document.querySelector('#edit-status') || {}).textContent || '')",
                                   timeout=15000)
            status_sel = "#edit-status"
        page.evaluate("document.activeElement && document.activeElement.blur()")
        rec.shot()
        n = round(1.4 * fps)
        for k in range(n):
            ev(f"__cadflash.orbit({az1 + 25 - 25 * ease((k + 1) / n)}, {el})")
            rec.shot()
        notes["edit"] = {"kind": pick["kind"], "param": pick["name"], "from": pick["value"], "to": new,
                         "status": page.inner_text(status_sel)}
    else:
        rec.hold(1.5)

    # 10.5-12.0 s: Track B, replayed fast
    ev("([t, n]) => __cadflash.load(t, n)", [trace_b_text, b_name])
    page.wait_for_function("__cadflash.ready && __cadflash.track === 'b'", timeout=20000)
    dur_b = ev("__cadflash.duration")
    speed_b = next((s for s in (2, 4, 8, 16) if dur_b / s <= 1.8), 16)
    ev(f"__cadflash.setSpeed({speed_b})")
    n = max(2, round(dur_b / speed_b * fps))
    for k in range(n):
        ev(f"__cadflash.seek({dur_b * k / (n - 1)})")
        rec.shot()
    ev("__cadflash.goto(__cadflash.frames - 1)")
    rec.shot()
    rec.hold(1.2)
    notes["track_b_speed"] = speed_b
    notes["track_b_realtime_label"] = page.inner_text("#realtime")
    return notes


# ---------------------------------------------------------------- GIF

def clip_palette(frames, colors: int = 256):
    """One palette for the whole clip (no flicker between frames): most entries from a median cut of
    sampled frames, plus a reserved share for saturated pixels so small accents (timing bar, legend,
    overlays) keep their colour."""
    import numpy as np
    from PIL import Image

    step = max(1, len(frames) // 16)
    px = np.concatenate([np.asarray(f[0]).reshape(-1, 3)[::3] for f in frames[::step]])
    mx, mn = px.max(1).astype(int), px.min(1).astype(int)
    sat = (mx - mn) / np.maximum(mx, 1)
    vivid = px[(sat > 0.35) & (mx > 60)]
    # flat UI fills use exact colours: keep the most frequent saturated ones verbatim
    exact = []
    if len(vivid):
        uniq, counts = np.unique(vivid, axis=0, return_counts=True)
        exact = uniq[np.argsort(-counts)[: min(40, colors // 6)]].astype(int).ravel().tolist()
    n_exact = len(exact) // 3
    n_vivid = min(24, colors // 10) if len(vivid) > 1000 else 0

    def cut(arr, n):
        side = int(np.ceil(np.sqrt(len(arr))))
        pad = np.zeros((side * side - len(arr), 3), np.uint8) + arr[:1]
        img = Image.fromarray(np.concatenate([arr, pad]).reshape(side, side, 3).astype(np.uint8))
        q = img.quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        return q.getpalette()[: 3 * n]

    pal = cut(px, colors - n_vivid - n_exact) + (cut(vivid, n_vivid) if n_vivid else []) + exact
    pal += [0] * (768 - len(pal))
    p = Image.new("P", (1, 1))
    p.putpalette(pal)
    return p


def write_gif(frames, out: Path, colors: int = 256) -> int:
    from PIL import Image

    pal = clip_palette(frames, colors)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im, _ in frames]
    out.parent.mkdir(parents=True, exist_ok=True)
    q[0].save(out, save_all=True, append_images=q[1:], duration=[d for _, d in frames], loop=0, optimize=False,
              disposal=1)
    return out.stat().st_size


# ---------------------------------------------------------------- examples

def write_examples(items, examples: Path) -> list[dict]:
    from cadflash.core.events import read_trace, validate_trace

    examples.mkdir(parents=True, exist_ok=True)
    written = []
    from cadflash.ui.meshcodec import inject_end_data, load_run_extras

    for track, trace, how in items:
        dst = examples / f"track_{track}_trace.jsonl"
        text = inject_end_data(trace.read_text(encoding="utf-8"), load_run_extras(trace))
        size = len(text.encode("utf-8"))
        if size > MAX_EXAMPLE_BYTES:
            log(f"example for track {track}: {trace} with its summary is {size} bytes, over 1 MB; skipped")
            continue
        dst.write_text(text, encoding="utf-8", newline="\n")
        validate_trace(read_trace(dst))
        written.append({"file": dst.name, "bytes": dst.stat().st_size, "how": how})
    return written


def examples_readme(written, args) -> str:
    lines = [
        "# Example traces",
        "",
        "Small traces (schema v1, `SPEC.md` section 2.6) for trying the viewer without running anything:",
        "",
        "```",
        "cadflash ui examples/track_a_trace.jsonl",
        "cadflash share examples/track_b_trace.jsonl -o replay.html",
        "cadflash validate examples/track_a_trace.jsonl",
        "```",
        "",
        "They were written by `python tools/record_hero.py "
        + f"--seed {args.seed} --family {args.family}` (the run behind `docs/media/hero.gif`):",
        "",
        "| file | size | produced by |",
        "|---|---|---|",
    ]
    for w in written:
        lines.append(f"| `{w['file']}` | {w['bytes'] / 1024:.0f} KB | {w['how']} |")
    lines += [
        "",
        "The Track A trace carries the fields of its run's `summary.json` in its `run.end` event (exact",
        "IoU, status, residual kinds, bodies, time budget), so the result card shows them without the",
        "run folder. The traces hold output paths relative to the folder they were recorded in; the",
        "viewer only shows file names. They carry no `final_mesh` (the viewer adds one only when a",
        "`model.stl` lies next to the trace).",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/media/hero.gif")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", default="l_bracket", help="Track A mesh family (meshgen) for the hero")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--work", default="cadflash_out/hero")
    ap.add_argument("--examples", default="examples", help="where to copy one trace per track ('' to skip)")
    args = ap.parse_args(argv)
    if not 10 <= args.fps <= 15:
        ap.error("--fps must be 10 to 15")

    from playwright.sync_api import sync_playwright

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    trace_a, how_a = run_track_a(args.seed, args.family, work)
    trace_b, how_b = run_track_b(args.seed, work)

    srv, th, url = start_server(trace_a, work)
    t0 = time.time()
    try:
        with sync_playwright() as pw:
            browser = launch(pw)
            ctx = browser.new_context(viewport={"width": LAYOUT_W, "height": LAYOUT_H},
                                      device_scale_factor=args.width / LAYOUT_W, color_scheme=args.theme)
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(url)
            page.wait_for_function("window.__cadflash && (window.__cadflash.ready || window.__cadflash.error)", timeout=30000)
            if page.evaluate("__cadflash.error"):
                raise SystemExit(f"viewer error: {page.evaluate('__cadflash.error')}")
            rec = Recorder(page, args.fps)
            notes = storyboard(rec, trace_b.read_text(encoding="utf-8"), trace_b.parent.name + "/trace.jsonl")
            if errors:
                raise SystemExit("page errors while recording: " + "; ".join(errors))
            browser.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)
    rec_s = time.time() - t0

    out = Path(args.out)
    frames = rec.frames
    size = write_gif(frames, out)
    colors = 256
    while size > MAX_GIF_BYTES and colors > 32:
        colors //= 2
        size = write_gif(frames, out, colors)
    if size > MAX_GIF_BYTES:
        raise SystemExit(f"GIF is {size} bytes, over the {MAX_GIF_BYTES / 1e6:.0f} MB limit")
    png = out.with_name("hero.png")
    frames[-1][0].save(png, optimize=True)

    from PIL import Image

    with Image.open(out) as g:
        n_frames, gw, gh = g.n_frames, g.width, g.height
    total_ms = sum(d for _, d in frames)
    log(f"wrote {out}: {gw}x{gh}, {n_frames} frames (GIF), {len(frames)} captured, {total_ms / 1000:.1f} s, "
        f"{size / 1e6:.2f} MB, {colors} colours; recording took {rec_s:.0f} s")
    log(f"wrote {png}")
    log("on screen: " + json.dumps(notes))

    if args.examples:
        written = write_examples([("a", trace_a, how_a), ("b", trace_b, how_b)], Path(args.examples))
        if written:
            (Path(args.examples) / "README.md").write_text(examples_readme(written, args), encoding="utf-8")
            log("examples: " + ", ".join(f"{w['file']} ({w['bytes']} bytes)" for w in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
