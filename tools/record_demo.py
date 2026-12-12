"""Record the demo clips from the showcase page (plan-demo section 7, decisions 0049 and 0050).

    python tools/record_demo.py hero   [--input tests/data/real/thingi_65004.stl] [--keep-frames]
    python tools/record_demo.py sketch [--seed 1 --family rounded_rect_plate_holes --level 3]
    python tools/record_demo.py all

``hero``: runs ``cadflash convert`` on the input (with STEP) into ``cadflash_out/demo/hero/run``,
builds the reel, starts the local server on a free port with that reel served at ``/api/reel``
(so the edit is live: every frame's slider value is rebuilt by the server's exact kernel), opens
``/showcase?capture=1`` in headless Chrome (Edge as a fallback) at 1280 x 720 with a device scale
factor of 1.5, seeks frame by frame at 25 frames per second (``await __showcase.seek(k / 25)``),
writes PNG frames, encodes MP4, WebM and GIF with the ffmpeg of ``imageio-ffmpeg``, writes the
poster, runs the frame check (``tools/check_frames.py``), writes ``docs/media/hero.*`` and
the local (git-ignored) ``docs/media/hero.json`` and prints the stills a person must look at.

``sketch``: runs ``cadflash demo b`` with the given seed, family and level into
``cadflash_out/demo/sketch``, builds the reel, writes a self-contained showcase page and records
it from ``file://`` the same way; writes ``docs/media/sketch.gif`` and ``sketch.mp4`` and adds a
``sketch`` entry to ``hero.json``.

``--media DIR`` writes the clips, the poster and ``hero.json`` into DIR instead of ``docs/media``
(for example ``--reuse-run --keep-frames --media cadflash_out/demoD2/media`` to look at a trial
recording without touching the committed media).

Nothing is downloaded: the browsers are the installed Chrome or Edge, ffmpeg is the binary the
``imageio-ffmpeg`` package already carries. A statement that cannot be computed fails the
recording (exit 1) instead of showing a placeholder (decision 0049).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import check_frames  # noqa: E402

BROWSER_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
DESIGN = (1280, 720)
SCALE = 1.5
FPS = 25
MEDIA = ROOT / "docs" / "media"
WORK = ROOT / "cadflash_out" / "demo"
HERO_INPUT = "tests/data/real/thingi_65004.stl"
# the two edits of the hero (plan-demo 3.2), chosen by looking at frames: the lug hole's diameter
# over the plan's range (the automatic range, 0.35 to 7.3 mm, ends with the lug nearly cut away),
# then the width of the cable notch in the front wall, which the camera faces. The automatic second
# choice, body_thickness (2.5 to 99 mm), leaves the lugs and ribs standing as pillars.
HERO_SWEEPS = ["hole_1_d=3.5:6.5", "pocket_2_size_y=6:20"]
SKETCH = {"seed": 1, "family": "rounded_rect_plate_holes", "level": 3}

# decision 0050 item 1; the sketch clip may last 7.5 s since M4 (decision 0059: every snap
# group is shown for 0.25 s, which made the clip of the chosen sketch 7.25 s)
BUDGET = {
    "hero.gif": {"bytes": 8_000_000, "width": 960, "height": 540, "seconds": [14.0, 18.0]},
    "hero.mp4": {"bytes": 6_000_000, "width": 1920, "height": 1080, "fps": 25.0, "seconds": [14.0, 18.0]},
    "hero.webm": {"bytes": 5_000_000, "width": 1920, "height": 1080, "fps": 25.0, "seconds": [14.0, 18.0]},
    "hero.png": {"bytes": 600_000, "width": 1920, "height": 1080},
    "sketch.gif": {"bytes": 2_500_000, "width": 960, "height": 540, "seconds": [5.0, 7.5]},
    "sketch.mp4": {"bytes": 2_000_000, "width": 1920, "height": 1080, "fps": 25.0, "seconds": [5.0, 7.5]},
}
GIF_TARGET = {"hero.gif": 6_000_000}
# frame-check thresholds that differ from tools/check_frames.py, per stage kind, with the measured
# reason (docs/results/demo-D-media.md): the sketch is thin lines on a still drawing, so a moving scan
# line or one entity being drawn changes few pixels (measured minimum 0.047 at 480 px)
# (measured minimum 0.047 at 480 px); in the hero's edit only the knob and one feature move outside the
# holds (measured 0.044 to 0.15)
THRESHOLDS = {"sketch": {"motion_mad": 0.03}, "mesh": {"motion_mad": 0.03}}
SKETCH_PROGRESS = """
#sc-timeline .head {
    width: calc(18 * var(--u));
    height: calc(18 * var(--u));
    margin: calc(-9 * var(--u)) 0 0 calc(-9 * var(--u));
    box-shadow: 0 0 0 calc(2 * var(--u)) #111723;
}
"""
# Text that remains visible in the public recording.
TEXT_REGIONS = {"brand": [12, 4, 120, 34], "credit": [16, 34, 310, 54]}
# the two CC0 files copied into tests/data/real (NOTICE section 2), for runs without the manifest
KNOWN_CREDITS = {
    "thingi_65004": {"title": "Arduino case", "credit": '"Arduino Cases" by variador, CC0', "license": "CC0",
                     "url": "https://www.thingiverse.com/thing:20739"},
    "thingi_65002": {"title": "Arduino case, lid side", "credit": '"Arduino Cases" by variador, CC0',
                     "license": "CC0", "url": "https://www.thingiverse.com/thing:20739"},
}


def log(msg: str) -> None:
    print(f"[record] {msg}", flush=True)


class RecordError(RuntimeError):
    pass


# ---------------------------------------------------------------- credits

def credit_for(stem: str) -> dict:
    """Title, on-screen credit, licence and source URL of a real file: the benchmark manifest
    (``CADFLASH_REAL_STL`` or ``../cadflash-data/real_stl``) when it is there, else the two files
    whose credit is in NOTICE section 2."""
    sys.path.insert(0, str(ROOT / "bench"))
    try:
        from bench_real import load_manifest, real_dir

        row = load_manifest(real_dir()).get(stem)
    except Exception:  # no bench folder or manifest: use the known credits
        row = None
    if row:
        lic = row["license"]
        name = row["name"]
        return {"title": KNOWN_CREDITS.get(stem, {}).get("title", name),
                "credit": f'"{name}" by {row["author"]}, {lic}', "license": lic, "url": row["source_url"]}
    if stem in KNOWN_CREDITS:
        return dict(KNOWN_CREDITS[stem])
    raise RecordError(f"no credit known for {stem}: a real file needs its licence and author on screen")


# ---------------------------------------------------------------- tools

def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
    except ImportError as e:
        raise RecordError("encoding needs the imageio-ffmpeg package (pip install imageio-ffmpeg); it carries "
                          "the ffmpeg binary used for MP4, WebM and GIF") from e
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg(args: list[str]) -> None:
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"] + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RecordError("ffmpeg failed: " + (r.stderr.strip().splitlines() or ["?"])[-1])


def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                           timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def git_dirty() -> bool | None:
    try:
        r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                           text=True, timeout=20)
        return bool(r.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_name() -> str:
    name = ""
    if sys.platform == "win32":
        try:
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name = winreg.QueryValueEx(k, "ProcessorNameString")[0]
        except OSError:
            name = ""
    return " ".join((name or platform.processor() or platform.machine()).split())


def rel(p: Path) -> str:
    """A path relative to the repository, with forward slashes (no absolute path in any output)."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).name


# ---------------------------------------------------------------- runs

def run_convert(inp: Path, out: Path, attempts: int) -> tuple[dict, int, str]:
    """``cadflash convert INPUT -o OUT`` (with STEP); up to ``attempts`` runs until one converges.
    Returns (summary, attempts used, command as a user types it)."""
    command = f"cadflash convert {inp.name} -o run"
    summary, used = None, 0
    for k in range(max(1, attempts)):
        used = k + 1
        if out.exists():
            shutil.rmtree(out)
        log(f"convert {inp.name}, attempt {used}")
        r = subprocess.run([sys.executable, "-m", "cadflash", "convert", str(inp), "-o", str(out)], cwd=ROOT,
                           capture_output=True, text=True)
        if r.returncode != 0 or not (out / "summary.json").is_file():
            raise RecordError(f"cadflash convert failed (exit {r.returncode}): {r.stderr.strip()[-400:]}")
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        line = next((x for x in r.stdout.splitlines() if x.startswith("result:")), "")
        log(line or f"status {summary.get('status')}")
        if summary.get("status") == "converged":
            break
    return summary, used, command


def run_sketch(seed: int, family: str, level: int, out: Path) -> tuple[Path, str]:
    if out.exists():
        shutil.rmtree(out)
    command = f"cadflash demo b --seed {seed} --family {family} --level {level}"
    log(command)
    r = subprocess.run([sys.executable, "-m", "cadflash", "demo", "b", "--seed", str(seed), "--family", family,
                        "--level", str(level), "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    run = out / f"b-{seed}"
    if r.returncode != 0 or not (run / "trace.jsonl").is_file():
        raise RecordError(f"cadflash demo b failed (exit {r.returncode}): {r.stderr.strip()[-400:]}")
    return run, command


# ---------------------------------------------------------------- server and browser

def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_server(trace: Path, reel: dict, out_dir: Path):
    """The local server of ``cadflash ui TRACE`` with the given reel as its (cached) ``/api/reel``
    answer: the same reel the GIF shows, with its credit line, and live editing through
    ``/api/execute``."""
    import uvicorn

    from cadflash.ui.server import create_app

    app = create_app(trace, out_dir=out_dir)
    app.state.reel = (app.state.trace_path, reel, None)  # the server's own reel cache
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    t = time.time()
    while not srv.started:
        if time.time() - t > 30:
            raise RecordError("the local server did not start")
        time.sleep(0.02)
    return srv, th, f"http://127.0.0.1:{port}"


def launch(pw):
    errors = []
    for channel in ("chrome", "msedge"):
        try:
            return pw.chromium.launch(channel=channel, headless=True, args=BROWSER_ARGS), channel
        except Exception as e:  # not installed or cannot start
            errors.append(f"{channel}: {str(e).splitlines()[0] if str(e) else type(e).__name__}")
    raise RecordError("cannot launch Chrome or Edge:\n" + "\n".join(errors))


def capture(url: str, frames_dir: Path, *, want_live: bool, max_seconds: float | None = None) -> dict:
    """Open the showcase at ``url`` and write one PNG per frame. Returns the page's facts: the
    duration, segments, live flag, hud at every frame (compact) and console errors."""
    from playwright.sync_api import sync_playwright

    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    errors: list[str] = []
    huds: list[dict] = []
    with sync_playwright() as pw:
        browser, channel = launch(pw)
        try:
            ctx = browser.new_context(viewport={"width": DESIGN[0], "height": DESIGN[1]}, device_scale_factor=SCALE)
            page = ctx.new_page()
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            page.add_style_tag(path=str(ROOT / "tools" / "public_demo.css"))
            if not want_live:
                # Keep progress visible at GIF scale while a thin sketch arc finishes.
                page.add_style_tag(content=SKETCH_PROGRESS)
            page.wait_for_function("() => window.__showcase && (window.__showcase.ready || window.__showcase.error)",
                                   timeout=120_000)
            info = page.evaluate("() => ({ready: __showcase.ready, error: __showcase.error, live: __showcase.live, "
                                 "duration: __showcase.duration, segments: __showcase.segments, "
                                 "reels: __showcase.reels})")
            if not info["ready"]:
                raise RecordError(f"the showcase did not start: {info['error']}")
            if want_live and not info["live"]:
                raise RecordError("the edit is not live (the page found no server); decision 0049 item 5 wants the "
                                  "recorded hero's edit live")
            dur = float(info["duration"])
            if max_seconds:
                dur = min(dur, max_seconds)
            n = int(round(dur * FPS))
            log(f"{channel}: {n} frames of {dur:.2f} s at {FPS} fps, live edit {info['live']}")
            # step windows from the pure hud (for stills and provenance)
            info["steps"] = page.evaluate("""(n) => {
                const out = []; let cur = null;
                for (let k = 0; k <= n; k++) {
                  const t = k / 100, h = __showcase.hudAt(t);
                  const i = h && h.segment === 'build' && h.step ? h.step.index : null;
                  if (i !== cur) { if (cur !== null) out[out.length - 1].t1 = t; if (i !== null) out.push({i, t0: t, t1: null}); cur = i; }
                }
                if (cur !== null) out[out.length - 1].t1 = n / 100;
                return out; }""", int(dur * 100))
            t0 = time.perf_counter()
            for k in range(n):
                page.evaluate("(t) => __showcase.seek(t)", k / FPS)
                page.screenshot(path=str(frames_dir / f"f{k:05d}.png"), type="png")
                h = page.evaluate("() => __showcase.hud()")
                huds.append(_compact_hud(h, k / FPS))
                if k and k % 50 == 0:
                    el = time.perf_counter() - t0
                    log(f"  frame {k}/{n}, {el:.0f} s, about {el / k * (n - k):.0f} s left")
            info["frames"] = n
            info["capture_s"] = round(time.perf_counter() - t0, 1)
            info["browser"] = channel
        finally:
            browser.close()
    info["huds"] = huds
    info["console_errors"] = errors
    return info


def _compact_hud(h: dict, t: float) -> dict:
    h = h or {}
    c = h.get("clock") or {}
    e = h.get("edit") or None
    m = h.get("metric") or {}
    out = {"t": round(t, 3), "segment": h.get("segment"), "clock": c.get("text"), "slowdown": c.get("slowdown"),
           "real_ms": c.get("realMs"), "metric": m.get("name"), "value": m.get("value"), "ops": h.get("ops"),
           "status": h.get("status")}
    if e:
        out["edit"] = {"param": e.get("param"), "value": e.get("value"), "ms": e.get("ms"), "source": e.get("source"),
                       "pointer": bool(e.get("pointer"))}
    if h.get("endcard"):
        out["endcard"] = {"command": h["endcard"].get("command"), "lines": h["endcard"].get("lines")}
    if h.get("badges"):
        out["badges"] = [f"{b.get('text')} {b.get('sub') or ''}".strip() for b in h["badges"]]
    return out


# ---------------------------------------------------------------- encoding

def encode_video(frames: Path, out: Path, kind: str, budget: int) -> dict:
    src = ["-framerate", str(FPS), "-i", str(frames / "f%05d.png")]
    tries = [18, 20, 23, 26, 29, 32] if kind == "mp4" else [32, 35, 38, 41, 44]
    for q in tries:
        if kind == "mp4":
            ffmpeg(src + ["-c:v", "libx264", "-preset", "slow", "-crf", str(q), "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(out)])
        else:
            ffmpeg(src + ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(q), "-row-mt", "1", "-deadline", "good",
                          "-cpu-used", "2", "-pix_fmt", "yuv420p", str(out)])
        size = out.stat().st_size
        if size <= budget:
            return {"crf": q, "bytes": size}
        log(f"  {out.name} at crf {q}: {size:,} bytes, over {budget:,}; next")
    raise RecordError(f"{out.name} stays over its budget of {budget:,} bytes")


def encode_gif(frames: Path, out: Path, budget: int, target: int | None = None) -> dict:
    """Every second frame (12.5 fps), Lanczos to 960, one global palette; reductions in the order
    of decision 0050 item 4 when over budget (never by cutting steps)."""
    ladder = [(256, 12.5, 960), (128, 12.5, 960), (128, 10.0, 960), (128, 10.0, 900), (128, 10.0, 864)]
    for colors, fps, width in ladder:
        vf = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
              f"[a]palettegen=stats_mode=diff:max_colors={colors}[p];"
              f"[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")
        ffmpeg(["-framerate", str(FPS), "-i", str(frames / "f%05d.png"), "-vf", vf, "-loop", "0", str(out)])
        size = out.stat().st_size
        if size <= (target or budget):
            return {"colors": colors, "fps": fps, "width": width, "bytes": size}
        log(f"  {out.name} with {colors} colours, {fps} fps, {width} px: {size:,} bytes; next reduction")
    size = out.stat().st_size
    if size > budget:
        raise RecordError(f"{out.name} stays over its budget of {budget:,} bytes")
    colors, fps, width = ladder[-1]
    return {"colors": colors, "fps": fps, "width": width, "bytes": size}


def write_poster(frame: Path, out: Path, budget: int) -> dict:
    from PIL import Image

    with Image.open(frame) as im:
        im = im.convert("RGB")
        im.save(out, optimize=True)
        how = "png rgb"
        if out.stat().st_size > budget:
            for colors in (256, 192, 128):
                im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
                    out, optimize=True)
                how = f"png {colors} colours"
                if out.stat().st_size <= budget:
                    break
    size = out.stat().st_size
    if size > budget:
        raise RecordError(f"{out.name} is {size:,} bytes, over {budget:,}")
    return {"bytes": size, "how": how}


# ---------------------------------------------------------------- plans and stills

def make_plan(info: dict, kind: str, stills: dict) -> dict:
    motion = ["scan", "build", "edit"] if kind == "mesh" else ["scan", "fit"]
    return {"fps": FPS, "design": list(DESIGN), "segments": info["segments"], "motion": motion,
            "text_regions": TEXT_REGIONS, "text_after": "intro", "holds": [], "stills": stills,
            "gif_fps": 12.5, "thresholds": dict(THRESHOLDS.get(kind, {}))}


def hero_stills(info: dict) -> dict:
    seg = {s["id"]: s for s in info["segments"]}
    steps = info.get("steps") or []
    fr = 1.0 / FPS

    def mid(i):
        return round((seg[i]["t0"] + seg[i]["t1"]) / 2, 3) if i in seg else None

    out = {"a_intro": round(seg["intro"]["t1"] - 0.3, 3) if "intro" in seg else None,
           "b_scan": mid("scan")}
    if len(steps) >= 1:
        out["c_step1"] = round(steps[0]["t1"] - 2 * fr, 3)
    if len(steps) >= 3:
        out["d_step3"] = round(steps[2]["t1"] - 2 * fr, 3)
    if "build" in seg:
        out["e_build_end"] = round(seg["build"]["t1"] - fr, 3)
    out["f_cleanup"] = round(seg["cleanup"]["t1"] - 0.2, 3) if "cleanup" in seg else None
    out["g_edit"] = mid("edit")
    out["h_export"] = round(seg["export"]["t1"] - 0.1, 3) if "export" in seg else None
    out["i_end"] = mid("end")
    return {k: v for k, v in out.items() if v is not None}


def sketch_stills(info: dict) -> dict:
    seg = {s["id"]: s for s in info["segments"]}
    out = {}
    for i, k in enumerate(("intro", "scan", "fit", "constraints", "export")):
        if k in seg:
            out[f"{chr(97 + i)}_{k}"] = round((seg[k]["t0"] + seg[k]["t1"]) / 2, 3)
    if "fit" in seg:
        out["f_fit_end"] = round(seg["fit"]["t1"] - 1.0 / FPS, 3)
    return out


def edit_holds(huds: list[dict], pad: int = 3) -> list[list[float]]:
    """The planned holds of the edit: runs of frames where the slider value does not change (the
    pointer reaching for the knob, the pause at the end of the drag), widened by ``pad`` frames for
    the easing on either side. The frame check skips its motion test there."""
    out, start = [], None
    for k in range(1, len(huds)):
        a, b = huds[k - 1].get("edit"), huds[k].get("edit")
        same = bool(a and b and a.get("param") == b.get("param") and a.get("value") == b.get("value"))
        if same and start is None:
            start = k - 1
        if (not same or k == len(huds) - 1) and start is not None:
            end = k if same else k - 1
            if end - start >= 2:
                out.append([round((start - pad) / FPS, 3), round((end + pad) / FPS, 3)])
            start = None
    return out


def segment_stats(info: dict) -> list[dict]:
    """Per segment: its time on screen and the clock statements shown in it (first and last)."""
    out = []
    for s in info["segments"]:
        hs = [h for h in info["huds"] if h["segment"] == s["id"]]
        texts = [h["clock"] for h in hs if h.get("clock")]
        slows = sorted({h["slowdown"] for h in hs if isinstance(h.get("slowdown"), (int, float))})
        out.append({"id": s["id"], "t0": round(s["t0"], 3), "t1": round(s["t1"], 3),
                    "slowdown": slows[0] if len(slows) == 1 else (slows or None),
                    "clock_first": texts[0] if texts else None, "clock_last": texts[-1] if texts else None})
    return out


def edit_stats(info: dict) -> dict | None:
    eds = [h["edit"] for h in info["huds"] if h.get("edit")]
    if not eds:
        return None
    ms = [e["ms"] for e in eds if isinstance(e.get("ms"), (int, float))]
    params = []
    for e in eds:
        if e["param"] not in params:
            params.append(e["param"])
    return {"params": params, "sources": sorted({e["source"] for e in eds if e.get("source")}),
            "frames": len(eds), "ms_min": round(min(ms), 1) if ms else None,
            "ms_median": round(sorted(ms)[len(ms) // 2], 1) if ms else None,
            "ms_max": round(max(ms), 1) if ms else None,
            "pointer": "scripted (drawn by the page, labelled 'scripted' once)" if any(e["pointer"] for e in eds)
            else None}


def media_dir(arg: str | None) -> Path:
    """The folder the clips are written to: ``docs/media`` unless ``--media`` names another."""
    if not arg:
        return ROOT / "docs" / "media"
    p = Path(arg)
    return p if p.is_absolute() else ROOT / p


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def write_hero_json(entry_name: str, entry: dict) -> Path:
    p = MEDIA / "hero.json"
    data = _load_json(p) or {"about": "Provenance of docs/media and every number on screen (decision 0049 "
                                      "item 8). Written by tools/record_demo.py."}
    data[entry_name] = entry
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return p


def check(frames: Path, plan: dict, plan_path: Path, names: list[str], stills_dir: Path, gif: Path | None) -> dict:
    plan = dict(plan)
    plan["media"] = {k: dict(BUDGET[k]) for k in names}
    for k in names:  # a GIF reduced by the ladder of decision 0050 item 4 is checked at its own size
        if k.endswith(".gif") and plan.get("gif"):
            w = plan["gif"]["width"]
            plan["media"][k].update(width=w, height=int(round(w * DESIGN[1] / DESIGN[0] / 2)) * 2,
                                    fps=plan["gif"]["fps"])
    if "gif" in plan and plan["gif"].get("fps"):
        plan["gif_fps"] = plan["gif"]["fps"]
    plan_path.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    res = check_frames.check_dir(frames, plan)
    res["failures"] += check_frames.check_media(plan, MEDIA)
    res["ok"] = not res["failures"]
    files = check_frames.frame_files(frames)
    written = check_frames.write_stills(files, plan, stills_dir, gif=gif)
    log(f"frame check: {'passed' if res['ok'] else 'FAILED'} {json.dumps(res['stats'])}")
    for f in res["failures"]:
        log(f"  FAIL {f}")
    log("look at these stills (text readable at 960 px, nothing overlapping, nothing cut off):")
    for w in written:
        log(f"  {rel(w)}")
    return res


# ---------------------------------------------------------------- hero

def record_hero(args) -> int:
    from cadflash import __version__
    from cadflash.ui.reel import build_reel, embedded_size, validate_reel, write_reel

    inp = (ROOT / args.input) if not Path(args.input).is_absolute() else Path(args.input)
    if not inp.is_file():
        raise RecordError(f"no such input: {args.input}")
    work = WORK / "hero"
    work.mkdir(parents=True, exist_ok=True)
    run = work / "run"
    stem = inp.stem
    cred = credit_for(stem)
    if args.reuse_run and (run / "summary.json").is_file():
        summary, command = json.loads((run / "summary.json").read_text(encoding="utf-8")), \
            f"cadflash convert {inp.name} -o run"
        attempts = (_load_json(work / "attempts.json") or {}).get("attempts")
        log("reusing the run folder of an earlier recording")
    else:
        summary, attempts, command = run_convert(inp, run, args.attempts)
        (work / "attempts.json").write_text(json.dumps({"attempts": attempts}), encoding="utf-8")
    sweeps = args.sweep or (HERO_SWEEPS if stem == "thingi_65004" else "auto")
    reel = build_reel(run, name=stem, title=cred["title"], credit=cred["credit"], license=cred["license"],
                      url=cred["url"], generated=False, split="dev", sweeps=sweeps)
    validate_reel(reel)
    write_reel(reel, work / f"{stem}.reel.json")
    log(f"reel: {len(reel['steps'])} steps, {len(reel['edit']['sweeps'])} sweeps, "
        f"{embedded_size(reel):,} bytes embedded")
    if not reel["edit"]["sweeps"]:
        raise RecordError("the reel has no valid edit sweep, so the clip would have no edit segment")

    srv, th, base = start_server(run / "trace.jsonl", reel, work / "ui")
    try:
        info = capture(base + "/showcase?capture=1", work / "frames", want_live=True)
    finally:
        srv.should_exit = True
        th.join(timeout=10)
    if info["console_errors"]:
        raise RecordError("console errors while recording: " + " | ".join(info["console_errors"][:3]))
    frames = work / "frames"
    (work / "huds.json").write_text(json.dumps(info["huds"]), encoding="utf-8")

    MEDIA.mkdir(parents=True, exist_ok=True)
    log("encoding")
    mp4 = encode_video(frames, MEDIA / "hero.mp4", "mp4", BUDGET["hero.mp4"]["bytes"])
    webm = encode_video(frames, MEDIA / "hero.webm", "webm", BUDGET["hero.webm"]["bytes"])
    gif = encode_gif(frames, MEDIA / "hero.gif", BUDGET["hero.gif"]["bytes"], GIF_TARGET["hero.gif"])
    stills = hero_stills(info)
    seg = {s["id"]: s for s in info["segments"]}
    poster_t = seg["build"]["t1"] - 1.0 / FPS
    poster_k = min(info["frames"] - 1, int(round(poster_t * FPS)))
    poster = write_poster(frames / f"f{poster_k:05d}.png", MEDIA / "hero.png", BUDGET["hero.png"]["bytes"])

    plan = make_plan(info, "mesh", stills)
    plan["holds"] = edit_holds(info["huds"])
    plan["gif"] = gif
    res = check(frames, plan, work / "plan.json", ["hero.gif", "hero.mp4", "hero.webm", "hero.png"],
                work / "stills", MEDIA / "hero.gif")

    fin = reel["final"]
    timing = reel["timing"]
    segs = segment_stats(info)
    build = next(s for s in segs if s["id"] == "build")
    if not isinstance(build["slowdown"], (int, float)):
        raise RecordError(f"the build's slow-down factor is not one computed number: {build['slowdown']}")
    edit = edit_stats(info)
    if edit is None or "live" not in edit["sources"]:
        raise RecordError("the recorded edit was not live")
    end = next((h for h in reversed(info["huds"]) if h.get("endcard")), None)
    sizes = {n: (MEDIA / n).stat().st_size for n in ("hero.gif", "hero.mp4", "hero.webm", "hero.png")}
    entry = {
        "input": {"file": inp.name, "repo_path": rel(inp), "triangles": reel["source"]["triangles"],
                  "title": cred["title"], "credit": cred["credit"], "license": cred["license"], "url": cred["url"],
                  "split": "dev"},
        "command": command,
        "reel_command": f"cadflash reel run -o {stem}.reel.json (built in tools/record_demo.py with the credit above)",
        "cadflash": __version__, "commit": git_commit(), "worktree_modified": git_dirty(),
        "date": _dt.date.today().isoformat(), "cpu": cpu_name(), "os": f"{platform.system()} {platform.release()}",
        "attempts": attempts,
        "run": {"status": fin["status"], "exact_iou": fin["exact_iou"], "loop_iou": fin["loop_iou"],
                "steps": len(reel["steps"]), "ops_raw": fin["ops_raw"], "ops": fin["ops"],
                "params": fin["counts"]["params"], "shared_params": fin["counts"]["shared"],
                "loop_ms": timing["loop_ms"], "total_ms": timing["total_ms"], "pre_ms": timing["pre_ms"],
                "cleanup_ms": timing["cleanup_ms"], "export_ms": timing["export_ms"], "step_ms": timing["step_ms"],
                "outputs": fin["outputs"]},
        "clip": {"seconds": round(info["frames"] / FPS, 2), "fps": FPS, "frames": info["frames"],
                 "design": list(DESIGN), "device_scale_factor": SCALE, "browser": info["browser"],
                 "renderer": "headless browser, software WebGL (SwiftShader), seeked frame by frame",
                 "capture_s": info["capture_s"], "segments": segs,
                 "build_slowdown": build["slowdown"],
                 "steps_on_screen": info.get("steps")},
        "edit": edit,
        "end_card": end and {"command": end["endcard"]["command"], "lines": end["endcard"]["lines"]},
        "media": {
            "hero.gif": {"bytes": sizes["hero.gif"], "width": gif["width"], "fps": gif["fps"],
                         "colors": gif["colors"]},
            "hero.mp4": {"bytes": sizes["hero.mp4"], "width": 1920, "height": 1080, "fps": FPS, "codec": "H.264",
                         "crf": mp4["crf"]},
            "hero.webm": {"bytes": sizes["hero.webm"], "width": 1920, "height": 1080, "fps": FPS, "codec": "VP9",
                          "crf": webm["crf"]},
            "hero.png": {"bytes": sizes["hero.png"], "width": 1920, "height": 1080, "t": round(poster_k / FPS, 2),
                         "what": "end of the build", "encoding": poster["how"]},
        },
        "frame_check": {"ok": res["ok"], "failures": res["failures"], "stats": res["stats"]},
        "pointer": "scripted",
    }
    write_hero_json("hero", entry)
    log(f"wrote {rel(MEDIA)}/hero.gif ({sizes['hero.gif']:,} B), hero.mp4 ({sizes['hero.mp4']:,} B), "
        f"hero.webm ({sizes['hero.webm']:,} B), hero.png ({sizes['hero.png']:,} B), hero.json")
    if not args.keep_frames:
        shutil.rmtree(frames, ignore_errors=True)
    return 0 if res["ok"] else 1


# ---------------------------------------------------------------- sketch

def record_sketch(args) -> int:
    from cadflash import __version__
    from cadflash.ui.reel import build_reel, validate_reel, write_reel
    from cadflash.ui.showcase import write_showcase_html

    work = WORK / "sketch"
    run, command = run_sketch(args.seed, args.family, args.level, work / "run")
    credit = f"generated by cadflash ({args.family}, level {args.level}, seed {args.seed})"
    reel = build_reel(run, name="sketch", title="Sketch to DXF", credit=credit, license="generated", generated=True)
    validate_reel(reel)
    write_reel(reel, work / "sketch.reel.json")
    page = work / "sketch.html"
    write_showcase_html([reel], page, title="cadflash sketch")
    info = capture(page.resolve().as_uri() + "?capture=1", work / "frames", want_live=False)
    if info["console_errors"]:
        raise RecordError("console errors while recording: " + " | ".join(info["console_errors"][:3]))
    frames = work / "frames"
    MEDIA.mkdir(parents=True, exist_ok=True)
    mp4 = encode_video(frames, MEDIA / "sketch.mp4", "mp4", BUDGET["sketch.mp4"]["bytes"])
    gif = encode_gif(frames, MEDIA / "sketch.gif", BUDGET["sketch.gif"]["bytes"])
    plan = make_plan(info, "sketch", sketch_stills(info))
    plan["gif"] = gif
    res = check(frames, plan, work / "plan.json", ["sketch.gif", "sketch.mp4"], work / "stills", MEDIA / "sketch.gif")
    summary = _load_json(run / "summary.json") or {}
    segs = segment_stats(info)
    end = next((h for h in reversed(info["huds"]) if h.get("clock")), {})
    entry = {
        "input": {"generated": True, "family": args.family, "level": args.level, "seed": args.seed,
                  "credit": credit},
        "command": command, "cadflash": __version__, "commit": git_commit(), "worktree_modified": git_dirty(),
        "date": _dt.date.today().isoformat(), "cpu": cpu_name(), "os": f"{platform.system()} {platform.release()}",
        "attempts": 1,
        "run": {"status": summary.get("status"), "steps": summary.get("steps"),
                "coverage": (summary.get("metrics") or {}).get("coverage"),
                "loop_ms": ((summary.get("timing") or {}).get("total_ms") or {}).get("sum"),
                "outputs": reel.get("outputs")},
        "clip": {"seconds": round(info["frames"] / FPS, 2), "fps": FPS, "frames": info["frames"],
                 "browser": info["browser"], "capture_s": info["capture_s"], "segments": segs,
                 "clock_last": end.get("clock")},
        "media": {"sketch.gif": {"bytes": (MEDIA / "sketch.gif").stat().st_size, "width": gif["width"],
                                 "fps": gif["fps"], "colors": gif["colors"]},
                  "sketch.mp4": {"bytes": (MEDIA / "sketch.mp4").stat().st_size, "width": 1920, "height": 1080,
                                 "fps": FPS, "codec": "H.264", "crf": mp4["crf"]}},
        "frame_check": {"ok": res["ok"], "failures": res["failures"], "stats": res["stats"]},
    }
    write_hero_json("sketch", entry)
    log(f"wrote {rel(MEDIA)}/sketch.gif ({entry['media']['sketch.gif']['bytes']:,} B), "
        f"sketch.mp4 ({entry['media']['sketch.mp4']['bytes']:,} B)")
    if not args.keep_frames:
        shutil.rmtree(frames, ignore_errors=True)
    return 0 if res["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record the demo clips from the showcase page (plan-demo section 7).")
    ap.add_argument("what", choices=["hero", "sketch", "all"])
    ap.add_argument("--input", default=HERO_INPUT, help="hero: the mesh to convert (repository-relative path)")
    ap.add_argument("--attempts", type=int, default=1, help="hero: convert runs until one converges (default 1)")
    ap.add_argument("--reuse-run", action="store_true", help="hero: keep the run folder of an earlier recording")
    ap.add_argument("--sweep", action="append", default=None, metavar="NAME[=LO:HI]",
                    help="hero: edit sweeps instead of the chosen ones (as cadflash reel --sweep)")
    ap.add_argument("--seed", type=int, default=SKETCH["seed"])
    ap.add_argument("--family", default=SKETCH["family"])
    ap.add_argument("--level", type=int, default=SKETCH["level"])
    ap.add_argument("--keep-frames", action="store_true", help="keep the PNG frames under cadflash_out/demo/")
    ap.add_argument("--media", default=None, metavar="DIR",
                    help="write the clips, poster and hero.json here instead of docs/media (relative paths are "
                         "read from the repository root), so a trial recording leaves docs/media unchanged")
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    global MEDIA
    MEDIA = media_dir(args.media)
    rc = 0
    try:
        if args.what in ("hero", "all"):
            rc |= record_hero(args)
        if args.what in ("sketch", "all"):
            rc |= record_sketch(args)
    except RecordError as e:
        print(f"record_demo: {e}", file=sys.stderr)
        return 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
