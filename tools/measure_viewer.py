"""Numbers for the viewer results files: static bundle size, shared replay sizes, time to ready,
frame rate in headless Chrome (software WebGL2 through SwiftShader, so a lower bound), and with
``--edit N`` the live preview round trip of the Parameters panel (docs/results/m2-F-viewer.md).

    python tools/measure_viewer.py TRACE_A [TRACE_B ...] [--ms 2000]
    python tools/measure_viewer.py --edit 20          # 12-operation generated flange, local server

The edit measurement changes one parameter 20 times through the page (fill the number field, wait
until the exact mesh is drawn). "round trip" is the page's own figure: request sent -> answer
decoded -> mesh drawn; the 60 ms debounce before the request is not included and is listed apart.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "ui"))

BROWSER_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


def free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_server(trace: Path, out_dir: Path):
    """The viewer server on a free local port, in a thread of this process."""
    import threading
    import time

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
    """Headless Chrome (Edge as a fallback) from the browsers already installed."""
    errors = []
    for channel in ("chrome", "msedge"):
        try:
            return pw.chromium.launch(channel=channel, headless=True, args=BROWSER_ARGS)
        except Exception as e:
            errors.append(f"{channel}: {e}")
    raise SystemExit("cannot launch Chrome or Edge:\n" + "\n".join(errors))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="*")
    ap.add_argument("--ms", type=int, default=2000, help="duration of the frame-rate measurement")
    ap.add_argument("--edit", type=int, default=0, help="measure N parameter edits on the generated flange")
    ap.add_argument("--param", default="mount_hole_d", help="parameter to edit (flange table)")
    ap.add_argument("--work", default="cadflash_out/measure-edit")
    ap.add_argument("--same-process", action="store_true",
                    help="run the server in a thread of this process (default: its own process, as `cadflash ui`)")
    args = ap.parse_args(argv)
    if args.edit:
        print(json.dumps(measure_edit(args.edit, args.param, Path(args.work), not args.same_process), indent=1))
        if not args.traces:
            return 0

    from playwright.sync_api import sync_playwright

    from cadflash.ui.server import STATIC
    from cadflash.ui.share import build_share_html, bundle_modules

    files = sorted(p for p in STATIC.iterdir() if p.is_file())
    raw = sum(p.stat().st_size for p in files)
    js = bundle_modules().encode("utf-8")
    out = {"static_files": {p.name: p.stat().st_size for p in files}, "static_total_bytes": raw,
           "static_total_gzip_bytes": sum(len(gzip.compress(p.read_bytes(), 9)) for p in files),
           "bundled_js_bytes": len(js), "runs": []}
    tmp = Path(tempfile.mkdtemp(prefix="cadflash-measure-"))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=BROWSER_ARGS)
        for t in args.traces:
            t = Path(t)
            html = build_share_html(t)
            share = tmp / (t.parent.name + ".html")
            share.write_text(html, encoding="utf-8")
            row = {"trace": str(t), "trace_bytes": t.stat().st_size, "share_bytes": share.stat().st_size}
            srv, th, url = start_server(t, tmp)
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 860})
                t0 = time.perf_counter()
                page.goto(url)
                page.wait_for_function("window.__cadflash && window.__cadflash.ready", timeout=30000)
                row["served_ready_ms"] = round((time.perf_counter() - t0) * 1000)
                info = page.evaluate("__cadflash.info()")
                row["track"] = info["track"]
                row["frames"] = page.evaluate("__cadflash.frames")
                page.evaluate("__cadflash.goto(__cadflash.frames - 2)")  # last step: voxel part + overlays
                fps = page.evaluate(f"__cadflash.measureFps({args.ms})")
                if fps:
                    row["fps_two_panes"] = round(fps["fps"], 1)
                    row["fps_frames"] = fps["frames"]
                    row["canvas_px"] = page.evaluate("[...document.querySelectorAll('#view-rebuild canvas.gl')].map(c => [c.width, c.height])[0]")
                page.close()
                page = browser.new_page(viewport={"width": 1440, "height": 860})
                t0 = time.perf_counter()
                page.goto(share.resolve().as_uri())
                page.wait_for_function("window.__cadflash && window.__cadflash.ready", timeout=30000)
                row["share_ready_ms"] = round((time.perf_counter() - t0) * 1000)
                page.close()
            finally:
                srv.should_exit = True
                th.join(timeout=10)
            out["runs"].append(row)
        out["browser"] = browser.version
        browser.close()
    print(json.dumps(out, indent=1))
    return 0


def _stats(xs):
    import statistics

    xs = sorted(xs)
    return {"n": len(xs), "median": round(statistics.median(xs), 1), "p90": round(xs[min(len(xs) - 1, int(0.9 * len(xs)))], 1),
            "min": round(xs[0], 1), "max": round(xs[-1], 1)}


def _server_process(trace: Path, work: Path):
    """``python -m cadflash ui TRACE`` in its own process, as a user runs it; returns (process, url)."""
    import os
    import subprocess
    import urllib.request

    port = free_port()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.Popen([sys.executable, "-m", "cadflash", "ui", str(trace), "--port", str(port), "--no-browser",
                             "--out", str(work)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/"
    t = time.time()
    while True:
        try:
            with urllib.request.urlopen(url + "api/health", timeout=2) as r:
                if r.status == 200:
                    return proc, url
        except OSError:
            pass
        if proc.poll() is not None or time.time() - t > 60:
            proc.kill()
            raise SystemExit("the viewer server did not start")
        time.sleep(0.2)


def measure_edit(n: int, param: str, work: Path, separate: bool = True) -> dict:
    from playwright.sync_api import sync_playwright
    from paramparts import flange_program, flange_table, write_flange_run

    trace = write_flange_run(work / "run", summary=None)
    table = {p["name"]: p for p in flange_table()["params"]}[param]
    lo, hi = table["min"], table["max"]
    values = [round(lo + (hi - lo) * (0.25 + 0.5 * ((k * 7) % n) / max(1, n - 1)), 3) for k in range(n + 1)]
    out = {"part": "generated flange (tests/ui/paramparts.py)", "operations": len(flange_program()), "param": param,
           "edits": n, "debounce_ms": 60, "server": "own process" if separate else "thread of the measuring process"}
    if separate:
        proc, url = _server_process(trace, work)
    else:
        srv, th, url = start_server(trace, work)
    try:
        with sync_playwright() as pw:
            browser = launch(pw)
            page = browser.new_page(viewport={"width": 1440, "height": 860})
            page.goto(url)
            page.wait_for_function("window.__cadflash && window.__cadflash.ready", timeout=30000)
            page.evaluate("__cadflash.goto(__cadflash.frames - 1)")
            field = page.locator(f"#params-panel .prow[data-name='{param}'] input[type=number]")
            wall = []
            for k, v in enumerate(values):  # the first edit warms the server up and is not counted
                before = page.evaluate("__cadflash.params().previews")
                t0 = time.perf_counter()
                field.fill(str(v))
                page.wait_for_function(f"__cadflash.params().previews > {before}", polling=5, timeout=30000)
                if k:
                    wall.append((time.perf_counter() - t0) * 1000)
            info = page.evaluate("__cadflash.params()")
            rt = info["roundTrips"][1:]
            out["round_trip_ms"] = _stats(rt)
            parts = info["parts"][1:]
            for i, k in enumerate(("fetch_and_parse_ms", "mesh_geometry_ms", "draw_ms", "server_reported_ms")):
                out["round_trip_parts"] = out.get("round_trip_parts", {})
                out["round_trip_parts"][k] = _stats([x[i] for x in parts])
            out["edit_to_drawn_ms_incl_debounce_and_playwright"] = _stats(wall)
            out["faces"] = info["last"]["faces"]
            out["errors"] = info["errors"]
            out["browser"] = browser.version
            browser.close()
        # server side alone: the same requests through the app, no browser
        from cadflash.ui.server import execute_program

        prog, tab = flange_program(), flange_table()
        srv_ms, clean_ms = [], []
        for v in values[1:]:
            t0 = time.perf_counter()
            execute_program({"program": prog, "params": tab, "values": {param: v + 1e-3}, "preview": "mesh",
                             "fast": True})
            srv_ms.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            execute_program({"program": prog, "params": tab, "values": {param: v + 1e-3}, "preview": "mesh"})
            clean_ms.append((time.perf_counter() - t0) * 1000)
        out["server_preview_ms"] = _stats(srv_ms)
        out["server_cleanliness_followup_ms"] = _stats(clean_ms)
    finally:
        if separate:
            proc.terminate()
            proc.wait(timeout=20)
        else:
            srv.should_exit = True
            th.join(timeout=10)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
