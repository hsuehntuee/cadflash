"""Numbers for docs/results/m1-D-viewer.md: static bundle size, shared replay sizes, time to ready,
and frame rate in headless Chrome (software WebGL2 through SwiftShader, so a lower bound).

    python tools/measure_viewer.py TRACE_A [TRACE_B ...] [--ms 2000]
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

from record_hero import BROWSER_ARGS, start_server  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--ms", type=int, default=2000, help="duration of the frame-rate measurement")
    args = ap.parse_args(argv)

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


if __name__ == "__main__":
    raise SystemExit(main())
