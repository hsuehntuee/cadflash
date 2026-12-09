"""External baseline: potrace (``potracer``, GPL; decision 0030) on one sketch image.

    python bench/baselines/run_potrace.py IN.png OUT.json [--blacklevel 0.5]

This is the only file of the repository that imports ``potrace``. It runs as its own process
(started by ``bench/bench_b.py --potrace``), reads a PNG, traces it and writes JSON:

``{"tool", "version", "width", "height", "ms", "n_curves", "n_segments", "n_corner",
"n_bezier", "closed_curves", "curves": [{"closed": true, "segments": n, "points": [[x, y],
...]}]}``. Points are sampled along every segment (corners as their two straight pieces, Bezier
segments at 16 points) in pixel coordinates with pixel centres at integers, ``x`` to the right,
``y`` down (the convention of ``cadflash.track_b.generator.px_to_mm``). Potrace outlines the ink,
so a stroke comes back as its two edges: entity counts and distances are reported, F1 is not.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def _bezier(p0, c1, c2, p1, n: int = 16):
    t = np.linspace(0.0, 1.0, n + 1)[1:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * c1 + 3 * (1 - t) * (t ** 2) * c2 + (t ** 3) * p1


def trace_image(gray: np.ndarray, blacklevel: float = 0.5) -> dict:
    import potrace  # GPL: only here, in a separate process

    t = time.perf_counter()
    # potracer marks pixels brighter than 255 * blacklevel as paper and inverts: dark ink is traced
    data = np.asarray(gray) > 255.0 * blacklevel
    path = potrace.Bitmap(data, blacklevel=blacklevel).trace()
    ms = (time.perf_counter() - t) * 1000.0
    curves, n_corner, n_bezier = [], 0, 0
    for c in path.curves:
        cur = np.array([c.start_point.x, c.start_point.y], dtype=np.float64)
        pts = [cur.copy()]
        for s in c.segments:
            end = np.array([s.end_point.x, s.end_point.y], dtype=np.float64)
            if s.is_corner:
                n_corner += 1
                mid = np.array([s.c.x, s.c.y], dtype=np.float64)
                for a, b in ((cur, mid), (mid, end)):
                    k = max(1, int(np.ceil(np.linalg.norm(b - a))))
                    pts.extend(a + (b - a) * (np.arange(1, k + 1)[:, None] / k))
            else:
                n_bezier += 1
                c1 = np.array([s.c1.x, s.c1.y], dtype=np.float64)
                c2 = np.array([s.c2.x, s.c2.y], dtype=np.float64)
                pts.extend(_bezier(cur, c1, c2, end))
            cur = end
        arr = np.asarray(pts) - 0.5  # potrace uses pixel corners; pixel centres at integers
        curves.append({"closed": True, "segments": len(c.segments), "points": np.round(arr, 3).tolist()})
    try:
        import importlib.metadata as md

        version = md.version("potracer")
    except Exception:
        version = "unknown"
    return {"tool": "potrace", "package": "potracer", "version": version, "width": int(gray.shape[1]),
            "height": int(gray.shape[0]), "ms": round(ms, 2), "n_curves": len(curves),
            "n_segments": n_corner + n_bezier, "n_corner": n_corner, "n_bezier": n_bezier,
            "closed_curves": sum(1 for c in curves if c["closed"]), "curves": curves}


def main(argv=None) -> int:
    import argparse

    import cv2

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("png")
    ap.add_argument("out")
    ap.add_argument("--blacklevel", type=float, default=0.5)
    a = ap.parse_args(argv)
    gray = cv2.imread(a.png, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print(f"error: cannot read {a.png}", file=sys.stderr)
        return 2
    res = trace_image(gray, a.blacklevel)
    Path(a.out).write_text(json.dumps(res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
