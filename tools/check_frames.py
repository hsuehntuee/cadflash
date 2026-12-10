"""Frame check of a recorded clip (plan-demo section 7, decision 0050 item 5).

    python tools/check_frames.py cadflash_out/demo/hero/frames --plan cadflash_out/demo/hero/plan.json

The plan (written by ``tools/record_demo.py``) gives the frame rate, the segments of the stage,
which segments must move, the text regions of the design and the planned holds. The check reads
every PNG frame (``f00000.png`` ...), works on a 480-pixel-wide grey copy, and fails (exit 1) when:

- not blank: a frame outside the fade windows has a luminance standard deviation under
  ``blank_std`` (of 255);
- motion: in a motion segment two consecutive frames are identical, or their mean absolute
  difference is under ``motion_mad``, outside the planned holds;
- no flash: a frame's mean luminance differs from both neighbours by more than ``flash``;
- loop: the first or the last frame has a mean luminance of ``loop_dark`` or more;
- text: after the intro (and before the final fade) a text region of the plan is empty
  (standard deviation under ``text_std``).

With ``--stills`` it also writes a contact sheet and full-size stills at the instants the plan
names; with ``--media`` it checks file sizes, dimensions, duration and frame rate of the encoded
files against the plan's budgets. Thresholds are in ``THRESHOLDS``; a plan may override them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

THRESHOLDS = {
    "blank_std": 4.0,  # luminance standard deviation of a non-blank frame
    "motion_mad": 0.15,  # mean absolute difference between consecutive frames in motion segments
    "flash": 25.0,  # mean luminance jump against both neighbours
    "loop_dark": 30.0,  # first and last frame darker than this mean
    "text_std": 6.0,  # a text region with text has at least this standard deviation
    "fade_in_s": 0.4,  # blank check skipped in the first ... seconds (fade in from black)
    "fade_out_s": 0.25,  # ... and in the last (fade out to black)
}
WORK_W = 480


def _grey(path: Path, width: int = WORK_W) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("L")
        if im.width != width:
            im = im.resize((width, max(1, round(im.height * width / im.width))), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32)


def frame_files(frames_dir: Path) -> list[Path]:
    return sorted(Path(frames_dir).glob("f*.png"))


def segment_at(plan: dict, t: float) -> str | None:
    segs = plan.get("segments") or []
    for s in segs:
        if s["t0"] <= t < s["t1"]:
            return s["id"]
    return segs[-1]["id"] if segs and t >= segs[-1]["t0"] else None


def _in_holds(plan: dict, t: float) -> bool:
    return any(h[0] <= t <= h[1] for h in plan.get("holds") or [])


def check_arrays(frames: list[np.ndarray], plan: dict) -> dict:
    """Run the checks on grey frames (all the same size, design aspect). Returns
    ``{"ok", "failures": [str], "stats": {...}}``; the frame list may be any length >= 2."""
    th = dict(THRESHOLDS)
    th.update(plan.get("thresholds") or {})
    fps = float(plan["fps"])
    n = len(frames)
    dur = n / fps
    failures: list[str] = []
    if n < 2:
        return {"ok": False, "failures": ["fewer than two frames"], "stats": {}}
    h, w = frames[0].shape
    means = np.array([f.mean() for f in frames])
    stds = np.array([f.std() for f in frames])
    mads = np.array([np.abs(frames[k + 1] - frames[k]).mean() for k in range(n - 1)])
    motion = set(plan.get("motion") or [])

    blank = [k for k in range(n) if stds[k] < th["blank_std"]
             and th["fade_in_s"] <= k / fps <= dur - th["fade_out_s"]]
    if blank:
        failures.append(f"blank: {len(blank)} frames with luminance std under {th['blank_std']} (first {blank[0]})")

    still, low = [], []
    for k in range(n - 1):
        t = (k + 1) / fps
        seg = segment_at(plan, t)
        if seg not in motion or _in_holds(plan, t):
            continue
        if seg != segment_at(plan, k / fps):  # a segment boundary is not a motion test
            continue
        if mads[k] == 0.0:
            still.append(k + 1)
        elif mads[k] < th["motion_mad"]:
            low.append(k + 1)
    if still:
        failures.append(f"motion: {len(still)} frames identical to the previous one in a motion segment "
                        f"(first {still[0]}, t={still[0] / fps:.2f} s)")
    if low:
        failures.append(f"motion: {len(low)} frames move less than {th['motion_mad']} (first {low[0]}, "
                        f"t={low[0] / fps:.2f} s)")

    flashes = [k for k in range(1, n - 1)
               if abs(means[k] - means[k - 1]) > th["flash"] and abs(means[k] - means[k + 1]) > th["flash"]]
    if flashes:
        failures.append(f"flash: frames {flashes[:5]} jump more than {th['flash']} against both neighbours")

    if means[0] >= th["loop_dark"] or means[-1] >= th["loop_dark"]:
        failures.append(f"loop: first frame mean {means[0]:.1f}, last {means[-1]:.1f}; both must be under "
                        f"{th['loop_dark']}")

    dw, dh = plan.get("design", [1280, 720])
    empty = []
    after = plan.get("text_after", "intro")
    t_after = next((s["t1"] for s in plan.get("segments") or [] if s["id"] == after), 0.0)
    for k in range(n):
        t = k / fps
        if t < t_after or t > dur - th["fade_out_s"]:
            continue
        for name, (x0, y0, x1, y1) in (plan.get("text_regions") or {}).items():
            r = frames[k][int(y0 * h / dh):int(y1 * h / dh), int(x0 * w / dw):int(x1 * w / dw)]
            if r.size == 0 or r.std() < th["text_std"]:
                empty.append((k, name))
    if empty:
        failures.append(f"text: {len(empty)} empty text regions after the intro (first frame {empty[0][0]}, "
                        f"region {empty[0][1]})")

    moving = [mads[k] for k in range(n - 1) if segment_at(plan, (k + 1) / fps) in motion]
    stats = {"frames": n, "seconds": round(dur, 3), "fps": fps,
             "mean_luma": [round(float(means.min()), 2), round(float(means.max()), 2)],
             "min_std_checked": round(float(min((stds[k] for k in range(n)
                                                  if th["fade_in_s"] <= k / fps <= dur - th["fade_out_s"]),
                                                 default=0.0)), 2),
             "motion_mad_min": round(float(min(moving)) if moving else 0.0, 3),
             "motion_mad_median": round(float(np.median(moving)) if moving else 0.0, 3),
             "first_mean": round(float(means[0]), 2), "last_mean": round(float(means[-1]), 2),
             "thresholds": th}
    return {"ok": not failures, "failures": failures, "stats": stats}


def check_media(plan: dict, root: Path) -> list[str]:
    """Budgets of the encoded files (``plan["media"]``: name -> {bytes, width, height, fps,
    seconds: [lo, hi]}); returns failures."""
    from PIL import Image

    fails = []
    for name, b in (plan.get("media") or {}).items():
        p = root / name
        if not p.is_file():
            fails.append(f"budget: {name} is missing")
            continue
        size = p.stat().st_size
        if size > b["bytes"]:
            fails.append(f"budget: {name} is {size:,} bytes, over {b['bytes']:,}")
        info = media_info(p)
        if info is None:
            continue
        if Image is not None and (info["width"], info["height"]) != (b["width"], b["height"]):
            fails.append(f"budget: {name} is {info['width']} x {info['height']}, expected {b['width']} x {b['height']}")
        if "fps" in b and info.get("fps") and abs(info["fps"] - b["fps"]) > 0.05:
            fails.append(f"budget: {name} plays at {info['fps']:.2f} frames per second, expected {b['fps']}")
        if "seconds" in b and info.get("seconds") is not None:
            lo, hi = b["seconds"]
            if not lo <= info["seconds"] <= hi:
                fails.append(f"budget: {name} lasts {info['seconds']:.2f} s, outside {lo} to {hi} s")
    return fails


def media_info(path: Path) -> dict | None:
    """Width, height, frame rate and duration of a GIF, PNG, MP4 or WebM file."""
    from PIL import Image

    path = Path(path)
    if path.suffix.lower() in (".gif", ".png"):
        with Image.open(path) as im:
            w, h = im.size
            if path.suffix.lower() == ".png":
                return {"width": w, "height": h}
            n, total = 0, 0
            try:
                while True:
                    total += int(im.info.get("duration", 0))
                    n += 1
                    im.seek(im.tell() + 1)
            except EOFError:
                pass
            return {"width": w, "height": h, "frames": n, "seconds": total / 1000.0,
                    "fps": (n * 1000.0 / total) if total else None}
    return probe_video(path)


def probe_video(path: Path) -> dict | None:
    import re
    import subprocess

    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True,
                       text=True)
    txt = r.stderr
    m = re.search(r"Stream .*Video: .*?(\d{2,5})x(\d{2,5}).*?(\d+(?:\.\d+)?) fps", txt)
    d = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", txt)
    if not m:
        return None
    out = {"width": int(m.group(1)), "height": int(m.group(2)), "fps": float(m.group(3))}
    if d:
        out["seconds"] = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3))
    return out


def write_stills(files: list[Path], plan: dict, out_dir: Path, gif: Path | None = None) -> list[Path]:
    """Full-size stills at ``plan["stills"]`` ({name: t}), their 960 px versions (from the GIF
    when given, else resized), and ``contact.png`` (one thumbnail every half second)."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    fps = float(plan["fps"])
    written = []
    gif_frames = None
    if gif is not None and gif.is_file():
        gif_frames = gif
    for name, t in (plan.get("stills") or {}).items():
        k = min(len(files) - 1, max(0, round(t * fps)))
        dst = out_dir / f"{name}_full.png"
        with Image.open(files[k]) as im:
            im.convert("RGB").save(dst)
        written.append(dst)
        small = out_dir / f"{name}_960.png"
        if gif_frames is not None:
            gfps = float(plan.get("gif_fps", fps / 2))
            with Image.open(gif_frames) as g:
                gi = min(int(round(t * gfps)), getattr(g, "n_frames", 1) - 1)
                g.seek(gi)
                g.convert("RGB").save(small)
        else:
            with Image.open(files[k]) as im:
                im.convert("RGB").resize((960, round(im.height * 960 / im.width)), Image.LANCZOS).save(small)
        written.append(small)
    # contact sheet
    step = max(1, int(round(fps / 2)))
    picks = files[::step]
    cols, tw = 6, 320
    with Image.open(files[0]) as im0:
        th = round(im0.height * tw / im0.width)
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
    for i, f in enumerate(picks):
        with Image.open(f) as im:
            sheet.paste(im.convert("RGB").resize((tw, th), Image.BILINEAR), ((i % cols) * tw, (i // cols) * th))
    dst = out_dir / "contact.png"
    sheet.save(dst)
    written.append(dst)
    return written


def check_dir(frames_dir: Path, plan: dict) -> dict:
    files = frame_files(frames_dir)
    if not files:
        return {"ok": False, "failures": [f"no frames in {Path(frames_dir).name}"], "stats": {}}
    return check_arrays([_grey(f) for f in files], plan)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("frames", help="folder of f00000.png ... frames")
    ap.add_argument("--plan", required=True, help="plan.json written by record_demo.py")
    ap.add_argument("--stills", default=None, help="write stills and a contact sheet to this folder")
    ap.add_argument("--media", default=None, help="folder of the encoded files to check against the budgets")
    args = ap.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    res = check_dir(Path(args.frames), plan)
    if args.media:
        res["failures"] += check_media(plan, Path(args.media))
        res["ok"] = not res["failures"]
    if args.stills:
        write_stills(frame_files(Path(args.frames)), plan, Path(args.stills))
    print(json.dumps(res["stats"], indent=1))
    for f in res["failures"]:
        print("FAIL " + f)
    print("frame check: " + ("passed" if res["ok"] else "FAILED"))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
