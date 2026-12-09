"""SketchToDxfEnv: the Track B environment (state = list of line/arc/circle entities)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import geom
from ._compat import Action, Metrics, StepResult, action_key, entities2d_payload
from .metrics import LoopScorer, downscale
from .ops import make_registry
from .payload import image_payload
from .preprocess import Target, preprocess
from .raster import render
from .snap import KINDS_ORDER, SnapContext, apply_snap, find_pending

COVERAGE_DONE = 0.98
SPURIOUS_DONE = 0.02


def snap_action(kind: str, group: dict) -> Action:
    p = {"kind": kind, "ids": [int(i) for i in group["ids"]]}
    if group.get("value") is not None:
        p["value"] = round(float(group["value"]), 4)
    return Action("snap", p)


@dataclass
class Observation:
    target: Target                  # ink mask, centreline, distance field, stroke width
    current: list                   # current entities (Actions)
    program: list                   # applied actions (entities and snaps), in order
    step: int
    banned: set                     # action keys reverted by the loop
    loops: list                     # chains/loops of the current entities (geom.chain_loops)
    segments: list | None           # left for policies (the search policy caches its own)
    mm_per_px: float
    snap_ctx: SnapContext | None = None
    image_shape: tuple = ()
    pending_fn: object = None       # computes pending_snaps on first access (snap phase only)
    _pending: dict | None = field(default=None, repr=False)

    @property
    def pending_snaps(self) -> dict:
        """{kind: [{"ids", "value"}]} of snaps that would change something and are not banned."""
        if self._pending is None:
            self._pending = self.pending_fn() if self.pending_fn is not None else {}
        return self._pending


class SketchToDxfEnv:
    track = "b"

    def __init__(self, image: np.ndarray, mm_per_px: float | None = None, width_mm: float | None = None,
                 input_info: dict | None = None, polyline: bool = False, name: str = "part",
                 rectify: str = "auto", paper: str | None = None):
        if rectify not in ("auto", "off"):
            raise ValueError(f"rectify must be 'auto' or 'off', not {rectify!r}")
        self.image = image
        self.rectify_mode = rectify
        self.paper = paper
        self.rect_info: dict = {"applied": False, "mode": rectify}
        self.rectify_ms = 0.0
        self.logs: list[dict] = []
        self.req_mm_per_px = mm_per_px
        self.width_mm = width_mm
        self.input_info = dict(input_info or {"kind": "image"})
        self.polyline = polyline
        self.name = name
        self.registry = make_registry()
        self.target: Target | None = None
        self.warnings: list[str] = []
        self._hist: list[dict] = []
        self.banned: set = set()
        self.n_steps = 0

    # ---------------------------------------------------------------- setup
    def _prepare(self):
        if self.target is not None:
            return
        import time

        img = self.image
        t0 = time.perf_counter()
        if self.rectify_mode == "auto":
            from .rectify import rectify

            img, info = rectify(self.image, paper=self.paper)
            info = {k: v for k, v in info.items() if k != "homography"} | {"mode": "auto"}
            self.rect_info = info
            if info["applied"]:
                msg = (f"rectified a {info.get('paper') or 'paper'} sheet seen in perspective to "
                       f"{info['size'][0]}x{info['size'][1]} px")
                if info.get("mm_per_px"):
                    msg += f", scale {info['mm_per_px']:.5f} mm/px from the paper size"
                self.logs.append({"level": "info", "msg": msg, "rectify": info})
            elif self.paper:
                self.warnings.append(f"--paper {self.paper} given but no sheet was found: scale not set by the paper")
        self.rectify_ms = (time.perf_counter() - t0) * 1000.0
        self.work_image = img
        self.target = preprocess(img)
        t = self.target
        paper_scale = self.rect_info.get("mm_per_px") if self.rect_info.get("applied") else None
        if paper_scale and not self.width_mm and not self.req_mm_per_px:
            self.req_mm_per_px = float(paper_scale)
        if self.width_mm:
            ys, xs = np.nonzero(t.ink)
            wpx = float(xs.max() - xs.min()) if len(xs) else 1.0
            self.s = float(self.width_mm) / max(wpx - t.stroke_px, 1.0)
        elif self.req_mm_per_px:
            self.s = float(self.req_mm_per_px) / t.scale
        else:
            self.s = 1.0 / t.scale
            self.warnings.append("no scale given: assuming 1 px = 1 mm (use --mm-per-px or --width-mm)")
        H, W = t.ink.shape
        self.H, self.W = H, W
        self.diag_mm = math.hypot(H, W) * self.s
        w = t.stroke_px
        self.ctx = SnapContext(join_tol=max(3.0 * w, 6.0) * self.s, centre_tol=max(2.0 * w, 0.01 * math.hypot(H, W)) * self.s)
        self.scorer = LoopScorer(t, self.s, join_tol=self.ctx.join_tol)

    def reset(self):
        self._prepare()
        self._hist = [{"ents": [], "program": [], "vals": None, "buf": None}]
        self.banned = set()
        self.n_steps = 0
        return self.observe()

    # ---------------------------------------------------------------- state
    @property
    def entities(self) -> list:
        return self._hist[-1]["ents"]

    def program(self) -> list:
        return list(self._hist[-1]["program"])

    def pending_snaps(self) -> dict:
        h = self._hist[-1]
        if h.get("pending") is None:
            h["pending"] = find_pending(h["ents"], self.ctx)
        pend = h["pending"]
        out = {}
        for k in KINDS_ORDER:
            groups = [g for g in pend.get(k, []) if action_key(snap_action(k, g)) not in self.banned]
            if groups:
                out[k] = groups
        return out

    def observe(self) -> Observation:
        ents = self.entities
        return Observation(
            target=self.target, current=list(ents), program=self.program(), step=self.n_steps,
            banned=set(self.banned), loops=geom.chain_loops(ents, self.ctx.join_tol), segments=None,
            mm_per_px=self.s, pending_fn=self.pending_snaps, snap_ctx=self.ctx,
            image_shape=(self.H, self.W))

    def state_payload(self) -> dict:
        return entities2d_payload(self.entities, [0.0, 0.0, self.W * self.s, self.H * self.s])

    def step(self, action) -> StepResult:
        self.n_steps += 1
        cur = self._hist[-1]
        info = {}
        ok = True
        new = cur["ents"]
        try:
            self.registry.validate(action)
            if action.op in geom.ENTITY_OPS:
                if action.op != "line" and action.params["r"] <= 0:
                    raise ValueError("radius must be positive")
                new = cur["ents"] + [action]
            elif action.op == "snap":
                p = action.params
                new = apply_snap(cur["ents"], p["kind"], p["ids"], self.ctx, p.get("value"))
            elif action.op == "stop":
                new = cur["ents"]
            else:
                raise ValueError(f"unsupported op {action.op}")
        except ValueError as e:
            ok = False
            info["error"] = str(e)
            new = cur["ents"]
        prog = cur["program"] + [action] if ok else cur["program"]
        self._hist.append({"ents": new, "program": prog, "vals": None, "buf": None})
        info["entities"] = len(new)
        return StepResult(ok=ok, state_payload=self.state_payload(), info=info)

    def undo(self) -> None:
        if len(self._hist) > 1:
            self._hist.pop()

    def ban(self, action) -> None:
        self.banned.add(action_key(action))

    # ---------------------------------------------------------------- verify
    def _vals(self, h: dict):
        if h["vals"] is None:
            h["vals"], h["buf"] = self.scorer.evaluate(h["ents"])
        return h["vals"], h["buf"]

    def metrics(self) -> Metrics:
        vals, buf = self._vals(self._hist[-1])
        if len(self._hist) > 1:
            prev, _ = self._vals(self._hist[-2])
            delta = {k: float(vals[k] - prev[k]) for k in vals}
        else:
            delta = {k: 0.0 for k in vals}
        return Metrics(values=dict(vals), delta=delta, error_payload=image_payload(self.scorer.error_image(buf)),
                       primary="score")

    def done(self, m) -> bool:
        v = m.values
        return v["coverage"] >= COVERAGE_DONE and v["spurious"] <= SPURIOUS_DONE and not self.pending_snaps()

    # ---------------------------------------------------------------- io
    def start_payload(self) -> dict:
        self._prepare()
        t = self.target
        g = downscale(cv2.cvtColor(t.gray, cv2.COLOR_GRAY2RGB), 512)
        inp = dict(self.input_info)
        inp.update({"w": int(self.image.shape[1]), "h": int(self.image.shape[0]), "rectify": self.rect_info})
        cfg = {"mm_per_px": self.s, "stroke_px": t.stroke_px, "work_px": [self.W, self.H],
               "preprocess_ms": t.ms, "rectify_ms": self.rectify_ms, "join_tol_mm": self.ctx.join_tol,
               "rectify": self.rectify_mode, "paper": self.paper, "warnings": list(self.warnings)}
        return {"input": inp, "config": cfg, "target": image_payload(g), "units": "mm"}

    def overlay(self) -> np.ndarray:
        base = cv2.cvtColor(self.target.gray, cv2.COLOR_GRAY2BGR)
        base = (0.55 * base + 0.45 * 255).astype(np.uint8)
        colors = {"line": (200, 90, 20), "arc": (20, 120, 240), "circle": (40, 160, 40)}  # BGR
        for e in self.entities:
            render([e], base.shape, self.s, 2, img=base, color=colors.get(e.op, (0, 0, 0)), aa=True)
        for e in self.entities:
            for p in geom.endpoints(e):
                c = (int(round(p[0] / self.s)), int(round(self.H - p[1] / self.s)))
                cv2.circle(base, c, 3, (60, 60, 200), -1, cv2.LINE_AA)
        return base

    def finish(self, out_dir) -> dict:
        from .dxf_io import write_dxf

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {}
        dxf = out / f"{self.name}.dxf"
        write_dxf(dxf, self.entities, polyline=self.polyline)
        paths["dxf"] = dxf
        prog = out / "program.json"
        prog.write_text(json.dumps({"units": "mm", "mm_per_px": self.s,
                                    "program": [a.to_dict() for a in self.program()],
                                    "entities": [e.to_dict() for e in self.entities]}, indent=1), encoding="utf-8")
        paths["program"] = prog
        ov = out / "overlay.png"
        ok, buf = cv2.imencode(".png", self.overlay())
        if ok:
            buf.tofile(str(ov))
            paths["overlay"] = ov
        return {k: str(v) for k, v in paths.items()}
