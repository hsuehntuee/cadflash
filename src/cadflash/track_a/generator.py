"""Procedural Track A parts: a program (the label) and its voxel target.

``generate(seed, family)`` is deterministic for a given seed, family and resolution.
Rejection rules (resample with the same RNG stream when violated):
- every geometric op changes at least 20 voxels,
- the solid is one 6-connected component,
- thin walls: fewer than 0.5% of the solid's voxels may be one voxel thick along an axis
  (a voxel whose two neighbours along x, y or z are both empty). A small allowance is needed
  because a voxelised circle has single-voxel rows at its extremes.

``generate_revolve(seed, family)`` (M4, contract K22) is the same family with exactly one
``revolve`` appended, by the family: a countersink on a hole (``plate_holes``; ``l_bracket`` on a
wall hole along Y, else on a base hole; ``stepped_block`` when it has a top hole), a conical cap
(``plate_slot_rounded``; ``stepped_block`` without a top hole), a chamfer on the round boss's top
edge (``flange``, on the disc when there is no boss; ``block_pocket_boss`` with a round boss) or a
drilled blind hole with a conical tip along X (``block_pocket_boss`` with a square boss). It has
its own random stream: ``generate(seed, family)`` of the six families is unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.dsl import Action
from .executor import VoxelExecutor, grid_frame, resolve_fillets
from .ops import PLANE_AXES, REGISTRY
from .profiles import profile_bounds

__all__ = ["FAMILIES", "Sample", "generate", "generate_revolve", "program_bounds", "build_target", "check_sample"]

FAMILIES = ["plate_holes", "plate_slot_rounded", "l_bracket", "stepped_block", "flange", "block_pocket_boss"]
MIN_CHANGE = 20
THIN_FRAC = 0.005
MAX_TRIES = 200


@dataclass
class Sample:
    program: list
    target_grid: np.ndarray
    origin: np.ndarray
    pitch: float
    family: str
    seed: int = 0
    grids: list = field(default_factory=list, repr=False)  # grid after each op


def _q(x: float, step: float = 0.5) -> float:
    return round(round(float(x) / step) * step, 4)


def _ext(plane, prof, z0, z1, mode="add") -> Action:
    return Action("extrude", {"plane": plane, "profile": prof, "z0": _q(z0), "z1": _q(z1), "mode": mode})


def _rect(cx, cy, w, h, rot=0.0) -> dict:
    p = {"type": "rect", "cx": _q(cx), "cy": _q(cy), "w": _q(w), "h": _q(h)}
    if rot:
        p["rot"] = round(float(rot), 1)
    return p


def _circle(cx, cy, r) -> dict:
    return {"type": "circle", "cx": _q(cx), "cy": _q(cy), "r": _q(r)}


def _hole(plane, cx, cy, r, z0=None, z1=None) -> Action:
    p = {"plane": plane, "cx": _q(cx), "cy": _q(cy), "r": _q(r)}
    if z0 is not None:
        p["z0"], p["z1"] = _q(z0), _q(z1)
    return Action("hole", p)


def _fillet(step, r) -> Action:
    return Action("fillet", {"step": int(step), "r": _q(r)})


# ---------------------------------------------------------------- families
# Each builder returns a program in mm. ``pt`` is the expected voxel pitch (longest side / 60),
# used to keep features at least a few voxels big.

def _plate_holes(rng):
    W = rng.uniform(60, 120)
    H = rng.uniform(0.45, 0.85) * W
    pt = W / 60
    T = max(3.5 * pt, rng.uniform(0.07, 0.14) * W)
    prog = [_ext("XY", _rect(0, 0, W, H), 0, T)]
    m = rng.uniform(0.14, 0.22) * min(W, H)
    r = pt * rng.uniform(1.8, 3.6)
    pattern = rng.choice(["corners", "corners_centre", "pair", "row"])
    if pattern in ("corners", "corners_centre"):
        pts = [(sx * (W / 2 - m), sy * (H / 2 - m)) for sx in (-1, 1) for sy in (-1, 1)]
        if pattern == "corners_centre":
            pts.append((0.0, 0.0))
    elif pattern == "pair":
        pts = [(-(W / 2 - m), 0.0), (W / 2 - m, 0.0)]
    else:
        pts = [(-(W / 2 - m), 0.0), (0.0, 0.0), (W / 2 - m, 0.0)]
    for x, y in pts:
        prog.append(_hole("XY", x, y, r))
    return prog


def _plate_slot_rounded(rng):
    W = rng.uniform(70, 120)
    H = rng.uniform(0.45, 0.8) * W
    pt = W / 60
    T = max(3.5 * pt, rng.uniform(0.06, 0.12) * W)
    rc = pt * rng.uniform(3.0, 6.0)
    sw = rng.uniform(0.3, 0.5) * W
    sh = pt * rng.uniform(4.0, 7.0)
    sy = rng.uniform(-0.15, 0.15) * H
    prog = [
        _ext("XY", _rect(0, 0, W, H), 0, T),
        _fillet(0, rc),
        _ext("XY", _rect(0, sy, sw, sh), -1.0, T + 1.0, mode="cut"),
    ]
    prog.append(_fillet(2, prog[2].params["profile"]["h"] / 2))
    nh = int(rng.integers(0, 3))
    r = pt * rng.uniform(1.8, 3.0)
    xs = [-(W / 2 - 0.13 * W), W / 2 - 0.13 * W][:nh]
    for x in xs:
        prog.append(_hole("XY", x, sy, r))
    return prog


def _l_bracket(rng):
    W = rng.uniform(50, 110)  # along x
    D = rng.uniform(35, 70)  # along y (base depth)
    Hh = rng.uniform(35, 75)  # along z (wall height)
    pt = max(W, D, Hh) / 60
    tb = pt * rng.uniform(3.5, 7.0)
    tw = pt * rng.uniform(3.5, 7.0)
    pts = [[0, 0], [D, 0], [D, tb], [tw, tb], [tw, Hh], [0, Hh]]
    pts = [[_q(u), _q(v)] for u, v in pts]
    prog = [_ext("YZ", {"type": "polygon", "points": pts}, -W / 2, W / 2)]
    r = pt * rng.uniform(1.8, 3.0)
    yb = (tw + D) / 2
    n = int(rng.integers(1, 3))
    for x in ([0.0] if n == 1 else [-W / 4, W / 4]):
        prog.append(_hole("XY", x, yb, r))
    zw = (tb + Hh) / 2 + pt
    if rng.uniform() < 0.8:
        for x in ([0.0] if n == 2 else [-W / 4, W / 4]):
            prog.append(_hole("XZ", x, zw, r))
    return prog


def _stepped_block(rng):
    W = rng.uniform(50, 100)
    D = rng.uniform(0.5, 1.0) * W
    pt = W / 60
    tiers = int(rng.integers(2, 4))
    prog = []
    z = 0.0
    cx, cy, w, d = 0.0, 0.0, W, D
    for t in range(tiers):
        h = pt * rng.uniform(4.0, 9.0)
        prog.append(_ext("XY", _rect(cx, cy, w, d), z, z + h))
        z = prog[-1].params["z1"]
        nw, nd = w * rng.uniform(0.45, 0.75), d * rng.uniform(0.45, 0.8)
        cx = cx + rng.uniform(-1, 1) * (w - nw) / 2 * 0.8
        cy = cy + rng.uniform(-1, 1) * (d - nd) / 2 * 0.8
        w, d = nw, nd
    if rng.uniform() < 0.6:
        top = prog[-1].params["profile"]
        r = pt * rng.uniform(1.8, min(3.5, 0.3 * min(top["w"], top["h"]) / pt))
        prog.append(_hole("XY", top["cx"], top["cy"], r))
    return prog


def _flange(rng):
    R = rng.uniform(25, 60)
    pt = 2 * R / 60
    T = pt * rng.uniform(3.5, 7.0)
    rh = R * rng.uniform(0.35, 0.5)
    hh = pt * rng.uniform(4.0, 10.0)
    prog = [_ext("XY", _circle(0, 0, R), 0, T)]
    if rng.uniform() < 0.8:
        prog.append(_ext("XY", _circle(0, 0, rh), T, T + hh))
    rb = rh * rng.uniform(0.45, 0.7)
    prog.append(_hole("XY", 0, 0, rb))
    rbolt = pt * rng.uniform(1.7, 2.8)
    rc = (rh + R) / 2
    rbolt = min(rbolt, (R - rh) / 2 - 1.8 * pt)
    n = int(rng.choice([3, 4, 6]))
    a0 = rng.uniform(0, math.pi / n)
    for k in range(n):
        a = a0 + 2 * math.pi * k / n
        prog.append(_hole("XY", rc * math.cos(a), rc * math.sin(a), rbolt))
    return prog


def _block_pocket_boss(rng):
    W = rng.uniform(60, 110)
    D = rng.uniform(0.5, 0.9) * W
    pt = W / 60
    H = pt * rng.uniform(8.0, 16.0)
    prog = [_ext("XY", _rect(0, 0, W, D), 0, H)]
    pw = W * rng.uniform(0.25, 0.4)
    pd = D * rng.uniform(0.4, 0.7)
    depth = H * rng.uniform(0.35, 0.6)
    px = -W / 4
    prog.append(_ext("XY", _rect(px, 0, pw, pd), H - depth, H + 1.0, mode="cut"))
    if rng.uniform() < 0.5:
        prog.append(_fillet(1, pt * rng.uniform(2.0, 4.0)))
    r = min(W / 4 - 2 * pt, D / 2 - 2 * pt) * rng.uniform(0.5, 0.9)
    hb = pt * rng.uniform(4.0, 10.0)
    if rng.uniform() < 0.5:
        prog.append(_ext("XY", _circle(W / 4, 0, r), H, H + hb))
    else:
        prog.append(_ext("XY", _rect(W / 4, 0, 1.6 * r, 1.6 * r), H, H + hb))
    return prog


_BUILDERS = {
    "plate_holes": _plate_holes,
    "plate_slot_rounded": _plate_slot_rounded,
    "l_bracket": _l_bracket,
    "stepped_block": _stepped_block,
    "flange": _flange,
    "block_pocket_boss": _block_pocket_boss,
}


# ---------------------------------------------------------------- build and check

def program_bounds(program) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box of the union of the program's add extrudes and revolves (cuts can only shrink
    it)."""
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for a in resolve_fillets(program):
        if a is not None and a.op == "revolve" and a.params["mode"] == "add":
            from .mesh_kernel import _revolve_box

            rlo, rhi = _revolve_box(a.params)
            lo, hi = np.minimum(lo, rlo), np.maximum(hi, rhi)
            continue
        if a is None or a.op != "extrude" or a.params["mode"] != "add":
            continue
        ua, va, na = PLANE_AXES[a.params["plane"]]
        umin, vmin, umax, vmax = profile_bounds(a.params["profile"])
        for ax, a_lo, a_hi in ((ua, umin, umax), (va, vmin, vmax), (na, a.params["z0"], a.params["z1"])):
            lo[ax] = min(lo[ax], float(a_lo))
            hi[ax] = max(hi[ax], float(a_hi))
    if not np.all(np.isfinite(lo)):
        raise ValueError("program has no add extrude")
    return lo, hi


def build_target(program, res: int = 64):
    shape, origin, pitch = grid_frame(*program_bounds(program), res=res)
    ex = VoxelExecutor(shape, origin, pitch)
    grids = [ex.execute(program[: i + 1]) for i in range(len(program))]
    return grids, origin, pitch, ex


def check_sample(program, grids) -> str | None:
    """Return a rejection reason, or None when the sample is valid."""
    from scipy import ndimage

    prev = np.zeros_like(grids[0])
    for i, (a, g) in enumerate(zip(program, grids)):
        if a.op != "stop" and np.count_nonzero(g != prev) < MIN_CHANGE:
            return f"op {i} ({a.op}) changes fewer than {MIN_CHANGE} voxels"
        prev = g
    final = grids[-1]
    n = np.count_nonzero(final)
    if n == 0:
        return "empty solid"
    _, ncomp = ndimage.label(final)
    if ncomp != 1:
        return f"{ncomp} connected components"
    p = np.pad(final, 1)
    c = p[1:-1, 1:-1, 1:-1]
    thin = (c & ~p[2:, 1:-1, 1:-1] & ~p[:-2, 1:-1, 1:-1]) | (c & ~p[1:-1, 2:, 1:-1] & ~p[1:-1, :-2, 1:-1]) | (
        c & ~p[1:-1, 1:-1, 2:] & ~p[1:-1, 1:-1, :-2])
    if np.count_nonzero(thin) > THIN_FRAC * n:
        return "walls thinner than 2 voxels"
    return None


def generate(seed: int, family: str | None = None, res: int = 64) -> Sample:
    if family is None:
        family = FAMILIES[int(seed) % len(FAMILIES)]
    if family not in _BUILDERS:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    rng = np.random.default_rng([int(seed), FAMILIES.index(family), int(res)])
    last = None
    for _ in range(MAX_TRIES):
        program = _BUILDERS[family](rng)
        try:
            for a in program:
                REGISTRY.validate(a)
            grids, origin, pitch, _ex = build_target(program, res=res)
        except ValueError as e:
            last = str(e)
            continue
        last = check_sample(program, grids)
        if last is None:
            target = np.array(grids[-1], dtype=bool)
            return Sample(program, target, origin, pitch, family, int(seed), grids)
    raise RuntimeError(f"could not generate a valid {family} sample for seed {seed}: {last}")


# ---------------------------------------------------------------- one revolve per part (M4)

def _rev(axis: str, cx, cy, pts, mode: str) -> Action:
    return Action("revolve", {"axis": axis, "cx": _q(cx), "cy": _q(cy),
                              "profile": [[_q(max(r, 0.0), 0.25), _q(h, 0.25)] for r, h in pts], "mode": mode})


def _countersink(axis: str, cx, cy, r, face, d, outward: float) -> Action:
    """A 90-degree countersink tool on a hole of radius ``r`` whose face is at ``face`` along the
    axis: a cone with its apex on the axis, ``d`` deep below the face (``outward`` = +1 when the
    material lies below the face along the axis, -1 when it lies above), grown past the face."""
    e = max(1.0, 0.25 * d)
    s = float(outward)
    apex = face - s * (d + r)
    return _rev(axis, cx, cy, [[0.0, apex], [r + d + e, face + s * e], [0.0, face + s * e]], "cut")


def _cap(cx, cy, z, r1, r2, hc) -> Action:
    """A conical cap (frustum) standing on the face at ``z``."""
    return _rev("Z", cx, cy, [[0.0, z], [r1, z], [r2, z + hc], [0.0, z + hc]], "add")


def _chamfer(cx, cy, r, ztop, c) -> Action:
    """A 45-degree chamfer of size ``c`` on the top outer edge (radius ``r``, height ``ztop``) of a
    round feature along Z: a triangle whose slanted side is the chamfer, grown past the material."""
    e = max(1.0, 0.5 * c)
    return _rev("Z", cx, cy, [[r - c - e, ztop + e], [r + e, ztop - c - e], [r + e, ztop + e]], "cut")


def _revolve_feature(family: str, prog: list, rng) -> Action:
    if family == "plate_holes":
        ext = prog[0].params
        T = float(ext["z1"])
        W, H = float(ext["profile"]["w"]), float(ext["profile"]["h"])
        h = prog[1 + int(rng.integers(0, len(prog) - 1))].params
        r = float(h["r"])
        room = min(W / 2 - abs(float(h["cx"])), H / 2 - abs(float(h["cy"]))) - r - 0.08 * W
        d = min(T * rng.uniform(0.35, 0.6), room)
        return _countersink("Z", h["cx"], h["cy"], r, T, d, 1.0)
    if family == "plate_slot_rounded":
        ext = prog[0].params
        T, W, H = float(ext["z1"]), float(ext["profile"]["w"]), float(ext["profile"]["h"])
        pt = W / 60
        sy = float(prog[2].params["profile"]["cy"])
        sh = float(prog[2].params["profile"]["h"])
        r1 = pt * rng.uniform(4.0, 6.0)
        side = -1.0 if sy > 0 else 1.0
        yc = side * (H / 2 - r1 - 3 * pt)
        if side * (yc - sy) < sh / 2 + r1 + 2 * pt:
            raise ValueError("no room for the cap beside the slot")
        return _cap(rng.uniform(-0.15, 0.15) * W, yc, T, r1, r1 * rng.uniform(0.25, 0.6), pt * rng.uniform(4.0, 8.0))
    if family == "l_bracket":
        walls = [a for a in prog if a.op == "hole" and a.params["plane"] == "XZ"]
        pts = prog[0].params["profile"]["points"]
        tb, tw = float(pts[2][1]), float(pts[3][0])
        if walls:
            h = walls[int(rng.integers(0, len(walls)))].params
            d = tw * rng.uniform(0.3, 0.5)
            return _countersink("Y", h["cx"], h["cy"], float(h["r"]), 0.0, d, -1.0)
        h = [a for a in prog if a.op == "hole"][0].params
        d = tb * rng.uniform(0.3, 0.5)
        return _countersink("Z", h["cx"], h["cy"], float(h["r"]), tb, d, 1.0)
    if family == "stepped_block":
        top = [a for a in prog if a.op == "extrude"][-1].params
        z = float(top["z1"])
        holes = [a for a in prog if a.op == "hole"]
        pr = top["profile"]
        small = min(float(pr["w"]), float(pr["h"]))
        pt = float(prog[0].params["profile"]["w"]) / 60
        if holes:
            r = float(holes[0].params["r"])
            d = min((z - float(top["z0"])) * rng.uniform(0.3, 0.5), small / 2 - r - 1.5 * pt)
            return _countersink("Z", pr["cx"], pr["cy"], r, z, d, 1.0)
        r1 = small * rng.uniform(0.25, 0.4)
        return _cap(pr["cx"], pr["cy"], z, r1, r1 * rng.uniform(0.2, 0.5), pt * rng.uniform(4.0, 8.0))
    if family == "flange":
        disc = prog[0].params
        R, T = float(disc["profile"]["r"]), float(disc["z1"])
        pt = 2 * R / 60
        if prog[1].op == "extrude":
            boss = prog[1].params
            rh, top = float(boss["profile"]["r"]), float(boss["z1"])
            rb = float(prog[2].params["r"])
            c = min(boss["z1"] - boss["z0"], rh - rb) * rng.uniform(0.3, 0.45)
            return _chamfer(0.0, 0.0, rh, top, max(c, 2.0 * pt))
        return _chamfer(0.0, 0.0, R, T, max(T * rng.uniform(0.3, 0.45), 2.0 * pt))
    if family == "block_pocket_boss":
        blk = prog[0].params
        W, D, H = float(blk["profile"]["w"]), float(blk["profile"]["h"]), float(blk["z1"])
        pt = W / 60
        boss = prog[-1].params
        if boss["profile"]["type"] == "circle":
            r, top = float(boss["profile"]["r"]), float(boss["z1"])
            c = min(boss["z1"] - boss["z0"], r) * rng.uniform(0.3, 0.45)
            return _chamfer(boss["profile"]["cx"], boss["profile"]["cy"], r, top, max(c, 2.0 * pt))
        r = min(H / 2, D / 2) * rng.uniform(0.25, 0.45)
        depth = W * rng.uniform(0.15, 0.25)
        x = W / 2
        e = 1.0
        return _rev("X", 0.0, H / 2, [[0.0, x - depth - 0.6 * r], [r, x - depth], [r, x + e], [0.0, x + e]], "cut")
    raise ValueError(f"no revolve feature for {family!r}")


def generate_revolve(seed: int, family: str | None = None, res: int = 64) -> Sample:
    """A part of ``family`` with exactly one revolve appended (see the module docstring); the same
    rules as :func:`generate`, with a random stream of its own."""
    if family is None:
        family = FAMILIES[int(seed) % len(FAMILIES)]
    if family not in _BUILDERS:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    rng = np.random.default_rng([int(seed), FAMILIES.index(family), int(res), 7919])
    last = None
    for _ in range(MAX_TRIES):
        program = _BUILDERS[family](rng)
        try:
            program = program + [_revolve_feature(family, program, rng)]
            for a in program:
                REGISTRY.validate(a)
            grids, origin, pitch, _ex = build_target(program, res=res)
        except ValueError as e:
            last = str(e)
            continue
        last = check_sample(program, grids)
        if last is None:
            target = np.array(grids[-1], dtype=bool)
            return Sample(program, target, origin, pitch, family, int(seed), grids)
    raise RuntimeError(f"could not generate a valid {family} revolve sample for seed {seed}: {last}")
