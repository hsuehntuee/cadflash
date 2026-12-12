"""Design-intent annotations of a Track A program (contract K5).

``annotate(program)`` finds the regular structure a designer would have drawn on purpose and
returns ``{"groups": [{"kind", "members", "values"}]}`` with ``members`` as step indices:

- ``bolt_circle``: three or more cylindrical cuts of equal radius on one plane, evenly spaced on a
  circle; ``values``: ``plane``, ``centre`` [u, v], ``diameter``, ``count``, ``start_angle`` (deg,
  of the first member), ``angles`` (deg, per member), ``radii`` (per member);
- ``row``: three or more cylindrical cuts of equal radius on one plane, on a line, evenly spaced;
  ``values``: ``plane``, ``start`` [u, v], ``direction`` [du, dv] (unit), ``pitch``, ``count``;
- ``mirror``: pairs of like features placed symmetrically about one of the part's centre planes,
  all with the same offset; ``values``: ``plane``, ``axis`` (world axis letter), ``coord``
  (``"u"`` or ``"v"`` of the plane), ``centre``, ``spacing`` (distance between the two of a
  pair), ``pairs``;
- ``equal_radius``: two or more cylindrical cuts (or two or more circular additions) of equal
  radius; ``values``: ``r``, ``d``, ``mode`` (``"cut"`` or ``"add"``);
- ``equal_depth``: two or more blind cuts of equal depth; ``values``: ``depth``.

Cylindrical cuts are ``hole`` actions and ``extrude`` cuts with a circle profile. Equality is
exact up to ``EQ_TOL`` (1e-6 mm), so a parameter shared by a group reproduces every member
exactly; position patterns (bolt circles, rows) allow the deviation of positions rounded to the
0.5 mm grid (``POS_TOL``). The part's centre planes are those of the bounding box of its additions.
Pure Python + numpy; no kernel needed.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.dsl import Action
from .executor import resolve_fillets
from .ops import PLANE_AXES
from .profiles import profile_bounds

__all__ = ["annotate", "cylinders", "part_box", "EQ_TOL", "POS_TOL", "ANGLE_TOL_DEG"]

EQ_TOL = 1e-6
POS_TOL = 0.4  # mm, absolute floor of the radial / line deviation allowed in position patterns
POS_REL = 0.02  # ... or this fraction of the pattern radius / pitch
ANGLE_TOL_DEG = 3.0


def _actions(program) -> list[Action]:
    return [a if isinstance(a, Action) else Action.from_dict(a) for a in program]


def cylinders(program) -> list[dict]:
    """Cylindrical features: ``{"step", "plane", "u", "v", "r", "mode", "z0", "z1"}`` (``z0``/``z1``
    ``None`` for a through-all hole). Circle additions have ``mode == "add"``."""
    out = []
    for i, a in enumerate(program):
        p = a.params
        if a.op == "hole":
            out.append({"step": i, "plane": p["plane"], "u": float(p["cx"]), "v": float(p["cy"]),
                        "r": float(p["r"]), "mode": "cut",
                        "z0": None if p.get("z0") is None else float(p["z0"]),
                        "z1": None if p.get("z1") is None else float(p["z1"])})
        elif a.op == "extrude" and p["profile"]["type"] == "circle":
            pr = p["profile"]
            out.append({"step": i, "plane": p["plane"], "u": float(pr["cx"]), "v": float(pr["cy"]),
                        "r": float(pr["r"]), "mode": p["mode"], "z0": float(p["z0"]), "z1": float(p["z1"])})
    return out


def part_box(program) -> tuple[np.ndarray, np.ndarray] | None:
    """World bounding box of the additions (``None`` without any)."""
    los, his = [], []
    for a in resolve_fillets(_actions(program)):
        if a is not None and a.op == "revolve" and a.params["mode"] == "add":
            from .mesh_kernel import _revolve_box

            lo, hi = _revolve_box(a.params)
            los.append(lo)
            his.append(hi)
            continue
        if a is None or a.op != "extrude" or a.params["mode"] != "add":
            continue
        ua, va, na = PLANE_AXES[a.params["plane"]]
        u0, v0, u1, v1 = profile_bounds(a.params["profile"])
        lo, hi = np.empty(3), np.empty(3)
        lo[ua], hi[ua], lo[va], hi[va] = u0, u1, v0, v1
        lo[na], hi[na] = float(a.params["z0"]), float(a.params["z1"])
        los.append(lo)
        his.append(hi)
    if not los:
        return None
    return np.min(los, axis=0), np.max(his, axis=0)


def _groups_equal(values: list[tuple[float, int]], tol: float) -> list[list[int]]:
    """Members whose value agrees with the group's first value within ``tol`` (sorted input)."""
    out, cur, ref = [], [], None
    for v, s in sorted(values):
        if cur and abs(v - ref) > tol:
            out.append(cur)
            cur = []
        if not cur:
            ref = v
        cur.append(s)
    if cur:
        out.append(cur)
    return [g for g in out if len(g) >= 2]


# ---------------------------------------------------------------- bolt circles

def _even_angles(angles: list[float]) -> bool:
    n = len(angles)
    a = sorted(x % 360.0 for x in angles)
    step = 360.0 / n
    gaps = [(a[(k + 1) % n] - a[k]) % 360.0 for k in range(n)]
    return all(abs(g - step) <= ANGLE_TOL_DEG for g in gaps)


def _bolt_circles(cyls: list[dict], centres: list[tuple[str, float, float]]) -> list[dict]:
    groups = []
    used: set = set()
    cuts = [c for c in cyls if c["mode"] == "cut"]
    for plane in ("XY", "XZ", "YZ"):
        on = [c for c in cuts if c["plane"] == plane]
        for eq in _groups_equal([(c["r"], c["step"]) for c in on], EQ_TOL):
            members = [c for c in on if c["step"] in eq and c["step"] not in used]
            if len(members) < 3:
                continue
            cands = [(u, v) for p, u, v in centres if p == plane]
            pts = np.array([[c["u"], c["v"]] for c in members])
            cands.append(tuple(pts.mean(axis=0)))
            for cu, cv in cands:
                d = np.hypot(pts[:, 0] - cu, pts[:, 1] - cv)
                rho = float(np.median(d))
                if rho <= 1e-6:
                    continue
                tol = max(POS_TOL, POS_REL * rho)
                ring = [k for k in range(len(members)) if abs(d[k] - rho) <= tol and d[k] > 1e-6]
                if len(ring) < 3:
                    continue
                ang = [math.degrees(math.atan2(pts[k, 1] - cv, pts[k, 0] - cu)) for k in ring]
                if not _even_angles(ang):
                    continue
                order = sorted(range(len(ring)), key=lambda q: ang[q] % 360.0)
                steps = [members[ring[q]]["step"] for q in order]
                angs = [ang[q] for q in order]
                radii = [float(d[ring[q]]) for q in order]
                groups.append({"kind": "bolt_circle", "members": steps, "values": {
                    "plane": plane, "centre": [float(cu), float(cv)], "diameter": 2.0 * float(np.mean(radii)),
                    "count": len(steps), "start_angle": float(angs[0] % 360.0), "angles": angs, "radii": radii,
                    "r": float(members[ring[0]]["r"])}})
                used.update(steps)
                break
    return groups


# ---------------------------------------------------------------- rows

def _rows(cyls: list[dict], used: set) -> list[dict]:
    groups = []
    cuts = [c for c in cyls if c["mode"] == "cut" and c["step"] not in used]
    for plane in ("XY", "XZ", "YZ"):
        on = [c for c in cuts if c["plane"] == plane]
        for eq in _groups_equal([(c["r"], c["step"]) for c in on], EQ_TOL):
            members = [c for c in on if c["step"] in eq]
            if len(members) < 3:
                continue
            pts = np.array([[c["u"], c["v"]] for c in members])
            # principal direction
            ctr = pts.mean(axis=0)
            _, _, vt = np.linalg.svd(pts - ctr)
            dvec = vt[0]
            if abs(dvec[0]) >= abs(dvec[1]):
                dvec = dvec if dvec[0] > 0 else -dvec
            else:
                dvec = dvec if dvec[1] > 0 else -dvec
            t = (pts - ctr) @ dvec
            off = (pts - ctr) @ np.array([-dvec[1], dvec[0]])
            order = np.argsort(t)
            ts = t[order]
            gaps = np.diff(ts)
            pitch = float(np.mean(gaps))
            if pitch <= 1e-6:
                continue
            tol = max(1e-3, POS_REL * pitch)
            if np.max(np.abs(off)) > tol or np.max(np.abs(gaps - pitch)) > tol:
                continue
            # snap the direction to an axis when the row is axis-aligned
            for ax in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
                if abs(abs(float(dvec @ ax)) - 1.0) < 1e-9:
                    dvec = ax
            first = members[int(order[0])]
            steps = [members[int(k)]["step"] for k in order]
            groups.append({"kind": "row", "members": steps, "values": {
                "plane": plane, "start": [first["u"], first["v"]], "direction": [float(dvec[0]), float(dvec[1])],
                "pitch": pitch, "count": len(steps), "r": float(first["r"])}})
            used.update(steps)
    return groups


# ---------------------------------------------------------------- mirror pairs

def _feature_signature(a: Action):
    """Features that mirror onto each other share this signature (op, plane, mode, size)."""
    p = a.params
    if a.op == "hole":
        return ("hole", p["plane"], round(float(p["r"]), 6),
                None if p.get("z0") is None else round(float(p["z1"]) - float(p["z0"]), 6))
    if a.op == "extrude":
        pr = p["profile"]
        if pr["type"] == "circle":
            size = (round(float(pr["r"]), 6),)
        elif pr["type"] == "rect":
            size = (round(float(pr["w"]), 6), round(float(pr["h"]), 6), round(float(pr.get("rot", 0.0) or 0.0), 6))
        else:
            return None
        return ("extrude", p["plane"], p["mode"], pr["type"], size, round(float(p["z1"]) - float(p["z0"]), 6))
    return None


def _position(a: Action) -> tuple[float, float]:
    p = a.params
    if a.op == "hole":
        return float(p["cx"]), float(p["cy"])
    return float(p["profile"]["cx"]), float(p["profile"]["cy"])


def _mirrors(program: list[Action], box, used: set) -> list[dict]:
    if box is None:
        return []
    centre = (box[0] + box[1]) / 2.0
    first_add = next((i for i, a in enumerate(program) if a.op == "extrude" and a.params["mode"] == "add"), None)
    feats = []
    for i, a in enumerate(program):
        if i == first_add or i in used:
            continue
        sig = _feature_signature(a)
        if sig is not None:
            feats.append((i, sig, _position(a), a))
    groups = []
    for coord in (0, 1):
        found: dict = {}
        taken: set = set()
        for x in range(len(feats)):
            i, si, pi, ai = feats[x]
            if i in taken:
                continue
            plane = ai.params["plane"]
            waxis = PLANE_AXES[plane][coord]
            c = float(centre[waxis])
            for y in range(x + 1, len(feats)):
                j, sj, pj, aj = feats[y]
                if j in taken or sj != si:
                    continue
                if abs(pi[1 - coord] - pj[1 - coord]) > EQ_TOL:
                    continue
                if abs(pi[coord] + pj[coord] - 2 * c) > EQ_TOL or abs(pi[coord] - pj[coord]) <= EQ_TOL:
                    continue
                lo, hi = (i, j) if pi[coord] < pj[coord] else (j, i)
                spacing = round(abs(pi[coord] - pj[coord]), 6)
                key = (plane, coord, spacing, si[0])
                found.setdefault(key, []).append([lo, hi])
                taken.update((i, j))
                break
        for (plane, crd, spacing, _), pairs in sorted(found.items(), key=lambda kv: min(min(p) for p in kv[1])):
            waxis = PLANE_AXES[plane][crd]
            groups.append({"kind": "mirror", "members": sorted(s for p in pairs for s in p), "values": {
                "plane": plane, "axis": "xyz"[waxis], "coord": "uv"[crd], "centre": float(centre[waxis]),
                "spacing": float(spacing), "pairs": sorted(pairs)}})
    return groups


# ---------------------------------------------------------------- equal radii / depths

def _equal_radii(cyls: list[dict]) -> list[dict]:
    groups = []
    for mode in ("cut", "add"):
        on = [c for c in cyls if c["mode"] == mode]
        for eq in _groups_equal([(c["r"], c["step"]) for c in on], EQ_TOL):
            r = next(c["r"] for c in on if c["step"] == eq[0])
            groups.append({"kind": "equal_radius", "members": sorted(eq), "values": {"r": r, "d": 2 * r,
                                                                                   "mode": mode}})
    return groups


def _equal_depths(program: list[Action], box) -> list[dict]:
    vals = []
    for i, a in enumerate(program):
        p = a.params
        if a.op == "hole" and p.get("z0") is not None and p.get("z1") is not None:
            z0, z1 = float(p["z0"]), float(p["z1"])
        elif a.op == "extrude" and p["mode"] == "cut":
            z0, z1 = float(p["z0"]), float(p["z1"])
        else:
            continue
        na = PLANE_AXES[p["plane"]][2]
        if box is not None and z0 <= box[0][na] + EQ_TOL and z1 >= box[1][na] - EQ_TOL:
            continue  # through the part: no depth
        vals.append((z1 - z0, i))
    groups = []
    for eq in _groups_equal(vals, EQ_TOL):
        depth = next(v for v, s in vals if s == eq[0])
        groups.append({"kind": "equal_depth", "members": sorted(eq), "values": {"depth": depth}})
    return groups


def annotate(program) -> dict:
    """Groups of regular structure in ``program`` (list of Action or action dicts); see the module
    docstring. Deterministic; an invalid program gives the groups that can still be read."""
    prog = _actions(program)
    try:
        box = part_box(prog)
    except Exception:  # noqa: BLE001 - e.g. a dangling fillet: no part box
        box = None
    cyls = cylinders(prog)
    centres = [(c["plane"], c["u"], c["v"]) for c in cyls]
    for a in prog:
        if a.op == "extrude" and a.params["profile"]["type"] == "rect":
            centres.append((a.params["plane"], float(a.params["profile"]["cx"]), float(a.params["profile"]["cy"])))
    seen = set()
    centres = [c for c in centres if not (c in seen or seen.add(c))]
    groups = _bolt_circles(cyls, centres)
    used = {s for g in groups for s in g["members"]}
    groups += _rows(cyls, used)
    used = {s for g in groups for s in g["members"]}
    groups += _mirrors(prog, box, used)
    groups += _equal_radii(cyls)
    groups += _equal_depths(prog, box)
    return {"groups": groups}
