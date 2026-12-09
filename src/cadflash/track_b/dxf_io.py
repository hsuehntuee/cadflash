"""DXF R2010 output (ezdxf): LINE / ARC / CIRCLE on layer CUT, or closed LWPOLYLINEs with
bulges per loop (``polyline=True``, what nestcut prefers; circles stay CIRCLE)."""
from __future__ import annotations

import math

import numpy as np

from . import geom
from .geom import arc, circle, line, sweep_deg

LAYER = "CUT"


def write_dxf(path, ents, polyline: bool = False, layer: str = LAYER) -> str:
    import ezdxf
    from ezdxf import units

    doc = ezdxf.new("R2010", setup=False)
    doc.units = units.MM
    doc.header["$MEASUREMENT"] = 1
    if layer not in doc.layers:
        doc.layers.add(layer, color=1)
    msp = doc.modelspace()
    attrs = {"layer": layer}
    ents = [e for e in ents if e.op in geom.ENTITY_OPS]
    done = set()
    if polyline and ents:
        diag = math.hypot(*(lambda b: (b[2] - b[0], b[3] - b[1]))(geom.bounds(ents)))
        for lp in geom.chain_loops(ents, 1e-6 * max(diag, 1.0)):
            if not lp["closed"] or ents[lp["ids"][0]].op == "circle":
                continue
            verts = []
            for i, fwd in lp["order"]:
                e = ents[i]
                p0, p1 = geom.endpoints(e)
                start = p0 if fwd else p1
                bulge = 0.0
                if e.op == "arc":
                    b = math.tan(math.radians(sweep_deg(e.params["a0"], e.params["a1"])) / 4.0)
                    bulge = b if fwd else -b
                verts.append((float(start[0]), float(start[1]), 0.0, 0.0, bulge))
            msp.add_lwpolyline(verts, format="xyseb", close=True, dxfattribs=attrs)
            done.update(lp["ids"])
    for i, e in enumerate(ents):
        if i in done:
            continue
        p = e.params
        if e.op == "line":
            msp.add_line((p["x1"], p["y1"]), (p["x2"], p["y2"]), dxfattribs=attrs)
        elif e.op == "arc":
            msp.add_arc((p["cx"], p["cy"]), p["r"], p["a0"], p["a1"], dxfattribs=attrs)
        elif e.op == "circle":
            msp.add_circle((p["cx"], p["cy"]), p["r"], dxfattribs=attrs)
    doc.saveas(str(path))
    return str(path)


def read_dxf(path, explode: bool = True) -> list:
    """Entities of a DXF as Track B actions. LWPOLYLINEs are exploded into lines and arcs
    when ``explode`` (otherwise skipped)."""
    import ezdxf

    doc = ezdxf.readfile(str(path))
    out = []

    def conv(d):
        t = d.dxftype()
        if t == "LINE":
            s, e = d.dxf.start, d.dxf.end
            out.append(line(s.x, s.y, e.x, e.y))
        elif t == "ARC":
            c = d.dxf.center
            out.append(arc(c.x, c.y, d.dxf.radius, d.dxf.start_angle, d.dxf.end_angle))
        elif t == "CIRCLE":
            c = d.dxf.center
            out.append(circle(c.x, c.y, d.dxf.radius))

    for d in doc.modelspace():
        if d.dxftype() == "LWPOLYLINE":
            if explode:
                for v in d.virtual_entities():
                    conv(v)
        else:
            conv(d)
    return out


def bulge_to_arc(p0, p1, bulge: float):
    """Arc (cx, cy, r, a0, a1 degrees, counter-clockwise a0 -> a1) of an LWPOLYLINE segment
    from ``p0`` to ``p1`` with ``bulge`` = tan(sweep / 4), positive = counter-clockwise."""
    p0, p1 = np.asarray(p0, float)[:2], np.asarray(p1, float)[:2]
    chord = p1 - p0
    c = float(np.linalg.norm(chord))
    if abs(bulge) < 1e-15 or c < 1e-15:
        return None
    theta = 4.0 * math.atan(bulge)  # signed sweep
    r = c / (2.0 * math.sin(abs(theta) / 2.0))
    mid = 0.5 * (p0 + p1)
    n = np.array([-chord[1], chord[0]]) / c  # left normal of the chord
    h = r * math.cos(theta / 2.0)  # centre offset (signed by the sweep)
    centre = mid + n * h * (1.0 if theta > 0 else -1.0)
    a_s = math.degrees(math.atan2(p0[1] - centre[1], p0[0] - centre[0]))
    a_e = math.degrees(math.atan2(p1[1] - centre[1], p1[0] - centre[0]))
    if theta > 0:
        return float(centre[0]), float(centre[1]), float(r), geom.norm_deg(a_s), geom.norm_deg(a_e)
    return float(centre[0]), float(centre[1]), float(r), geom.norm_deg(a_e), geom.norm_deg(a_s)


def audit_dxf(path, weld_tol: float = 1e-6) -> dict:
    """Re-read a written DXF and report what a CAM tool will see: entity counts per type,
    layer names, units, closed loops (end points coincide within ``weld_tol`` mm; closed
    LWPOLYLINEs and CIRCLEs count as closed loops), open chains and the bounding box."""
    import ezdxf

    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()
    counts: dict = {}
    layers = set()
    curves, n_closed_poly, n_open_poly, n_circles = [], 0, 0, 0
    for d in msp:
        t = d.dxftype()
        counts[t] = counts.get(t, 0) + 1
        layers.add(d.dxf.layer)
        if t == "LWPOLYLINE":
            if d.closed:
                n_closed_poly += 1
            else:
                n_open_poly += 1
        elif t == "CIRCLE":
            n_circles += 1
        elif t in ("LINE", "ARC"):
            curves.append(d)
    ents = read_dxf(path, explode=True)
    loose = []
    for d in curves:
        if d.dxftype() == "LINE":
            s, e = d.dxf.start, d.dxf.end
            loose.append(line(s.x, s.y, e.x, e.y))
        else:
            c = d.dxf.center
            loose.append(arc(c.x, c.y, d.dxf.radius, d.dxf.start_angle, d.dxf.end_angle))
    chains = geom.chain_loops(loose, weld_tol) if loose else []
    closed_chains = sum(1 for lp in chains if lp["closed"])
    if ents:
        x0, y0, x1, y1 = geom.bounds(ents)
        bbox = [round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)]
    else:
        bbox = None
    loops = len(chains) + n_closed_poly + n_open_poly + n_circles
    closed = closed_chains + n_closed_poly + n_circles
    return {
        "path": str(path), "dxfversion": doc.dxfversion, "units": int(doc.units),
        "entities": dict(sorted(counts.items())), "layers": sorted(layers),
        "loops": loops, "closed_loops": closed, "open_chains": loops - closed,
        "all_closed": loops > 0 and closed == loops, "bbox_mm": bbox, "weld_tol_mm": weld_tol,
    }
