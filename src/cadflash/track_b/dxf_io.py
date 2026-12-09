"""DXF R2010 output (ezdxf): LINE / ARC / CIRCLE on layer CUT, or closed LWPOLYLINEs with
bulges per loop (``polyline=True``, what nestcut prefers; circles stay CIRCLE)."""
from __future__ import annotations

import math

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
