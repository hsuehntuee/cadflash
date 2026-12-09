"""Track B op table: line, arc, circle, snap, stop."""
from __future__ import annotations

from ._compat import OpRegistry, OpSpec, ParamSpec

SNAP_KINDS = ("axis", "weld", "tangent", "equal_radius", "concentric", "close")

_F = lambda n, lo=None, hi=None: ParamSpec(n, "float", lo, hi)  # noqa: E731

SPECS = (
    OpSpec("line", (_F("x1"), _F("y1"), _F("x2"), _F("y2")), "Straight segment (mm)."),
    OpSpec("arc", (_F("cx"), _F("cy"), _F("r", 0.0), _F("a0", 0.0, 360.0), _F("a1", 0.0, 360.0)),
           "Circular arc, counter-clockwise from a0 to a1 (degrees)."),
    OpSpec("circle", (_F("cx"), _F("cy"), _F("r", 0.0)), "Full circle."),
    OpSpec("snap", (ParamSpec("kind", "enum", choices=SNAP_KINDS), ParamSpec("ids", "ids"),
                    ParamSpec("value", "float", optional=True)),
           "Constraint clean-up on earlier entities (indices into the current entity list)."),
    OpSpec("stop", (), "End the episode."),
)


def make_registry() -> OpRegistry:
    reg = OpRegistry("b")
    for s in SPECS:
        reg.register(s)
    return reg
