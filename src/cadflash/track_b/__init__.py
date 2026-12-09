"""cadflash Track B: photo or hand sketch of a flat part -> clean DXF.

Nothing heavy is imported here; use the submodules, e.g.
``from cadflash.track_b.cli import run_demo``.
"""

__all__ = ["FAMILIES"]

FAMILIES = (
    "rounded_rect_plate_holes",
    "stadium_slot",
    "l_bracket_filleted",
    "flange_ring_bolt_circle",
    "polygon_center_hole",
    "plate_rect_window",
)
