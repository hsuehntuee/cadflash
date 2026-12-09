from cadflash.track_b.generator import generate
from cadflash.track_b.metrics import evaluate


def test_f1_self_and_drop():
    s = generate(0, "rounded_rect_plate_holes", 0)
    m = evaluate(s.entities, s.entities)
    assert m["f1"] == 1.0 and m["closed_loop_rate"] == 1.0 and m["chamfer_mm"] < 1e-6
    m2 = evaluate(s.entities[1:], s.entities)
    assert m2["f1"] < 1.0 and m2["recall"] < 1.0 and m2["precision"] == 1.0
