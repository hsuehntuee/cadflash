import ezdxf

from cadflash.track_b.dxf_io import read_dxf, write_dxf
from cadflash.track_b.generator import filleted_polygon
from cadflash.track_b.geom import circle


def _part():
    return filleted_polygon([(0, 0), (100, 0), (100, 60), (0, 60)], [0, 10, 10, 0]) + [circle(50, 30, 8)]


def test_roundtrip_entities(tmp_path):
    ents = _part()
    p = tmp_path / "a.dxf"
    write_dxf(p, ents)
    back = read_dxf(p)
    assert [e.op for e in back] == [e.op for e in ents]
    for a, b in zip(ents, back):
        for k, v in a.params.items():
            if k in ("a0", "a1"):
                assert abs(((v - b.params[k]) + 180) % 360 - 180) < 1e-6
            else:
                assert abs(v - b.params[k]) < 1e-6
    doc = ezdxf.readfile(str(p))
    assert doc.dxfversion == "AC1024"  # R2010
    assert {e.dxf.layer for e in doc.modelspace()} == {"CUT"}


def test_polyline_mode(tmp_path):
    ents = _part()
    p = tmp_path / "b.dxf"
    write_dxf(p, ents, polyline=True)
    msp = ezdxf.readfile(str(p)).modelspace()
    polys = [e for e in msp if e.dxftype() == "LWPOLYLINE"]
    assert len(polys) == 1 and polys[0].closed
    assert len([e for e in msp if e.dxftype() == "CIRCLE"]) == 1
    # exploded back: same primitive mix as the input
    back = read_dxf(p)
    assert sorted(e.op for e in back) == sorted(e.op for e in ents)
