"""M3 package D-kernel: manifold3d compatibility, checked booleans (contract K19), the cheaper
exact judge, and STEP / OpenSCAD / STL verified on real conversion results and on programs with
several disjoint bodies (decisions 0031, 0036, 0038)."""
import inspect
import json
import os
import subprocess
import types
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")

from cadflash.core.dsl import Action, program_from_json  # noqa: E402
from cadflash.track_a import mesh_kernel as mk  # noqa: E402
from cadflash.track_a.export import export_program, find_openscad  # noqa: E402
from cadflash.track_a.generator import FAMILIES, generate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REAL = Path(os.environ.get("CADFLASH_REAL_STL") or (ROOT.parent / "cadflash-data" / "real_stl"))
DEV = json.loads((ROOT / "bench" / "real_split.json").read_text(encoding="utf-8"))["dev"]
OPENSCAD = find_openscad()

STEP_REL_TOL = 1e-3  # decision 0031
SCAD_REL_TOL = 5e-3
STL_IOU_GAP = 2e-3
STL_VOLUME_REL_TOL = 1e-4


def _ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def _box_program():
    return [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 20, "h": 10}, 0, 5),
            Action("hole", {"plane": "XY", "cx": 0, "cy": 0, "r": 2.0})]


# ====================================================================== 1. compatibility

def _stand_in(drop=(), version=None, **extra):
    """A manifold3d stand-in: the real module's attributes without ``drop``."""
    real = mk._INSTALLED
    ns = {k: getattr(real, k) for k in dir(real) if not k.startswith("__") and k not in drop}
    ns.update(extra)
    if version is not None:
        ns["__version__"] = version
    return types.SimpleNamespace(**ns)


def test_kernel_supported_here():
    assert mk.kernel_error() is None
    assert mk._even_odd_rule(mk._INSTALLED) is not None
    assert mk.SUPPORTED_MANIFOLD == "manifold3d>=3,<4"


def test_manifold_without_fill_rule_gives_one_clear_error(monkeypatch):
    monkeypatch.setattr(mk, "_m3d", _stand_in(drop=("FillRule",), version="4.0.0"))
    msg = mk.kernel_error()
    assert msg and "manifold3d" in msg and ">=3,<4" in msg and "4.0.0" in msg
    box = trimesh.creation.box((10, 10, 10))
    for call in (lambda: mk.program_to_manifold(_box_program()), lambda: mk.mesh_to_manifold(box),
                 lambda: mk.volume_iou(_box_program(), box), lambda: mk._require()):
        with pytest.raises(mk.ManifoldUnsupported) as e:
            call()
        assert str(e.value) == msg  # the same message every time, never an AttributeError
    assert issubclass(mk.ManifoldUnsupported, ImportError)
    judge = mk.ExactJudge(box)
    assert judge.ok is False and ">=3,<4" in judge.reason
    with pytest.raises(mk.JudgeUnavailable):
        judge.iou(_box_program())
    # K19 helpers never raise
    assert mk.solid_ok(mk._INSTALLED.Manifold.cube((1, 1, 1))) is False
    assert mk.checked_volume(lambda: 1.0, operands=(mk._INSTALLED.Manifold.cube((1, 1, 1)),)) is None


def test_unknown_major_version_is_refused_and_supported_one_accepted(monkeypatch):
    monkeypatch.setattr(mk, "_m3d", _stand_in(version="4.1.2"))
    msg = mk.kernel_error()
    assert "4.1.2" in msg and "major version 4" in msg and ">=3,<4" in msg
    monkeypatch.setattr(mk, "_m3d", _stand_in(version="3.9.0"))
    assert mk.kernel_error() is None
    assert mk.program_to_manifold(_box_program()).volume() > 0


def test_fill_rule_is_looked_up_defensively():
    sentinel = object()
    on_section = types.SimpleNamespace(CrossSection=types.SimpleNamespace(
        FillRule=types.SimpleNamespace(EvenOdd=sentinel)))
    assert mk._even_odd_rule(on_section) is sentinel
    assert mk._even_odd_rule(types.SimpleNamespace(FillRule=types.SimpleNamespace(EvenOdd=sentinel))) is sentinel
    assert mk._even_odd_rule(types.SimpleNamespace(CrossSection=types.SimpleNamespace())) is None
    src = Path(mk.__file__).read_text(encoding="utf-8")
    helper = inspect.getsource(mk._even_odd_rule)
    assert src.count("FillRule") == helper.count("FillRule") > 0  # only inside the helper


def test_missing_methods_are_named(monkeypatch):
    monkeypatch.setattr(mk, "_m3d", _stand_in(drop=("JoinType",), version="3.5.5"))
    assert "JoinType" in mk.kernel_error()


# ====================================================================== 2. checked booleans (K19)

def _invalid_manifold():
    m = mk._INSTALLED
    box = trimesh.creation.box((1, 1, 1))
    s = m.Manifold(m.Mesh64(vert_properties=np.ascontiguousarray(box.vertices, dtype=np.float64),
                            tri_verts=np.ascontiguousarray(box.faces[:-1], dtype=np.uint32)))
    assert s.status() != m.Error.NoError
    return s


def test_solid_ok():
    m = mk._INSTALLED
    assert mk.solid_ok(m.Manifold.cube((1, 2, 3))) is True
    assert mk.solid_ok(mk.program_to_manifold(_box_program())) is True
    for bad in (None, m.Manifold(), _invalid_manifold(), "cube", 3.0, trimesh.creation.box((1, 1, 1))):
        assert mk.solid_ok(bad) is False


def test_checked_volume():
    m = mk._INSTALLED
    a = m.Manifold.cube((2, 2, 2))
    b = m.Manifold.cube((2, 2, 2)).translate((1, 0, 0))
    assert mk.checked_volume(lambda: a ^ b, operands=(a, b)) == pytest.approx(4.0)
    assert mk.checked_volume(lambda: (a ^ b).volume()) == pytest.approx(4.0)
    assert mk.checked_volume(lambda: a ^ b.translate((10, 0, 0))) == 0.0  # empty result: volume 0
    assert mk.checked_volume(lambda: a - m.Manifold(), operands=(a, m.Manifold())) == pytest.approx(8.0)
    called = []

    def thunk():
        called.append(1)
        return a ^ b

    for ops in ((None, a), (a, _invalid_manifold()), ("x",)):
        assert mk.checked_volume(thunk, operands=ops) is None
    assert not called  # invalid operands: the boolean is never run
    assert mk.checked_volume(lambda: None) is None
    assert mk.checked_volume(lambda: float("nan")) is None
    assert mk.checked_volume(lambda: 1 / 0) is None
    assert mk.checked_volume(lambda: _invalid_manifold()) is None


def test_boolean_entry_points_validate_operands():
    box = trimesh.creation.box((10, 10, 10))
    nan = trimesh.Trimesh(box.vertices.copy(), box.faces.copy(), process=False)
    nan.vertices[0, 0] = np.nan
    assert mk.mesh_to_manifold(nan) is None
    oob = trimesh.Trimesh(box.vertices.copy(), box.faces.copy(), process=False)
    oob.faces[0, 0] = 999
    assert mk.mesh_to_manifold(oob) is None
    assert mk.mesh_to_manifold(_invalid_manifold()) is None
    with pytest.raises(ValueError):
        mk.volume_iou(_invalid_manifold(), box)
    with pytest.raises(ValueError):
        mk.program_to_manifold([_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 1, "h": 1}, 0, float("inf"))])
    with pytest.raises(ValueError):
        mk.program_to_manifold([_ext("XY", {"type": "polygon", "points": [[0, 0], [1, 0], [float("nan"), 1]]}, 0, 1)])
    assert mk.ExactJudge(nan).ok is False


# ====================================================================== 3. the judge

def _generated(seeds):
    return {f"{f}-{s}": generate(s, f).program for f in FAMILIES for s in seeds}


def _judge_matches_volume_iou(seeds):
    total_ops = total_bool = 0
    for name, prog in _generated(seeds).items():
        target = mk.program_to_trimesh(prog, segments=64)  # another tessellation: IoU below 1
        tm = mk.mesh_to_manifold(target)
        judge = mk.ExactJudge(target)
        assert judge.ok, name
        for n in range(1, len(prog) + 1):
            ref = mk.volume_iou(mk.program_to_manifold(prog[:n]), tm)
            assert abs(judge.iou(prog[:n]) - ref) <= 1e-9, (name, n)
        assert judge.solid(prog).volume() == pytest.approx(mk.program_to_manifold(prog).volume(), rel=1e-9)
        st = judge.stats
        assert st["calls"] == len(prog) and st["prefix_hits"] >= 1 and st["ops_applied"] >= len(prog) - 1
        assert st["cell_booleans"] == st["solid_booleans"] + st["target_booleans"]
        assert st["solid_booleans"] <= 2 * st["ops_applied"]
        total_ops += st["ops_applied"]
        total_bool += st["cell_booleans"]
    assert total_bool <= 4 * total_ops  # M2 ran about 20 per operation on these programs


def test_exact_judge_equals_volume_iou_on_six_generated_programs():
    _judge_matches_volume_iou([0])


@pytest.mark.slow
def test_exact_judge_equals_volume_iou_on_48_generated_programs():
    _judge_matches_volume_iou(range(8))


def test_exact_judge_cache_is_bounded_by_vertices_with_the_same_answers():
    prog = generate(3, FAMILIES[0]).program
    target = mk.program_to_trimesh(prog, segments=64)
    free = mk.ExactJudge(target, cache_vertices=None)
    tight = mk.ExactJudge(target, cache_vertices=1)
    variants = [prog[:n] for n in range(1, len(prog) + 1)] + [prog[:1] + prog[2:], prog[::-1]]
    for p in variants + variants:
        assert tight.iou(p) == pytest.approx(free.iou(p), abs=1e-12)
    assert tight.stats["evictions"] > 0 and len(tight._states) == 1
    assert tight.stats["peak_cache_vertices"] <= free.stats["peak_cache_vertices"]
    assert free.stats["evictions"] == 0 and free.stats["cache_vertices"] == free.stats["peak_cache_vertices"]
    few = mk.ExactJudge(target, cache_size=2)
    for p in variants:
        few.iou(p)
    assert len(few._states) <= 2
    few.clear_cache()
    assert few.stats["cache_vertices"] == 0 and few.iou(prog) == pytest.approx(free.iou(prog), abs=1e-12)


def test_cut_that_removes_nothing_keeps_the_solid():
    prog = _box_program()
    judge = mk.ExactJudge(mk.program_to_trimesh(prog))
    far = prog + [_ext("XY", {"type": "rect", "cx": 50, "cy": 50, "w": 2, "h": 2}, 0, 5, "cut")]
    assert judge.iou(far) == pytest.approx(1.0, abs=1e-12)
    assert judge.solid(far) is judge.solid(prog)
    assert judge.stats["cache_vertices"] == judge._ledger.vertices > 0


# ====================================================================== 4. exports

def _closed_and_oriented(mesh) -> bool:
    """Every directed edge is matched by as many in the opposite direction: a closed, consistently
    oriented surface. Where two parts of a solid touch along an edge (the exact result of some
    programs) OpenSCAD writes that edge with four faces; such an edge is still balanced."""
    f = np.asarray(mesh.faces, dtype=np.int64)
    if not len(f):
        return False
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    n = int(max(a.max(), b.max())) + 1
    fwd = a * n + b
    rev = b * n + a
    u, c = np.unique(fwd, return_counts=True)
    ur, cr = np.unique(rev, return_counts=True)
    return bool(np.array_equal(u, ur) and np.array_equal(c, cr))


def _render(scad: Path, stl: Path):
    r = subprocess.run([OPENSCAD, "-o", str(stl), str(scad)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and stl.exists(), r.stderr[-2000:]
    return trimesh.load(str(stl), force="mesh")


def _step_check(program, out: Path, params=None):
    """(relative volume error against the kernel at 256 segments, number of solids) of the STEP
    file written from the program's CadQuery script; every solid must be valid."""
    cq = pytest.importorskip("cadquery")
    from cadflash.track_a.export import export_step

    path = export_step(program, out, params=params)
    assert path is not None and path.exists()
    solids = cq.importers.importStep(str(path)).solids().vals()
    assert solids and all(s.isValid() for s in solids)
    k = float(mk.program_to_manifold(program, segments=256).volume())
    return abs(sum(float(s.Volume()) for s in solids) - k) / k, len(solids)


def _stl_check(program, stl: Path):
    """(IoU of the written model.stl read back with the program's solid, relative volume error).

    STL stores float32 coordinates. A program whose faces nearly coincide (2e-9 mm apart on real
    results) gives a solid that manifold3d itself resolves differently once its tolerance is that
    of float32: ``solid.set_tolerance(1e-6)`` moved 0.5% of the volume on one dev program and
    0.09% on another, and any float32 copy read back by manifold3d follows that solid. So when the
    read-back misses the exact solid, it must match the solid at the file's resolution instead.
    The volume error (signed volume of the file, no manifold3d involved) is always against the
    exact solid."""
    m = trimesh.load(str(stl), force="mesh")
    assert m.is_watertight
    solid = mk.program_to_manifold(program)
    back = mk.mesh_to_manifold(m)
    assert back is not None
    iou = mk.volume_iou(solid, back)
    if iou < 1 - STL_IOU_GAP:
        res = max(1e-6, 1.2e-7 * float(np.abs(m.vertices).max()))  # float32 resolution
        iou = max(iou, mk.volume_iou(solid.set_tolerance(res), back))
    return iou, abs(float(m.volume) - solid.volume()) / solid.volume()


def _multi_programs():
    from cadflash.track_a.meshgen import explicit_holes, make_mesh_sample, translate_program

    two = make_mesh_sample(0, "l_bracket", "multi").program
    base = explicit_holes(generate(1, "l_bracket").program)
    lo, hi = mk.program_to_trimesh(base).bounds
    w = float(hi[0] - lo[0]) + 6.0
    three = base + translate_program(base, (w, 0.0, 0.0), step_offset=len(base))
    three += translate_program(base, (0.0, float(hi[1] - lo[1]) + 6.0, 0.0), step_offset=2 * len(base))
    return {"two_bodies": (two, 2), "three_bodies": (three, 3)}


@pytest.mark.parametrize("name", ["two_bodies", "three_bodies"])
def test_multi_body_programs_kernel_and_stl(name, tmp_path):
    prog, n = _multi_programs()[name]
    solid = mk.program_to_manifold(prog)
    assert len(solid.decompose()) == n
    export_program(prog, None, None, None, tmp_path, step=False)
    iou, rel = _stl_check(prog, tmp_path / "model.stl")
    assert iou >= 1 - STL_IOU_GAP and rel <= STL_VOLUME_REL_TOL
    assert len(trimesh.load(str(tmp_path / "model.stl"), force="mesh").split(only_watertight=False)) == n


@pytest.mark.cad
@pytest.mark.parametrize("name", ["two_bodies", "three_bodies"])
def test_multi_body_programs_step(name, tmp_path):
    prog, n = _multi_programs()[name]
    rel, solids = _step_check(prog, tmp_path)
    assert rel <= STEP_REL_TOL and solids == n


@pytest.mark.scad
@pytest.mark.slow
@pytest.mark.skipif(OPENSCAD is None, reason="OpenSCAD not found (set CADFLASH_OPENSCAD)")
@pytest.mark.parametrize("name", ["two_bodies", "three_bodies"])
def test_multi_body_programs_scad(name, tmp_path):
    prog, n = _multi_programs()[name]
    export_program(prog, None, None, None, tmp_path, step=False)
    m = _render(tmp_path / "model.scad", tmp_path / "scad.stl")
    k = float(mk.program_to_manifold(prog, segments=256).volume())
    assert _closed_and_oriented(m) and abs(float(m.volume) - k) / k <= SCAD_REL_TOL
    assert len(m.split(only_watertight=False)) == n


# ---------------------------------------------------------------- real dev results

real = pytest.mark.skipif(not REAL.is_dir(), reason="real meshes not found (set CADFLASH_REAL_STL)")


@pytest.fixture(scope="module")
def dev_runs(tmp_path_factory):
    """Every dev file converted with the default settings and no STEP (two worker processes)."""
    from cadflash.track_a.cli import run_mesh2cad

    out = tmp_path_factory.mktemp("dev_runs")
    with ProcessPoolExecutor(2) as pool:
        futs = {n: pool.submit(run_mesh2cad, str(REAL / f"{n}.stl"), str(out / n), step=False) for n in DEV}
        errors = {n: f.exception() for n, f in futs.items()}
    return out, errors


def _run_dir(dev_runs, name) -> Path:
    out, errors = dev_runs
    assert errors[name] is None, f"conversion failed: {errors[name]!r}"
    d = out / name
    assert (d / "program.json").exists()
    return d


def _program(d: Path):
    return program_from_json((d / "program.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dev_renders(dev_runs):
    """OpenSCAD renders of every dev result's model.scad (two at a time)."""
    out, errors = dev_runs
    if OPENSCAD is None:
        pytest.skip("OpenSCAD not found (set CADFLASH_OPENSCAD)")
    names = [n for n in DEV if errors[n] is None]

    def one(n):
        try:
            return n, _render(out / n / "model.scad", out / n / "scad.stl")
        except Exception as e:  # noqa: BLE001 - reported by the test of that file
            return n, e

    with ThreadPoolExecutor(2) as pool:
        return dict(pool.map(one, names))


@real
@pytest.mark.real
@pytest.mark.slow
@pytest.mark.parametrize("name", DEV)
def test_real_dev_stl_reads_back_as_the_program(name, dev_runs):
    d = _run_dir(dev_runs, name)
    iou, rel = _stl_check(_program(d), d / "model.stl")
    assert iou >= 1 - STL_IOU_GAP and rel <= STL_VOLUME_REL_TOL, (iou, rel)


@real
@pytest.mark.real
@pytest.mark.slow
@pytest.mark.cad
@pytest.mark.parametrize("name", DEV)
def test_real_dev_step_matches_kernel(name, dev_runs, tmp_path):
    d = _run_dir(dev_runs, name)
    params = json.loads((d / "params.json").read_text(encoding="utf-8")) if (d / "params.json").exists() else None
    rel, _ = _step_check(_program(d), tmp_path, params=params)
    assert rel <= STEP_REL_TOL, rel


@real
@pytest.mark.real
@pytest.mark.slow
@pytest.mark.scad
@pytest.mark.parametrize("name", DEV)
def test_real_dev_openscad_matches_kernel(name, dev_runs, dev_renders):
    d = _run_dir(dev_runs, name)
    m = dev_renders[name]
    if isinstance(m, Exception):
        raise m
    k = float(mk.program_to_manifold(_program(d), segments=256).volume())
    assert _closed_and_oriented(m)
    assert abs(float(m.volume) - k) / k <= SCAD_REL_TOL


# ---------------------------------------------------------------- STL writer helpers

def _split_edge(v, f, a, b, t=1e-9):
    """Insert a vertex at ``a + t (b - a)`` into the edge (a, b) of a closed mesh: a short edge
    as manifold3d leaves them, with the mesh still closed and oriented."""
    v = np.vstack([v, v[a] + t * (v[b] - v[a])])
    m = len(v) - 1
    out = []
    for tri in f.tolist():
        for k in range(3):
            p, q, r = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            if {p, q} == {a, b}:
                out += [[p, m, r], [m, q, r]]
                break
        else:
            out.append(tri)
    return v, np.asarray(out, dtype=np.int64)


def test_weld_short_edges_collapses_slivers_and_keeps_the_mesh_closed(tmp_path):
    from cadflash.track_a.export import weld_short_edges, write_stl

    box = trimesh.creation.box((10, 10, 10))
    v0, f0 = np.asarray(box.vertices, dtype=np.float64), np.asarray(box.faces, dtype=np.int64)
    a, b = int(f0[0, 0]), int(f0[0, 1])
    v, f = _split_edge(v0, f0, a, b)
    c = int(f0[1, 2]) if int(f0[1, 2]) not in (a, b) else int(f0[1, 0])
    v, f = _split_edge(v, f, c, a)  # a second short edge next to the first
    assert len(f) == len(f0) + 4
    vw, fw, n = weld_short_edges(v, f)
    assert n == 2 and len(vw) == len(v0) and len(fw) == len(f0)
    assert trimesh.Trimesh(vw, fw, process=False).is_watertight
    assert abs(trimesh.Trimesh(vw, fw, process=False).volume - 1000.0) < 1e-9
    write_stl(tmp_path / "w.stl", vw, fw)
    assert trimesh.load(str(tmp_path / "w.stl"), force="mesh").is_watertight
    # nothing short, or a mesh that is not closed: unchanged
    assert weld_short_edges(v0, f0)[2] == 0
    assert weld_short_edges(v, f[:-1])[2] == 0
    assert weld_short_edges(v, f, tol=1e-12)[2] == 0


def test_separate_touching_parts_that_meet_within_the_reader_tolerance(tmp_path):
    from cadflash.track_a.export import separate_touching, write_stl

    a = trimesh.creation.box((10, 10, 10))
    b = trimesh.creation.box((10, 10, 10))
    b.vertices = b.vertices + np.array([10.0, 10.0, 0.0]) + 1e-9  # touch along an edge, 1e-9 apart
    v = np.vstack([a.vertices, b.vertices])
    f = np.vstack([a.faces, b.faces + len(a.vertices)])
    vs, moved = separate_touching(v, f)
    assert moved == 4
    write_stl(tmp_path / "t.stl", vs, f)
    back = trimesh.load(str(tmp_path / "t.stl"), force="mesh")
    assert back.is_watertight and len(back.split(only_watertight=False)) == 2
    assert abs(back.volume - 2000.0) / 2000.0 < 1e-4


def test_weld_drops_zero_volume_sliver_pieces(tmp_path):
    from cadflash.track_a.export import weld_short_edges, write_stl

    box = trimesh.creation.box((10, 10, 10))
    # a closed bipyramid 2e-9 mm thick: the kind of piece manifold3d leaves where a cut grazes a face
    sv = np.array([[20, 0, 0], [21, 0, 0], [20, 1, 0], [20.3, 0.3, 1e-9], [20.3, 0.3, -1e-9]], dtype=np.float64)
    sf = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3], [1, 0, 4], [2, 1, 4], [0, 2, 4]])
    v = np.vstack([box.vertices, sv])
    f = np.vstack([box.faces, sf + len(box.vertices)])
    vw, fw, n = weld_short_edges(v, f)
    assert n == 5 and len(fw) == len(box.faces)
    write_stl(tmp_path / "s.stl", vw, fw)
    back = trimesh.load(str(tmp_path / "s.stl"), force="mesh")
    assert back.is_watertight and abs(back.volume - 1000.0) < 1e-6
