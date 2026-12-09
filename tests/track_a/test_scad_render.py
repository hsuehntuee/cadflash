"""Verified OpenSCAD (decision 0031): model.scad is rendered to STL with the OpenSCAD binary and
its volume must be within 0.5% of the manifold3d kernel at 256 segments per circle.

The binary is found through ``CADFLASH_OPENSCAD``, then ``PATH``, then the standard install
locations (``cadflash.track_a.export.find_openscad``); without it the tests skip. The default set
(every operation and profile kind, one sample of each generator family, a parameter table and an
edited parameter line) renders in parallel; the full generator set (seeds 0-7) is marked ``slow``."""
import importlib.util
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")

from cadflash.track_a.codegen_scad import program_to_openscad  # noqa: E402
from cadflash.track_a.export import find_openscad  # noqa: E402
from cadflash.track_a.mesh_kernel import program_to_manifold  # noqa: E402

OPENSCAD = find_openscad()
pytestmark = [pytest.mark.scad,
              pytest.mark.skipif(OPENSCAD is None, reason="OpenSCAD not found (set CADFLASH_OPENSCAD to the binary, "
                                                          "or install it on PATH or in the standard location)")]

SCAD_REL_TOL = 5e-3


def _shared():
    spec = importlib.util.spec_from_file_location("_cadflash_export_m2_shared_scad",
                                                  Path(__file__).with_name("test_export_m2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _shared()


def render(src: str, workdir: Path, name: str, timeout: float = 300.0):
    """Render OpenSCAD source to STL; returns the trimesh mesh."""
    scad = workdir / f"{name}.scad"
    stl = workdir / f"{name}.stl"
    scad.write_text(src, encoding="utf-8")
    r = subprocess.run([OPENSCAD, "-o", str(stl), str(scad)], capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0 and stl.exists(), r.stderr[-2000:]
    return trimesh.load(str(stl), force="mesh")


def render_all(jobs: dict, workdir: Path) -> dict:
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    with ThreadPoolExecutor(workers) as pool:
        futs = {k: pool.submit(render, src, workdir, k) for k, src in jobs.items()}
        return {k: f.result() for k, f in futs.items()}


def kernel_volume(program) -> float:
    return float(program_to_manifold(program, segments=256).volume())


def rel(a, b):
    return abs(a - b) / abs(b)


def _default_jobs():
    gen = S.generator_programs((0,))
    gen.update({k: v for k, v in S.generator_programs((1,)).items() if k.startswith(("flange", "plate_slot"))})
    progs = dict(S.OP_CASES)
    progs.update(gen)
    jobs = {k: (p, program_to_openscad(p, version="test")) for k, p in progs.items()}
    # with a parameter table, unchanged and with one shared parameter edited
    for k in ("flange-0", "polygon_fillet_cut"):
        p = progs[k]
        table = S.make_table(p)
        src = program_to_openscad(p, version="test", params=table)
        jobs[f"{k}+params"] = (p, src)
        prm = next(q for q in table["params"] if q["shared"]) if any(q["shared"] for q in table["params"]) \
            else table["params"][-1]
        jobs[f"{k}+edit"] = (S.apply_table(p, table, {prm["name"]: prm["value"] * 1.05}),
                             S.edit_param_line(src, prm["name"], prm["value"] * 1.05))
    return jobs


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    jobs = _default_jobs()
    meshes = render_all({k: src for k, (_, src) in jobs.items()}, tmp_path_factory.mktemp("scad"))
    return {k: (jobs[k][0], meshes[k]) for k in jobs}


def test_default_set_covers_every_kind():
    jobs = _default_jobs()
    assert len(jobs) >= 12
    kinds = set()
    for prog, _ in jobs.values():
        for a in prog:
            p = a.params
            if a.op == "extrude":
                prof = p["profile"]
                kinds.add((p["mode"], p["plane"]))
                kinds.add(prof["type"] + ("_round" if prof.get("corner_r") else "") + ("_rot" if prof.get("rot") else ""))
            elif a.op == "hole":
                kinds.add("hole_blind" if p.get("z0") is not None else "hole_thru")
            kinds.add(a.op)
    need = {("add", "XY"), ("add", "XZ"), ("add", "YZ"), ("cut", "XY"), ("cut", "XZ"), ("cut", "YZ"), "rect",
            "rect_round_rot", "circle", "polygon", "polygon_round", "hole_blind", "hole_thru", "fillet"}
    assert need <= kinds, need - kinds


@pytest.mark.parametrize("name", sorted(_default_jobs()))
def test_openscad_render_matches_kernel(rendered, name):
    prog, mesh = rendered[name]
    assert len(mesh.faces) > 0 and mesh.is_watertight, name
    assert rel(mesh.volume, kernel_volume(prog)) <= SCAD_REL_TOL, name


def test_rounded_concave_polygon_area_openscad_vs_kernel(tmp_path):
    from cadflash.track_a import codegen_scad

    for i, prof in enumerate((S.ROUNDED_CONCAVE, {"type": "polygon", "points": S.L_ROUNDED, "corner_r": 4.0})):
        pts = "[" + ", ".join(f"[{u}, {v}]" for u, v in prof["points"]) + "]"
        src = f"$fn = 256;\n{codegen_scad._HELPERS}\nlinear_extrude(height = 1) polygon_2d({pts}, corner_r = {prof['corner_r']});\n"
        mesh = render(src, tmp_path, f"area{i}")
        assert rel(mesh.volume, S.kernel_area(prof)) <= SCAD_REL_TOL


@pytest.mark.slow
def test_openscad_render_full_generator_set(tmp_path):
    progs = S.generator_programs(range(8))
    meshes = render_all({k: program_to_openscad(p, version="test") for k, p in progs.items()}, tmp_path)
    bad = {k: rel(m.volume, kernel_volume(progs[k])) for k, m in meshes.items()
           if not m.is_watertight or rel(m.volume, kernel_volume(progs[k])) > SCAD_REL_TOL}
    assert not bad, bad
