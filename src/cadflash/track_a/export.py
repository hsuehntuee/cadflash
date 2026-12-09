"""Write Track A outputs: program.json, model.py (CadQuery), model.scad (OpenSCAD), model.stl and,
with CadQuery installed, model.step.

model.stl comes from the exact manifold3d kernel when it is installed (watertight, smooth arcs);
otherwise it is the blocky mesh of the voxel grid. STEP needs CadQuery (decision 0007).
"""
from __future__ import annotations

from pathlib import Path

from ..core.dsl import program_to_json
from .codegen_cq import program_to_cadquery
from .codegen_scad import program_to_openscad
from .voxelize import grid_to_blocky_mesh

__all__ = ["export_program", "run_cadquery_script", "exact_mesh"]


def run_cadquery_script(script: str):
    """Execute a generated script and return its ``result`` (needs cadquery)."""
    ns: dict = {"__name__": "cadflash_model"}
    exec(compile(script, "model.py", "exec"), ns)
    return ns["result"]


def exact_mesh(program):
    """Exact kernel mesh of ``program``, or ``None`` when manifold3d is missing or the solid is empty."""
    from .mesh_kernel import HAVE_MANIFOLD, program_to_trimesh

    if not HAVE_MANIFOLD or not program:
        return None
    mesh = program_to_trimesh(program)
    return mesh if len(mesh.faces) else None


def export_program(program, grid, origin, pitch, out_dir, log=None) -> dict:
    def _log(level, msg):
        if log is not None:
            log(level, msg)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    (out / "program.json").write_text(program_to_json(program), encoding="utf-8")
    outputs["program"] = out / "program.json"
    script = program_to_cadquery(program)
    (out / "model.py").write_text(script, encoding="utf-8")
    outputs["cadquery"] = out / "model.py"
    (out / "model.scad").write_text(program_to_openscad(program), encoding="utf-8")
    outputs["scad"] = out / "model.scad"

    try:
        import cadquery as cq  # noqa: F401
    except ImportError:
        cq = None
    if cq is not None:
        try:
            result = run_cadquery_script(script)
            cq.exporters.export(result, str(out / "model.step"))
            outputs["step"] = out / "model.step"
        except Exception as e:
            _log("warning", f"CadQuery STEP export failed ({type(e).__name__}: {e})")
    else:
        _log("info", "cadquery is not installed: STEP export skipped (pip install cadflash[cad] for STEP)")

    stl = out / "model.stl"
    mesh = None
    try:
        mesh = exact_mesh(program)
    except Exception as e:  # never lose the run's outputs over the STL
        _log("warning", f"exact kernel failed ({type(e).__name__}: {e}); writing the voxel mesh instead")
    if mesh is not None:
        mesh.export(str(stl))
        _log("info", f"model.stl: exact kernel mesh (manifold3d), {len(mesh.faces)} triangles, "
                     f"watertight={bool(mesh.is_watertight)}")
    else:
        from .mesh_kernel import HAVE_MANIFOLD

        if not HAVE_MANIFOLD:
            _log("info", "manifold3d is not installed: model.stl is the blocky voxel mesh "
                         "(pip install cadflash[mesh] for an exact STL)")
        mesh = grid_to_blocky_mesh(grid, origin, pitch)
        mesh.export(str(stl))
        _log("info", f"model.stl: blocky voxel mesh, {len(mesh.faces)} triangles")
    outputs["stl"] = stl
    return outputs
