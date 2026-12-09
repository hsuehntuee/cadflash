"""Write Track A outputs: program.json, model.py, and model.step/model.stl."""
from __future__ import annotations

from pathlib import Path

from ..core.dsl import program_to_json
from .codegen_cq import program_to_cadquery
from .voxelize import grid_to_blocky_mesh

__all__ = ["export_program", "run_cadquery_script"]


def run_cadquery_script(script: str):
    """Execute a generated script and return its ``result`` (needs cadquery)."""
    ns: dict = {"__name__": "cadflash_model"}
    exec(compile(script, "model.py", "exec"), ns)
    return ns["result"]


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

    try:
        import cadquery as cq  # noqa: F401
    except ImportError:
        cq = None
    if cq is not None:
        try:
            result = run_cadquery_script(script)
            cq.exporters.export(result, str(out / "model.step"))
            cq.exporters.export(result, str(out / "model.stl"))
            outputs["step"] = out / "model.step"
            outputs["stl"] = out / "model.stl"
            return outputs
        except Exception as e:  # fall back to the voxel mesh
            _log("warning", f"CadQuery export failed ({type(e).__name__}: {e}); writing the voxel mesh instead")
    else:
        _log("info", "cadquery is not installed: STEP export skipped; model.stl is the blocky voxel mesh "
                     "(pip install cadflash[cad] for exact STEP/STL)")
    mesh = grid_to_blocky_mesh(grid, origin, pitch)
    mesh.export(str(out / "model.stl"))
    outputs["stl"] = out / "model.stl"
    return outputs
