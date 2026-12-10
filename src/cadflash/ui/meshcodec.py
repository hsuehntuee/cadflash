"""Mesh payloads for the viewer (decision 0011) and what the viewer adds to a trace it serves.

``run.end.data.final_mesh`` is not written by the loop: the viewer server and ``cadflash share``
add it when a ``model.stl`` lies next to the trace. In the same way (contract K10) they copy
``params`` (from ``params.json``), ``cleanliness``, ``cleanup``, ``unexplained``, ``exact_iou``,
``exact_iou_converted``, ``bodies``, ``budget`` and ``status`` (as ``summary_status``) from
``summary.json`` next to the trace. The file on disk is
never modified; missing or unreadable files change nothing.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

__all__ = ["MAX_FINAL_TRIANGLES", "mesh_payload", "load_final_mesh", "inject_final_mesh", "load_run_extras",
           "inject_end_data", "trace_text_for_viewer"]

MAX_FINAL_TRIANGLES = 200_000
MAX_SIDE_FILE = 8 * 1024 * 1024
# contract K10, and K9 as of M3: bodies, the time budget and the IoU against the converted bodies
SUMMARY_KEYS = ("cleanliness", "cleanup", "unexplained", "exact_iou", "exact_iou_converted", "bodies", "budget")


def mesh_payload(vertices, faces) -> dict:
    """``{kind: 'mesh', encoding: 'f32-u32-b64', ...}`` from an (n, 3) vertex and (m, 3) face array."""
    v = np.ascontiguousarray(np.asarray(vertices, dtype="<f4").reshape(-1, 3))
    f = np.ascontiguousarray(np.asarray(faces, dtype="<u4").reshape(-1, 3))
    if len(f) and int(f.max()) >= len(v):
        raise ValueError("face index out of range")
    return {
        "kind": "mesh",
        "n_vertices": int(len(v)),
        "n_faces": int(len(f)),
        "encoding": "f32-u32-b64",
        "vertices": base64.b64encode(v.tobytes()).decode("ascii"),
        "faces": base64.b64encode(f.tobytes()).decode("ascii"),
    }


def load_final_mesh(trace_path, max_triangles: int = MAX_FINAL_TRIANGLES) -> dict | None:
    """Mesh payload of ``model.stl`` next to the trace, or None (missing, unreadable, too large)."""
    stl = Path(trace_path).parent / "model.stl"
    if not stl.is_file():
        return None
    try:
        import trimesh

        mesh = trimesh.load(str(stl), force="mesh", process=True)
        if mesh is None or len(mesh.faces) == 0 or len(mesh.faces) > max_triangles:
            return None
        return mesh_payload(mesh.vertices, mesh.faces)
    except Exception:  # a broken STL must not break the replay
        return None


def _read_json(path: Path):
    try:
        if not path.is_file() or path.stat().st_size > MAX_SIDE_FILE:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_run_extras(trace_path) -> dict:
    """What ``summary.json`` and ``params.json`` next to the trace add to ``run.end.data``."""
    d = Path(trace_path).parent
    out: dict = {}
    summary = _read_json(d / "summary.json")
    if isinstance(summary, dict):
        for k in SUMMARY_KEYS:
            if summary.get(k) is not None:
                out[k] = summary[k]
        if isinstance(summary.get("status"), str):
            out["summary_status"] = summary["status"]
        if isinstance(summary.get("params"), dict):
            out["params"] = summary["params"]
    table = _read_json(d / "params.json")
    if isinstance(table, dict) and isinstance(table.get("params"), list):
        out["params"] = table
    return out


def inject_final_mesh(text: str, payload: dict | None) -> str:
    """Return the trace text with ``final_mesh`` added to the (last) ``run.end`` event."""
    return inject_end_data(text, {"final_mesh": payload} if payload else {})


def inject_end_data(text: str, extra: dict) -> str:
    """Return the trace text with the keys of ``extra`` added to the (last) ``run.end`` event."""
    if not extra:
        return text
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        s = lines[i].strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict) and ev.get("type") == "run.end" and isinstance(ev.get("data"), dict):
            ev["data"].update(extra)
            lines[i] = json.dumps(ev, separators=(",", ":"))
            break
    return "\n".join(lines) + "\n"


def trace_text_for_viewer(trace_path) -> str:
    """The trace as the page should see it: file contents plus ``final_mesh`` and the run's summary
    fields when available."""
    p = Path(trace_path)
    text = p.read_text(encoding="utf-8")
    extra = load_run_extras(p)
    fm = load_final_mesh(p)
    if fm:
        extra["final_mesh"] = fm
    return inject_end_data(text, extra)
