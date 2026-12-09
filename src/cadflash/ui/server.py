"""FastAPI server for the viewer. Binds 127.0.0.1 only.

Endpoints:
    GET  /               the page (static files under ``static/``)
    GET  /api/health     ``{"ok": true, ...}``; the page uses it to switch on server features
    GET  /api/trace      the trace given on the command line, with ``final_mesh`` injected
    POST /api/run        ``?kind=mesh|image&name=<file>``, raw file bytes as body: runs the pipeline
                         in ``<out>/ui-runs/<id>/`` and returns the trace as NDJSON
    POST /api/execute    ``{program, shape, origin, pitch}`` -> ``voxels`` payload of the program
    GET  /api/file       ``?run=<id>&name=<file>``: an output file of an uploaded run
"""
# no `from __future__ import annotations`: FastAPI resolves the Request annotation at runtime

import math
import re
import secrets
import threading
import time
from pathlib import Path

from .meshcodec import trace_text_for_viewer

STATIC = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1"
MAX_UPLOAD = 64 * 1024 * 1024
MESH_EXT = (".stl", ".obj", ".ply", ".3mf")
IMAGE_EXT = (".png", ".jpg", ".jpeg")
MAX_GRID = 256
MAX_PROGRAM = 256
FAVICON = (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#ffb020" '
           b'd="M13.5 2 5 13.2h6.1L9.8 22l9.2-12.4h-6.3L13.5 2Z"/></svg>')
_RUN_ID = re.compile(r"^[0-9A-Za-z_-]{1,64}$")

__all__ = ["create_app", "serve", "STATIC", "safe_upload_name", "MAX_UPLOAD"]


class BadRequest(ValueError):
    pass


def safe_upload_name(name: str, kind: str) -> str:
    """Validate an uploaded file name: a plain file name with an extension that matches ``kind``.

    Names with path separators, ``..``, drive letters or control characters are rejected rather
    than silently rewritten; other unusual characters become ``_``."""
    if kind not in ("mesh", "image"):
        raise BadRequest("kind must be 'mesh' or 'image'")
    if not name or len(name) > 160:
        raise BadRequest("name must be 1 to 160 characters")
    if any(c in name for c in "/\\:") or ".." in name or any(ord(c) < 32 for c in name):
        raise BadRequest(f"invalid file name {name!r}: give a plain file name")
    clean = re.sub(r"[^0-9A-Za-z._ -]", "_", name).strip(" .")
    if not clean:
        raise BadRequest(f"invalid file name {name!r}")
    ext = Path(clean).suffix.lower()
    allowed = MESH_EXT if kind == "mesh" else IMAGE_EXT
    if ext not in allowed:
        raise BadRequest(f"a {kind} must be one of {', '.join(allowed)}; got {name!r}")
    return clean


def _new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def _vec3(x, what: str, integer: bool = False) -> list:
    if not isinstance(x, (list, tuple)) or len(x) != 3:
        raise BadRequest(f"{what} must be a list of three numbers")
    out = []
    for v in x:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise BadRequest(f"{what} must contain finite numbers")
        if integer and (int(v) != v or not 1 <= v <= MAX_GRID):
            raise BadRequest(f"{what} must contain integers from 1 to {MAX_GRID}")
        out.append(int(v) if integer else float(v))
    return out


def execute_program(body) -> dict:
    """Run a Track A program on the voxel executor; raises BadRequest on invalid input."""
    from ..core.dsl import Action
    from ..core.events import voxels_payload
    from ..track_a.executor import VoxelExecutor
    from ..track_a.ops import REGISTRY

    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    program = body.get("program")
    if not isinstance(program, list) or len(program) > MAX_PROGRAM:
        raise BadRequest(f"program must be a list of at most {MAX_PROGRAM} actions")
    shape = _vec3(body.get("shape"), "shape", integer=True)
    origin = _vec3(body.get("origin"), "origin")
    pitch = body.get("pitch")
    if isinstance(pitch, bool) or not isinstance(pitch, (int, float)) or not math.isfinite(pitch) or pitch <= 0:
        raise BadRequest("pitch must be a positive number")
    actions = []
    for i, d in enumerate(program):
        try:
            a = Action.from_dict(d)
            REGISTRY.validate(a)
        except (ValueError, TypeError, KeyError) as e:
            raise BadRequest(f"action {i}: {e}") from None
        actions.append(a)
    try:
        grid = VoxelExecutor(shape, origin, float(pitch)).execute(actions)
    except (ValueError, TypeError, KeyError, IndexError) as e:
        raise BadRequest(f"program failed: {e}") from None
    return voxels_payload(grid, origin, float(pitch))


def _run_pipeline(kind: str, path: Path, run_dir: Path) -> None:
    if kind == "mesh":
        from ..track_a.cli import run_mesh2cad

        run_mesh2cad(str(path), str(run_dir))
    else:
        from ..track_b.cli import sketch2dxf

        sketch2dxf(str(path), str(run_dir), verbose=False)


def create_app(trace_path: str | Path | None = None, out_dir: str | Path = "cadflash_out", max_upload: int = MAX_UPLOAD):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="cadflash viewer", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.trace_path = Path(trace_path) if trace_path else None
    app.state.out_dir = Path(out_dir)
    run_lock = threading.Lock()

    def runs_dir() -> Path:
        return app.state.out_dir / "ui-runs"

    def err(status: int, msg: str):
        return JSONResponse({"error": msg}, status_code=status)

    def ndjson(text: str, headers: dict):
        return PlainTextResponse(text, media_type="application/x-ndjson", headers={"cache-control": "no-store", **headers})

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html", headers={"cache-control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(FAVICON, media_type="image/svg+xml", headers={"cache-control": "max-age=86400"})

    @app.get("/api/health")
    def health():
        p = app.state.trace_path
        return {"ok": True, "trace": str(p) if p else None, "upload_limit": max_upload}

    @app.get("/api/trace")
    def trace():
        p = app.state.trace_path
        if p is None or not p.is_file():
            raise HTTPException(status_code=404, detail="no trace loaded; drop a trace.jsonl on the page")
        return ndjson(trace_text_for_viewer(p), {"x-trace-name": p.name})

    @app.post("/api/run")
    async def run(request: Request, kind: str = "", name: str = ""):
        try:
            clean = safe_upload_name(name, kind)
        except BadRequest as e:
            return err(400, str(e))
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_upload:
            return err(413, f"file too large: {int(declared)} bytes (limit {max_upload})")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > max_upload:
                return err(413, f"file too large (limit {max_upload} bytes)")
        if not body:
            return err(400, "empty request body: send the file bytes")
        rid = _new_run_id()
        run_dir = runs_dir() / rid
        run_dir.mkdir(parents=True, exist_ok=False)
        src = run_dir / clean
        src.write_bytes(bytes(body))

        def work():
            with run_lock:
                _run_pipeline(kind, src, run_dir)

        try:
            await run_in_threadpool(work)
        except Exception as e:  # report the pipeline error to the page instead of a bare 500
            return err(422, f"{'mesh2cad' if kind == 'mesh' else 'sketch2dxf'} failed on {clean}: {type(e).__name__}: {e}")
        tp = run_dir / "trace.jsonl"
        if not tp.is_file():
            return err(500, "the pipeline finished without writing trace.jsonl")
        return ndjson(trace_text_for_viewer(tp), {"x-run-id": rid, "x-trace-name": clean})

    @app.post("/api/execute")
    async def execute(request: Request):
        try:
            body = await request.json()
        except Exception:
            return err(400, "body must be JSON")
        try:
            return await run_in_threadpool(execute_program, body)
        except BadRequest as e:
            return err(400, str(e))

    @app.get("/api/file")
    def file(run: str = "", name: str = ""):
        if not _RUN_ID.match(run or ""):
            return err(400, "invalid run id")
        if not name or any(c in name for c in "/\\:") or name in (".", ".."):
            return err(400, "invalid file name")
        base = (runs_dir() / run).resolve()
        p = (base / name).resolve()
        if not p.is_relative_to(base) or not p.is_file():
            return err(404, "no such file in this run")
        return FileResponse(p, filename=p.name)

    app.mount("/", StaticFiles(directory=STATIC), name="static")
    return app


def serve(trace_path=None, port: int = 8642, open_browser: bool = True, out_dir: str | Path = "cadflash_out") -> None:
    import webbrowser

    import uvicorn

    app = create_app(trace_path, out_dir=out_dir)
    url = f"http://{HOST}:{port}/"
    what = f"(trace: {trace_path})" if trace_path else "(drop a trace, a mesh or an image on the page)"
    print(f"cadflash viewer at {url}  {what}\nuploaded runs go to {Path(out_dir) / 'ui-runs'}")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=HOST, port=port, log_level="warning")
