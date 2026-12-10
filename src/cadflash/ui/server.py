"""FastAPI server for the viewer. Binds 127.0.0.1 only.

Endpoints:
    GET  /               the page (static files under ``static/``)
    GET  /api/health     ``{"ok": true, ...}``; the page uses it to switch on server features
    GET  /api/trace      the trace given on the command line, with ``final_mesh`` injected
    POST /api/run        ``?kind=mesh|image&name=<file>``, raw file bytes as body: runs the pipeline
                         in ``<out>/ui-runs/<id>/`` and returns the trace as NDJSON
    POST /api/execute    ``{program, shape, origin, pitch}`` -> ``voxels`` payload of the program; with
                         ``params``/``values`` the parameter table is applied first, with
                         ``preview: "mesh"`` the answer is the exact kernel mesh (contract K10)
    POST /api/export     ``{program, params?, values?, formats?}`` -> one zip of the (edited) part
    POST /api/unlink     ``{params, name}`` -> ``{params, names}``: a shared parameter split into one
                         parameter per feature it drives
    GET  /api/file       ``?run=<id>&name=<file>``: an output file of an uploaded run
    GET  /showcase       the showcase player (``static/showcase.html``, decision 0046)
    GET  /api/reel       the reel of the served trace's run folder (built once, then cached); 404
                         ``{"error": ...}`` without a trace or when the reel cannot be built
"""
# no `from __future__ import annotations`: FastAPI resolves the Request annotation at runtime

import json
import math
import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path

from .editing import (
    MAX_PROGRAM,
    BadRequest,
    apply_table,
    build_table,
    check_program,
    check_table,
    check_values,
    cleanliness_of,
    export_zip,
    features,
    limit_violations,
    mesh_preview,
    ops_without_effect,
    preview_warnings,
    unlink_table,
    validate_actions,
)
from .meshcodec import trace_text_for_viewer

STATIC = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1"
MAX_UPLOAD = 64 * 1024 * 1024
MESH_EXT = (".stl", ".obj", ".ply", ".3mf")
IMAGE_EXT = (".png", ".jpg", ".jpeg")
MAX_GRID = 256
FAVICON = (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#ffb020" '
           b'd="M13.5 2 5 13.2h6.1L9.8 22l9.2-12.4h-6.3L13.5 2Z"/></svg>')
_RUN_ID = re.compile(r"^[0-9A-Za-z_-]{1,64}$")

__all__ = ["create_app", "serve", "STATIC", "safe_upload_name", "execute_program", "MAX_UPLOAD", "MAX_PROGRAM",
           "BadRequest"]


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


class _Lru:
    """A small thread-safe LRU of exact previews keyed by the program (the viewer re-asks for the
    program it just previewed when it wants the cleanliness report)."""

    def __init__(self, n: int = 16):
        self.n, self.d, self.lock = n, OrderedDict(), threading.Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.n:
                self.d.popitem(last=False)


_PREVIEWS = _Lru()


def _execute_voxels(actions, body, extra: dict | None = None) -> dict:
    from ..core.events import voxels_payload
    from ..track_a.executor import VoxelExecutor

    shape = _vec3(body.get("shape"), "shape", integer=True)
    origin = _vec3(body.get("origin"), "origin")
    pitch = body.get("pitch")
    if isinstance(pitch, bool) or not isinstance(pitch, (int, float)) or not math.isfinite(pitch) or pitch <= 0:
        raise BadRequest("pitch must be a positive number")
    try:
        grid = VoxelExecutor(shape, origin, float(pitch)).execute(actions)
    except (ValueError, TypeError, KeyError, IndexError) as e:
        raise BadRequest(f"program failed: {e}") from None
    out = voxels_payload(grid, origin, float(pitch))
    if extra:
        out.update(extra)
    return out


def execute_program(body) -> dict:
    """``POST /api/execute`` (contract K10).

    M1 body ``{program, shape, origin, pitch}`` -> the voxel payload of the program. Optional keys:
    ``params`` (a parameter table) and ``values`` (``{name: number}``) are applied first;
    ``preview: "mesh"`` answers ``{mesh, volume_mm3, cleanliness, warnings, ms, program}`` from the
    exact kernel (and ``params``, a table built by the server, when none was sent and the table
    builder is installed). ``fast: true`` skips the checks that cost one or more booleans per
    operation (the cleanliness report and "no longer changes the solid"); the viewer previews with
    it while the user edits and asks again without it once the edit has settled (the mesh is then
    served from a small cache). Raises BadRequest on invalid input."""
    t0 = time.perf_counter()
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    program = check_program(body.get("program"))
    preview = body.get("preview", "voxels")
    if preview not in ("voxels", "mesh"):
        raise BadRequest("preview must be 'voxels' or 'mesh'")
    fast = body.get("fast", False)
    if not isinstance(fast, bool):
        raise BadRequest("fast must be true or false")
    table = check_table(body["params"]) if body.get("params") is not None else None
    values = check_values(body.get("values"), table)
    warnings: list[str] = []
    edited = table is not None
    if edited:
        warnings += limit_violations(table, values)
        program = apply_table(program, table, values, enforce_limits=False)
    actions = validate_actions(program)
    if preview == "mesh":
        from ..track_a.mesh_kernel import HAVE_MANIFOLD

        if HAVE_MANIFOLD:
            prog_out = [a.to_dict() for a in actions]
            key = json.dumps(prog_out, sort_keys=True, separators=(",", ":"))
            entry = _PREVIEWS.get(key)
            if entry is None:
                try:
                    entry = {"prev": mesh_preview(actions)}
                except (ValueError, KeyError, IndexError) as e:
                    raise BadRequest(f"program failed: {e}") from None
                _PREVIEWS.put(key, entry)
            prev = entry["prev"]
            clean, no_effect = None, None
            if not fast:
                if "clean" not in entry:
                    entry["no_effect"] = ops_without_effect(actions)
                    entry["clean"] = cleanliness_of(prog_out)
                clean, no_effect = entry["clean"], entry["no_effect"]
            warnings += preview_warnings(actions, prev, no_effect)
            out = {"kind": "mesh-preview", "mesh": prev["mesh"], "volume_mm3": prev["volume_mm3"],
                   "bodies": prev["bodies"], "cleanliness": clean, "warnings": warnings, "program": prog_out}
            if table is None:
                built = build_table(prog_out)
                if built is not None:
                    out["params"] = built
            out["kernel_ms"] = prev["ms"]
            out["checked"] = not fast
            out["ms"] = (time.perf_counter() - t0) * 1000
            return out
        warnings.append("manifold3d is not installed: showing the voxel preview (pip install cadflash[mesh])")
    if edited or preview == "mesh":
        return _execute_voxels(actions, body, {"warnings": warnings, "program": [a.to_dict() for a in actions],
                                               "ms": (time.perf_counter() - t0) * 1000})
    return _execute_voxels(actions, body)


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
    feats = features()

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
        return {"ok": True, "trace": str(p) if p else None, "upload_limit": max_upload, "features": feats}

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
            return JSONResponse(await run_in_threadpool(execute_program, body), headers={"cache-control": "no-store"})
        except BadRequest as e:
            return err(400, str(e))

    @app.post("/api/unlink")
    async def unlink(request: Request):
        try:
            body = await request.json()
        except Exception:
            return err(400, "body must be JSON")
        try:
            return JSONResponse(unlink_table(body), headers={"cache-control": "no-store"})
        except BadRequest as e:
            return err(400, str(e))

    @app.post("/api/export")
    async def export(request: Request):
        try:
            body = await request.json()
        except Exception:
            return err(400, "body must be JSON")
        try:
            data, names, logs = await run_in_threadpool(export_zip, body, app.state.out_dir)
        except BadRequest as e:
            return err(400, str(e))
        headers = {"content-disposition": 'attachment; filename="cadflash-edited.zip"', "cache-control": "no-store",
                   "x-cadflash-files": ",".join(names)}
        warn = [m for m in logs if m.startswith("warning")]
        if warn:  # header values must be latin-1 and on one line
            text = " ".join(" | ".join(warn).split())[:500]
            headers["x-cadflash-warnings"] = text.encode("ascii", "replace").decode("ascii")
        return Response(data, media_type="application/zip", headers=headers)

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

    reel_lock = threading.Lock()
    app.state.reel = None  # (trace path, reel or None, error or None) once built

    def build_served_reel():
        p = app.state.trace_path
        with reel_lock:
            cached = app.state.reel
            if cached is None or cached[0] != p:
                from .reel import build_reel

                try:
                    cached = (p, build_reel(p.parent), None)
                except Exception as e:  # remembered too: a failed build is not retried per request
                    cached = (p, None, f"{type(e).__name__}: {e}")
                app.state.reel = cached
            if cached[2] is not None:
                raise ValueError(cached[2])
            return cached[1]

    @app.get("/showcase")
    def showcase():
        page = STATIC / "showcase.html"
        if not page.is_file():
            return err(404, "the showcase page (showcase.html) is not installed")
        return FileResponse(page, media_type="text/html", headers={"cache-control": "no-store"})

    @app.get("/api/reel")
    async def reel():
        p = app.state.trace_path
        if p is None or not p.is_file():
            return err(404, "no trace loaded: start the server with a run's trace.jsonl")
        try:
            data = await run_in_threadpool(build_served_reel)
        except ValueError as e:  # not a mesh/sketch run, no manifold3d, a broken run folder
            return err(404, f"no reel for this run: {e}")
        return JSONResponse(data, headers={"cache-control": "no-store"})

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
