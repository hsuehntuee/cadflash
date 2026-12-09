"""FastAPI server for the trace viewer: static files plus ``GET /api/trace``."""
from __future__ import annotations

from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"

__all__ = ["create_app", "serve", "STATIC"]


def create_app(trace_path: str | Path | None = None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, PlainTextResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="cadflash viewer")
    app.state.trace_path = Path(trace_path) if trace_path else None

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/api/trace")
    def trace():
        p = app.state.trace_path
        if p is None or not p.exists():
            raise HTTPException(status_code=404, detail="no trace loaded; drop a trace.jsonl on the page")
        return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="application/x-ndjson",
                                 headers={"x-trace-name": p.name, "cache-control": "no-store"})

    @app.get("/api/health")
    def health():
        return {"ok": True, "trace": str(app.state.trace_path) if app.state.trace_path else None}

    app.mount("/", StaticFiles(directory=STATIC), name="static")
    return app


def serve(trace_path=None, port: int = 8642, host: str = "127.0.0.1", open_browser: bool = True) -> None:
    import threading
    import webbrowser

    import uvicorn

    app = create_app(trace_path)
    url = f"http://{host}:{port}/"
    print(f"cadflash viewer at {url}" + (f"  (trace: {trace_path})" if trace_path else "  (drop a trace.jsonl on the page)"))
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
