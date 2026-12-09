"""``cadflash share``: one self-contained HTML replay (viewer CSS, JS and the trace inlined).

The viewer's ES modules are joined by a tiny bundler that understands exactly the module style the
viewer uses (``import { a, b as c } from "./x.js";`` on one line, ``export function|class|const``)
and fails loudly on anything else, so the shared file can never silently miss code.
"""
from __future__ import annotations

import base64
import gzip
import html
import re
from pathlib import Path

from .meshcodec import trace_text_for_viewer
from .server import STATIC

__all__ = ["bundle_modules", "build_share_html", "write_share_html"]

_IMPORT = re.compile(r'^import\s*\{([^}]*)\}\s*from\s*"\./([\w.-]+\.js)";[ \t]*$', re.M)
_ANY_IMPORT = re.compile(r"^\s*import\b", re.M)
_EXPORT = re.compile(r"^export\s+(async\s+function\*?|function\*?|class|const|let)\s+([A-Za-z_$][\w$]*)", re.M)
_OTHER_EXPORT = re.compile(r"^\s*export\b", re.M)


def _module_var(name: str) -> str:
    return "__m_" + re.sub(r"\W", "_", name[:-3])


def bundle_modules(static_dir: Path = STATIC, entry: str = "app.js") -> str:
    """Join the viewer's modules into one script (dependencies first, each in its own scope)."""
    order: list[str] = []
    sources: dict[str, str] = {}
    visiting: set[str] = set()

    def visit(name: str) -> None:
        if name in sources:
            return
        if name in visiting:
            raise ValueError(f"import cycle through {name}")
        visiting.add(name)
        path = static_dir / name
        if not path.is_file():
            raise ValueError(f"module {name} not found in {static_dir}")
        src = path.read_text(encoding="utf-8")
        deps = [m.group(2) for m in _IMPORT.finditer(src)]
        if len(deps) != len(_ANY_IMPORT.findall(src)):
            raise ValueError(f"{name}: only single-line `import {{ ... }} from \"./x.js\";` is supported")
        for d in deps:
            visit(d)
        visiting.discard(name)
        sources[name] = src
        order.append(name)

    visit(entry)
    parts = []
    for name in order:
        src = sources[name]

        def imp(m: re.Match) -> str:
            names = []
            for item in m.group(1).split(","):
                item = item.strip()
                if not item:
                    continue
                a, _, b = item.partition(" as ")
                names.append(f"{a.strip()}: {b.strip()}" if b else a.strip())
            return f"const {{ {', '.join(names)} }} = {_module_var(m.group(2))};"

        body = _IMPORT.sub(imp, src)
        exports = [m.group(2) for m in _EXPORT.finditer(body)]
        body = _EXPORT.sub(lambda m: f"{m.group(1)} {m.group(2)}", body)
        if _OTHER_EXPORT.search(body):
            raise ValueError(f"{name}: unsupported export form")
        if name == entry:
            parts.append(f"// ---- {name}\n{{\n{body}\n}}")
        else:
            parts.append(f"// ---- {name}\nconst {_module_var(name)} = (() => {{\n{body}\nreturn {{ {', '.join(exports)} }};\n}})();")
    js = "\n".join(parts)
    return js.replace("</script", "<\\/script")


def _embed_trace(text: str, name: str, compress: bool) -> str:
    attr_name = html.escape(name, quote=True)
    if compress:
        data = base64.b64encode(gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0)).decode("ascii")
        return (f'<script type="application/octet-stream" id="cadflash-trace" data-encoding="gzip-b64" '
                f'data-name="{attr_name}">\n{data}\n</script>')
    # JSON only has "<" inside strings, where < is an equivalent escape
    safe = text.replace("<", "\\u003c")
    return f'<script type="application/x-ndjson" id="cadflash-trace" data-encoding="text" data-name="{attr_name}">\n{safe}</script>'


def build_share_html(trace_path, compress: bool = True) -> str:
    """One HTML document with the viewer and the trace; opens from file:// with no network access."""
    trace_path = Path(trace_path)
    text = trace_text_for_viewer(trace_path)
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    link = '<link rel="stylesheet" href="style.css">'
    script = '<script type="module" src="app.js"></script>'
    if link not in page or script not in page:
        raise ValueError("index.html does not have the expected stylesheet and script tags")
    page = page.replace(link, f"<style>\n{css}</style>")
    name = trace_path.parent.name + "/" + trace_path.name if trace_path.parent.name else trace_path.name
    body = _embed_trace(text, name, compress) + f'\n<script type="module">\n{bundle_modules()}\n</script>'
    page = page.replace(script, body)
    page = page.replace("<title>cadflash viewer</title>", f"<title>cadflash replay: {html.escape(name)}</title>")
    page = page.replace('<meta charset="utf-8">', '<meta charset="utf-8">\n<meta name="generator" content="cadflash share">')
    return page


def write_share_html(trace_path, out_path, compress: bool = True) -> int:
    html_text = build_share_html(trace_path, compress=compress)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8", newline="\n")
    return out.stat().st_size
