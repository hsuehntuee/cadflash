"""``cadflash showcase``: one self-contained showcase page with one or more reels embedded.

``build_showcase_html(reels)`` reads ``static/showcase.html``, inlines ``showcase.css``, replaces
each module script tag by its bundle (``cadflash.ui.share.bundle_modules``; the sketch stage
first, dropped silently when ``showcase_sketch.js`` does not exist) and embeds every reel as
``<script type="application/octet-stream" class="showcase-reel" data-encoding="gzip-b64"
data-name="NAME">`` (plan-demo section 5.4), plus the optional ``showcase-about`` JSON. The page
opens from ``file://`` with no network access: the result holds no ``http://`` or ``https://``
other than the SVG namespace.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

from .reel import embedded_gzip_b64, validate_reel
from .server import STATIC

__all__ = ["build_showcase_html", "write_showcase_html", "LINK_TAG", "SKETCH_TAG", "MAIN_TAG"]

LINK_TAG = '<link rel="stylesheet" href="showcase.css">'
SKETCH_TAG = '<script type="module" src="showcase_sketch.js"></script>'
MAIN_TAG = '<script type="module" src="showcase.js"></script>'
SVG_NS = "http://www.w3.org/2000/svg"
_URL = re.compile(r"https?://")


def _external_urls(text: str) -> list[str]:
    return [text[m.start():m.start() + 60] for m in _URL.finditer(text.replace(SVG_NS, ""))]


def _about_script(about: dict) -> str:
    if not isinstance(about, dict) or not isinstance(about.get("heading", ""), str):
        raise ValueError("about must be {heading: str, lines: [str], links: [{text, href}]}")
    lines = about.get("lines", [])
    links = about.get("links", [])
    if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
        raise ValueError("about.lines must be a list of strings")
    if not isinstance(links, list) or not all(isinstance(x, dict) and isinstance(x.get("text"), str)
                                              and isinstance(x.get("href"), str) for x in links):
        raise ValueError("about.links must be a list of {text, href}")

    def js(x: str) -> str:
        # '<' and ':' as JSON escapes inside the string: no tag can close early, and a link target
        # is data for the drawer, never a URL the page loads (no literal http:// in the page)
        return json.dumps(x, ensure_ascii=False).replace("<", "\\u003c").replace(":", "\\u003a")

    text = ('{"heading":' + js(about.get("heading", "")) + ',"lines":[' + ",".join(js(x) for x in lines)
            + '],"links":[' + ",".join('{"text":' + js(x["text"]) + ',"href":' + js(x["href"]) + "}" for x in links)
            + "]}")
    return f'<script type="application/json" id="showcase-about">{text}</script>'


def _reel_script(reel: dict) -> str:
    name = html.escape(str(reel["name"]), quote=True)
    return (f'<script type="application/octet-stream" class="showcase-reel" data-encoding="gzip-b64" '
            f'data-name="{name}">\n{embedded_gzip_b64(reel)}\n</script>')


def build_showcase_html(reels, *, title: str = "cadflash", about: dict | None = None,
                        static_dir: str | Path | None = None) -> str:
    """The showcase page with ``reels`` (a list of reel dicts, in picker order) embedded.

    Raises ``ValueError`` when a reel does not validate, two reels share a name, the page lacks
    the expected tags, or an inlined file references an external URL."""
    from .share import bundle_modules

    static = Path(static_dir) if static_dir is not None else STATIC
    reels = list(reels)
    names = set()
    for i, r in enumerate(reels):
        try:
            validate_reel(r)
        except ValueError as e:
            raise ValueError(f"reel {i + 1}: {e}") from None
        if r["name"] in names:
            raise ValueError(f"two reels are named {r['name']!r}: give each a unique --name")
        names.add(r["name"])
    page_path = static / "showcase.html"
    if not page_path.is_file():
        raise ValueError(f"showcase.html not found in {static.name}/: the showcase page is not installed")
    page = page_path.read_text(encoding="utf-8")
    missing = [t for t in (LINK_TAG, MAIN_TAG) if t not in page]
    if missing:
        raise ValueError("showcase.html does not have the expected tags: " + " and ".join(missing))
    css = (static / "showcase.css").read_text(encoding="utf-8")
    if "</style" in css.lower():
        raise ValueError("showcase.css contains '</style'")
    page = page.replace(LINK_TAG, f"<style>\n{css}</style>", 1)

    has_sketch = SKETCH_TAG in page and (static / "showcase_sketch.js").is_file()
    data = "".join(_reel_script(r) + "\n" for r in reels)
    if about is not None:
        data += _about_script(about) + "\n"
    first = SKETCH_TAG if SKETCH_TAG in page and page.index(SKETCH_TAG) < page.index(MAIN_TAG) else MAIN_TAG
    # the reels go right before the first module script: split there so the reels' own text is
    # never searched for tags
    head, tail = page.split(first, 1)
    tail = first + tail
    if SKETCH_TAG in head + tail:
        repl = f'<script type="module">\n{bundle_modules(static, "showcase_sketch.js")}\n</script>' if has_sketch else ""
        head, tail = head.replace(SKETCH_TAG, repl, 1), tail.replace(SKETCH_TAG, repl, 1)
    tail = tail.replace(MAIN_TAG, f'<script type="module">\n{bundle_modules(static, "showcase.js")}\n</script>', 1)
    out = head + data + tail
    out = re.sub(r"<title>.*?</title>", lambda _: f"<title>{html.escape(title)}</title>", out, count=1, flags=re.S)
    bad = _external_urls(out)
    if bad:
        raise ValueError(f"the showcase page would reference an external URL: {bad[0]!r}")
    return out


def write_showcase_html(reels, out, *, title: str = "cadflash", about: dict | None = None,
                        static_dir: str | Path | None = None) -> int:
    """Write :func:`build_showcase_html` to ``out``; returns the bytes written."""
    text = build_showcase_html(reels, title=title, about=about, static_dir=static_dir)
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    p.write_bytes(data)
    return len(data)
