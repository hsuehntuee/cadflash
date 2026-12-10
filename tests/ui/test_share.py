"""``cadflash share``: one self-contained HTML file, plus the CLI changes of package D."""
import base64
import gzip
import json
import re

import pytest

from cadflash.cli import build_parser, main

pytest.importorskip("fastapi")


def embedded_trace(html: str) -> tuple[str, str]:
    m = re.search(r'<script type="[^"]+" id="cadflash-trace" data-encoding="([\w-]+)"[^>]*>\n?(.*?)</script>', html, re.S)
    assert m, "no embedded trace"
    enc, body = m.group(1), m.group(2).strip()
    if enc == "gzip-b64":
        return enc, gzip.decompress(base64.b64decode(body)).decode("utf-8")
    return enc, body.replace("\\u003c", "<")


def outside_trace(html: str) -> str:
    return re.sub(r'(<script[^>]*id="cadflash-trace"[^>]*>).*?(</script>)', r"\1\2", html, flags=re.S)


def test_share_is_one_self_contained_file(trace_a, tmp_path):
    from cadflash.ui.share import build_share_html

    html = build_share_html(trace_a)
    rest = outside_trace(html)
    assert "<script src" not in html and "<link href" not in html
    assert not re.search(r"<link\b[^>]*\bhref=", rest), "a stylesheet or icon would be fetched"
    assert not re.search(r"https?://", rest), "an external URL outside the embedded trace"
    assert not re.search(r"\bimport\s*\{[^}]*\}\s*from", rest), "an ES import survived bundling"
    assert "importmap" not in html
    assert html.count("<script") == 2  # the trace data and one module
    assert "window.__cadflash" in html
    enc, text = embedded_trace(html)
    assert enc == "gzip-b64"
    original = [json.loads(line) for line in trace_a.read_text(encoding="utf-8").splitlines() if line.strip()]
    shared = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert len(shared) == len(original) and shared[0] == original[0]


def test_share_adds_final_mesh_when_model_stl_is_there(mesh_trace):
    from cadflash.ui.share import build_share_html

    _, text = embedded_trace(build_share_html(mesh_trace))
    end = json.loads(text.strip().splitlines()[-1])
    assert end["type"] == "run.end" and end["data"]["final_mesh"]["kind"] == "mesh"


def test_share_plain_embedding_escapes_html(tmp_path):
    from cadflash.core.events import TraceWriter
    from cadflash.ui.share import build_share_html

    p = tmp_path / "trace.jsonl"
    with TraceWriter(p, track="a", run_id="a-x") as tw:
        tw.emit("run.start", {"input": {"path": "</script><script>alert(1)</script>"}, "config": {}, "policy": "p",
                              "target": {}, "units": "mm"})
        tw.emit("run.end", {"status": "stopped", "steps": 0, "metrics": {}, "timing": {}, "program": [], "outputs": {}})
    html = build_share_html(p, compress=False)
    enc, text = embedded_trace(html)
    assert enc == "text"
    assert "</script><script>alert" not in html
    assert json.loads(text.splitlines()[0])["data"]["input"]["path"].startswith("</script>")


def test_bundler_rejects_unsupported_module_syntax(tmp_path):
    from cadflash.ui.share import bundle_modules

    (tmp_path / "app.js").write_text('import x from "./a.js";\n', encoding="utf-8")
    with pytest.raises(ValueError):
        bundle_modules(tmp_path)
    (tmp_path / "app.js").write_text('import { a } from "./a.js";\nconsole.log(a);\n', encoding="utf-8")
    (tmp_path / "a.js").write_text("export default 1;\n", encoding="utf-8")
    with pytest.raises(ValueError):
        bundle_modules(tmp_path)
    (tmp_path / "a.js").write_text("export const a = 1;\nexport function b() { return a; }\n", encoding="utf-8")
    js = bundle_modules(tmp_path)
    assert "const { a } = __m_a;" in js and "return { a, b };" in js


def test_cli_share(trace_a, tmp_path, capsys):
    out = tmp_path / "replay-a.html"
    assert main(["share", str(trace_a), "-o", str(out)]) == 0
    assert out.is_file() and "wrote" in capsys.readouterr().out
    assert main(["share", str(tmp_path / "missing.jsonl"), "-o", str(out)]) == 1


def test_cli_help_lists_share_and_ui_out():
    p = build_parser()
    text = p.format_help()
    assert "share" in text and "ui" in text
    sub = next(a for a in p._actions if a.dest == "command")
    assert "--out" in sub.choices["ui"].format_help()
    assert "--no-compress" in sub.choices["share"].format_help()


def test_demo_policy_is_a_free_string(capsys, tmp_path):
    args = build_parser().parse_args(["demo", "a", "--policy", "some-future-policy"])
    assert args.policy == "some-future-policy"
    rc = main(["demo", "a", "--policy", "definitely-not-a-policy", "--out", str(tmp_path)])
    assert rc == 2
    assert "definitely-not-a-policy" in capsys.readouterr().err


def test_pyproject_version_and_extras():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    import cadflash

    assert data["project"]["version"] == cadflash.__version__ == "0.3.0.dev0"
    markers = {m.split(":")[0] for m in data["tool"]["pytest"]["ini_options"]["markers"]}
    assert {"cad", "scad", "browser", "real", "slow"} <= markers
    extras = data["project"]["optional-dependencies"]
    assert extras["mesh"] == ["manifold3d>=3.0,<4"] and extras["browser-test"] == ["playwright"]
    assert "mesh" in extras["all"][0]
    from cadflash.ui.server import STATIC

    assert data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/cadflash"]
    rel = STATIC.relative_to(root / "src" / "cadflash")
    assert rel.as_posix() == "ui/static"  # inside the package directory that the wheel ships
