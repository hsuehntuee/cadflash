"""Packaging, CI workflow and command-line checks of package F (decision 0033)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"
HOME_PATH = re.compile(r"(C:[/\\]Users|/home/[a-z]+/|/Users/[A-Za-z]+/)")


def load_ci():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def test_ci_workflow_structure():
    ci = load_ci()
    on = ci.get("on", ci.get(True))  # YAML 1.1 reads the key `on` as True
    assert on["push"]["branches"] == ["main"] and on["pull_request"]["branches"] == ["main"]
    assert ci["permissions"] == {"contents": "read"}
    assert set(ci["jobs"]) == {"test", "cad", "wheel", "lint", "latest"}
    m = ci["jobs"]["test"]["strategy"]["matrix"]
    assert set(m["os"]) == {"ubuntu-latest", "windows-latest"} and set(m["python"]) == {"3.10", "3.12"}
    assert set(ci["jobs"]["cad"]["strategy"]["matrix"]["os"]) == {"ubuntu-latest", "windows-latest"}
    uses = [s["uses"] for job in ci["jobs"].values() for s in job["steps"] if "uses" in s]
    assert uses and all(re.fullmatch(r"actions/(checkout|setup-python|upload-artifact)@v\d+", u) for u in uses), uses
    text = CI.read_text(encoding="utf-8")
    for needle in ('pip install -c constraints/tested.txt -e ".[dev,mesh,sketch]"', '-m "cad or scad"',
                   "apt-get install -y openscad",
                   "python -m build", "cadflash\" demo a --seed 0", "ui/static/index.html", "ruff check src", "git grep"):
        assert needle in text, needle


def test_ci_home_path_pattern_matches_what_it_should():
    ci = CI.read_text(encoding="utf-8")
    m = re.search(r'git grep -nIE "([^"]+)"', ci)
    pat = re.compile(m.group(1))  # the file's two backslashes reach grep as one; both bracket sets mean '/' or '\'
    # split so that the CI grep over tracked files does not match this test itself
    for bad in ("C:\\" "Users\\someone", "C:/" "Users/someone", "/home/" "someone/x", "/" "Users/Someone/x"):
        assert pat.search(bad), bad
    for ok in ("cadflash_out/hero/a", "src/cadflash/ui", "../cadflash-data/real_stl"):
        assert not pat.search(ok), ok


def test_version_is_one_number_everywhere():
    import cadflash
    from cadflash.cli import build_parser

    assert cadflash.__version__ == "0.3.0.dev0"
    assert re.search(r'^version = "0\.3\.0\.dev0"$', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--version"])


def test_help_mentions_track_commands_and_hides_aliases(capsys):
    from cadflash.cli import build_parser

    ap = build_parser()
    text = ap.format_help()
    assert "editing the named" in text and "converting a mesh" in text and "learning a profile" in text
    sub = next(a for a in ap._actions if a.dest == "command")
    hidden = [a.dest for a in getattr(sub, "_choices_actions", []) if a.help == "==SUPPRESS=="]
    assert hidden == [] and "==SUPPRESS==" not in text
    if "mesh2cad" in sub.choices:  # the alias still parses
        assert "mesh2cad" not in text.split("positional arguments")[0]


def test_wheel_ships_the_viewer():
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = data["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["src/cadflash"] and "src/cadflash/ui/static/*" in wheel["artifacts"]
    from cadflash.ui.server import STATIC

    for name in ("index.html", "app.js", "params.js", "style.css"):
        assert (STATIC / name).is_file()


@pytest.mark.parametrize("rel", ["src/cadflash/ui", "examples", ".github", "tests/ui", "tools/record_hero.py",
                                 "tools/measure_viewer.py", "docs/results/m2-F-viewer.md", "tools/lint_local.py",
                                 "constraints", "tests/conftest.py", "tests/slow_tests.txt", "pyproject.toml",
                                 "docs/results/m3-F-release.md"])
def test_no_home_directory_paths_in_package_f_files(rel):
    p = ROOT / rel
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if f.name == "test_packaging.py" or f == CI:
            continue  # these hold the pattern itself
        m = HOME_PATH.search(text)
        assert m is None, f"{f.relative_to(ROOT)}: {m.group(0)}"


def test_static_files_load_nothing_from_outside():
    from cadflash.ui.server import STATIC

    for f in STATIC.iterdir():
        text = f.read_text(encoding="utf-8")
        urls = re.findall(r"https?://[^\s\"'<>)]+", text)
        assert all(u.startswith("http://www.w3.org/") for u in urls), (f.name, urls)  # SVG namespace only
