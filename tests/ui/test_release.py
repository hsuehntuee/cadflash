"""Release engineering of M3 (decision 0036): dependency bounds, the tested-version constraints,
the CI workflow, the local lint stand-in and the test tiers (contract K20)."""
import importlib.util
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"
CONSTRAINTS = ROOT / "constraints" / "tested.txt"
PYPROJECT = ROOT / "pyproject.toml"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def lint():
    return load_module("lint_local_under_test", ROOT / "tools" / "lint_local.py")


@pytest.fixture(scope="module")
def tiers():
    return load_module("tests_conftest_under_test", ROOT / "tests" / "conftest.py")


def pins() -> dict:
    out = {}
    for line in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _, ver = line.partition("==")
            assert ver, f"not an exact pin: {line}"
            out[name.strip()] = ver.strip()
    return out


# ---------------------------------------------------------------- pyproject.toml

def test_bounds_ruff_rules_and_version():
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    proj = data["project"]
    assert proj["version"] == "0.3.0a1"
    import cadflash

    assert cadflash.__version__ == proj["version"]
    reqs = proj["dependencies"] + [r for extra in proj["optional-dependencies"].values() for r in extra]
    for need in ("manifold3d>=3.0,<4", "trimesh>=4.4,<5", "opencv-python-headless>=4.9,<5", "numpy>=1.26,<3",
                 "ezdxf>=1.3,<2", "cadquery>=2.5,<3"):
        assert need in reqs, need
    assert data["tool"]["ruff"]["lint"]["select"] == ["E4", "E7", "E9", "F"]
    assert data["tool"]["ruff"]["target-version"] == "py310"
    ini = data["tool"]["pytest"]["ini_options"]
    assert '-m "not slow"' in ini["addopts"]
    marks = {m.split(":")[0] for m in ini["markers"]}
    assert {"cad", "scad", "browser", "real", "slow"} <= marks


def test_requirements_track_b_has_the_same_bounds():
    text = (ROOT / "requirements-track-b.txt").read_text(encoding="utf-8")
    for need in ("opencv-python-headless>=4.9,<5", "ezdxf>=1.3,<2", "numpy>=1.26,<3"):
        assert re.search(rf"^{re.escape(need)}$", text, re.M), need


# ---------------------------------------------------------------- constraints/tested.txt

@pytest.mark.pinned
def test_every_pin_is_the_installed_version():
    from importlib.metadata import PackageNotFoundError, version

    p = pins()
    assert len(p) >= 40
    for name in ("numpy", "scipy", "trimesh", "manifold3d", "opencv-python-headless", "ezdxf", "fastapi", "uvicorn",
                 "pydantic", "httpx", "cadquery", "cadquery-ocp", "pytest"):
        assert name in p, name
    checked = 0
    wrong = {}
    for name, ver in p.items():
        try:
            have = version(name)
        except PackageNotFoundError:
            continue
        checked += 1
        if have != ver:
            wrong[name] = (ver, have)
    assert checked >= 10
    assert wrong == {}, wrong


@pytest.mark.pinned
def test_pins_agree_with_each_other():
    """No pinned package asks for a version of another pinned package that the file excludes
    (that would make pip fail on the runner), on Python 3.10 and 3.12, Linux and Windows."""
    pytest.importorskip("packaging")
    from importlib.metadata import PackageNotFoundError, distribution

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name as cn

    p = {cn(k): v for k, v in pins().items()}
    envs = [dict(python_version=v, python_full_version=v + ".0", sys_platform=sp, platform_system=ps, os_name=on,
                 platform_machine="x86_64", implementation_name="cpython", platform_python_implementation="CPython",
                 extra="")
            for v in ("3.10", "3.12") for sp, ps, on in (("linux", "Linux", "posix"), ("win32", "Windows", "nt"))]
    checked = 0
    bad = []
    for name in p:
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        checked += 1
        for rs in dist.requires or []:
            r = Requirement(rs)
            dep = cn(r.name)
            if dep in p and any(r.marker is None or r.marker.evaluate(e) for e in envs):
                if not r.specifier.contains(p[dep], prereleases=True):
                    bad.append(f"{name} needs {rs}, pinned {p[dep]}")
    assert checked >= 10
    assert bad == []


def test_pins_satisfy_the_bounds_of_pyproject():
    tomllib = pytest.importorskip("tomllib")
    pytest.importorskip("packaging")
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name as cn

    proj = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    p = {cn(k): v for k, v in pins().items()}
    for rs in proj["dependencies"] + [r for extra in proj["optional-dependencies"].values() for r in extra]:
        r = Requirement(rs)
        if cn(r.name) in p:
            assert r.specifier.contains(p[cn(r.name)], prereleases=True), (rs, p[cn(r.name)])


# ---------------------------------------------------------------- the workflow

def ci_text():
    return CI.read_text(encoding="utf-8")


def test_workflow_installs_tested_versions_and_runs_everything():
    text = ci_text()
    yaml = pytest.importorskip("yaml")
    ci = yaml.safe_load(text)
    jobs = ci["jobs"]

    def runs(job):
        return "\n".join(s.get("run", "") for s in jobs[job]["steps"])

    for job in ("test", "cad", "wheel"):
        installs = [line for line in runs(job).splitlines() if "pip install" in line and "upgrade" not in line]
        assert installs and all("-c constraints/tested.txt" in line for line in installs), (job, installs)
    assert '-m "slow or not slow"' in runs("test") and '-m "cad or scad"' in runs("cad")
    assert jobs["latest"]["continue-on-error"] is True and "constraints" not in runs("latest")
    assert 'python -m pip check' in runs("latest")
    assert '-m "not pinned"' in runs("latest")  # includes slow tests
    assert "ruff==0.17.6" in runs("lint") and "ruff check src" in runs("lint")
    assert "tools/lint_local.py --syntax-only src tests bench tools" in runs("lint")
    assert "git grep -nIE" in runs("lint")
    assert all("continue-on-error" not in jobs[j] for j in ("test", "cad", "wheel", "lint"))
    assert "${{ secrets" not in text
    uses = [s["uses"] for job in jobs.values() for s in job["steps"] if "uses" in s]
    assert all(re.fullmatch(r"actions/(checkout|setup-python|upload-artifact)@v\d+", u) for u in uses), uses


# ---------------------------------------------------------------- tools/lint_local.py

BAD = textwrap.dedent('''\
    """doc"""
    import os
    import sys
    import json as js  # noqa: F401
    import re as re
    from typing import TYPE_CHECKING, List
    from . import used_mod, exported
    __all__ = ["exported"]

    def f(a, l):
        x = 1
        _ignored = 2
        y, z = 3, 4
        with open(a) as fh:
            pass
        try:
            pass
        except ValueError as e:
            pass
        used = 5
        def g():
            return used
        q: "List[int]" = []
        return g, q, used_mod
    if x == None: pass
    t = f"plain"
    lam = lambda: 0
    ''')


def test_lint_local_finds_what_ruff_would(lint):
    got = {(f.code, f.line) for f in lint.lint_source(BAD, "bad.py")}
    assert ("F401", 2) in got and ("F401", 3) in got  # os, sys
    assert not any(c == "F401" and ln in (4, 5, 7) for c, ln in got)  # suppressed import, re-export, __all__ / used
    assert ("F401", 6) in got  # TYPE_CHECKING unused; List is used in a string annotation
    assert len([1 for c, ln in got if c == "F401" and ln == 6]) == 1
    f841 = sorted(ln for c, ln in got if c == "F841")
    assert f841 == [11, 14, 18]  # x, fh, e; not _ignored, not the unpacking, not `used` (read by g)
    assert ("E741", 10) in got
    assert ("E711", 25) in got and ("E701", 25) in got
    assert ("F541", 26) in got and ("E731", 27) in got


def test_lint_local_syntax_and_layout(lint):
    assert [f.code for f in lint.lint_source("def f(:\n", "x.py")] == ["E999"]
    got = {f.code for f in lint.lint_source("import os, sys\nos.sep; sys.argv\nx = 1;\n", "y.py")}
    assert {"E401", "E702", "E703"} <= got
    late = "import os\nX = 1\nimport sys\nprint(os, sys, X)\n"
    assert [f.code for f in lint.lint_source(late, "z.py")] == ["E402"]
    ok = '"""d"""\nfrom __future__ import annotations\nimport sys\nsys.path.insert(0, "x")\nimport os\nprint(os)\n'
    assert lint.lint_source(ok, "w.py") == []
    assert lint.lint_source("import os\n", "v.py", select=("E",)) == []
    assert lint.lint_source("import os\n", "v.py", ignore=("F401",)) == []
    assert lint.lint_source("import os\n", "v.py", syntax_only=True) == []


def test_lint_local_reads_the_ruff_config_with_and_without_tomllib(lint, tmp_path):
    select, pfi = lint.read_ruff_config(PYPROJECT)
    assert select == ("E4", "E7", "E9", "F")
    # the reader for Python 3.10 (no tomllib) gives the same answer
    real = sys.modules.get("tomllib")
    sys.modules["tomllib"] = None
    try:
        assert lint.read_ruff_config(PYPROJECT) == (select, pfi)
    finally:
        if real is None:
            sys.modules.pop("tomllib", None)
        else:
            sys.modules["tomllib"] = real
    assert lint.ignored_for(ROOT / "src" / "x.py", ROOT, {"src/x.py": ("E741",)}) == ("E741",)
    assert lint.ignored_for(ROOT / "src" / "y.py", ROOT, {"src/x.py": ("E741",)}) == ()


def test_lint_local_is_clean_on_src_and_parses_everything():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "lint_local.py"), "src"], cwd=ROOT, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "lint_local.py"), "--syntax-only", "src", "tests", "bench",
                        "tools"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_three_findings_of_the_first_ci_run_are_gone(lint):
    for rel, code in (("src/cadflash/model/record.py", "F401"), ("src/cadflash/track_b/snap.py", "F401"),
                      ("src/cadflash/track_b/generator.py", "F841")):
        found = [f for f in lint.lint_source((ROOT / rel).read_text(encoding="utf-8"), rel) if f.code == code]
        assert found == [], [str(f) for f in found]


# ---------------------------------------------------------------- test tiers (K20)

@pytest.mark.parametrize("nodeid,entry,hit", [
    ("tests/a/test_x.py::test_f", "tests/a/test_x.py::test_f", True),
    ("tests/a/test_x.py::test_f[1-2]", "tests/a/test_x.py::test_f", True),
    ("tests/a/test_x.py::test_f_other", "tests/a/test_x.py::test_f", False),
    ("tests/a/test_x.py::test_f", "tests/a/test_x.py", True),
    ("tests/a/test_xy.py::test_f", "tests/a/test_x.py", False),
    ("tests/a/test_x.py::C::test_f", "tests/a/test_x.py::C", True),
    ("tests/a/test_x.py::test_f", "tests/a/", True),
    ("tests/a/test_x.py::test_f", "tests/a", True),
    ("tests/ab/test_x.py::test_f", "tests/a", False),
    ("tests\\a\\test_x.py::test_f", "tests/a/test_x.py", True),
])
def test_slow_entry_matching(tiers, nodeid, entry, hit):
    assert tiers.slow_entry_matches(nodeid, entry) is hit


def test_slow_list_entries_name_existing_files(tiers):
    entries = tiers.read_slow_list()
    assert entries, "tests/slow_tests.txt is empty"
    missing = [e for e in entries if not (ROOT / e.split("::", 1)[0].split("[", 1)[0]).exists()]
    assert missing == []


def test_slow_list_reader_skips_comments(tiers, tmp_path):
    f = tmp_path / "slow.txt"
    f.write_text("# header\n\ntests/a.py::f   # 12 s\n  tests\\b.py\n", encoding="utf-8")
    assert tiers.read_slow_list(f) == ["tests/a.py::f", "tests/b.py"]


def test_load_scale(tiers, monkeypatch):
    monkeypatch.setenv("CADFLASH_TIME_SCALE", "3.5")
    assert tiers.load_scale() == 3.5
    monkeypatch.setenv("CADFLASH_TIME_SCALE", "0.2")
    assert tiers.load_scale() == 1.0
    monkeypatch.delenv("CADFLASH_TIME_SCALE")
    monkeypatch.delenv("CI", raising=False)
    assert 1.0 <= tiers.load_scale() <= 4.0


def test_time_bound_fixture(time_bound):
    assert time_bound(10.0) == pytest.approx(10.0 * time_bound.scale) and time_bound.scale >= 1.0


def test_plain_run_deselects_slow_and_the_full_run_keeps_it(tmp_path):
    """A tiny project with this conftest: the listed test is deselected by the project's addopts
    and runs with -m "slow or not slow"."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "conftest.py").write_text((ROOT / "tests" / "conftest.py").read_text(encoding="utf-8"),
                                                    encoding="utf-8")
    (tmp_path / "tests" / "slow_tests.txt").write_text("tests/test_t.py::test_slow\n", encoding="utf-8")
    (tmp_path / "tests" / "test_t.py").write_text("def test_slow():\n    pass\n\ndef test_fast():\n    pass\n",
                                                  encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\naddopts = \'-m "not slow"\'\n'
                                             'markers = ["slow: x"]\n', encoding="utf-8")
    # no third-party plugin autoload: the tiny project needs only pytest and this conftest, and the
    # site plugins of the development environment take seconds to import per run
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    env.pop("PYTEST_ADDOPTS", None)

    def run(*extra):
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *extra], cwd=tmp_path,
                              capture_output=True, text=True, env=env, timeout=120)

    plain = run()
    assert "1 passed, 1 deselected" in plain.stdout, plain.stdout
    full = run("-m", "slow or not slow")
    assert "2 passed" in full.stdout and "deselected" not in full.stdout, full.stdout
