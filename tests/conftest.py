"""Suite-wide test tiers and timing bounds (contract K20, decision 0036).

- ``slow``: applied here to every test whose node id is listed in ``tests/slow_tests.txt``, or
  starts with a listed prefix (a file, a test function with all its parameters, or a folder ending
  in ``/``). A test file may also set ``pytest.mark.slow`` itself. ``pyproject.toml`` makes plain
  ``pytest -q`` deselect slow tests; ``pytest -q -m "slow or not slow"`` runs everything (CI does).
- ``time_bound``: a fixture that scales a wall-clock bound by the machine's load, so a timing
  assertion measures the code and not the other jobs on the machine. ``CADFLASH_TIME_SCALE``
  overrides the factor.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

SLOW_LIST = Path(__file__).resolve().with_name("slow_tests.txt")
_STALE = pytest.StashKey[list]()


def read_slow_list(path: Path = SLOW_LIST) -> list[str]:
    """Entries of the slow list: one node id or prefix per line, ``#`` starts a comment."""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.split("#", 1)[0].strip().replace("\\", "/")
        if entry:
            out.append(entry)
    return out


def slow_entry_matches(nodeid: str, entry: str) -> bool:
    """True when ``entry`` names ``nodeid``: the same id, a test with its parameters
    (``f`` matches ``f[x]``), a file (``a.py`` matches ``a.py::f``), a class, or a folder."""
    nodeid = nodeid.replace("\\", "/")
    if nodeid == entry:
        return True
    if entry.endswith("/"):
        return nodeid.startswith(entry)
    if nodeid.startswith(entry + "::") or nodeid.startswith(entry + "["):
        return True
    return "::" not in entry and not entry.endswith(".py") and nodeid.startswith(entry + "/")


@pytest.hookimpl(tryfirst=True)  # before the mark plugin deselects by -m
def pytest_collection_modifyitems(config, items):
    entries = read_slow_list()
    if not entries:
        return
    used = set()
    for item in items:
        for e in entries:
            if slow_entry_matches(item.nodeid, e):
                item.add_marker(pytest.mark.slow)
                used.add(e)
                break
    root = Path(str(config.rootpath))
    files = {item.nodeid.split("::", 1)[0] for item in items}
    stale = []
    for e in entries:
        if e in used:
            continue
        path = e.split("::", 1)[0].split("[", 1)[0]
        if not (root / path).exists() or path in files:  # gone, or its file was collected but nothing matched
            stale.append(e)
    config.stash[_STALE] = stale


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    stale = config.stash.get(_STALE, [])
    if stale:
        terminalreporter.write_line(f"tests/slow_tests.txt: {len(stale)} entries match no test: " + ", ".join(stale[:5])
                                    + (" ..." if len(stale) > 5 else ""), yellow=True)


# ---------------------------------------------------------------------------------------------
# load-aware wall-clock bounds


def _busy_fraction() -> float:
    """Share of the CPUs busy right now, 0..1 (0 when it cannot be read)."""
    try:
        import psutil

        return min(1.0, max(0.0, psutil.cpu_percent(interval=0.25) / 100.0))
    except Exception:
        pass
    try:
        return min(1.0, max(0.0, os.getloadavg()[0] / (os.cpu_count() or 1)))
    except (AttributeError, OSError):
        return 0.0


def load_scale() -> float:
    """Factor for wall-clock bounds: 1 on an idle machine, up to 4 on a busy one, doubled on CI
    runners (shared, slower cores), at most 8. ``CADFLASH_TIME_SCALE`` sets it outright."""
    env = os.environ.get("CADFLASH_TIME_SCALE")
    if env:
        try:
            return max(1.0, float(env))
        except ValueError:
            pass
    scale = 1.0 + 3.0 * _busy_fraction()
    if os.environ.get("CI"):
        scale *= 2.0
    return min(scale, 8.0)


@pytest.fixture(scope="session")
def time_bound():
    """``time_bound(seconds_or_ms)`` -> the bound times :func:`load_scale` (measured once per session)."""
    scale = load_scale()

    def bound(x: float) -> float:
        return x * scale

    bound.scale = scale
    return bound
