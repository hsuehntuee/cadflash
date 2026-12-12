"""M4 package S (cold start): what each entry point imports, checked in a fresh interpreter.

- ``import cadflash.track_a.cli`` and the conversion of a 12-triangle box with ``step=False`` load
  none of the heavy optional packages; before the first decision nothing heavier than numpy and
  manifold3d (the exact judge) is loaded;
- ``python -m cadflash --help`` (and ``--version``) import neither numpy nor manifold3d and print
  the same help as the full parser;
- one test per module group: importing it loads no heavy optional package.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

HEAVY = ("scipy", "trimesh", "cadquery", "OCP", "matplotlib", "PIL", "cv2", "torch", "networkx", "shapely")


_TOP = """
    import json, sys
    def tops(names):
        return sorted({m.split(".")[0] for m in names})
"""


def _run(code: str, *args: str, timeout: int = 300) -> dict:
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(_TOP) + textwrap.dedent(code), *args],
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])




def test_conversion_of_a_box_imports_no_heavy_package(tmp_path):
    pytest.importorskip("manifold3d")
    out = _run("""
    import os
    import cadflash.track_a.cli as cli
    from cadflash.track_a import search_policy as sp
    from cadflash.track_a.stl_io import write_stl
    import numpy as np
    seen = {}
    real = sp.GreedyResidualPolicy.decide
    def decide(self, obs):
        seen.setdefault("first", set(sys.modules))
        return real(self, obs)
    sp.GreedyResidualPolicy.decide = decide
    v = np.array([[0, 0, 0], [30, 0, 0], [30, 20, 0], [0, 20, 0], [0, 0, 10], [30, 0, 10], [30, 20, 10],
                  [0, 20, 10]], float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    d = sys.argv[1]
    write_stl(os.path.join(d, "box.stl"), v, f)
    res = cli.run_mesh2cad(os.path.join(d, "box.stl"), os.path.join(d, "out"), step=False)
    print(json.dumps({"status": res["status"], "after": tops(sys.modules), "first": tops(seen["first"])}))
    """, str(tmp_path))
    assert out["status"] == "converged"
    assert not set(HEAVY) & set(out["after"]), out["after"]
    third_party_before = set(out["first"]) - set(sys.stdlib_module_names) - {"cadflash", "_distutils_hack", "google"}
    third_party_before = {m for m in third_party_before if not m.startswith(("_", "pywin32", "win32"))}
    assert third_party_before <= {"numpy", "manifold3d"}, third_party_before


def test_help_imports_neither_numpy_nor_manifold3d():
    for argv in (["--help"], ["--version"], []):
        out = _run("""
        import io, contextlib, runpy
        sys.argv = ["cadflash"] + sys.argv[1:]
        buf = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            try:
                runpy.run_module("cadflash", run_name="__main__")
            except SystemExit as e:
                code = e.code
        print(json.dumps({"mods": tops(sys.modules), "code": code, "text": buf.getvalue()}))
        """, *argv)
        assert "numpy" not in out["mods"] and "manifold3d" not in out["mods"], (argv, out["mods"])
        assert out["code"] == (2 if not argv else 0)
    light = _run("""
    import io, contextlib
    from cadflash.cli import build_parser
    a, b = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(a):
        build_parser(light=True).print_help()
    light_mods = tops(sys.modules)
    with contextlib.redirect_stdout(b):
        build_parser().print_help()
    print(json.dumps({"light": a.getvalue(), "full": b.getvalue(), "mods": light_mods}))
    """)
    assert light["light"] == light["full"]  # the same commands and help lines
    assert "convert" in light["light"] and "sketch2dxf" in light["light"] and "mesh2cad  " not in light["light"]
    assert "numpy" not in light["mods"]


@pytest.mark.parametrize("group", [
    ("cadflash", "cadflash.cli", "cadflash.core.dsl", "cadflash.core.events", "cadflash.core.loop"),
    ("cadflash.track_a.voxel_eval", "cadflash.track_a.workcount", "cadflash.track_a.search_policy",
     "cadflash.track_a.labels", "cadflash.track_a.executor", "cadflash.track_a.fitting"),
    ("cadflash.track_a.stl_io", "cadflash.track_a.voxelize", "cadflash.track_a.align",
     "cadflash.track_a.metrics", "cadflash.track_a.env", "cadflash.track_a.mesh_hints"),
    ("cadflash.track_a.mesh_kernel", "cadflash.track_a.simplify", "cadflash.track_a.cleanliness",
     "cadflash.track_a.residual_kinds", "cadflash.track_a.params", "cadflash.track_a.annotate"),
    ("cadflash.track_a.cli", "cadflash.track_a.export", "cadflash.track_a.codegen_cq",
     "cadflash.track_a.codegen_scad"),
], ids=["core", "search", "frontend", "kernel-finish", "cli-export"])
def test_module_group_imports_no_heavy_package(group):
    if "cadflash.track_a.mesh_kernel" in group:
        pytest.importorskip("manifold3d")
    out = _run("""
    import importlib
    for name in sys.argv[1:]:
        importlib.import_module(name)
    print(json.dumps({"mods": tops(sys.modules)}))
    """, *group)
    assert not set(HEAVY) & set(out["mods"]), out["mods"]
