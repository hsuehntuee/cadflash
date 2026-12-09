"""M2 exports (decision 0031, contracts K3 and K5): parameter tables in the scripts, M1 output
unchanged without a table, export without CadQuery, polygon limit, corner_r as an opening.

Shared by test_step_cq.py and test_scad_render.py (loaded with importlib): ``OP_CASES`` (one
hand-written program per operation and profile kind), ``make_table`` (a parameter table of the
format of decision 0027 for any program, with shared and trigonometric references) and
``apply_table`` (what ``params.apply_params`` does, written out here so these tests do not depend
on package E)."""
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cadflash.core.dsl import Action, program_from_json
from cadflash.track_a.codegen_cq import program_to_cadquery
from cadflash.track_a.codegen_scad import program_to_openscad
from cadflash.track_a.generator import FAMILIES, generate
from cadflash.track_a.ops import POLYGON_MAX_POINTS, REGISTRY

SRC = Path(__file__).resolve().parents[2] / "src"


# ---------------------------------------------------------------- shared programs

def _ext(plane, prof, z0, z1, mode="add"):
    return Action("extrude", {"plane": plane, "profile": prof, "z0": z0, "z1": z1, "mode": mode})


def _hole(plane, cx, cy, r, z0=None, z1=None):
    p = {"plane": plane, "cx": cx, "cy": cy, "r": r}
    if z0 is not None:
        p["z0"], p["z1"] = z0, z1
    return Action("hole", p)


def star16(r_out=30.0, r_in=14.0):
    return [[round((r_out if k % 2 == 0 else r_in) * math.cos(2 * math.pi * k / 16), 3),
             round((r_out if k % 2 == 0 else r_in) * math.sin(2 * math.pi * k / 16), 3)] for k in range(16)]


def gear64(r_out=40.0, r_in=33.0):
    """A 64-point concave outline (32 teeth), counter-clockwise."""
    return [[round((r_out if k % 2 == 0 else r_in) * math.cos(2 * math.pi * k / 64), 4),
             round((r_out if k % 2 == 0 else r_in) * math.sin(2 * math.pi * k / 64), 4)] for k in range(64)]


L_ROUNDED = [[0, 0], [40, 0], [40, 10], [10, 10], [10, 45], [0, 45]]

OP_CASES = {
    # rect with rotation and corner radius, added on XY, cut on XZ and YZ, through and blind holes
    "rect_rot_round_xy": [_ext("XY", {"type": "rect", "cx": 3, "cy": -2, "w": 50, "h": 22, "rot": 27.5,
                                      "corner_r": 4.0}, 0, 8)],
    "rect_full_round_slot": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 20, "rot": 10,
                                         "corner_r": 10.0}, 0, 6)],
    "fillet_rect": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 36}, 0, 10),
                    Action("fillet", {"step": 0, "r": 8.0})],
    "circle_add_xz_yz": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 40}, 0, 20),
                         _ext("XZ", {"type": "circle", "cx": -10, "cy": 10, "r": 7.0}, 20, 32),
                         _ext("YZ", {"type": "circle", "cx": 5, "cy": 12, "r": 6.0}, 30, 41)],
    "rect_add_xz_yz": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 40}, 0, 20),
                       _ext("XZ", {"type": "rect", "cx": 0, "cy": 25, "w": 20, "h": 14, "rot": 20, "corner_r": 2.0},
                            -10, 5),
                       _ext("YZ", {"type": "rect", "cx": -5, "cy": 26, "w": 12, "h": 16}, 25, 34)],
    "cut_xz_rect_and_hole": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 40}, 0, 30),
                             _ext("XZ", {"type": "rect", "cx": 10, "cy": 22, "w": 20, "h": 30, "rot": 15}, -12, 25,
                                  mode="cut"),
                             _hole("XZ", -15, 12, 5.0)],
    "cut_yz_polygon_and_hole": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 60, "h": 40}, 0, 30),
                                _ext("YZ", {"type": "polygon", "points": [[-10, 18], [12, 18], [0, 34]]}, -40, 10,
                                     mode="cut"),
                                _hole("YZ", -8, 9, 4.0)],
    "circle_cut_xy": [_ext("XY", {"type": "circle", "cx": 0, "cy": 0, "r": 30.0}, 0, 12),
                      _ext("XY", {"type": "circle", "cx": 8, "cy": -3, "r": 9.0}, 6, 13, mode="cut")],
    "holes_through_and_blind": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 50, "h": 40}, 0, 20),
                                _hole("XY", 12, 8, 4.0),
                                _hole("XY", 5, -3, 6.0, 8.0, 25.0),
                                _hole("YZ", 0, 10, 4.0, -30.0, -5.0),
                                _hole("XZ", -12, 10, 3.0, -25.0, 0.0)],
    "polygon_concave_l_yz": [_ext("YZ", {"type": "polygon", "points": [[0, 0], [40, 0], [40, 8], [8, 8], [8, 45],
                                                                         [0, 45]]}, -25, 25)],
    "polygon_concave_rounded": [_ext("XY", {"type": "polygon", "points": L_ROUNDED, "corner_r": 4.0}, 0, 6)],
    "polygon_star_rounded": [_ext("XY", {"type": "polygon", "points": star16(), "corner_r": 3.0}, 0, 10)],
    "polygon_fillet_cut": [_ext("XY", {"type": "rect", "cx": 0, "cy": 0, "w": 80, "h": 60}, 0, 12),
                           _ext("XY", {"type": "polygon", "points": [[-20, -15], [20, -15], [20, 15], [5, 15], [5, 0],
                                                                    [-5, 0], [-5, 15], [-20, 15]]}, 4, 13, mode="cut"),
                           Action("fillet", {"step": 1, "r": 2.0})],
    "polygon_64_points": [_ext("XY", {"type": "polygon", "points": gear64(), "corner_r": 1.0}, 0, 5),
                          _hole("XY", 0, 0, 10.0)],
}


# ---------------------------------------------------------------- parameter tables

def _set(params: dict, path, value):
    node = params
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = float(value)


def _get(params: dict, path):
    node = params
    for key in path:
        node = node[key]
    return float(node)


def eval_ref(ref, values) -> float:
    v = float(ref.get("const", 0.0))
    for t in ref.get("terms", []):
        f = 1.0
        if len(t) == 4:
            f = (math.cos if t[2] == "cos" else math.sin)(math.radians(t[3]))
        v += float(t[1]) * float(values[t[0]]) * f
    return v


def apply_table(program, table, values=None):
    """The program with every referenced number recomputed from the table's values (overridden
    by ``values``): what ``cadflash.track_a.params.apply_params`` does."""
    vals = {p["name"]: float(p["value"]) for p in table["params"]}
    vals.update(values or {})
    out = [copy.deepcopy(a.to_dict() if isinstance(a, Action) else a) for a in program]
    for ref in table["refs"]:
        _set(out[ref["step"]]["params"], ref["path"], eval_ref(ref, vals))
    return [Action.from_dict(d) for d in out]


def make_table(program) -> dict:
    """A parameter table for any program: thickness of every extrude, width/height or diameter of
    its profile, one polygon coordinate, fillet and corner radii, one shared diameter per group of
    equal holes and a bolt-circle diameter (cos/sin terms) for three or more equal holes at one
    distance from the origin."""
    prog = [a if isinstance(a, Action) else Action.from_dict(a) for a in program]
    params, refs, groups = [], [], []

    def par(name, value, kind, label, shared=False):
        params.append({"name": name, "value": float(value), "unit": "mm", "kind": kind, "min": 0.0,
                       "max": 10.0 * abs(float(value)) + 10.0, "shared": shared, "label": label})

    holes = {}
    for i, a in enumerate(prog):
        p = a.params
        if a.op == "extrude":
            prof = p["profile"]
            par(f"t{i}", float(p["z1"]) - float(p["z0"]), "depth", f"step {i}: thickness")
            refs.append({"step": i, "path": ["z1"], "const": float(p["z0"]), "terms": [[f"t{i}", 1.0]]})
            if prof["type"] == "rect":
                for k in ("w", "h"):
                    par(f"{k}{i}", prof[k], "length", f"step {i}: {k}")
                    refs.append({"step": i, "path": ["profile", k], "const": 0.0, "terms": [[f"{k}{i}", 1.0]]})
            elif prof["type"] == "circle":
                par(f"d{i}", 2 * prof["r"], "diameter", f"step {i}: diameter")
                refs.append({"step": i, "path": ["profile", "r"], "const": 0.0, "terms": [[f"d{i}", 0.5]]})
            else:
                par(f"px{i}", prof["points"][1][0], "position", f"step {i}: x of point 1")
                refs.append({"step": i, "path": ["profile", "points", 1, 0], "const": 0.0, "terms": [[f"px{i}", 1.0]]})
            if prof.get("corner_r"):
                par(f"cr{i}", prof["corner_r"], "radius", f"step {i}: corner radius")
                refs.append({"step": i, "path": ["profile", "corner_r"], "const": 0.0, "terms": [[f"cr{i}", 1.0]]})
        elif a.op == "hole":
            holes.setdefault(float(p["r"]), []).append(i)
        elif a.op == "fillet":
            par(f"fr{i}", p["r"], "radius", f"step {i}: fillet radius")
            refs.append({"step": i, "path": ["r"], "const": 0.0, "terms": [[f"fr{i}", 1.0]]})
    for k, (r, members) in enumerate(sorted(holes.items())):
        name = f"hole_d{k}"
        par(name, 2 * r, "diameter", f"{len(members)} holes: diameter", shared=len(members) > 1)
        for j in members:
            refs.append({"step": j, "path": ["r"], "const": 0.0, "terms": [[name, 0.5]]})
        dist = {j: math.hypot(prog[j].params["cx"], prog[j].params["cy"]) for j in members
                if prog[j].params["plane"] == "XY"}
        ring = [j for j in members if j in dist and dist[j] > 1 and abs(dist[j] - dist[members[0]]) < 1.0]
        if len(ring) >= 3:
            bc = f"bolt_d{k}"
            D = 2 * float(np.mean([dist[j] for j in ring]))
            par(bc, D, "diameter", f"bolt circle of {len(ring)} holes: diameter", shared=True)
            for j in ring:
                cx, cy = float(prog[j].params["cx"]), float(prog[j].params["cy"])
                ang = math.degrees(math.atan2(cy, cx))
                refs.append({"step": j, "path": ["cx"], "const": cx - 0.5 * D * math.cos(math.radians(ang)),
                             "terms": [[bc, 0.5, "cos", ang]]})
                refs.append({"step": j, "path": ["cy"], "const": cy - 0.5 * D * math.sin(math.radians(ang)),
                             "terms": [[bc, 0.5, "sin", ang]]})
            groups.append({"kind": "bolt_circle", "members": ring, "params": [bc]})
    return {"version": 1, "params": params, "refs": refs, "groups": groups}


def edit_param_line(script: str, name: str, value: float) -> str:
    """Change one ``name = value`` line of a generated script (Python or OpenSCAD)."""
    new, n = re.subn(rf"^{re.escape(name)} = [^;#/\n]+", f"{name} = {float(value)!r}", script, count=1, flags=re.M)
    assert n == 1, name
    return new


def generator_programs(seeds=range(8)):
    return {f"{fam}-{seed}": generate(seed, fam).program for fam in FAMILIES for seed in seeds}


# ---------------------------------------------------------------- M1 output kept (golden)

# Hashes of the M1 code generators (commit 1f6367f) on seeds 0-7 of the six families, written
# with version="golden": (cadquery, cadquery with header and helper block masked,
# openscad, openscad masked).
M1_OUTPUTS = {
    "plate_holes-0": ("19b89071c6b61ef3", "108b5669f16c3327", "249de0c8a7b8b7bc", "7a35339372b131cd"),
    "plate_holes-1": ("3495cd5b52dbdc99", "16e6f2932e8b0e99", "4a943c7d581a5924", "58210fc141431363"),
    "plate_holes-2": ("22ad171fc5e63b92", "e87300b50e24dda6", "4b6157f82eb7a8a8", "ac1f78f79911ec75"),
    "plate_holes-3": ("33505683a350b255", "747666ef1db8f95e", "5dff0bbaf96d9a44", "42aa32c1d9a6ea37"),
    "plate_holes-4": ("1234318c63db2934", "4825d72fcedc65d0", "aeb54271549b3216", "5fecd217d9147e2f"),
    "plate_holes-5": ("2cac354a38826e27", "29b0617e2dcb5575", "22da9eb652ab54b5", "e145e56bea435618"),
    "plate_holes-6": ("4734d6aebacd19ad", "48f213e23368289b", "c98c95d28e1ebc13", "8a29133e427df63e"),
    "plate_holes-7": ("422868e4f03d865c", "8746692bf2809175", "c92b1765c312a4ed", "629a1c8fa4a416c5"),
    "plate_slot_rounded-0": ("fb049f3b25028b59", "453a9fdb8ce9f6de", "0a9d9b8bb73d9ab5", "0e79d49043a13780"),
    "plate_slot_rounded-1": ("0f31a384aef23d38", "bd8792ea1f1a3813", "2358400f00d13bab", "cb3f7da8cc916eed"),
    "plate_slot_rounded-2": ("26cadd0f3461d0da", "21b12e3181a8b696", "c3dbd6bcb8b3b5fa", "33692ee676963bd7"),
    "plate_slot_rounded-3": ("32f4743ce8113e7f", "ad30d9074653c581", "96d08dc6d81433d0", "171b90af8dc8c175"),
    "plate_slot_rounded-4": ("1cf716e88f0c3bd4", "30e0d778c19c0a94", "a7d6afc77a0a2ef5", "4a6deea0bacd4e53"),
    "plate_slot_rounded-5": ("01a64f9da2ac9f30", "bcfd1f01db9aa4b3", "628b7a019b732c1e", "7ab11a50166e56d6"),
    "plate_slot_rounded-6": ("ea23e2c154103eb6", "3066a9b6013ab8ea", "c1aaf4683b8f4841", "e80b7d299f44f811"),
    "plate_slot_rounded-7": ("0363f1a232d8bdc5", "bd57d35395d3a94d", "a9d1502869ddd63d", "eebe7f4c46b9944d"),
    "l_bracket-0": ("fc3386d580d4c3a5", "c8b0bbe41aa4cac7", "f809a2f3f73ba53e", "aa6f8adc47506bf5"),
    "l_bracket-1": ("2fc4f95b42d77750", "77a9ef5c6ca390d5", "49845290d6b27439", "353c27012a4d58b2"),
    "l_bracket-2": ("b44e471bb511055f", "f9791d8dab9ddadc", "6655d8e7ed15508d", "01e28c5eb4c8d3da"),
    "l_bracket-3": ("b6b1283d2423179b", "0f337618726a9dff", "bb6666dac46f4740", "c41dac30e6d93344"),
    "l_bracket-4": ("cadd258c98e5a88a", "b983a7d41f5ba403", "828e216e377621a7", "8860f9a4479642ff"),
    "l_bracket-5": ("9a176f88c10a981c", "97d43a920cd684a7", "e7ea4f3beda42f28", "e42cf6cd9e5f4993"),
    "l_bracket-6": ("c002bf9738e306ad", "198c56bf6f9ee3dc", "e3198c4346c90f61", "3c044f69a9b26305"),
    "l_bracket-7": ("ea87eda97be231a4", "7dca3757b7a1291e", "039fd32eb8252305", "477251a213d5c955"),
    "stepped_block-0": ("67f1431e9801a6c6", "f6d886e30568f601", "0dffcd4a9e37c525", "9257ce740ed30ccc"),
    "stepped_block-1": ("5a0f60a93dbf6b6d", "37886d7da31325b6", "4909ad965b529774", "71d9a8a4acdd6cdd"),
    "stepped_block-2": ("2b44287f1177f956", "acaad74ad7b19f9b", "4067182481d96f5b", "c898eeb45eea8661"),
    "stepped_block-3": ("409467d67050e7b9", "2176cf853492910b", "38cac16f80b35e0d", "551207778a8acba8"),
    "stepped_block-4": ("ed706b9a9420c72f", "d7988dc1c82c8246", "48c2b5cdac3aabac", "06677aef533b473f"),
    "stepped_block-5": ("9aac72b4c9d69061", "0252658ab2f31298", "53762fc3435b68e0", "6d7ecaa09cebcce6"),
    "stepped_block-6": ("935c109576fd58c5", "576f6f2fbfa3cf65", "386cb93ab5c0e8e8", "cf890c8146028514"),
    "stepped_block-7": ("3fe4c8543e75905f", "fe1cd8c6300f3835", "f470f5632d37c364", "d6663349b04c9957"),
    "flange-0": ("65765a4a771b3bee", "8f199747c6fba4fa", "a22e6916249bbdaa", "8c05518dc8b8fb33"),
    "flange-1": ("c9f3a24c968d5424", "076d03a68f590ac6", "5e7d47bed6f3f9a2", "f0cb9b9c11df695c"),
    "flange-2": ("31d1368dbf217748", "54499b2f0b6c9244", "346bebabed122979", "3ebef64dbbddbed1"),
    "flange-3": ("e8ba0ee704c00a91", "f88cec9d6e636fa9", "7727c7e7e3485f6a", "9fae7878c3bd4836"),
    "flange-4": ("dfbda141cdd646b4", "502643b41c929661", "e748fe56c7c732b9", "1f75e88c3088828c"),
    "flange-5": ("186b2e167fd3096b", "3b88cb3058c106c8", "7560497b8a7703aa", "558251c1da69d68f"),
    "flange-6": ("d5a4f4432effbacd", "e1933af229c4070f", "0f73915457189a79", "2cc7d3a948dde80c"),
    "flange-7": ("728be2a805fa89ae", "83e8ee49a1de4a9b", "c1b68daa9da6d5f6", "f8e591b0b2e69e60"),
    "block_pocket_boss-0": ("bbfcd6c16fb1af24", "be0315953c1f15d2", "034858ed0eccb910", "ef302beea7f676aa"),
    "block_pocket_boss-1": ("7a86b51a018a35c9", "435b8a9a360e7899", "4d4c8968066b4dc5", "cf74f6fd077732bf"),
    "block_pocket_boss-2": ("89ad110a7e423b68", "a0f9bb37d912d23c", "9c4af75c0b711970", "041556c6c7bc01b4"),
    "block_pocket_boss-3": ("39448cc30af671c2", "e6f71680267240c9", "584613d3bcc8c5a2", "539f5164171d87e0"),
    "block_pocket_boss-4": ("9f6c8011c00d72da", "ca05b64f401a60fb", "900d02e43f483563", "62b8ace00d45093f"),
    "block_pocket_boss-5": ("ddadf4e4c75d2529", "d295cb184062ad88", "b24b87a7bc4b5f14", "adf9a1b98eaa364c"),
    "block_pocket_boss-6": ("d22e300df0c9f5f2", "37f5634e925596a4", "36e5888d0fc69203", "175d53711386d9b2"),
    "block_pocket_boss-7": ("dbe5310a666e4352", "cdaa096bd134e34d", "46de6f13d4348f3b", "a277bbb9db303131"),
}
M1_CQ_HELPERS = {"_preamble": "01ba4719c80b6fe9", "workplane": "75cb3cd1f2255a90", "rect": "118631f597257215", "circle": "990700494ed6361e", "_area": "806be50c332260dc", "polygon": "a9bafb0cd8c11916", "add": "a7e1804b0e5c716e", "cut": "0e116996c98607ce"}
M1_SCAD_HELPERS = {"_preamble": "e3b0c44298fc1c14", "on_XY": "9d9acf9698d6aba8", "on_YZ": "ff1f6a53009c0c70", "on_XZ": "73a7019da1939177", "rect_2d": "c8bb444765308d3b", "circle_2d": "a11a4441054e400b", "polygon_2d": "525b737241cf6b3e"}
M1_CQ_HEADER = "b7aa082f20a864b5"
M1_SCAD_HEADER = "c17d27678dabb7da"

# The helper functions that changed since M1, and why. Everything else in the generated files is
# byte for byte the M1 output.
CQ_HELPER_FIXES = {
    "rect": "CadQuery 2.8 needs reset() before selecting the sketch vertices to fillet (M1 raised)",
    "polygon": "corner_r is the true opening (decision 0021); offset2D failed on concave polygons",
}
CQ_HELPERS_ADDED = {"_v", "_disk", "_capsule", "_near_arc", "opened_polygon"}
SCAD_HELPER_FIXES = {
    "polygon_2d": "corner_r is the true opening (decision 0021): round, not mitred, erosion",
}
SCAD_HEADER_FIXED = "the header no longer says the file was never rendered (decision 0031)"


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def helper_chunks(text, kw):
    """Split a helper block into named chunks (one per def/module, with the comment lines just
    above it) and hash each."""
    out = {}
    name, buf = "_preamble", []
    com = "#" if kw == "def" else "//"
    for line in text.split("\n"):
        m = re.match(rf"^{kw} (\w+)", line)
        if m:
            lead = []
            while buf and buf[-1].startswith(com):
                lead.insert(0, buf.pop())
            out[name] = "\n".join(buf)
            name, buf = m.group(1), lead
        buf.append(line)
    out[name] = "\n".join(buf)
    return {k: hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in out.items()}


def _masked_cq(src: str) -> str:
    from cadflash.track_a import codegen_cq

    assert codegen_cq._HELPERS in src
    return src.replace(codegen_cq._HELPERS, "<HELPERS>").replace(codegen_cq._HEADER.format(version="golden"),
                                                                 "<HEADER>")


def _masked_scad(src: str) -> str:
    from cadflash.track_a import codegen_scad

    assert codegen_scad._HELPERS in src
    return src.replace(codegen_scad._HELPERS, "<HELPERS>").replace(
        codegen_scad._HEADER.format(version="golden").rstrip("\n"), "<HEADER>")


def test_golden_table_covers_the_generator_samples():
    assert sorted(M1_OUTPUTS) == sorted(f"{f}-{s}" for f in FAMILIES for s in range(8))


@pytest.mark.parametrize("family", FAMILIES)
def test_params_none_is_the_m1_output(family):
    """Without a table the scripts are the M1 scripts: outside the header and the helper block,
    byte for byte; the helper block differs only in the documented fixes."""
    from cadflash.track_a import codegen_cq, codegen_scad

    cq_same = helper_chunks(codegen_cq._HELPERS, "def") == M1_CQ_HELPERS
    scad_same = helper_chunks(codegen_scad._HELPERS, "module") == M1_SCAD_HELPERS
    cq_head = _h(codegen_cq._HEADER.format(version="golden")) == M1_CQ_HEADER
    scad_head = _h(codegen_scad._HEADER.format(version="golden")) == M1_SCAD_HEADER
    for seed in range(8):
        prog = generate(seed, family).program
        full_cq, masked_cq, full_scad, masked_scad = M1_OUTPUTS[f"{family}-{seed}"]
        cq = program_to_cadquery(prog, version="golden")
        scad = program_to_openscad(prog, version="golden")
        assert cq == program_to_cadquery(prog, version="golden", params=None)
        assert scad == program_to_openscad(prog, version="golden", params=None)
        assert _h(_masked_cq(cq)) == masked_cq, (family, seed)
        assert _h(_masked_scad(scad)) == masked_scad, (family, seed)
        if cq_same and cq_head:
            assert _h(cq) == full_cq
        if scad_same and scad_head:
            assert _h(scad) == full_scad


def test_helper_changes_are_the_documented_ones():
    from cadflash.track_a import codegen_cq, codegen_scad

    now = helper_chunks(codegen_cq._HELPERS, "def")
    changed = {k for k in M1_CQ_HELPERS if now.get(k) != M1_CQ_HELPERS[k]}
    assert changed == set(CQ_HELPER_FIXES), changed
    assert set(now) - set(M1_CQ_HELPERS) == CQ_HELPERS_ADDED
    assert _h(codegen_cq._HEADER.format(version="golden")) == M1_CQ_HEADER
    now = helper_chunks(codegen_scad._HELPERS, "module")
    changed = {k for k in M1_SCAD_HELPERS if now.get(k) != M1_SCAD_HELPERS[k]}
    assert changed == set(SCAD_HELPER_FIXES), changed
    assert set(now) == set(M1_SCAD_HELPERS)
    # the OpenSCAD header changed once: renders are now verified (decision 0031)
    head = codegen_scad._HEADER.format(version="golden")
    assert _h(head) != M1_SCAD_HEADER and "experimental" not in head.lower() and "NOT run" not in head


# ---------------------------------------------------------------- parameter tables in the scripts

def test_op_cases_are_valid_programs():
    from cadflash.track_a.mesh_kernel import program_to_manifold

    for name, prog in OP_CASES.items():
        for a in prog:
            REGISTRY.validate(a)
        solid = program_to_manifold(prog)
        assert solid.volume() > 0 and len(solid.decompose()) == 1, name


@pytest.mark.parametrize("name", sorted(OP_CASES) + ["flange-0", "l_bracket-1", "plate_holes-0"])
def test_scripts_start_with_one_line_per_parameter(name):
    prog = OP_CASES.get(name) or generator_programs((0, 1))[name]
    table = make_table(prog)
    same = apply_table(prog, table)  # the table reproduces the program
    for r in table["refs"]:
        assert _get(same[r["step"]].params, r["path"]) == pytest.approx(_get(prog[r["step"]].params, r["path"]),
                                                                         abs=1e-9)
    for lang, src in (("py", program_to_cadquery(prog, version="t", params=table)),
                      ("scad", program_to_openscad(prog, version="t", params=table))):
        lines = src.splitlines()
        for prm in table["params"]:
            pat = rf"^{prm['name']} = {re.escape(repr(float(prm['value'])))}" + (";" if lang == "scad" else "")
            hits = [i for i, ln in enumerate(lines) if re.match(pat, ln)]
            assert len(hits) == 1, (lang, prm["name"])
            assert prm["label"] in lines[hits[0]]
        # the parameter block comes first: before THRU and every per-feature number
        first_param = min(i for i, ln in enumerate(lines) if re.match(rf"^{table['params'][0]['name']} = ", ln))
        thru = next(i for i, ln in enumerate(lines) if ln.startswith("THRU = "))
        assert first_param < thru
        assert not any(re.match(r"^[A-Za-z_]\w* = ", ln) for ln in lines[:first_param]), lang
        # every referenced number is an expression of a parameter, never a bare literal
        for ref in table["refs"]:
            for t in ref["terms"]:
                assert re.search(rf"\b{t[0]}\b", "\n".join(lines[thru:])), (lang, t[0])
    if lang == "scad":
        assert "cos(" in src or not any(len(t) == 4 for r in table["refs"] for t in r["terms"])


def test_expressions_compute_the_referenced_numbers():
    """Executing the parameter block and the per-feature assignments of model.py (no CadQuery
    needed) gives every referenced number as apply_table computes it, also after an edit."""
    from cadflash.track_a.codegen_cq import feature_names

    prog = generate(0, "flange").program
    table = make_table(prog)
    assert any(len(t) == 4 for r in table["refs"] for t in r["terms"])  # a bolt circle
    src = program_to_cadquery(prog, version="t", params=table)
    names = feature_names(prog)
    bolt = next(p for p in table["params"] if p["name"].startswith("bolt_d"))
    for values in ({}, {bolt["name"]: bolt["value"] * 1.07, "t0": 9.25}):
        s = src
        for k, v in values.items():
            s = edit_param_line(s, k, v)
        head = s.split("# ---------------------------------------------------------------- helpers")[0]
        head = head.replace("import cadquery as cq", "")
        ns = {}
        exec(compile(head, "model.py", "exec"), ns)
        want = apply_table(prog, table, values)
        for i, a in enumerate(want):
            if a.op == "hole":
                n = names[i]
                assert ns[f"{n}_cx"] == pytest.approx(a.params["cx"], abs=1e-9)
                assert ns[f"{n}_cy"] == pytest.approx(a.params["cy"], abs=1e-9)
                assert ns[f"{n}_d"] == pytest.approx(2 * a.params["r"], abs=1e-9)
            elif a.op == "extrude":
                assert ns[f"{names[i]}_z1"] == pytest.approx(a.params["z1"], abs=1e-9)


def test_bad_tables_are_rejected():
    prog = OP_CASES["holes_through_and_blind"]
    good = make_table(prog)
    for bad in ({"params": [{"name": "1x", "value": 1.0}], "refs": []},
                {"params": [{"name": "hole1_d", "value": 1.0}], "refs": []},  # a name the scripts define
                {"params": [{"name": "rect", "value": 1.0}], "refs": []},
                {"params": [{"name": "a", "value": float("nan")}], "refs": []},
                {"params": [{"name": "a", "value": 1.0}, {"name": "a", "value": 2.0}], "refs": []},
                {"params": [{"name": "a", "value": 1.0}], "refs": [{"step": 99, "path": ["r"], "terms": [["a", 1]]}]},
                {"params": [{"name": "a", "value": 1.0}], "refs": [{"step": 1, "path": ["r"], "terms": [["b", 1]]}]},
                {"params": [{"name": "a", "value": 1.0}],
                 "refs": [{"step": 1, "path": ["r"], "terms": [["a", 1, "tan", 3]]}]}):
        for fn in (program_to_cadquery, program_to_openscad):
            with pytest.raises(ValueError):
                fn(prog, version="t", params=bad)
    program_to_cadquery(prog, version="t", params=good)
    # an empty table writes no parameter block (but is not the M1 output's None either way)
    assert program_to_cadquery(prog, version="t", params={"params": [], "refs": []}) == \
        program_to_cadquery(prog, version="t")


# ---------------------------------------------------------------- export (contract K3)

def test_export_without_step_never_imports_cadquery(tmp_path):
    code = f"""
import sys
from cadflash.track_a.export import export_program
from cadflash.track_a.generator import generate
smp = generate(0, 'plate_slot_rounded')
out = export_program(smp.program, None, None, None, r'{tmp_path}', step=False)
assert 'cadquery' not in sys.modules and 'OCP' not in sys.modules, 'cadquery was imported'
assert set(out) == {{'program', 'cadquery', 'scad', 'stl'}}, out
print('OK')
"""
    env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr


def test_export_with_params_and_without_grid(tmp_path):
    pytest.importorskip("manifold3d")
    trimesh = pytest.importorskip("trimesh")
    from cadflash.track_a.export import export_program
    from cadflash.track_a.mesh_kernel import program_to_manifold

    prog = generate(2, "flange").program
    table = make_table(prog)
    logs = []
    out = export_program(prog, None, None, None, tmp_path, lambda lvl, m: logs.append(m), step=False, params=table)
    assert set(out) == {"program", "cadquery", "scad", "stl", "params"}
    assert json.loads(Path(out["params"]).read_text()) == table
    assert program_from_json(Path(out["program"]).read_text()) == list(prog)
    assert Path(out["cadquery"]).read_text() == program_to_cadquery(prog, params=table)
    assert Path(out["scad"]).read_text() == program_to_openscad(prog, params=table)
    mesh = trimesh.load(str(out["stl"]), force="mesh")
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(program_to_manifold(prog).volume(), rel=1e-5)  # float32 STL
    assert any("exact kernel mesh" in m and "watertight=True" in m for m in logs), logs


def test_export_positional_m1_call_still_works(tmp_path):
    pytest.importorskip("manifold3d")
    from cadflash.track_a.export import export_program

    smp = generate(1, "plate_holes")
    out = export_program(smp.program, smp.target_grid, smp.origin, smp.pitch, tmp_path, None, step=False)
    assert {"program", "cadquery", "scad", "stl"} == set(out)
    assert "# ---------------------------------------------------------------- named parameters" not in \
        Path(out["cadquery"]).read_text()


def test_write_stl_round_trip(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    from cadflash.track_a.export import write_stl

    box = trimesh.creation.box((2, 3, 4))
    assert write_stl(tmp_path / "b.stl", box.vertices, box.faces) == 12
    back = trimesh.load(str(tmp_path / "b.stl"), force="mesh")
    assert back.is_watertight and back.volume == pytest.approx(24.0)
    assert np.allclose(np.sort(back.face_normals, axis=0), np.sort(box.face_normals, axis=0), atol=1e-6)


# ---------------------------------------------------------------- DSL: polygon limit, corner_r (decision 0021)

def _ngon(n, r=20.0):
    return [[round(r * math.cos(2 * math.pi * k / n), 6), round(r * math.sin(2 * math.pi * k / n), 6)]
            for k in range(n)]


def test_polygon_limit_is_64_points():
    assert POLYGON_MAX_POINTS == 64
    REGISTRY.validate(_ext("XY", {"type": "polygon", "points": _ngon(64)}, 0, 1))
    REGISTRY.validate(_ext("XY", {"type": "polygon", "points": gear64(), "corner_r": 1.0}, 0, 1))
    with pytest.raises(ValueError, match="3..64"):
        REGISTRY.validate(_ext("XY", {"type": "polygon", "points": _ngon(65)}, 0, 1))
    with pytest.raises(ValueError, match="3..64"):
        REGISTRY.validate(_ext("XY", {"type": "polygon", "points": _ngon(2)[:2]}, 0, 1))
    # validation is otherwise unchanged: clockwise, self-touching and bad keys are still refused
    with pytest.raises(ValueError, match="counter-clockwise"):
        REGISTRY.validate(_ext("XY", {"type": "polygon", "points": _ngon(64)[::-1]}, 0, 1))
    with pytest.raises(ValueError, match="simple"):
        REGISTRY.validate(_ext("XY", {"type": "polygon", "points": [[0, 0], [6, 0], [6, 6], [3, 0.0], [0, 6]]}, 0, 1))
    with pytest.raises(ValueError, match="unknown profile keys"):
        REGISTRY.validate(_ext("XY", {"type": "polygon", "points": _ngon(5), "r": 1}, 0, 1))


ROUNDED_CONCAVE = {"type": "polygon", "points": star16(), "corner_r": 3.0}


def kernel_area(profile, segments=1024) -> float:
    from cadflash.track_a.mesh_kernel import _cross_section

    return float(_cross_section(profile, segments).area())


def voxel_area(profile, n=600) -> float:
    """Area of the profile as the voxel executor sees it: one layer of an n x n grid."""
    from cadflash.track_a.executor import VoxelExecutor
    from cadflash.track_a.profiles import profile_bounds

    u0, v0, u1, v1 = profile_bounds(profile)
    pitch = max(u1 - u0, v1 - v0) * 1.02 / n
    ex = VoxelExecutor((n, n, 1), (u0 - 0.01 * (u1 - u0), v0 - 0.01 * (v1 - v0), -0.5 * pitch), pitch)
    grid = ex.execute([_ext("XY", profile, -pitch, pitch)])
    return float(np.count_nonzero(grid)) * pitch * pitch


def test_corner_r_is_the_opening_voxel_and_kernel_agree():
    pytest.importorskip("manifold3d")
    from cadflash.track_a.profiles import polygon_area, rounding_applies

    k = kernel_area(ROUNDED_CONCAVE)
    assert voxel_area(ROUNDED_CONCAVE) == pytest.approx(k, rel=0.01)
    # the opening never adds area; the two cases of decision 0021
    assert k < polygon_area(ROUNDED_CONCAVE["points"])
    star12 = {"type": "polygon", "points": star16(), "corner_r": 12.0}
    assert rounding_applies(star12["points"], 12.0)
    assert kernel_area(star12) < 0.5 * polygon_area(star16())  # M1's rule gave 1,465 > 1,286
    assert voxel_area(star12) == pytest.approx(kernel_area(star12), rel=0.01)
    tri = {"type": "polygon", "points": [[0, 0], [6, 0], [0, 5]], "corner_r": 5.0}  # area 15, erosion empty
    assert not rounding_applies(tri["points"], 5.0)
    assert kernel_area(tri) == pytest.approx(15.0) and voxel_area(tri) == pytest.approx(15.0, rel=0.01)
    # a part narrower than 2r disappears (a neck of width 7.8 opened by r = 3.9 + epsilon)
    u = [[0, 0], [30, 0], [30, 20], [22, 20], [22, 6], [8, 6], [8, 20], [0, 20]]
    opened = {"type": "polygon", "points": u, "corner_r": 4.1}
    assert kernel_area(opened) == pytest.approx(voxel_area(opened), rel=0.01)
    assert kernel_area(opened) < 0.35 * polygon_area(u)
