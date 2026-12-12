"""M3 viewer additions: residual kinds, bodies, status ``partial``, the time-budget notice and
``unlink`` of a shared parameter (contracts K9, K14, K15). Old traces must still load."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from paramparts import SUMMARY, SUMMARY_M3, apply_by_hand, flange_program, flange_table, write_flange_run  # noqa: E402

STATIC = Path(__file__).resolve().parents[2] / "src" / "cadflash" / "ui" / "static"


def client(trace=None):
    from fastapi.testclient import TestClient

    from cadflash.ui.server import create_app

    return TestClient(create_app(trace, out_dir="cadflash_out"))


def end_data(text):
    return [json.loads(x) for x in text.splitlines() if x.strip()][-1]["data"]


# ---------------------------------------------------------------- summary fields in the served trace

def test_served_trace_carries_the_m3_summary_keys(tmp_path):
    trace = write_flange_run(tmp_path / "run", summary=SUMMARY_M3)
    d = end_data(client(trace).get("/api/trace").text)
    assert d["summary_status"] == "partial"
    assert d["bodies"] == SUMMARY_M3["bodies"] and d["budget"] == SUMMARY_M3["budget"]
    assert d["exact_iou_converted"] == 0.9874
    assert [r["kind"] for r in d["unexplained"]["regions"]][:7] == [
        "prismatic", "cone", "curved", "small_features", "thin_wall", "extra_body", "unknown"]
    from cadflash.core.events import validate_trace

    validate_trace([json.loads(x) for x in client(trace).get("/api/trace").text.splitlines() if x.strip()])


def test_m2_summary_has_none_of_the_m3_keys(tmp_path):
    trace = write_flange_run(tmp_path / "run", summary=SUMMARY)
    d = end_data(client(trace).get("/api/trace").text)
    for k in ("bodies", "budget", "exact_iou_converted"):
        assert k not in d
    assert "regions" not in d["unexplained"]


def test_share_carries_the_m3_keys(tmp_path):
    import base64
    import gzip
    import re

    from cadflash.ui.share import build_share_html

    trace = write_flange_run(tmp_path / "run", summary=SUMMARY_M3)
    m = re.search(r'id="cadflash-trace" data-encoding="gzip-b64"[^>]*>\s*(.*?)</script>', build_share_html(trace), re.S)
    d = end_data(gzip.decompress(base64.b64decode(m.group(1).strip())).decode("utf-8"))
    assert d["budget"]["exhausted"] is True and d["bodies"]["n"] == 3 and d["summary_status"] == "partial"


# ---------------------------------------------------------------- POST /api/unlink

def unlink(table, name):
    return client().post("/api/unlink", json={"params": table, "name": name})


def test_unlink_splits_a_shared_parameter_into_one_per_feature():
    pytest.importorskip("cadflash.track_a.params")
    r = unlink(flange_table(), "mount_hole_d")
    assert r.status_code == 200, r.text
    body = r.json()
    names = [p["name"] for p in body["params"]["params"]]
    assert "mount_hole_d" not in names and len(body["names"]) == 4 and set(body["names"]) <= set(names)
    assert len(names) == len(flange_table()["params"]) + 3
    new = [p for p in body["params"]["params"] if p["name"] in body["names"]]
    assert all(p["value"] == 5.0 and p["shared"] is False and p["min"] == 1.0 and p["max"] == 9.0 for p in new)
    # each new parameter drives one hole: the refs of steps 3..6 name four different parameters
    radius_terms = {r["step"]: r["terms"][0][0] for r in body["params"]["refs"] if r["path"] == ["r"] and 3 <= r["step"] <= 6}
    assert sorted(radius_terms) == [3, 4, 5, 6] and len(set(radius_terms.values())) == 4
    assert set(radius_terms.values()) == set(body["names"])


def test_unlinked_table_gives_the_same_part_and_edits_one_hole():
    pytest.importorskip("cadflash.track_a.params")
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing: no exact preview")
    table = unlink(flange_table(), "mount_hole_d").json()["params"]
    c = client()
    prog = flange_program()
    same = c.post("/api/execute", json={"program": prog, "params": table, "values": {}, "preview": "mesh"}).json()
    ref = c.post("/api/execute", json={"program": prog, "params": flange_table(), "values": {}, "preview": "mesh"}).json()
    assert abs(same["volume_mm3"] - ref["volume_mm3"]) <= 1e-6 * ref["volume_mm3"]
    # one of the four holes grows; the others keep 5 mm
    first = next(r["terms"][0][0] for r in table["refs"] if r["step"] == 3 and r["path"] == ["r"])
    one = c.post("/api/execute", json={"program": prog, "params": table, "values": {first: 8.0}, "preview": "mesh"}).json()
    expect = apply_by_hand(prog, flange_table(), {})
    expect[3]["params"]["r"] = 4.0
    from cadflash.track_a.mesh_kernel import program_to_manifold

    assert abs(one["volume_mm3"] - float(program_to_manifold(expect).volume())) <= 1e-6 * ref["volume_mm3"]


def test_unlink_of_a_parameter_with_one_feature_keeps_it():
    pytest.importorskip("cadflash.track_a.params")
    r = unlink(flange_table(), "bore_d")
    assert r.status_code == 200 and r.json()["names"] == []
    assert [p["name"] for p in r.json()["params"]["params"]] == [p["name"] for p in flange_table()["params"]]


@pytest.mark.parametrize("body,word", [
    ({"params": None, "name": "mount_hole_d"}, "parameter table"),
    ({"name": "mount_hole_d"}, "parameter table"),
    ({"params": "TABLE", "name": "no such"}, "parameter name"),
    ({"params": "TABLE", "name": "nope"}, "unknown parameter"),
    ([], "object"),
])
def test_unlink_rejects_bad_requests_naming_the_problem(body, word):
    if isinstance(body, dict) and body.get("params") == "TABLE":
        body = dict(body, params=flange_table())
    r = client().post("/api/unlink", json=body)
    assert r.status_code == 400 and word in r.json()["error"], r.text


def test_unlink_does_not_trust_feature_names_from_the_page():
    pytest.importorskip("cadflash.track_a.params")
    table = dict(flange_table(), features={"3": "../evil", "4": "hole_b", "x": "y"})
    r = unlink(table, "mount_hole_d")
    assert r.status_code == 200, r.text
    assert all(".." not in n and "/" not in n for n in r.json()["names"])
    assert r.json()["params"]["features"] == {"4": "hole_b"}


# ---------------------------------------------------------------- runinfo.js, pure functions, under node

NODE = shutil.which("node")
RUNINFO_CHECK = r"""
const m = await import(process.argv[2]);
const out = {};
const s = JSON.parse(process.argv[3]);
out.regions = m.residualRegions(s.unexplained);
out.totals = m.kindTotals(out.regions).map((t) => t.kind);
out.bodies = m.bodiesInfo(s.bodies);
out.notice = m.budgetNotice(s.budget);
out.noticeOff = m.budgetNotice({ seconds: 20, exhausted: false, stage: null });
out.old = [m.residualRegions(undefined), m.residualRegions({ boxes: [] }), m.bodiesInfo(undefined), m.budgetNotice(undefined)];
out.one = m.bodiesInfo({ n: 1, converted: 1, mode: "whole", dropped_small: 0 });
out.status = ["partial", "converged", "weird"].map(m.statusClass);
out.kinds = m.KIND_ORDER;
out.roles = m.KIND_ORDER.map((k) => m.REGION_KINDS[k].role);
out.skin = m.residualRegions({ regions: [{ kind: "offset_skin", sign: "missing", volume_mm3: 1.5 }] });
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def runinfo(tmp_path_factory):
    if NODE is None:
        pytest.skip("node is not installed")
    d = tmp_path_factory.mktemp("runinfo")
    mod = d / "runinfo.mjs"
    mod.write_text((STATIC / "runinfo.js").read_text(encoding="utf-8"), encoding="utf-8")
    script = d / "check.mjs"
    script.write_text(RUNINFO_CHECK, encoding="utf-8")
    r = subprocess.run([NODE, str(script), mod.as_uri(), json.dumps(SUMMARY_M3)], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_runinfo_regions_keep_order_and_map_unknown_kinds(runinfo):
    kinds = [r["kind"] for r in runinfo["regions"]]
    assert kinds == ["prismatic", "cone", "curved", "small_features", "thin_wall", "extra_body", "unknown", "unknown"]
    assert runinfo["regions"][-1]["given"] == "a_kind_from_the_future"
    assert runinfo["regions"][0]["sign"] == "missing" and runinfo["regions"][2]["sign"] == "extra"
    assert runinfo["regions"][0]["min"] == [10.0, 10.0, 0.0] and runinfo["regions"][0]["volume"] == 72.0
    assert runinfo["totals"][0] == "prismatic"  # largest share first
    assert len(set(runinfo["roles"])) == 7  # one colour per kind
    assert runinfo["kinds"] == ["prismatic", "cone", "curved", "small_features", "thin_wall", "extra_body", "unknown"]


def test_runinfo_shows_offset_skin_as_small_features(runinfo):
    # K15: a consumer that does not know the M4 kind shows it as its legacy kind
    (r,) = runinfo["skin"]
    assert r["kind"] == "small_features" and r["given"] == "offset_skin" and r["volume"] == 1.5


def test_runinfo_bodies_budget_and_status(runinfo):
    b = runinfo["bodies"]
    assert b["line"] == "2 of 3 bodies converted (largest body)" and b["partial"] is True and b["left"] == 1
    assert b["notes"] == ["1 body left out", "1 small piece dropped"]
    assert [x["converted"] for x in b["list"]] == [True, True, False]
    assert runinfo["notice"] == "the 20 s time budget ran out at residual kinds: the result is what was ready by then"
    assert runinfo["noticeOff"] is None
    assert runinfo["old"] == [[], [], None, None]
    assert runinfo["one"]["line"] == "1 body (whole file)" and runinfo["one"]["partial"] is False
    assert runinfo["status"] == ["partial", "converged", ""]


def test_theme_and_css_have_a_colour_for_every_kind():
    theme = (STATIC / "theme.js").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    for role in ("kindPrismatic", "kindCone", "kindCurved", "kindSmall", "kindThin", "kindExtraBody", "kindUnknown"):
        assert theme.count(role + ":") == 2, role  # dark and light
    for kind in ("prismatic", "cone", "curved", "small_features", "thin_wall", "extra_body", "unknown"):
        assert f".sw.kind-{kind} " in css, kind
    assert ".chip.status.partial" in css and ".result .st.partial" in css
