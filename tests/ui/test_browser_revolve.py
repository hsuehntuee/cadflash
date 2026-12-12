"""The analysis viewer on a run whose program has a revolve (M4 package V): the label, the tool
solid's outline, a parameter edit of one profile radius with the exact preview, and the export of
the edited program."""
import io
import json
import zipfile

import pytest

pytest.importorskip("playwright")

pytestmark = pytest.mark.browser
READY_MS = 30000


@pytest.fixture(scope="module")
def revolve_run(tmp_path_factory):
    """A generated part with a conical cap (seed 100, a tuning seed) converted by the pipeline."""
    mk = pytest.importorskip("cadflash.track_a.mesh_kernel")
    if not mk.HAVE_MANIFOLD:
        pytest.skip("manifold3d missing: no exact kernel")
    from cadflash.track_a.cli import run_mesh2cad
    from cadflash.track_a.meshgen import make_mesh_sample

    root = tmp_path_factory.mktemp("revolve_run")
    smp = make_mesh_sample(100, "plate_slot_rounded", "revolve")
    stl = root / "cap.stl"
    smp.mesh.export(str(stl))
    run_mesh2cad(str(stl), str(root / "run"), step=False)
    prog = json.loads((root / "run" / "program.json").read_text(encoding="utf-8"))
    if not any(a["op"] == "revolve" for a in prog):
        pytest.fail(f"the run has no revolve: {[a['op'] for a in prog]}")
    return root / "run" / "trace.jsonl"


def _open(w, url):
    w.page.set_viewport_size({"width": 1280, "height": 720})
    w.page.goto(url)
    w.wait_ready(READY_MS)


def _revolve_radius(run_dir):
    table = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    rs = [p for p in table["params"] if p["name"].startswith("revolve_1_r")]
    return table, max(rs, key=lambda p: p["value"])


def test_revolve_label_tool_outline_and_radius_edit(revolve_run, live_server, page_watch):
    from cadflash.core.dsl import Action
    from cadflash.track_a.mesh_kernel import program_to_manifold
    from cadflash.track_a.params import apply_params

    srv = live_server(revolve_run, out_dir=str(revolve_run.parent / "ui_out"))
    w = page_watch()
    _open(w, srv.origin + "/")
    # the chosen phase of the revolve step draws the tool solid's outline
    idx = w.page.evaluate("__cadflash.internals.frames.findIndex(f => f.chosen && f.chosen.action && "
                          "f.chosen.action.op === 'revolve')")
    assert idx > 0
    e = w.page.evaluate("__cadflash.timeline()")[idx]
    w.page.evaluate(f"__cadflash.seek({e['start'] + e['dur'] * 0.5})")
    assert w.page.evaluate("__cadflash.phase") == "chosen"
    labels = w.page.evaluate("[...document.querySelectorAll('.card.step .label')].map(e => e.textContent)")
    assert any(lab.startswith("add revolve") and "about Z" in lab for lab in labels), labels
    n = w.page.evaluate("(() => { const L = __cadflash.internals.views.a.rebuild.layers.get('chosen'); "
                        "return L && !L.hidden ? (L.count || L.n || 1) : 0; })()")
    assert n
    # the end: the program lists the revolve; its radius parameters are editable
    w.page.evaluate("__cadflash.goto(__cadflash.frames - 1)")
    assert "revolve" in w.page.evaluate("[...document.querySelectorAll('#program .act .op')].map(e => e.textContent)")
    table, prm = _revolve_radius(revolve_run.parent)
    row = w.page.locator(f"#params-panel .prow[data-name='{prm['name']}']")
    assert row.count() == 1
    row.hover()
    assert w.page.evaluate("!!__cadflash.internals.views.a.rebuild.layers.get('highlight')")
    new = round(prm["value"] * 0.8, 3)
    row.locator("input[type=number]").fill(str(new))
    w.page.wait_for_function("__cadflash.params().previews >= 1 && __cadflash.params().last", timeout=30000)
    prog = [Action.from_dict(a) for a in json.loads((revolve_run.parent / "program.json").read_text(encoding="utf-8"))]
    v0 = float(program_to_manifold(prog).volume())
    v1 = float(program_to_manifold(apply_params(prog, table, {prm["name"]: new})).volume())
    assert abs(v1 - v0) > 1e-4 * v0
    last = w.page.evaluate("__cadflash.params()")["last"]
    assert abs(last["volume"] - v1) <= 1e-6 * v1 and last["faces"] > 100
    assert "edited part (exact)" in w.page.inner_text("#badge")
    w.page.wait_for_timeout(800)  # let a pending cleanliness request finish
    w.assert_clean()


def test_export_of_an_edited_revolve_program(revolve_run, live_server, page_watch):
    srv = live_server(revolve_run, out_dir=str(revolve_run.parent / "ui_out"))
    w = page_watch()
    _open(w, srv.origin + "/")
    w.page.evaluate("__cadflash.goto(__cadflash.frames - 1)")
    _table, prm = _revolve_radius(revolve_run.parent)
    new = round(prm["value"] * 0.8, 3)
    w.page.locator(f"#params-panel .prow[data-name='{prm['name']}'] input[type=number]").fill(str(new))
    w.page.wait_for_function("__cadflash.params().previews >= 1", timeout=30000)
    with w.page.expect_download(timeout=90000) as dl:
        w.page.click("#param-export")
    with zipfile.ZipFile(io.BytesIO(open(dl.value.path(), "rb").read())) as z:
        names = set(z.namelist())
        prog = json.loads(z.read("program.json"))
        table = json.loads(z.read("params.json"))
        scad = z.read("model.scad").decode()
        py = z.read("model.py").decode()
    assert {"program.json", "params.json", "model.py", "model.scad", "model.stl"} <= names
    assert any(a["op"] == "revolve" for a in prog)
    assert {p["name"]: p["value"] for p in table["params"]}[prm["name"]] == new
    assert "rotate_extrude" in scad and "def revolve(" in py
    w.page.wait_for_timeout(600)
    w.assert_clean()
