// cadflash viewer: replays a trace.jsonl (schema v1). Plain ES modules, no third-party code.
import { actionLabel, buildFrames, decodeImage, decodeMesh, decodeVoxels, keyParams, parseTrace, primaryOf, traceTiming, b64ToBytes } from "./trace.js";
import { actionOutline, boxLines, groundGrid, meshBounds, meshGeometry, occupiedBounds, regionBox, voxelSurface } from "./geometry.js";
import { OrbitCamera, Viewport, measureFps } from "./viewport3d.js";
import { SketchView } from "./sketch2d.js";
import { Theme } from "./theme.js";
import { cleanlinessLine, drivenSteps, fmtNum, outsideLimits, paramTable, recoveredValues, sliderRange } from "./params.js";
import { KIND_ORDER, REGION_KINDS, bodiesInfo, budgetNotice, kindTotals, residualRegions, statusClass } from "./runinfo.js";

const $ = (id) => document.getElementById(id);
const PHASES = ["scan", "candidates", "chosen", "applied", "verified"];
const PHASE_EDGES = [0, 0.2, 0.4, 0.58, 0.76, 1];
const DUR = { start: 1.0, step: 1.5, end: 1.6 }; // seconds per frame at 1x
const MESH_EXT = ["stl", "obj", "ply", "3mf"], IMAGE_EXT = ["png", "jpg", "jpeg"];
const MAX_REGION_BOXES = 16, MAX_CANDIDATE_OUTLINES = 5;

const theme = new Theme();
const app = {
  built: null, frames: [], timeline: [], total: 0, idx: 0, phase: 4, time: 0, speed: 1, playing: false,
  track: null, server: false, embedded: false, runId: null, name: "", ready: false, error: null,
  a: null, b: null, views: { a: null, b: null }, cam: null, shownKey: "", editSeq: 0, edited: null,
  features: {}, pt: null, editGeo: null, editVolume: null, ghost: true, highlight: null,
};

// ------------------------------------------------------------------ small helpers
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const ms = (x, d = 1) => (typeof x === "number" && isFinite(x) ? x.toFixed(x >= 100 ? 0 : d) : "-");
const METRIC_NAMES = { iou: "IoU", f1: "F1", coverage: "coverage", score: "score" };
const metricLabel = (k) => METRIC_NAMES[k] || String(k).replace(/_/g, " ");
const fmtMetric = (v) => (typeof v === "number" ? v.toFixed(4) : "-");
const basename = (p) => String(p || "").split(/[\\/]/).pop();
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const thousands = (n) => Number(n).toLocaleString("en-US");

function toast(msg, ttl = 6000) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, ttl);
}

function fail(msg) {
  app.error = String(msg);
  console.error("cadflash viewer:", msg);
  toast(String(msg), 10000);
}

// ------------------------------------------------------------------ views
function viewsFor(track) {
  const tEl = $("view-target"), rEl = $("view-rebuild");
  if (app.track !== track) {
    for (const el of [tEl, rEl]) for (const c of [...el.querySelectorAll("canvas")]) c.remove();
    app.views.a = app.views.b = null;
  }
  if (track === "b") {
    if (!app.views.b) app.views.b = { target: new SketchView(tEl, theme), rebuild: new SketchView(rEl, theme) };
    return app.views.b;
  }
  if (!app.views.a) {
    app.cam = app.cam || new OrbitCamera();
    const t = new Viewport(tEl, app.cam, theme), r = new Viewport(rEl, app.cam, theme);
    t.onRefit = r.onRefit = () => app.a && app.cam.fit(app.a.bounds);
    app.views.a = { target: t, rebuild: r };
  }
  return app.views.a;
}
const currentViews = () => (app.track === "b" ? app.views.b : app.views.a);
const afterRender = () => { const v = currentViews(); return v ? Promise.all([v.target.afterRender(), v.rebuild.afterRender()]) : Promise.resolve(); };

theme.listeners.add(() => {
  const v = currentViews();
  if (v) { v.target.requestRender(); v.rebuild.requestRender(); }
  drawCurve();
});

// ------------------------------------------------------------------ Track A scene
const geoCache = new WeakMap();
function voxGeo(src, which, grid, meta) {
  let m = geoCache.get(src);
  if (!m) { m = new Map(); geoCache.set(src, m); }
  let g = m.get(which);
  if (!g) { g = voxelSurface(grid, meta.shape, meta.origin, meta.pitch); m.set(which, g); }
  return g;
}

// Show voxel grid `grid` (decoded from payload object `src`, part `which`) as layer `name`.
function setVox(view, name, src, which, grid, meta, style = {}) {
  const tag = name + ":src", prev = view[tag];
  const same = prev ? src && prev[0] === src && prev[1] === which : !src;
  if (same) return;
  view[tag] = src ? [src, which] : null;
  if (!src || !grid) { view.clear(name); view.clear(name + "-edges"); return; }
  const g = voxGeo(src, which, grid, meta);
  view.set(name, { type: "surface", pos: g.pos, nrm: g.nrm, uv: g.uv, index: g.index, color: style.color,
    alpha: style.alpha ?? 1, edgeDark: style.edgeDark ?? 0.045, order: style.order || 0, spec: style.spec });
  if (style.edges) view.set(name + "-edges", { type: "lines", pos: g.edges, color: "edge", alpha: style.edgeAlpha ?? 0.55, mode: "depth" });
  else view.clear(name + "-edges");
}

function setMesh(view, name, geo, color) {
  view.set(name, { type: "surface", pos: geo.pos, nrm: geo.nrm, color, alpha: 1, spec: 0.14 });
  view.set(name + "-edges", { type: "lines", pos: geo.edges, color: "edge", alpha: 0.85, mode: "depth", width: 2 });
}

function setStatic(view, name, key, spec) {
  const tag = name + ":src";
  if (view[tag] === key) return;
  view[tag] = key;
  if (!spec) view.clear(name); else view.set(name, spec);
}

function prepareA(built) {
  const st = (built.start && built.start.data) || {};
  const target = decodeVoxels(st.target);
  const tmesh = decodeMesh(st.target_mesh);
  const fmesh = built.end ? decodeMesh(built.end.data.final_mesh) : null;
  let bounds = tmesh ? meshBounds(tmesh.vertices) : target ? occupiedBounds(target.grid, target.shape, target.origin, target.pitch)
    : fmesh ? meshBounds(fmesh.vertices) : null;
  const meta = target || built.frames.map((f) => decodeVoxels(f.state)).find(Boolean);
  if (!bounds && meta) {
    const o = meta.origin, p = meta.pitch, s = meta.shape;
    bounds = [o[0], o[1], o[2], o[0] + s[0] * p, o[1] + s[1] * p, o[2] + s[2] * p];
  }
  if (!bounds) bounds = [-50, -50, -50, 50, 50, 50];
  const ctx = { st, target, meta, tmesh, fmesh, bounds, grid: groundGrid(bounds) };
  ctx.targetGeo = tmesh ? meshGeometry(tmesh.vertices, tmesh.faces) : null;
  ctx.finalGeo = fmesh ? meshGeometry(fmesh.vertices, fmesh.faces) : null;
  ctx.ghostEdges = ctx.targetGeo ? ctx.targetGeo.edges : target ? voxGeo(st.target, "grid", target.grid, target).edges : null;
  return ctx;
}

function installA(views) {
  const A = app.a;
  for (const v of [views.target, views.rebuild]) {
    v.clearAll();
    for (const k of Object.keys(v)) if (k.endsWith(":src")) delete v[k];
    v.set("grid-minor", { type: "lines", pos: A.grid.minor, color: "gridMinor", mode: "grid", fade: { center: A.grid.center, radius: A.grid.radius } });
    v.set("grid-major", { type: "lines", pos: A.grid.major, color: "gridMajor", mode: "grid", fade: { center: A.grid.center, radius: A.grid.radius } });
  }
  if (A.targetGeo) setMesh(views.target, "target", A.targetGeo, "target");
  else if (A.target) setVox(views.target, "target", A.st.target, "grid", A.target.grid, A.target, { color: "target", edges: true });
  if (A.ghostEdges) views.rebuild.set("ghost", { type: "lines", pos: A.ghostEdges, color: "edge", alpha: 0.16, mode: "depth" });
  app.cam.fit(A.bounds);
}

function regionBoxes(regions) {
  const boxes = [];
  for (const r of regions || []) {
    const b = regionBox(r);
    if (b) boxes.push(b);
    if (boxes.length >= MAX_REGION_BOXES) break;
  }
  if (!boxes.length) return null;
  const out = new Float32Array(boxes.length * 72);
  boxes.forEach((b, i) => out.set(boxLines(b), i * 72));
  return out;
}

function outlines(actions, span = app.a.bounds) {
  const parts = actions.map((a) => actionOutline(a, span)).filter(Boolean);
  if (!parts.length) return null;
  const n = parts.reduce((s, p) => s + p.length, 0), out = new Float32Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function renderA(f, phase) {
  const views = app.views.a, A = app.a, R = views.rebuild, T = views.target;
  let state = f.state, error = f.error, showErr = true, scan = null, cand = null, chosen = null, final = false;
  if (f.kind === "step") {
    if (phase < 3) { state = f.before.state; error = f.before.error; }
    else if (phase === 3) { state = f.applied ? f.applied.state : f.state; showErr = false; }
    if (phase === 0 && f.scan) scan = f.scan.regions;
    if (phase === 1) cand = f.candidates.slice(0, MAX_CANDIDATE_OUTLINES).map((c) => c.action);
    if ((phase === 2 || phase === 3) && f.chosen) chosen = [f.chosen.action];
  } else if (f.kind === "end" && A.finalGeo) {
    final = true;
  }
  if (app.editGeo && f.kind === "end") {
    for (const n of ["part", "missing", "extra"]) setVox(R, n, null, n, null, null);
    R.setVisible("final", false); R.setVisible("final-edges", false);
    if (R["edit:src"] !== app.editGeo) { R["edit:src"] = app.editGeo; setMesh(R, "edit", app.editGeo, "final"); }
    R.setVisible("edit", true); R.setVisible("edit-edges", true);
  } else if (app.edited && f.kind === "end") {
    const E = app.edited;
    setVox(R, "part", E.key, "grid", E.grid, A.meta, { color: "part", edges: true });
    setVox(R, "missing", E.key, "missing", E.missing, A.meta, { color: "missing", alpha: 0.32, order: 1, edgeDark: 0 });
    setVox(R, "extra", E.key, "extra", E.extra, A.meta, { color: "extra", alpha: 0.6, order: 2, edgeDark: 0 });
    R.setVisible("final", false); R.setVisible("final-edges", false);
  }
  if (!(app.editGeo && f.kind === "end")) { R.setVisible("edit", false); R.setVisible("edit-edges", false); }
  if (!(f.kind === "end" && (app.editGeo || app.edited))) {
    const sv = state ? decodeVoxels(state) : null;
    if (final) {
      setVox(R, "part", null, "grid", null, null);
      if (R["final:src"] !== A.finalGeo) { R["final:src"] = A.finalGeo; setMesh(R, "final", A.finalGeo, "final"); }
      R.setVisible("final", true); R.setVisible("final-edges", true);
    } else {
      setVox(R, "part", sv ? state : null, "grid", sv && sv.grid, sv, { color: "part", edges: true });
      R.setVisible("final", false); R.setVisible("final-edges", false);
    }
    const ev = showErr && error && !final ? decodeVoxels(error) : null;
    setVox(R, "missing", ev ? error : null, "missing", ev && ev.missing, ev, { color: "missing", alpha: 0.32, order: 1, edgeDark: 0 });
    setVox(R, "extra", ev ? error : null, "extra", ev && ev.extra, ev, { color: "extra", alpha: 0.6, order: 2, edgeDark: 0 });
  }
  const scanKey = scan ? f.scan : null;
  const sb = scan ? regionBoxes(scan) : null;
  setStatic(R, "scan", scanKey, sb && { type: "lines", pos: sb, color: "scan", alpha: 0.9, mode: "xray", order: 1, width: 2 });
  setStatic(T, "scan", scanKey, sb && { type: "lines", pos: sb, color: "scan", alpha: 0.9, mode: "xray", order: 1, width: 2 });
  const cKey = cand ? f.candidates : null;
  const co = cand ? outlines(cand) : null;
  setStatic(R, "cands", cKey, co && { type: "lines", pos: co, color: "scan", alpha: 0.8, mode: "xray", width: 2 });
  const chKey = chosen ? f.chosen : null;
  const cut = chosen && (chosen[0].op === "hole" || (chosen[0].params && chosen[0].params.mode === "cut"));
  const cho = chosen ? outlines(chosen) : null;
  setStatic(R, "chosen", chKey, cho && { type: "lines", pos: cho, color: cut ? "cut" : "accent", alpha: 1, mode: "xray", order: 2, width: 3 });
  const atEnd = f.kind === "end";
  const ux = atEnd ? unexplainedBoxes() : null;
  setStatic(R, "unexp-missing", ux ? ux.missing : null, ux && ux.missing && { type: "lines", pos: ux.missing, color: "missing", alpha: 0.95, mode: "xray", order: 2, width: 2 });
  setStatic(R, "unexp-extra", ux ? ux.extra : null, ux && ux.extra && { type: "lines", pos: ux.extra, color: "extra", alpha: 0.95, mode: "xray", order: 2, width: 2 });
  for (const k of KIND_ORDER) {  // residual kinds (contract K15): one colour per kind
    const pos = ux && ux.kinds ? ux.kinds[k] : null;
    setStatic(R, `unexp-kind-${k}`, pos, pos && { type: "lines", pos, color: REGION_KINDS[k].role, alpha: 0.95, mode: "xray", order: 2, width: 2 });
  }
  const hl = atEnd && app.highlight ? highlightOutline(app.highlight) : null;
  setStatic(R, "highlight", hl ? hl.key : null, hl && { type: "lines", pos: hl.pos, color: "accent", alpha: 1, mode: "xray", order: 3, width: 3 });
  R.setVisible("ghost", app.ghost);
  R.requestRender(); T.requestRender();
}

// `unexplained` regions of the summary (contract K6) as line boxes, cached per trace
// With `regions` (contract K15) the boxes are drawn in the colour of their kind; older traces
// carry `boxes` only (missing / extra).
function unexplainedBoxes() {
  const end = app.built.end ? app.built.end.data : null;
  const u = end && end.unexplained;
  if (!u) return null;
  if (app.a.unexp && app.a.unexp.src === u) return app.a.unexp;
  const lines = (bs) => {
    bs = bs.filter((b) => b && Array.isArray(b.min) && Array.isArray(b.max)).slice(0, MAX_REGION_BOXES);
    if (!bs.length) return null;
    const out = new Float32Array(bs.length * 72);
    bs.forEach((b, i) => out.set(boxLines([...b.min, ...b.max]), i * 72));
    return out;
  };
  const regions = residualRegions(u, MAX_REGION_BOXES);
  const boxes = Array.isArray(u.boxes) ? u.boxes : [];
  let res = { src: u, missing: null, extra: null, kinds: null };
  if (regions.length) {
    res.kinds = {};
    for (const k of KIND_ORDER) res.kinds[k] = lines(regions.filter((r) => r.kind === k));
  } else if (boxes.length) {
    res.missing = lines(boxes.filter((b) => b && b.kind === "missing"));
    res.extra = lines(boxes.filter((b) => b && b.kind === "extra"));
  } else res = null;
  app.a.unexp = res;
  return res;
}

// outline of the operations a parameter drives, in the program shown now (edited or recovered)
function highlightOutline(name) {
  const pt = app.pt;
  if (!pt) return null;
  const steps = pt.driven.get(name) || [];
  const prog = (pt.preview && pt.preview.program) || app.built.end.data.program || [];
  const acts = steps.map((i) => prog[i]).filter(Boolean);
  const pos = acts.length ? outlines(acts, (app.editGeo && app.editBounds) || app.a.bounds) : null;
  return pos ? { key: `${name}:${pt.count}`, pos } : null;
}

// ------------------------------------------------------------------ Track B scene
async function prepareB(built) {
  const st = (built.start && built.start.data) || {};
  const cfg = st.config || {};
  const pending = [st.target, ...built.frames.map((f) => f.error), ...built.frames.map((f) => f.before && f.before.error)];
  const bitmaps = new Map();
  await Promise.all(pending.filter((p) => p && p.kind === "image").map(async (p) => { bitmaps.set(p, await decodeImage(p)); }));
  let extent = null;
  const s = cfg.mm_per_px, wp = cfg.work_px;
  if (typeof s === "number" && Array.isArray(wp) && wp.length === 2) extent = [0, 0, wp[0] * s, wp[1] * s];
  if (!extent) {
    const withBounds = built.frames.find((f) => f.state && Array.isArray(f.state.bounds));
    if (withBounds) extent = withBounds.state.bounds.slice(0, 4);
  }
  if (!extent && st.target && st.target.w) extent = [0, 0, st.target.w, st.target.h];
  if (!extent) extent = [0, 0, 100, 100];
  return { st, bitmaps, extent, target: bitmaps.get(st.target) || null };
}

const ents = (state) => (state && state.kind === "entities2d" && Array.isArray(state.entities) ? state.entities : []);
const GEOMETRIC = new Set(["line", "arc", "circle"]);

function renderB(f, phase) {
  const B = app.b, views = app.views.b;
  let state = f.state, error = f.error, boxes = [], ghosts = [], highlight = [];
  if (f.kind === "step") {
    if (phase < 3) { state = f.before.state; error = f.before.error; }
    else if (phase === 3 && f.applied) state = f.applied.state;
    if (phase === 0 && f.scan) boxes = f.scan.regions.map((r) => r.bbox).filter((b) => Array.isArray(b) && b.length === 4);
    if (phase === 1) ghosts = f.candidates.slice(0, 12).map((c) => c.action).filter((a) => a && GEOMETRIC.has(a.op));
    if (phase === 2 && f.chosen && GEOMETRIC.has(f.chosen.action.op)) ghosts = [f.chosen.action];
  }
  const list = ents(state);
  if (f.kind === "step" && phase >= 3) {
    const old = new Set(ents(f.before.state).map((e) => JSON.stringify(e)));
    highlight = list.filter((e) => !old.has(JSON.stringify(e)));
  }
  views.target.set({ extent: B.extent, image: B.target, boxes });
  views.rebuild.set({ extent: B.extent, errorMap: B.bitmaps.get(error) || null, entities: list, highlight, ghosts, boxes });
}

// ------------------------------------------------------------------ timeline and playback
function buildTimeline() {
  let t = 0;
  app.timeline = app.frames.map((f) => {
    const dur = DUR[f.kind] || DUR.step;
    const e = { start: t, dur, kind: f.kind, step: f.step };
    t += dur;
    return e;
  });
  app.total = t;
}

function position(t) {
  const tl = app.timeline;
  if (!tl.length) return [0, 4];
  t = Math.max(0, Math.min(app.total, t));
  let i = tl.findIndex((e) => t < e.start + e.dur);
  if (i < 0) i = tl.length - 1;
  const frac = (t - tl[i].start) / tl[i].dur;
  if (app.frames[i].kind !== "step") return [i, 4];
  let p = 0;
  while (p < 4 && frac >= PHASE_EDGES[p + 1]) p++;
  return [i, p];
}

function show(i, phase, force = false) {
  if (!app.frames.length) return;
  i = Math.max(0, Math.min(app.frames.length - 1, i));
  const f = app.frames[i];
  if (f.kind !== "step") phase = 4;
  const key = `${i}:${phase}`;
  app.idx = i; app.phase = phase;
  if (key === app.shownKey && !force) { updateRealtime(); return; }
  app.shownKey = key;
  if (app.track === "b") renderB(f, phase); else renderA(f, phase);
  updatePanels(f, phase);
}

function goto(i) {
  pause();
  i = Math.max(0, Math.min(app.frames.length - 1, i | 0));
  const e = app.timeline[i];
  if (e) app.time = e.start + e.dur * 0.999;
  show(i, 4);
  return afterRender();
}

function seek(t) {
  app.time = Math.max(0, Math.min(app.total, t));
  const [i, p] = position(app.time);
  show(i, p);
  return afterRender();
}

let lastTick = 0;
function tick(now) {
  if (!app.playing) return;
  const dt = Math.min(0.1, (now - lastTick) / 1000);
  lastTick = now;
  app.time += dt * app.speed;
  if (app.time >= app.total) { app.time = app.total; seek(app.total); pause(); return; }
  const [i, p] = position(app.time);
  show(i, p);
  requestAnimationFrame(tick);
}

function play() {
  if (!app.frames.length || app.playing) return;
  if (app.time >= app.total - 1e-6) app.time = 0;
  app.playing = true;
  document.body.classList.add("playing");
  $("play").setAttribute("aria-label", "Pause");
  lastTick = performance.now();
  requestAnimationFrame(tick);
}

function pause() {
  app.playing = false;
  document.body.classList.remove("playing");
  $("play").setAttribute("aria-label", "Play");
}

// ------------------------------------------------------------------ panels
function metricAt(f, phase) {
  if (f.kind === "step" && phase < 4) return f.before.metrics;
  return f.metrics;
}

function updatePanels(f, phase) {
  const i = app.idx;
  $("slider").value = String(i);
  const nSteps = app.frames.filter((x) => x.kind === "step").length;
  $("frame-label").textContent = f.kind === "start" ? `start  ·  ${plural(nSteps, "step")}` : f.kind === "end" ? "final" : `step ${f.step + 1} of ${nSteps}`;
  const [mname, mval] = primaryOf(metricAt(f, phase));
  $("metric-name").textContent = metricLabel(mname);
  $("metric-value").textContent = fmtMetric(mval);
  const dEl = $("metric-delta");
  const d = f.kind === "step" && phase === 4 && f.verify && f.verify.delta ? f.verify.delta[app.metricName] : null;
  dEl.textContent = typeof d === "number" && !f.reverted ? `${d >= 0 ? "+" : ""}${d.toFixed(4)}` : f.reverted && phase === 4 ? "reverted" : "";
  dEl.classList.toggle("neg", (typeof d === "number" && d < 0) || (!!f.reverted && phase === 4));
  const ph = $("phases");
  ph.classList.toggle("idle", f.kind !== "step");
  for (const li of ph.children) {
    const p = Number(li.dataset.p);
    li.classList.toggle("on", f.kind === "step" && p === phase);
    li.classList.toggle("done", f.kind === "step" && p < phase);
  }
  updateBadge(f, phase);
  updateFeed(i, phase);
  $("summary").hidden = f.kind !== "end";
  $("program").hidden = !(f.kind === "end" && app.built.end);
  $("result").hidden = !(f.kind === "end" && $("result").dataset.has);
  document.querySelector(".side").classList.toggle("at-end", f.kind === "end" && !!app.built.end);
  drawCurve();
  updateRealtime();
}

function updateBadge(f, phase) {
  const el = $("badge");
  const [mname, mval] = primaryOf(metricAt(f, phase));
  let html = "", cls = "";
  if (f.kind === "start") html = `<span class="k">start</span>  ${esc(metricLabel(mname))} ${fmtMetric(mval)}`;
  else if (f.kind === "end") {
    const st = statusOf(app.built.end.data);
    html = app.editGeo && app.editVolume !== null ? `<span class="k">edited part (exact)</span>  volume ${fmtNum(app.editVolume, 1)} mm³`
      : app.edited ? `<span class="k">edited program</span>  voxel IoU ${fmtMetric(app.edited.iou)}`
      : `<span class="k">${app.a && app.a.finalGeo ? "result (model.stl)" : "final"}</span>  ${esc(st)}  ${esc(metricLabel(mname))} ${fmtMetric(mval)}`;
    cls = "final";
  } else {
    const s = `<span class="k">step ${f.step + 1}</span>  `;
    if (phase === 0) html = s + (f.scan ? `scan: ${plural(f.scan.regions.length, "region")}, ${plural(f.features.length, "feature")}` : "observe");
    else if (phase === 1) html = s + `${plural(f.candidates.length, "candidate")} scored in ${ms(f.candidatesMs, 2)} ms`;
    else if (phase === 2) html = s + esc(f.label || "chosen");
    else if (phase === 3) html = s + (f.applied ? `applied in ${ms(f.applied.ms, 2)} ms` : f.stop ? "stop" : "not executed");
    else if (f.reverted) { html = s + `reverted: ${esc(f.reverted.reason || "")}`; cls = "reverted"; }
    else html = s + `${esc(metricLabel(mname))} ${fmtMetric(mval)}`;
  }
  el.innerHTML = html;
  el.className = "badge " + cls;
  el.hidden = !html;
}

const OP_ICONS = {
  extrude: '<path d="M4 15l8 4 8-4M4 15V9l8-4 8 4v6M12 19v-6M4 9l8 4 8-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>',
  hole: '<ellipse cx="12" cy="7" rx="6" ry="2.6" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M6 7v9c0 1.4 2.7 2.6 6 2.6s6-1.2 6-2.6V7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="2 2"/>',
  fillet: '<path d="M5 19V11a6 6 0 0 1 6-6h8" fill="none" stroke="currentColor" stroke-width="1.6"/>',
  revolve: '<path d="M12 3v18" stroke="currentColor" stroke-width="1.2" stroke-dasharray="2 2"/><path d="M12 5l6 10H6z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><ellipse cx="12" cy="15" rx="6" ry="2.4" fill="none" stroke="currentColor" stroke-width="1.6"/>',
  line: '<path d="M5 18L19 6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="5" cy="18" r="1.8" fill="currentColor"/><circle cx="19" cy="6" r="1.8" fill="currentColor"/>',
  arc: '<path d="M5 18A12 12 0 0 1 18 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>',
  circle: '<circle cx="12" cy="12" r="7" fill="none" stroke="currentColor" stroke-width="1.8"/>',
  stop: '<rect x="7" y="7" width="10" height="10" rx="1.5" fill="currentColor"/>',
  other: '<path d="M7 12l3 3 7-7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>',
};

function stepCard(fi) {
  const f = app.frames[fi];
  const card = document.createElement("div");
  card.className = "card step" + (f.reverted ? " reverted" : "");
  card.dataset.frame = String(fi);
  const a = f.chosen ? f.chosen.action : null;
  const icon = OP_ICONS[a && a.op] || OP_ICONS.other;
  const tags = (f.reverted ? '<span class="tag rev">reverted</span>' : "") + (f.fallback ? '<span class="tag fb">fallback</span>' : "");
  const params = keyParams(a).map(([k, v]) => `${esc(k)} <b>${esc(v)}</b>`).join("  ");
  const conf = Math.max(0, Math.min(1, (f.chosen && f.chosen.confidence) || 0));
  card.innerHTML =
    `<div class="row1"><span class="num">${String(f.step + 1).padStart(2, "0")}</span>` +
    `<svg class="icon" viewBox="0 0 24 24">${icon}</svg><span class="label">${esc(f.label || (a ? actionLabel(a) : "step"))}</span>${tags}</div>` +
    (params ? `<div class="params">${params}</div>` : "") +
    `<div class="dyn"></div>` +
    `<div class="row3"><span class="conf" title="confidence ${conf.toFixed(2)}"><i style="width:${(conf * 100).toFixed(0)}%"></i></span>` +
    `<span class="times">decide ${ms(f.chosen && f.chosen.ms, 1)} ms  exec ${ms(f.applied && f.applied.ms, 1)} ms</span>` +
    `<span class="dm"></span></div>`;
  card.addEventListener("click", () => goto(fi));
  return card;
}

function updateFeed(i, phase) {
  const feed = $("feed");
  const want = app.frames.map((f, k) => (f.kind === "step" && (k < i || (k === i))) ? k : -1).filter((k) => k >= 0);
  const have = new Map([...feed.children].map((c) => [Number(c.dataset.frame), c]));
  for (const [k, c] of have) if (!want.includes(k)) c.remove();
  for (const k of want) {
    if (have.has(k)) continue;
    const card = stepCard(k);
    if (app.playing) card.classList.add("enter");
    feed.appendChild(card);
  }
  for (const c of feed.children) {
    const k = Number(c.dataset.frame), f = app.frames[k];
    const active = k === i;
    const p = active ? phase : 4;
    c.classList.toggle("active", active && app.frames[i].kind === "step");
    const dyn = c.querySelector(".dyn");
    let html = "";
    if (active && p === 0 && f.scan) html = `<div class="scanline">scan <b>${f.scan.regions.length}</b> regions, <b>${f.features.length}</b> features in ${ms(f.scan.ms, 1)} ms</div>`;
    else if (active && (p === 1 || p === 2) && f.candidates.length) {
      const top = f.candidates.slice(0, 4);
      const smax = Math.max(...top.map((c) => (typeof c.score === "number" ? c.score : 0)), 1e-9);
      const chosenKey = f.chosen ? JSON.stringify(f.chosen.action) : "";
      html = '<ul class="cands">' + top.map((c) => {
        const isC = p === 2 && JSON.stringify(c.action) === chosenKey;
        const w = Math.max(4, (100 * (c.score || 0)) / smax);
        return `<li class="${isC ? "chosen" : ""}"><span>${esc(actionLabel(c.action))}</span><i style="width:${w.toFixed(0)}%"></i></li>`;
      }).join("") + (f.candidates.length > 4 ? `<li><span>+ ${f.candidates.length - 4} more</span></li>` : "") + "</ul>";
    }
    if (dyn.dataset.html !== html) { dyn.innerHTML = html; dyn.dataset.html = html; }
    const dm = c.querySelector(".dm");
    const d = f.verify && f.verify.delta ? f.verify.delta[app.metricName] : null;
    const showD = p === 4 && typeof d === "number";
    dm.textContent = showD ? (f.reverted ? `Δ ${d.toFixed(4)}` : `Δ ${d >= 0 ? "+" : ""}${d.toFixed(4)}`) : f.stop && p === 4 ? "stop" : "";
    dm.className = "dm" + (showD && d < 0 ? " neg" : showD && Math.abs(d) < 5e-5 ? " zero" : "");
  }
  const active = feed.querySelector(".step.active") || feed.lastElementChild;
  if (active) {
    const top = active.offsetTop - feed.offsetTop, bottom = top + active.offsetHeight;
    if (bottom > feed.scrollTop + feed.clientHeight) feed.scrollTop = bottom - feed.clientHeight;
    else if (top < feed.scrollTop) feed.scrollTop = top;
  }
}

function drawCurve() {
  const c = $("curve");
  if (!c || !app.frames.length) return;
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const css = getComputedStyle(document.documentElement);
  const line = css.getPropertyValue("--line").trim(), dim = css.getPropertyValue("--faint").trim();
  const acc = css.getPropertyValue("--accent").trim(), miss = css.getPropertyValue("--miss").trim();
  const n = app.frames.length;
  const vals = app.frames.map((f) => primaryOf(f.metrics)[1]);
  const finite = vals.filter((v) => typeof v === "number");
  let lo = Math.min(0, ...finite), hi = Math.max(1, ...finite);
  const L = 30, Rr = 8, T = 6, Bm = 14;
  const X = (k) => L + (n > 1 ? (k / (n - 1)) * (W - L - Rr) : 0), Y = (v) => T + (1 - (v - lo) / (hi - lo || 1)) * (H - T - Bm);
  ctx.font = "10px " + css.getPropertyValue("--mono");
  ctx.fillStyle = dim; ctx.strokeStyle = line; ctx.lineWidth = 1;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const g of [0, 0.5, 1]) {
    const y = Math.round(Y(lo + g * (hi - lo))) + 0.5;
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - Rr, y); ctx.stroke();
    ctx.fillText((lo + g * (hi - lo)).toFixed(1), L - 5, y);
  }
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText("steps →", L, H - 2);
  const upto = app.idx + (app.frames[app.idx].kind === "step" && app.phase < 4 ? -1 : 0);
  const pts = [];
  for (let k = 0; k <= Math.min(upto, n - 1); k++) if (typeof vals[k] === "number") pts.push([X(k), Y(vals[k]), app.frames[k].reverted]);
  if (pts.length) {
    const grad = ctx.createLinearGradient(0, T, 0, H - Bm);
    grad.addColorStop(0, acc + "55"); grad.addColorStop(1, acc + "00");
    ctx.beginPath(); ctx.moveTo(pts[0][0], Y(lo));
    for (const [x, y] of pts) ctx.lineTo(x, y);
    ctx.lineTo(pts[pts.length - 1][0], Y(lo)); ctx.closePath();
    ctx.fillStyle = grad; ctx.fill();
    ctx.beginPath();
    pts.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.strokeStyle = acc; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
    for (const [x, y, rev] of pts) {
      if (!rev) continue;
      ctx.fillStyle = miss; ctx.beginPath(); ctx.arc(x, y, 3, 0, 2 * Math.PI); ctx.fill();
    }
    const [x, y] = pts[pts.length - 1];
    ctx.fillStyle = acc; ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = css.getPropertyValue("--panel").trim(); ctx.lineWidth = 1.5; ctx.stroke();
  }
}

function setupTiming() {
  const t = app.timing;
  const parts = [["observe", t.observe], ["decide", t.decide], ["exec", t.exec], ["verify", t.verify]];
  const total = parts.reduce((s, [, v]) => s + (v || 0), 0);
  $("tbar").innerHTML = total > 0 ? parts.map(([k, v]) => `<i class="${k}" style="flex:${Math.max(v || 0, total * 0.004)}" title="${k} ${ms(v, 2)} ms"></i>`).join("") : "";
  $("tlegend").innerHTML = parts.map(([k, v]) => `<span class="tl"><i class="${k}"></i>${k} <b>${ms(v, 1)}</b></span>`).join("") +
    `<span class="tl total">${t.loop !== null ? `loop <b>${ms(t.loop, 1)}</b> ms` : "ms"}</span>`;
}

function stepShownSeconds() {
  return app.timeline.filter((e) => e.kind === "step").reduce((s, e) => s + e.dur, 0) / app.speed;
}

function realAt() {
  const fr = app.frames, i = app.idx, f = fr[i];
  const base = fr[0].t;
  if (f.kind === "start") return 0;
  if (f.kind === "end") return app.timing.stepsWall;
  const prev = fr[i - 1] ? fr[i - 1].t : base;
  const e = app.timeline[i];
  const frac = app.playing || app.phase < 4 ? Math.max(0, Math.min(1, (app.time - e.start) / e.dur)) : 1;
  return Math.max(0, prev - base + (f.t - prev) * frac);
}

function updateRealtime() {
  if (!app.frames.length) { $("realtime").textContent = ""; return; }
  const wall = app.timing.stepsWall;
  const slow = wall > 0 ? (stepShownSeconds() * 1000) / wall : null;
  $("realtime").innerHTML = `real time <b>${ms(realAt(), 1)} ms</b> of ${ms(wall, 1)} ms` +
    (slow ? `, shown ${slow >= 10 ? Math.round(slow) : slow.toFixed(1)}x slower` : "");
}

function setupHeader() {
  const st = (app.built.start && app.built.start.data) || {};
  const inp = st.input || {};
  let name = inp.path ? basename(inp.path) : inp.family ? `${inp.family} (generated, seed ${inp.seed ?? "?"})` : app.name;
  if (app.name && app.name !== "trace.jsonl" && !inp.path) name = `${name}  ·  ${app.name}`;
  $("run-name").textContent = name;
  $("run-name").title = app.name;
  const chip = (id, text) => { const el = $(id); el.textContent = text || ""; el.hidden = !text; };
  chip("run-track", app.track === "b" ? "Track B  sketch → DXF" : "Track A  mesh → CAD");
  let size = "";
  const tm = st.target_mesh;
  const tris = inp.triangles ?? inp.n_faces ?? (tm && tm.n_faces);
  if (typeof tris === "number") size = `${thousands(tris)} triangles`;
  else if (inp.w && inp.h) size = `${inp.w} × ${inp.h} px`;
  else if (st.target && st.target.shape) size = `voxels ${st.target.shape.join("×")}`;
  chip("run-size", size);
  chip("run-policy", st.policy ? `policy ${st.policy}` : "");
  const end = app.built.end ? app.built.end.data : null;
  chip("run-status", end ? statusOf(end) : "incomplete");
  $("run-status").className = "chip status " + (end ? statusClass(statusOf(end)) : "");
  $("run-status").title = end && end.summary_status && end.summary_status !== end.status ? `loop status: ${end.status}` : "";
  let sub = "";
  if (app.track === "b") sub = st.target ? `sketch ${st.target.w}×${st.target.h} px` + (st.config && st.config.mm_per_px ? `, ${st.config.mm_per_px.toFixed(3)} mm/px` : "") : "";
  else if (app.a.tmesh) sub = `input mesh, ${thousands(app.a.tmesh.nFaces)} triangles`;
  else if (app.a.target) sub = `voxel target ${app.a.target.shape.join("×")}, pitch ${app.a.target.pitch.toFixed(2)} mm, ${thousands(app.a.target.count)} voxels`;
  $("target-sub").textContent = sub;
  const sw = (cls, text) => `<span><i class="sw ${cls}"></i>${text}</span>`;
  $("legend").innerHTML = app.track === "b"
    ? sw("miss", "missing ink") + sw("extra", "extra") + sw("chosen", "new entity")
    : sw("part", "part") + sw("miss", "missing") + sw("extra", "extra") + sw("scan", "scan region");
}

// summary.json's status (decided after the exact check, contract K14) wins over the loop's own word
const statusOf = (end) => (end && typeof end.summary_status === "string" ? end.summary_status : end ? end.status : "");

function setupSummary() {
  const end = app.built.end ? app.built.end.data : null;
  const el = $("summary");
  if (!end) { el.innerHTML = ""; return; }
  const [mname, mval] = primaryOf(end.metrics);
  const t = app.timing;
  const exact = typeof end.exact_iou === "number";
  const label = exact && mname === "iou" ? "loop's voxel IoU" : metricLabel(mname);
  el.innerHTML = (exact ? `<b>exact IoU ${fmtMetric(end.exact_iou)}</b>  ·  ${esc(label)} ${fmtMetric(mval)}`
    : `<b>${esc(label)} ${fmtMetric(mval)}</b>`) + `  ·  ${plural(end.steps ?? 0, "step")}  ·  ` +
    `real time <b>${ms(t.loop ?? t.stepsWall, 1)} ms</b>` +
    (t.run > 0 ? `<div class="sub">decision loop only; the whole run incl. loading and export took ${ms(t.run, 0)} ms</div>` : "");
}

// ------------------------------------------------------------------ result card (exact IoU, status, cleanliness, clean-up, unexplained)
const fmtBox = (b) => {
  const d = [0, 1, 2].map((k) => b.max[k] - b.min[k]), c = [0, 1, 2].map((k) => (b.max[k] + b.min[k]) / 2);
  return `${d.map((x) => fmtNum(x, 1)).join(" × ")} mm at (${c.map((x) => fmtNum(x, 1)).join(", ")})`;
};

function setupResult() {
  const el = $("result");
  const end = app.built.end ? app.built.end.data : null;
  if (!end || app.track !== "a") { el.innerHTML = ""; el.dataset.has = ""; return; }
  const rows = [];
  const [mname, mval] = primaryOf(end.metrics);
  if (typeof end.exact_iou === "number") {
    rows.push(`<div class="rrow"><span class="k">exact IoU</span><b id="exact-iou">${fmtMetric(end.exact_iou)}</b>` +
      (mname === "iou" ? `<span class="k">loop's voxel IoU</span><span>${fmtMetric(mval)}</span>` : "") + "</div>");
  }
  const notice = budgetNotice(end.budget);
  if (notice) rows.unshift(`<div class="notice" id="budget-notice">${esc(notice)}</div>`);
  if (end.summary_status) {
    rows.push(`<div class="rrow"><span class="k">status</span><b class="st ${statusClass(end.summary_status)}">${esc(end.summary_status)}</b>` +
      (end.status && end.status !== end.summary_status ? `<span class="k">loop said ${esc(end.status)}</span>` : "") + "</div>");
  }
  if (typeof end.exact_iou_converted === "number") {
    rows.push(`<div class="rrow"><span class="k">exact IoU, converted bodies only</span><span>${fmtMetric(end.exact_iou_converted)}</span></div>`);
  }
  const bi = bodiesInfo(end.bodies);
  if (bi && (bi.n > 1 || bi.partial || bi.dropped)) {
    let h = `<div class="rrow" id="bodies-line"><span class="k">bodies</span><b>${esc(bi.line)}</b>` +
      (bi.notes.length ? `<span class="k">${esc(bi.notes.join(", "))}</span>` : "") + "</div>";
    if (bi.list.length > 1) {
      h += `<ul class="rlist" id="bodies-list">` + bi.list.map((b) => `<li class="${b.converted ? "" : "left"}">body ${b.i + 1}` +
        (b.volume !== null ? `, ${fmtNum(b.volume, 1)} mm³` : "") + (b.triangles !== null ? `, ${thousands(b.triangles)} triangles` : "") +
        (b.converted ? "" : ", left out") + "</li>").join("") + (bi.more ? `<li>+ ${bi.more} more</li>` : "") + "</ul>";
    }
    rows.push(h);
  }
  const cl = cleanlinessLine(end.cleanliness);
  if (cl) rows.push(`<div class="rrow clean-line ${end.cleanliness.clean ? "ok" : "bad"}" id="clean-line">${esc(cl)}</div>`);
  const cu = end.cleanup;
  if (cu && typeof cu === "object") {
    const before = cu.ops_before ?? (Array.isArray(cu.program_before) ? cu.program_before.length : null);
    const after = cu.ops_after ?? (Array.isArray(end.program) ? end.program.length : null);
    const removed = Array.isArray(cu.removed_small) ? cu.removed_small : [];
    let h = `<div class="rrow"><span class="k">clean-up</span>${before ?? "?"} → <b>${after ?? "?"}</b> operations`;
    if (typeof cu.iou_before === "number" && typeof cu.iou_after === "number") h += `<span class="k">IoU ${fmtMetric(cu.iou_before)} → ${fmtMetric(cu.iou_after)}</span>`;
    h += "</div>";
    if (removed.length) {
      h += `<ul class="rlist">` + removed.slice(0, 12).map((r) => `<li>removed ${esc(r.label || `op ${(r.op ?? 0) + 1}`)}` +
        (typeof r.volume_mm3 === "number" ? `, ${fmtNum(r.volume_mm3, 2)} mm³` : "") + "</li>").join("") +
        (removed.length > 12 ? `<li>+ ${removed.length - 12} more</li>` : "") + "</ul>";
    }
    rows.push(h);
  }
  const u = end.unexplained;
  const regions = residualRegions(u, MAX_REGION_BOXES);
  if (regions.length) {
    const fr = (x) => (typeof x === "number" ? `${(100 * x).toFixed(1)}%` : "-");
    const totals = kindTotals(regions);
    let h = `<div class="rrow"><span class="k">unexplained</span>${plural(regions.length, "region")}` +
      (u && (typeof u.missing_frac === "number" || typeof u.extra_frac === "number") ? `<span class="k">missing ${fr(u.missing_frac)}, extra ${fr(u.extra_frac)}</span>` : "") + "</div>";
    h += `<div class="kinds" id="unexplained-kinds">` + totals.map((t) => `<span data-kind="${t.kind}" title="${esc(REGION_KINDS[t.kind].hint)}">` +
      `<i class="sw kind kind-${t.kind}"></i>${esc(t.label)} ${t.frac ? fr(t.frac) : plural(t.n, "region")}</span>`).join("") + "</div>";
    h += `<ul class="rlist" id="unexplained-list">` + regions.map((r) => `<li data-kind="${r.kind}" title="${esc(r.hint)}">` +
      `<i class="sw kind kind-${r.kind}"></i><b>${esc(r.label)}</b>` + (r.sign ? ` <span class="sign">${r.sign}</span>` : "") +
      (r.min && r.max ? ` ${fmtBox(r)}` : "") + (r.volume !== null ? `, ${fmtNum(r.volume, 1)} mm³` : "") +
      (r.frac !== null ? ` (${fr(r.frac)})` : "") + "</li>").join("") + "</ul>";
    rows.push(h);
  } else if (u && Array.isArray(u.boxes)) {
    const fr = (x) => (typeof x === "number" ? `${(100 * x).toFixed(1)}%` : "-");
    let h = `<div class="rrow"><span class="k">unexplained</span>${plural(u.boxes.length, "region")}` +
      `<span class="k">missing ${fr(u.missing_frac)}, extra ${fr(u.extra_frac)}</span></div>`;
    if (u.boxes.length) {
      h += `<ul class="rlist" id="unexplained-list">` + u.boxes.slice(0, MAX_REGION_BOXES).map((b) =>
        `<li><i class="sw ${b.kind === "extra" ? "extra" : "miss"}"></i>${esc(b.kind)} ${Array.isArray(b.min) && Array.isArray(b.max) ? fmtBox(b) : ""}` +
        (typeof b.volume_mm3 === "number" ? `, ${fmtNum(b.volume_mm3, 1)} mm³` : "") + "</li>").join("") + "</ul>";
    }
    rows.push(h);
  }
  el.innerHTML = rows.length ? `<h3>Result</h3>${rows.join("")}` : "";
  el.dataset.has = rows.length ? "1" : "";
}

// ------------------------------------------------------------------ final program, parameters, editing, outputs
function numInput(ai, path, v) {
  const w = Math.max(4, String(Number(v)).length + 2.5);
  return `<input type="number" step="0.1" value="${Number(v)}" style="width:${w}ch" data-a="${ai}" data-path="${esc(path)}" aria-label="${esc(path)}">`;
}

const EMPTY_GEO = { pos: new Float32Array(0), nrm: new Float32Array(0), edges: new Float32Array(0) };
const canEdit = () => app.server && !app.embedded && app.track === "a";

function initParams(table, source) {
  if (!table) { app.pt = null; return; }
  const values = recoveredValues(table);
  app.pt = { table, source, driven: drivenSteps(table), recovered: { ...values }, values, preview: null, count: 0,
    inflight: false, pending: false, seq: 0, last: null, timer: null, cleanTimer: null, errors: 0, times: [], parts: [], checks: 0 };
}

function paramRows(editable) {
  const pt = app.pt;
  return pt.table.params.map((p) => {
    const n = (pt.driven.get(p.name) || []).length;
    const badge = p.shared || n > 1 ? `<span class="tag drives" title="operations ${(pt.driven.get(p.name) || []).map((i) => i + 1).join(", ")}">drives ${plural(n, "feature")}</span>` : "";
    const unlink = editable && app.features.unlink && p.shared && n > 1
      ? `<button class="unlink" type="button" data-unlink="${esc(p.name)}" title="give each of the ${n} features its own parameter">unlink</button>` : "";
    const v = pt.values[p.name];
    let ctl;
    if (editable) {
      const [lo, hi] = sliderRange(p);
      ctl = `<input type="range" min="${lo}" max="${hi}" step="any" value="${v}" aria-label="${esc(p.label || p.name)} slider">` +
        `<input type="number" step="0.1" value="${+v.toFixed(4)}" aria-label="${esc(p.label || p.name)}">`;
    } else ctl = `<span class="pv">${esc(fmtNum(v, 4))}</span>`;
    const lim = typeof p.min === "number" && typeof p.max === "number" ? `${fmtNum(p.min, 2)} to ${fmtNum(p.max, 2)} ${p.unit || ""}` : "";
    return `<div class="prow" data-name="${esc(p.name)}" title="${esc(p.name)}${lim ? `: ${esc(lim)}` : ""}">` +
      `<div class="pl"><span class="plabel">${esc(p.label || p.name)}</span>${badge}${unlink}</div>` +
      `<div class="pc">${ctl}<span class="unit">${esc(p.unit || "")}</span></div></div>`;
  }).join("");
}

function setupProgram() {
  const el = $("program");
  const end = app.built.end ? app.built.end.data : null;
  if (!end) { el.innerHTML = ""; return; }
  const prog = Array.isArray(end.program) ? end.program : [];
  const editable = canEdit() && app.a && (app.a.meta || app.features.mesh);
  const pEditable = canEdit() && app.pt;
  const item = (a, ai) => {
    const p = a.params || {};
    const bits = [`<span class="n">${ai + 1}</span><span class="op">${esc(a.op)}</span>`];
    const field = (k, v, path) => {
      if (typeof v === "number") bits.push(`<span class="f"><span class="k">${esc(k)}</span>${editable ? numInput(ai, path, v) : `<span class="v">${esc(+v.toFixed(3))}</span>`}</span>`);
      else if (typeof v === "string") bits.push(`<span class="s">${esc(v)}</span>`);
    };
    const entries = Object.entries(p).sort(([ka, va], [kb, vb]) => (typeof va === "string" ? 0 : ka === "profile" ? 1 : 2) - (typeof vb === "string" ? 0 : kb === "profile" ? 1 : 2));
    for (const [k, v] of entries) {
      if (k === "profile" && Array.isArray(v)) {  // a revolve: the (r, h) points
        bits.push(`<span class="s">profile</span>`);
        v.forEach((q, j) => { field(`r${j}`, q[0], `profile.${j}.0`); field(`h${j}`, q[1], `profile.${j}.1`); });
      } else if (k === "profile" && v && typeof v === "object") {
        bits.push(`<span class="s">${esc(v.type || "profile")}</span>`);
        for (const [pk, pv] of Object.entries(v)) if (pk !== "type" && pk !== "points") field(pk, pv, `profile.${pk}`);
        if (Array.isArray(v.points)) bits.push(`<span class="k">${v.points.length} points</span>`);
      } else field(k, v, k);
    }
    return `<div class="act" data-a="${ai}">${bits.join("")}</div>`;
  };
  const outs = Object.entries(end.outputs || {});
  const links = outs.map(([k, p]) => app.server && app.runId
    ? `<a href="/api/file?run=${encodeURIComponent(app.runId)}&name=${encodeURIComponent(basename(p))}" download="${esc(basename(p))}">${esc(basename(p))}</a>`
    : `<a title="${esc(basename(p))}">${esc(k)}: ${esc(basename(p))}</a>`).join("");
  let params = "";
  if (app.pt) {
    const n = app.pt.table.params.length;
    params = `<h3>Parameters <span class="hint">${pEditable ? `${plural(n, "parameter")}, exact preview` : `${plural(n, "parameter")}, read-only`}</span></h3>` +
      `<div class="params-panel${pEditable ? "" : " ro"}" id="params-panel">${paramRows(pEditable)}</div>` +
      (pEditable
        ? `<div class="param-status" id="param-status">edit a value: the exact part is rebuilt by the local server</div>` +
          `<div class="param-actions"><button class="btn" id="param-reset" type="button">Reset</button>` +
          `<button class="btn" id="param-export" type="button">Export edited</button>` +
          `<label class="ghost-toggle"><input type="checkbox" id="ghost-toggle"${app.ghost ? " checked" : ""}> ghost target</label></div>`
        : `<div class="param-status ro" id="param-status">to edit, run <code>cadflash ui trace.jsonl</code> on this run</div>`);
  } else if (canEdit() && prog.length) {
    params = `<div class="param-actions"><button class="btn" id="param-export" type="button">Export edited</button></div>`;
  }
  const rawOpen = !app.pt || app.pt.source !== "trace";
  el.innerHTML = params +
    `<details class="raw" id="raw"${rawOpen ? " open" : ""}><summary><h3>${app.pt ? "All numbers" : "Program"} <span class="hint">${editable ? "edit a number to re-run the executor" : plural(prog.length, "operation")}</span></h3></summary>` +
    `<div class="acts">${prog.map(item).join("")}</div>` + (editable ? '<div class="edit-status" id="edit-status"></div>' : "") + "</details>" +
    (outs.length ? `<div class="outputs">${links}</div>` : "");
  if (editable) {
    el.querySelectorAll(".raw input").forEach((inp) => inp.addEventListener("input", () => { inp.classList.add("dirty"); scheduleEdit(); }));
  }
  if (pEditable) wireParams(el);
  const ex = $("param-export");
  if (ex) ex.addEventListener("click", () => exportEdited());
  document.querySelector(".side").classList.toggle("has-params", !!app.pt);
}

function wireParams(el) {
  for (const row of el.querySelectorAll(".prow")) {
    const name = row.dataset.name;
    const [range, num] = row.querySelectorAll("input");
    const set = (v, from) => {
      if (!isFinite(v)) return;
      app.pt.values[name] = v;
      if (from !== range) range.value = String(v);
      if (from !== num) num.value = String(+v.toFixed(4));
      const p = app.pt.table.params.find((q) => q.name === name);
      row.classList.toggle("out", outsideLimits(p, v));
      row.classList.toggle("dirty", v !== app.pt.recovered[name]);
      schedulePreview();
    };
    range.addEventListener("input", () => set(parseFloat(range.value), range));
    num.addEventListener("input", () => set(parseFloat(num.value), num));
    row.addEventListener("mouseenter", () => setHighlight(name));
    row.addEventListener("mouseleave", () => setHighlight(null));
  }
  for (const b of el.querySelectorAll("button[data-unlink]")) b.addEventListener("click", () => unlinkParam(b.dataset.unlink, b));
  $("param-reset").addEventListener("click", resetParams);
  $("ghost-toggle").addEventListener("change", (e) => { app.ghost = !!e.target.checked; rerender(); });
}

function rerender() { app.shownKey = ""; show(app.idx, app.phase, true); }

// Split a shared parameter into one per feature (cadflash.track_a.params.unlink, on the server).
// The values stay as they are, edited or not, so the part does not change; each new parameter
// can then be edited on its own.
async function unlinkParam(name, btn) {
  const pt = app.pt;
  if (!pt) return;
  if (btn) btn.disabled = true;
  try {
    const r = await fetch("/api/unlink", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ params: pt.table, name }) });
    const body = await r.json();
    if (app.pt !== pt) return;
    if (!r.ok) { setStatus(esc(body.error || `unlink failed: server error ${r.status}`), true); return; }
    const t = paramTable({ params: body.params });
    if (!t) { setStatus("unlink failed: the server sent no table", true); return; }
    const values = {}, recovered = {};
    for (const q of t.params) {
      const from = q.name in pt.values ? q.name : name;
      values[q.name] = pt.values[from];
      recovered[q.name] = pt.recovered[from];
    }
    const keep = { preview: pt.preview, last: pt.last, count: pt.count, times: pt.times, parts: pt.parts, checks: pt.checks, errors: pt.errors };
    initParams(t, pt.source);
    Object.assign(app.pt, keep, { values, recovered, unlinked: (pt.unlinked || 0) + 1 });
    if (app.highlight === name) app.highlight = null;
    setupProgram();
    for (const row of $("params-panel").querySelectorAll(".prow")) {
      const v = app.pt.values[row.dataset.name];
      row.classList.toggle("dirty", v !== app.pt.recovered[row.dataset.name]);
    }
    const made = (body.names || []).length;
    if (app.pt.last) renderStatus();
    toast(`${name} unlinked into ${plural(made || t.params.length - pt.table.params.length + 1, "parameter")}`);
  } catch (e) {
    if (app.pt === pt) setStatus(esc(String(e)), true);
  } finally {
    if (btn && btn.isConnected) btn.disabled = false;
  }
}

function setHighlight(name) {
  if (app.highlight === name) return;
  app.highlight = name;
  for (const r of $("program").querySelectorAll(".act")) r.classList.toggle("hl", !!name && (app.pt.driven.get(name) || []).includes(Number(r.dataset.a)));
  if (app.frames[app.idx] && app.frames[app.idx].kind === "end") rerender();
}

function resetParams() {
  const pt = app.pt;
  pt.values = { ...pt.recovered };
  pt.preview = null;
  app.editVolume = null;
  pt.seq++;
  pt.last = null;
  clearTimeout(pt.timer);
  clearTimeout(pt.cleanTimer);
  app.editGeo = null;
  setupProgram();
  rerender();
}

function setStatus(html, bad = false) {
  const s = $("param-status");
  if (!s) return;
  s.innerHTML = html;
  s.classList.toggle("bad", bad);
}

function schedulePreview() {
  const pt = app.pt;
  clearTimeout(pt.timer);
  clearTimeout(pt.cleanTimer);
  pt.timer = setTimeout(sendPreview, 60);
}

// fast: the mesh, volume and body count only; the settled request adds the cleanliness report
// and the per-operation checks (the server answers it from its cache plus those checks)
function previewBody(pt, fast) {
  return JSON.stringify({ program: app.built.end.data.program, params: pt.table, values: pt.values, preview: "mesh", fast });
}

function renderStatus() {
  const pt = app.pt, L = pt && pt.last;
  if (!L) return;
  const cl = L.cleanliness ? cleanlinessLine(L.cleanliness) : app.features.cleanliness && !L.checked ? "cleanliness …" : "";
  const warn = L.warnings.map((w) => `<div class="warn">${esc(w)}</div>`).join("");
  setStatus(`volume <b id="edit-volume">${fmtNum(L.volume, 1)}</b> mm³` + (cl ? `  ·  <span id="edit-clean">${esc(cl)}</span>` : "") +
    `  ·  round trip <b>${ms(L.roundTripMs, 0)}</b> ms (server ${ms(L.serverMs, 0)} ms)` + warn, L.warnings.length > 0);
}

// the full checks cost a few booleans per operation: ask for them once the edits settle
async function fetchCleanliness(pt, seq) {
  if (app.pt !== pt || seq !== pt.seq || pt.inflight) return;
  try {
    const r = await fetch("/api/execute", { method: "POST", headers: { "content-type": "application/json" }, body: previewBody(pt, false) });
    const body = await r.json();
    if (!r.ok || app.pt !== pt || seq !== pt.seq || !pt.last) return;
    pt.last.cleanliness = body.cleanliness || null;
    pt.last.warnings = body.warnings || pt.last.warnings;
    pt.last.checked = true;
    pt.checks++;
    renderStatus();
  } catch (e) { /* keep the fast status */ }
}

async function sendPreview() {
  const pt = app.pt;
  if (!pt) return;
  if (pt.inflight) { pt.pending = true; return; }
  pt.inflight = true;
  const seq = ++pt.seq, t0 = performance.now();
  try {
    const r = await fetch("/api/execute", {
      method: "POST", headers: { "content-type": "application/json" },
      body: previewBody(pt, true),
    });
    const body = await r.json();
    const t1 = performance.now();
    if (app.pt !== pt || seq !== pt.seq) return;
    if (!r.ok) { pt.errors++; setStatus(esc(body.error || `server error ${r.status}`), true); return; }
    if (body.kind === "voxels") {  // the server has no exact kernel: show its voxel answer as an M1 edit
      showVoxelEdit(body);
      setStatus(esc((body.warnings || []).join("; ")), true);
      return;
    }
    const m = decodeMesh(body.mesh);
    app.editGeo = m && m.nFaces ? meshGeometry(m.vertices, m.faces) : EMPTY_GEO;
    app.editBounds = m && m.nFaces ? meshBounds(m.vertices) : null;
    const t2 = performance.now();
    app.editVolume = body.volume_mm3;
    app.edited = null;
    app.editSource = "params";
    pt.preview = body;
    pt.count++;
    rerender();
    await afterRender();
    const rt = performance.now() - t0;
    pt.last = { volume: body.volume_mm3, serverMs: body.ms, roundTripMs: rt, warnings: body.warnings || [], faces: m ? m.nFaces : 0,
      cleanliness: body.cleanliness || null, fetchMs: t1 - t0, geometryMs: t2 - t1, drawMs: performance.now() - t2 };
    pt.parts.push([t1 - t0, t2 - t1, performance.now() - t2, body.ms]);
    pt.times.push(rt);
    renderStatus();
    clearTimeout(pt.cleanTimer);
    pt.cleanTimer = setTimeout(() => fetchCleanliness(pt, seq), 350);
  } catch (e) {
    if (app.pt === pt && seq === pt.seq) setStatus(esc(String(e)), true);
  } finally {
    pt.inflight = false;
    if (pt.pending && app.pt === pt) { pt.pending = false; sendPreview(); }
  }
}

// a parameter table built by the server for a trace that carries none (needs cadflash.track_a.params)
async function fetchServerTable() {
  const end = app.built.end ? app.built.end.data : null;
  if (!end || !Array.isArray(end.program) || !end.program.length) return;
  const built = app.built;
  try {
    const r = await fetch("/api/execute", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ program: end.program, preview: "mesh" }),
    });
    if (!r.ok || app.built !== built) return;
    const body = await r.json();
    const t = paramTable({ params: body.params });
    if (t && app.built === built && !app.pt) { initParams(t, "server"); setupProgram(); }
  } catch (e) { /* the raw grid stays */ }
}

async function exportEdited() {
  const end = app.built.end.data;
  const btn = $("param-export");
  const body = app.pt && app.editSource !== "raw" ? { program: end.program, params: app.pt.table, values: app.pt.values } : { program: rawProgram() };
  btn.disabled = true;
  try {
    const r = await fetch("/api/export", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) {
      let msg = `export failed: server error ${r.status}`;
      try { const j = await r.json(); msg = `export failed: ${j.error || msg}`; } catch (e) { /* not JSON */ }
      if (app.pt) setStatus(esc(msg), true); else toast(msg);
      return;
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "cadflash-edited.zip";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
    app.lastExport = { bytes: blob.size, files: (r.headers.get("x-cadflash-files") || "").split(",").filter(Boolean) };
  } catch (e) {
    toast(String(e));
  } finally {
    btn.disabled = false;
  }
}

function rawProgram() {
  const prog = JSON.parse(JSON.stringify(app.built.end.data.program));
  for (const inp of $("program").querySelectorAll(".raw input")) {
    const v = parseFloat(inp.value);
    if (!isFinite(v)) continue;
    let o = prog[Number(inp.dataset.a)].params;
    const path = inp.dataset.path.split(".");
    for (const k of path.slice(0, -1)) o = o[k];
    o[path[path.length - 1]] = v;
  }
  return prog;
}

// raw edit of a run without a voxel target: the exact kernel preview
async function runEditExact(prog, seq, status, t0) {
  try {
    const r = await fetch("/api/execute", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ program: prog, preview: "mesh" }),
    });
    const body = await r.json();
    if (seq !== app.editSeq) return;
    if (!r.ok) { status.textContent = body.error || `error ${r.status}`; status.style.color = "var(--miss)"; return; }
    const m = decodeMesh(body.mesh);
    app.editGeo = m && m.nFaces ? meshGeometry(m.vertices, m.faces) : EMPTY_GEO;
    app.editVolume = body.volume_mm3;
    app.edited = null;
    app.editSource = "raw";
    rerender();
    status.style.color = (body.warnings || []).length ? "var(--miss)" : "";
    status.innerHTML = `edited: volume <b>${fmtNum(body.volume_mm3, 1)}</b> mm³, round trip ${ms(performance.now() - t0, 0)} ms` +
      (body.warnings || []).map((w) => `<div>${esc(w)}</div>`).join("");
  } catch (e) {
    if (seq === app.editSeq) { status.textContent = String(e); status.style.color = "var(--miss)"; }
  }
}

let editTimer = null;
function scheduleEdit() { clearTimeout(editTimer); editTimer = setTimeout(runEdit, 220); }

function showVoxelEdit(body) {
  const v = decodeVoxels(body);
  const tg = app.a.target ? app.a.target.grid : null;
  const n = v.grid.length, missing = new Uint8Array(n), extra = new Uint8Array(n);
  let inter = 0, uni = 0;
  for (let k = 0; k < n; k++) {
    const a = v.grid[k], b = tg ? tg[k] : 0;
    inter += a & b; uni += a | b;
    missing[k] = b & (a ^ 1); extra[k] = a & (b ^ 1);
  }
  app.edited = { key: body, grid: v.grid, missing, extra, iou: uni ? inter / uni : 0, count: v.count };
  app.editSource = "raw";
  app.editGeo = null;
  rerender();
  return app.edited;
}

async function runEdit() {
  const prog = rawProgram();
  const meta = app.a.meta, seq = ++app.editSeq;
  const status = $("edit-status");
  const t0 = performance.now();
  if (!meta) return runEditExact(prog, seq, status, t0);
  try {
    const r = await fetch("/api/execute", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ program: prog, shape: meta.shape, origin: meta.origin, pitch: meta.pitch }),
    });
    const body = await r.json();
    if (seq !== app.editSeq) return;
    if (!r.ok) { status.textContent = body.error || body.detail || `error ${r.status}`; status.style.color = "var(--miss)"; return; }
    const E = showVoxelEdit(body);
    status.style.color = "";
    status.innerHTML = `edited: IoU <b>${E.iou.toFixed(4)}</b> vs target, ${thousands(E.count)} voxels, round trip ${ms(performance.now() - t0, 0)} ms`;
  } catch (e) {
    if (seq === app.editSeq) { status.textContent = String(e); status.style.color = "var(--miss)"; }
  }
}

// ------------------------------------------------------------------ loading
async function load(text, name, opts = {}) {
  pause();
  app.ready = false;
  app.error = null;
  app.edited = null;
  app.editGeo = null;
  app.editVolume = null;
  app.highlight = null;
  app.pt = null;
  try {
    const { events } = parseTrace(text);
    if (!events.length) throw new Error(`no events in ${name}`);
    const built = buildFrames(events);
    const track = (built.start && built.start.track) || events[0].track || "a";
    const views = viewsFor(track === "b" ? "b" : "a");
    app.track = track === "b" ? "b" : "a";
    app.built = built;
    app.frames = built.frames;
    app.name = name;
    app.runId = opts.runId || null;
    app.timing = traceTiming(built);
    app.metricName = primaryOf((app.frames.find((f) => f.metrics) || {}).metrics)[0];
    if (app.track === "b") { app.b = await prepareB(built); app.a = null; }
    else { app.a = prepareA(built); app.b = null; installA(views); }
    buildTimeline();
    $("slider").max = String(Math.max(0, app.frames.length - 1));
    $("feed").innerHTML = "";
    $("empty").hidden = true;
    setupHeader();
    setupTiming();
    setupSummary();
    if (app.track === "a" && built.end) initParams(paramTable(built.end.data), "trace");
    setupResult();
    setupProgram();
    $("outputs-btn").hidden = true;
    app.shownKey = "";
    app.time = 0;
    show(0, 4, true);
    await afterRender();
    if (canEdit() && built.end && !app.pt && app.features.params) await fetchServerTable();
    app.ready = true;
    if (opts.autoplay) play();
  } catch (e) {
    fail(e && e.message ? e.message : e);
  }
}

async function inflate(b64) {
  const bytes = b64ToBytes(b64);
  if (typeof DecompressionStream === "undefined") throw new Error("this browser cannot inflate the embedded trace (no DecompressionStream); re-export with cadflash share --no-compress");
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return await new Response(stream).text();
}

async function handleFile(file) {
  if (!file) return;
  const ext = file.name.toLowerCase().split(".").pop();
  if (ext === "jsonl" || ext === "json") return load(await file.text(), file.name);
  const kind = MESH_EXT.includes(ext) ? "mesh" : IMAGE_EXT.includes(ext) ? "image" : null;
  if (!kind) return toast(`cannot open ${file.name}: expected .jsonl, a mesh (${MESH_EXT.join(", ")}) or an image (${IMAGE_EXT.join(", ")})`);
  if (!app.server) return toast(`running ${file.name} needs the local server: start it with  cadflash ui`);
  pause();
  $("busy").hidden = false;
  $("busy-text").textContent = kind === "mesh" ? `Rebuilding ${file.name} as CAD…` : `Tracing ${file.name} to DXF…`;
  try {
    const r = await fetch(`/api/run?kind=${kind}&name=${encodeURIComponent(file.name)}`, {
      method: "POST", headers: { "content-type": "application/octet-stream" }, body: file,
    });
    if (!r.ok) {
      let msg = `server error ${r.status}`;
      try { const j = await r.json(); msg = j.error || j.detail || msg; } catch (e) { /* not JSON */ }
      throw new Error(msg);
    }
    const text = await r.text();
    await load(text, r.headers.get("x-trace-name") || file.name, { runId: r.headers.get("x-run-id"), autoplay: true });
  } catch (e) {
    fail(e && e.message ? e.message : e);
  } finally {
    $("busy").hidden = true;
  }
}

// ------------------------------------------------------------------ wiring
function wire() {
  $("play").addEventListener("click", () => (app.playing ? pause() : play()));
  $("slider").addEventListener("input", (e) => goto(Number(e.target.value)));
  $("speed").addEventListener("change", (e) => { app.speed = Number(e.target.value) || 1; updateRealtime(); });
  $("file").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });
  let depth = 0;
  window.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; $("drop").hidden = false; });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) $("drop").hidden = true; });
  window.addEventListener("drop", (e) => {
    e.preventDefault(); depth = 0; $("drop").hidden = true;
    const f = e.dataTransfer && e.dataTransfer.files[0];
    if (f) handleFile(f);
  });
  window.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (!app.frames.length) return;
    if (e.key === " ") { e.preventDefault(); app.playing ? pause() : play(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); goto(app.idx + (app.phase < 4 ? 0 : 1)); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); goto(app.idx - 1); }
    else if (e.key === "Home") { e.preventDefault(); goto(0); }
    else if (e.key === "End") { e.preventDefault(); goto(app.frames.length - 1); }
  });
  window.addEventListener("resize", () => drawCurve());
  window.addEventListener("error", (e) => { app.error = String(e.message || e); });
  window.addEventListener("unhandledrejection", (e) => { app.error = String((e.reason && e.reason.message) || e.reason); });
}

const hook = {
  get ready() { return app.ready; },
  get error() { return app.error; },
  get frames() { return app.frames.length; },
  get frame() { return app.idx; },
  get phase() { return PHASES[app.phase]; },
  get track() { return app.track; },
  get server() { return app.server; },
  get embedded() { return app.embedded; },
  get duration() { return app.total; },
  get time() { return app.time; },
  get speed() { return app.speed; },
  goto, play, pause, seek,
  setSpeed(x) {
    app.speed = Number(x) || 1;
    const sel = $("speed");
    if (![...sel.options].some((o) => Number(o.value) === app.speed)) sel.add(new Option(`${app.speed}x`, String(app.speed)));
    sel.value = [...sel.options].find((o) => Number(o.value) === app.speed).value;
    updateRealtime();
  },
  timeline() { return app.timeline.map((e) => ({ ...e })); },
  orbit(azDeg, elDeg) {
    if (!app.cam) return Promise.resolve();
    app.cam.az = (azDeg * Math.PI) / 180;
    if (typeof elDeg === "number") app.cam.el = (elDeg * Math.PI) / 180;
    app.cam.changed();
    return afterRender();
  },
  view() { return app.cam ? { az: (app.cam.az * 180) / Math.PI, el: (app.cam.el * 180) / Math.PI } : null; },
  load(text, name = "trace.jsonl") { return load(text, name); },
  setTheme(name) { theme.set(name); app.shownKey = ""; if (app.frames.length) show(app.idx, app.phase, true); return afterRender(); },
  measureFps(ms = 2000) { const v = currentViews(); return v && app.track === "a" ? measureFps([v.target, v.rebuild], ms) : Promise.resolve(null); },
  get internals() { return app; },
  params() {
    const pt = app.pt;
    if (!pt) return null;
    return { source: pt.source, names: pt.table.params.map((p) => p.name), values: { ...pt.values }, recovered: { ...pt.recovered },
      previews: pt.count, checks: pt.checks, errors: pt.errors, last: pt.last, unlinked: pt.unlinked || 0, roundTrips: pt.times.slice(), parts: pt.parts.slice(), editable: !!document.querySelector("#params-panel:not(.ro)") };
  },
  get lastExport() { return app.lastExport || null; },
  info() {
    return { name: app.name, runId: app.runId, track: app.track, steps: app.frames.filter((f) => f.kind === "step").length,
      timing: app.timing, finalMesh: !!(app.a && app.a.fmesh), targetMesh: !!(app.a && app.a.tmesh) };
  },
};
window.__cadflash = hook;

async function boot() {
  wire();
  const params = new URLSearchParams(location.search);
  if (params.get("theme")) theme.set(params.get("theme"));
  const embedded = document.getElementById("cadflash-trace");
  if (embedded) {
    app.embedded = true;
    const enc = embedded.dataset.encoding || "text";
    const raw = embedded.textContent.trim();
    try {
      const text = enc === "gzip-b64" ? await inflate(raw) : raw;
      await load(text, embedded.dataset.name || "trace.jsonl", { autoplay: params.has("autoplay") });
    } catch (e) { fail(e && e.message ? e.message : e); }
    return;
  }
  if (location.protocol === "http:" || location.protocol === "https:") {
    let health = null;
    try {
      const h = await fetch("/api/health", { cache: "no-store" });
      if (h.ok) { health = await h.json(); app.server = !!health.ok; app.features = health.features || {}; }
    } catch (e) { app.server = false; }
    document.body.classList.toggle("server", app.server);
    if (app.server && health.trace) {
      const r = await fetch("/api/trace", { cache: "no-store" });
      if (r.ok) {
        await load(await r.text(), r.headers.get("x-trace-name") || "trace.jsonl", { runId: r.headers.get("x-run-id"), autoplay: params.has("autoplay") });
        return;
      }
    }
  }
  $("empty").hidden = false;
}

boot();
