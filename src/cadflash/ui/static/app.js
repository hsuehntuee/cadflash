// cadflash trace viewer: replays a trace.jsonl (schema v1). No build step.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const COLORS = { cur: 0xc9d1e0, target: 0x9aa3b5, miss: 0xff4d5a, extra: 0x3d8bff };

// ------------------------------------------------------------------ trace parsing
function parseTrace(text) {
  const events = [];
  for (const line of text.split(/\r?\n/)) {
    const s = line.trim();
    if (!s) continue;
    try { events.push(JSON.parse(s)); } catch (e) { console.warn("bad line", e); }
  }
  events.sort((a, b) => a.seq - b.seq);
  return events;
}

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// np.packbits order: big-endian bits, C order (x slowest, z fastest)
function unpackBits(b64, n) {
  const bytes = b64ToBytes(b64);
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
  return out;
}

const decodeCache = new WeakMap();
function decodeVoxels(p) {
  if (!p) return null;
  if (decodeCache.has(p)) return decodeCache.get(p);
  const [nx, ny, nz] = p.shape;
  const n = nx * ny * nz;
  let r;
  if (p.kind === "voxels") r = { shape: p.shape, origin: p.origin, pitch: p.pitch, grid: unpackBits(p.data, n) };
  else if (p.kind === "voxels_pair") r = { shape: p.shape, origin: p.origin, pitch: p.pitch,
    missing: unpackBits(p.missing, n), extra: unpackBits(p.extra, n) };
  decodeCache.set(p, r);
  return r;
}

const imageCache = new Map();
function decodeImage(p) {
  if (!p || p.kind !== "image") return null;
  if (imageCache.has(p.data)) return imageCache.get(p.data);
  const img = new Image();
  img.src = "data:image/png;base64," + p.data;
  imageCache.set(p.data, img);
  return img;
}

// ------------------------------------------------------------------ frames
function primaryOf(metrics) {
  if (!metrics) return ["metric", null];
  for (const k of ["iou", "coverage", "f1"]) if (k in metrics) return [k, metrics[k]];
  for (const [k, v] of Object.entries(metrics)) if (typeof v === "number") return [k, v];
  return ["metric", null];
}

function buildFrames(events) {
  const start = events.find((e) => e.type === "run.start");
  const end = events.find((e) => e.type === "run.end");
  const frames = [];
  let state = null, error = null, metrics = null;
  const bySteps = new Map();
  for (const ev of events) {
    if (ev.type === "verify.metrics" && ev.step < 0) { error = ev.data.error; metrics = ev.data.metrics; }
    if (ev.step < 0) continue;
    if (!bySteps.has(ev.step)) bySteps.set(ev.step, []);
    bySteps.get(ev.step).push(ev);
  }
  frames.push({ step: -1, state, error, metrics, decision: null, label: "start", reverted: false });
  for (const step of [...bySteps.keys()].sort((a, b) => a - b)) {
    const evs = bySteps.get(step);
    const get = (t) => evs.find((e) => e.type === t);
    const chosen = get("decision.chosen"), applied = get("exec.applied"), vm = get("verify.metrics");
    const reverted = get("exec.reverted"), scan = get("observe.scan"), feats = get("feature.detected");
    const cands = get("decision.candidates");
    let fs = state, fe = error, fm = metrics;
    if (applied && vm && !reverted) { fs = applied.data.state; fe = vm.data.error; fm = vm.data.metrics; }
    frames.push({
      step, state: fs, error: fe, metrics: fm, reverted: !!reverted,
      attempted: reverted && applied ? applied.data.state : null,
      decision: chosen ? chosen.data : null, label: chosen ? chosen.data.label : "",
      exec_ms: applied ? applied.data.ms : null, verify_ms: vm ? vm.data.ms : null,
      scan_ms: scan ? scan.data.ms : null, regions: scan ? scan.data.regions.length : 0,
      features: feats ? feats.data.features.length : 0, candidates: cands ? cands.data.candidates.length : 0,
      delta: vm ? vm.data.delta : null, t_ms: evs[evs.length - 1].t_ms,
    });
    state = fs; error = fe; metrics = fm;
  }
  if (end) frames.push({ step: "end", state, error, metrics: end.data.metrics, decision: null,
    label: `end: ${end.data.status}`, reverted: false, end: end.data });
  return { start, end, frames };
}

// ------------------------------------------------------------------ 3D view
class VoxelView {
  constructor(el) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.1, 1e5);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const d1 = new THREE.DirectionalLight(0xffffff, 1.6); d1.position.set(1, -1.5, 2); this.scene.add(d1);
    const d2 = new THREE.DirectionalLight(0xffffff, 0.5); d2.position.set(-1, 1, -0.5); this.scene.add(d2);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.peers = [];
    this.syncing = false;
    this.controls.addEventListener("change", () => this.sync());
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    const loop = () => { this.controls.update(); this.renderer.render(this.scene, this.camera); requestAnimationFrame(loop); };
    loop();
  }
  sync() {
    if (this.syncing) return;
    for (const p of this.peers) {
      p.syncing = true;
      p.camera.position.copy(this.camera.position); p.controls.target.copy(this.controls.target);
      p.controls.update(); p.syncing = false;
    }
  }
  resize() {
    const w = this.el.clientWidth || 300, h = this.el.clientHeight || 300;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    if (this.framed) this.frame(...this.framed);
  }
  frame(origin, shape, pitch) {
    this.framed = [origin, shape, pitch];
    const size = shape.map((s) => s * pitch);
    const c = new THREE.Vector3(origin[0] + size[0] / 2, origin[1] + size[1] / 2, origin[2] + size[2] / 2);
    const r = 0.5 * Math.hypot(...size) * 0.8;  // the part fills about 60/64 of the grid
    const fov = (this.camera.fov * Math.PI) / 180;
    const dist = r / Math.sin(fov / 2) / Math.min(1, this.camera.aspect);
    const dir = new THREE.Vector3(0.55, -0.75, 0.5).normalize();
    this.controls.target.copy(c);
    this.camera.position.copy(c.clone().addScaledVector(dir, dist));
    this.camera.near = dist / 100; this.camera.far = dist * 10; this.camera.updateProjectionMatrix();
    this.controls.update();
  }
  clear() {
    for (const m of [...this.group.children]) { m.geometry.dispose(); m.material.dispose(); this.group.remove(m); }
  }
  // layers: [{grid, color, opacity, surface}]
  show(meta, layers) {
    this.clear();
    if (!meta) return;
    const [nx, ny, nz] = meta.shape, p = meta.pitch, o = meta.origin;
    const geo = new THREE.BoxGeometry(p * 0.97, p * 0.97, p * 0.97);
    const m4 = new THREE.Matrix4();
    for (const L of layers) {
      if (!L.grid) continue;
      const g = L.grid, idx = [];
      const at = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) ? 0 : g[(i * ny + j) * nz + k];
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
        if (!g[(i * ny + j) * nz + k]) continue;
        if (L.surface !== false && at(i - 1, j, k) && at(i + 1, j, k) && at(i, j - 1, k) && at(i, j + 1, k) &&
            at(i, j, k - 1) && at(i, j, k + 1)) continue;
        idx.push(i, j, k);
      }
      const n = idx.length / 3;
      if (!n) continue;
      const mat = new THREE.MeshStandardMaterial({ color: L.color, transparent: L.opacity < 1, opacity: L.opacity,
        depthWrite: L.opacity >= 1, roughness: 0.6, metalness: 0.1 });
      const mesh = new THREE.InstancedMesh(geo.clone(), mat, n);
      for (let q = 0; q < n; q++) {
        m4.makeTranslation(o[0] + (idx[3 * q] + 0.5) * p, o[1] + (idx[3 * q + 1] + 0.5) * p, o[2] + (idx[3 * q + 2] + 0.5) * p);
        mesh.setMatrixAt(q, m4);
      }
      mesh.renderOrder = L.opacity < 1 ? 2 : 1;
      this.group.add(mesh);
    }
    geo.dispose();
  }
}

// ------------------------------------------------------------------ 2D view (Track B)
class SketchView {
  constructor(el) {
    this.el = el;
    this.canvas = document.createElement("canvas");
    el.appendChild(this.canvas);
    new ResizeObserver(() => this.redraw()).observe(el);
    this.args = null;
  }
  draw(image, entities, bounds, fade) { this.args = [image, entities, bounds, fade]; this.redraw(); }
  redraw() {
    const c = this.canvas, dpr = window.devicePixelRatio || 1;
    const W = this.el.clientWidth || 300, H = this.el.clientHeight || 300;
    c.width = W * dpr; c.height = H * dpr; c.style.width = W + "px"; c.style.height = H + "px";
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!this.args) return;
    const [image, entities, bounds, fade] = this.args;
    let b = bounds;
    if (!b && image) b = [0, 0, image.naturalWidth || 1, image.naturalHeight || 1];
    if (!b) return;
    const bw = b[2] - b[0], bh = b[3] - b[1];
    const s = Math.min((W - 20) / bw, (H - 20) / bh);
    const ox = (W - bw * s) / 2, oy = (H - bh * s) / 2;
    const X = (x) => ox + (x - b[0]) * s, Y = (y) => oy + (b[3] - y) * s; // Y up
    if (image) {
      const paint = () => { ctx.globalAlpha = fade ? 0.35 : 1; ctx.drawImage(image, ox, oy, bw * s, bh * s); ctx.globalAlpha = 1; };
      if (image.complete) paint(); else image.onload = () => this.redraw();
    }
    ctx.lineWidth = 2; ctx.lineCap = "round";
    for (const e of entities || []) {
      const p = e.params || {};
      ctx.strokeStyle = e.op === "line" ? "#ffb020" : e.op === "arc" ? "#3dd6ff" : "#5ee07a";
      ctx.beginPath();
      if (e.op === "line") { ctx.moveTo(X(p.x1), Y(p.y1)); ctx.lineTo(X(p.x2), Y(p.y2)); }
      else if (e.op === "circle") ctx.arc(X(p.cx), Y(p.cy), p.r * s, 0, 2 * Math.PI);
      else if (e.op === "arc") {
        // CCW from a0 to a1 in degrees with Y up == clockwise on the Y-down canvas
        const a0 = -p.a0 * Math.PI / 180, a1 = -p.a1 * Math.PI / 180;
        ctx.arc(X(p.cx), Y(p.cy), p.r * s, a0, a1, true);
      }
      ctx.stroke();
    }
  }
}

// ------------------------------------------------------------------ app state
const app = { trace: null, frames: [], idx: 0, timer: null, views: null, track: null, metricName: "IoU" };

function ensureViews(track) {
  if (app.views && app.track === track) return app.views;
  for (const id of ["view-target", "view-rebuild"]) $(id).innerHTML = "";
  if (track === "b") app.views = { target: new SketchView($("view-target")), rebuild: new SketchView($("view-rebuild")) };
  else {
    const t = new VoxelView($("view-target")), r = new VoxelView($("view-rebuild"));
    t.peers = [r]; r.peers = [t];
    app.views = { target: t, rebuild: r };
  }
  app.track = track;
  document.querySelector(".legend").style.display = track === "b" ? "none" : "";
  return app.views;
}

function load(text, name) {
  const events = parseTrace(text);
  if (!events.length) { $("runinfo").textContent = "No events in " + name; return; }
  const built = buildFrames(events);
  app.trace = { events, ...built, name };
  app.frames = built.frames;
  const st = built.start ? built.start.data : {};
  const track = events[0].track;
  const views = ensureViews(track);
  const inp = st.input || {};
  const desc = [name, `track ${track}`, `policy ${st.policy || "?"}`, inp.family ? `family ${inp.family}` : "",
    inp.path ? inp.path : "", inp.triangles ? `${inp.triangles} triangles` : ""].filter(Boolean).join("  |  ");
  $("runinfo").textContent = desc;
  const [mname] = primaryOf(app.frames.find((f) => f.metrics)?.metrics);
  app.metricName = mname;
  $("metric-name").textContent = mname.toUpperCase();
  if (track !== "b" && st.target && st.target.kind === "voxels") {
    const tgt = decodeVoxels(st.target);
    views.target.frame(tgt.origin, tgt.shape, tgt.pitch);
    views.rebuild.frame(tgt.origin, tgt.shape, tgt.pitch);
    views.target.show(tgt, [{ grid: tgt.grid, color: COLORS.target, opacity: 1 }]);
  } else if (track === "b") {
    views.target.draw(decodeImage(st.target), [], null, false);
  }
  buildFeed();
  const end = built.end ? built.end.data : null;
  if (end) {
    const t = end.timing || {};
    const f = (k) => (t[k] ? t[k].sum.toFixed(1) : "-");
    $("timing").innerHTML = `status <b>${end.status}</b>, ${end.steps} steps. Real time: observe ${f("observe_ms")} ms, ` +
      `decide ${f("decide_ms")} ms, exec ${f("exec_ms")} ms, verify ${f("verify_ms")} ms, loop ${f("total_ms")} ms`;
  }
  $("slider").max = String(app.frames.length - 1);
  setFrame(0);
}

function buildFeed() {
  const feed = $("feed");
  feed.innerHTML = "";
  app.frames.forEach((f, i) => {
    if (!f.decision) return;
    const d = f.decision;
    const card = document.createElement("div");
    card.className = "card" + (f.reverted ? " reverted" : "");
    card.dataset.frame = i;
    const fb = d.meta && d.meta.fallback ? '<span class="tag">fallback</span>' : "";
    const conf = Math.max(0, Math.min(1, d.confidence || 0));
    const delta = f.delta && f.delta[app.metricName] !== undefined ? f.delta[app.metricName] : null;
    card.innerHTML = `<div class="top"><span class="label">${escapeHtml(f.label || d.action.op)}</span>` +
      `<span class="step">#${f.step}${fb}</span></div>` +
      `<div class="bar"><i style="width:${(conf * 100).toFixed(0)}%"></i></div>` +
      `<div class="meta">conf ${conf.toFixed(2)} | decide ${num(d.ms)} ms | exec ${num(f.exec_ms)} ms` +
      (delta !== null ? ` | &Delta;${app.metricName} ${delta >= 0 ? "+" : ""}${delta.toFixed(4)}` : "") +
      `<br>scan ${f.regions} regions, ${f.features} features, ${f.candidates} candidates` +
      (f.reverted ? " | reverted" : "") + `</div>`;
    card.onclick = () => { stop(); setFrame(i); };
    feed.appendChild(card);
  });
}

const num = (x) => (typeof x === "number" ? x.toFixed(2) : "-");
const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function setFrame(i) {
  if (!app.frames.length) return;
  i = Math.max(0, Math.min(app.frames.length - 1, i));
  app.idx = i;
  $("slider").value = String(i);
  const f = app.frames[i];
  const st = app.trace.start ? app.trace.start.data : {};
  const views = app.views;
  if (app.track === "b") {
    const ents = f.state && f.state.kind === "entities2d" ? f.state.entities : [];
    const bounds = f.state && f.state.bounds ? f.state.bounds : null;
    const img = decodeImage(f.error && f.error.kind === "image" ? f.error : st.target);
    views.rebuild.draw(img, ents, bounds, true);
    views.target.draw(decodeImage(st.target), [], bounds, false);
  } else {
    const tgt = st.target ? decodeVoxels(st.target) : null;
    const cur = f.state ? decodeVoxels(f.state) : null;
    const err = f.error ? decodeVoxels(f.error) : null;
    const layers = [];
    if (cur) layers.push({ grid: cur.grid, color: COLORS.cur, opacity: 1 });
    if (err) {
      layers.push({ grid: err.missing, color: COLORS.miss, opacity: 0.55 });
      layers.push({ grid: err.extra, color: COLORS.extra, opacity: 0.85 });
    }
    if ($("ghost").checked && tgt && !err) layers.push({ grid: tgt.grid, color: COLORS.target, opacity: 0.12 });
    views.rebuild.show(tgt, layers);
  }
  const [, v] = primaryOf(f.metrics);
  $("metric-value").textContent = v === null || v === undefined ? "-" : v.toFixed(4);
  $("frame-label").textContent = `frame ${i + 1}/${app.frames.length}  ${f.step === -1 ? "start" : f.step === "end" ? "end" : "step " + f.step}`;
  document.querySelectorAll(".card").forEach((c) => {
    const fi = Number(c.dataset.frame);
    c.classList.toggle("done", fi <= i);
    c.classList.toggle("active", fi === i);
    if (fi === i) c.scrollIntoView({ block: "nearest" });
  });
  drawCurve();
}

function drawCurve() {
  const c = $("curve"), ctx = c.getContext("2d");
  const W = (c.width = c.clientWidth * (window.devicePixelRatio || 1)), H = (c.height = 120 * (window.devicePixelRatio || 1));
  ctx.clearRect(0, 0, W, H);
  const vals = app.frames.map((f) => primaryOf(f.metrics)[1]);
  const n = vals.length;
  if (n < 2) return;
  const X = (i) => 8 + (i / (n - 1)) * (W - 16), Y = (v) => H - 10 - (v || 0) * (H - 20);
  ctx.strokeStyle = "#262b36"; ctx.lineWidth = 1;
  for (const g of [0, 0.5, 1]) { ctx.beginPath(); ctx.moveTo(8, Y(g)); ctx.lineTo(W - 8, Y(g)); ctx.stroke(); }
  ctx.strokeStyle = "#ffb020"; ctx.lineWidth = 2 * (window.devicePixelRatio || 1);
  ctx.beginPath();
  vals.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
  ctx.stroke();
  ctx.fillStyle = "#fff";
  ctx.beginPath(); ctx.arc(X(app.idx), Y(vals[app.idx]), 4 * (window.devicePixelRatio || 1), 0, 2 * Math.PI); ctx.fill();
}

// ------------------------------------------------------------------ playback + loading
function play() {
  if (app.timer) return stop();
  $("play").textContent = "Pause";
  if (app.idx >= app.frames.length - 1) setFrame(0);
  app.timer = setInterval(() => {
    if (app.idx >= app.frames.length - 1) return stop();
    setFrame(app.idx + 1);
  }, Number($("speed").value));
}
function stop() { clearInterval(app.timer); app.timer = null; $("play").textContent = "Play"; }

$("play").onclick = play;
$("slider").oninput = (e) => { stop(); setFrame(Number(e.target.value)); };
$("ghost").onchange = () => setFrame(app.idx);
$("file").onchange = async (e) => { const f = e.target.files[0]; if (f) load(await f.text(), f.name); };
window.addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.remove("hidden"); });
window.addEventListener("dragleave", (e) => { if (e.target === $("drop")) $("drop").classList.add("hidden"); });
window.addEventListener("drop", async (e) => {
  e.preventDefault(); $("drop").classList.add("hidden");
  const f = e.dataTransfer.files[0]; if (f) load(await f.text(), f.name);
});
window.addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight") { stop(); setFrame(app.idx + 1); }
  if (e.key === "ArrowLeft") { stop(); setFrame(app.idx - 1); }
  if (e.key === " ") { e.preventDefault(); play(); }
});

(async () => {
  if (location.protocol.startsWith("http")) {
    try {
      const r = await fetch("/api/trace");
      if (r.ok) { load(await r.text(), r.headers.get("x-trace-name") || "trace.jsonl"); if (new URLSearchParams(location.search).has("autoplay")) play(); }
    } catch (e) { /* no server trace */ }
  }
})();
window.cadflash = app;
