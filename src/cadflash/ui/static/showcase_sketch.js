// cadflash showcase: the sketch stage (Track B, sketch to DXF). Plan section 6.1, decision 0052.
// One Canvas 2D that fills the host. Every pixel and every hud field is a function of (reel, t):
// no wall clock, no random numbers, no timers, no CSS animation (decision 0046).
// Registers globalThis.__showcaseStages.sketch; exports nothing the shell imports.

import { decodeImage } from "./trace.js";

// ------------------------------------------------------------------ constants

const SEG = { intro: 0.6, scan: 1.0, beat: 0.35, fitMax: 3.5, beatMin: 0.15, constraints: 0.8, export: 0.9 };
// a snap group (consecutive snaps of one kind) gets GROUP_BEAT of the constraints segment, which
// grows from SEG.constraints up to CON_MAX; each group's entities stay lit for at least GROUP_BEAT
const GROUP_BEAT = 0.25, CON_MAX = 2.5, FLASH_IN = 0.06, FLASH_OUT = 0.35;
const SEG_LABEL = { intro: "Sketch", scan: "Scan", fit: "Fit", constraints: "Constraints", export: "Export" };
const GEOMETRIC = new Set(["line", "arc", "circle", "polyline"]);
const MAX_GHOSTS = 3;

// decision 0048
const C = {
  bgTop: [10, 13, 19], bgBottom: [17, 23, 35], sheet: [19, 26, 39], blueprint: [11, 27, 46],
  graphite: [170, 180, 198], cyan: [53, 208, 255], amber: [255, 176, 32], white: [240, 244, 250],
  cut: [255, 106, 61], gridMinor: [110, 160, 230], dim: [214, 226, 245],
};
const RAMP = [[0, [27, 34, 51]], [0.33, [122, 44, 255]], [0.66, [255, 61, 110]], [1, [255, 210, 61]]];
// error-map palette written by cadflash.track_b.metrics.error_image
const ERR_MISSING = [225, 50, 50], ERR_FAR = [40, 90, 235];

const MONO = 'ui-monospace, "Cascadia Mono", "SF Mono", Menlo, Consolas, monospace';

// ------------------------------------------------------------------ small helpers

const clamp = (x, a = 0, b = 1) => (x < a ? a : x > b ? b : x);
const lerp = (a, b, u) => a + (b - a) * u;
const ease = (u) => { u = clamp(u); return u * u * (3 - 2 * u); };
const ramp01 = (u, a, b) => clamp((u - a) / (b - a));
const rgba = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${Math.round(clamp(a) * 1000) / 1000})`;
const mix = (c1, c2, u) => [lerp(c1[0], c2[0], u), lerp(c1[1], c2[1], u), lerp(c1[2], c2[2], u)];
const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
const base = (p) => (typeof p === "string" ? p.split(/[\\/]/).pop() : "");

function rampColour(v) {
  v = clamp(v);
  for (let i = 1; i < RAMP.length; i++) {
    if (v <= RAMP[i][0]) return mix(RAMP[i - 1][1], RAMP[i][1], (v - RAMP[i - 1][0]) / (RAMP[i][0] - RAMP[i - 1][0]));
  }
  return RAMP[RAMP.length - 1][1];
}

function fmtMs(ms) {
  if (ms === null) return "?";
  if (ms === 0) return "0";
  if (ms >= 10) return Math.round(ms).toLocaleString("en-US");
  return (Math.round(ms * 10) / 10).toFixed(1);
}
function fmtFactor(f) { return f >= 10 ? String(Math.round(f)) : (Math.round(f * 10) / 10).toFixed(1); }
function fmtBytes(b) {
  if (typeof b !== "number") return "";
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} kB`;
  return `${(b / 1024 / 1024).toFixed(2)} MB`;
}
const f1 = (x) => (Math.round(x * 10) / 10).toFixed(1);

// ------------------------------------------------------------------ entity geometry (mm, Y up)

function arcSweep(p) {
  let sw = (((p.a1 - p.a0) % 360) + 360) % 360;
  return sw === 0 ? 360 : sw;
}

// polyline approximation in mm; at most ~1 degree or 0.5% of the length per segment
function samplePts(e) {
  const p = (e && e.params) || {};
  if (e.op === "line") return [[p.x1, p.y1], [p.x2, p.y2]];
  if (e.op === "circle" || e.op === "arc") {
    const a0 = e.op === "circle" ? 90 : p.a0;
    const sw = e.op === "circle" ? 360 : arcSweep(p);
    const n = Math.max(8, Math.ceil(sw / 1.5));
    const out = [];
    for (let i = 0; i <= n; i++) {
      const a = ((a0 + (sw * i) / n) * Math.PI) / 180;
      out.push([p.cx + p.r * Math.cos(a), p.cy + p.r * Math.sin(a)]);
    }
    return out;
  }
  if (Array.isArray(p.points)) return p.points.filter((q) => Array.isArray(q) && q.length >= 2);
  return [];
}

function endPoints(e) {
  const pts = samplePts(e);
  if (e.op === "circle" || pts.length < 2) return [];
  return [pts[0], pts[pts.length - 1]];
}

function polyLength(pts) {
  let L = 0;
  for (let i = 1; i < pts.length; i++) L += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  return L;
}

// point at fraction u of the length, and the prefix up to it
function partial(pts, u) {
  if (u >= 1 || pts.length < 2) return pts;
  const total = polyLength(pts), goal = total * clamp(u);
  const out = [pts[0]];
  let acc = 0;
  for (let i = 1; i < pts.length; i++) {
    const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    if (acc + d >= goal) {
      const w = d > 0 ? (goal - acc) / d : 0;
      out.push([lerp(pts[i - 1][0], pts[i][0], w), lerp(pts[i - 1][1], pts[i][1], w)]);
      return out;
    }
    acc += d;
    out.push(pts[i]);
  }
  return out;
}

function midPoint(pts) { const q = partial(pts, 0.5); return q[q.length - 1]; }

function bboxOf(list) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const pts of list) for (const [x, y] of pts) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (x < x0) x0 = x; if (y < y0) y0 = y; if (x > x1) x1 = x; if (y > y1) y1 = y;
  }
  return x0 <= x1 ? [x0, y0, x1, y1] : null;
}

const entitiesOf = (state) => (state && state.kind === "entities2d" && Array.isArray(state.entities)
  ? state.entities.filter((e) => e && GEOMETRIC.has(e.op)) : null);
const entKey = (e) => JSON.stringify([e.op, e.params]);

// ------------------------------------------------------------------ model: the trace -> beats

function buildModel(reel) {
  const events = (Array.isArray(reel && reel.events) ? reel.events : [])
    .filter((e) => e && typeof e === "object" && typeof e.type === "string")
    .slice().sort((a, b) => (a.seq ?? 0) - (b.seq ?? 0));
  const start = events.find((e) => e.type === "run.start");
  const end = [...events].reverse().find((e) => e.type === "run.end");
  const sd = (start && start.data) || {};
  const cfg = sd.config || {};
  const input = sd.input || {};
  const s = num(cfg.mm_per_px);
  const wp = Array.isArray(cfg.work_px) && cfg.work_px.length === 2 ? cfg.work_px : null;

  // initial metrics (verify before step 0)
  const init = events.find((e) => e.type === "verify.metrics" && (e.step ?? -1) < 0);
  const initMetrics = (init && init.data && init.data.metrics) || {};

  const bySteps = new Map();
  for (const e of events) {
    if (typeof e.step !== "number" || e.step < 0) continue;
    if (!bySteps.has(e.step)) bySteps.set(e.step, []);
    bySteps.get(e.step).push(e);
  }
  const stepIds = [...bySteps.keys()].sort((a, b) => a - b);
  const firstScan = events.find((e) => e.type === "observe.scan" && e.data);
  const loopT0 = firstScan ? (firstScan.t_ms ?? 0) - (num(firstScan.data.ms) ?? 0) : 0;
  const timing = (end && end.data && end.data.timing) || {};
  const sumOf = (k) => (timing[k] && num(timing[k].sum) !== null ? timing[k].sum : null);
  let lastT = loopT0;
  for (const id of stepIds) for (const e of bySteps.get(id)) lastT = Math.max(lastT, e.t_ms ?? 0);
  const totalMs = sumOf("total_ms") ?? Math.max(0, lastT - loopT0);

  let ents = [];
  let err = (init && init.data && init.data.error) || null;
  let cov = num(initMetrics.coverage) ?? 0;
  const steps = [];
  let stop = null;
  for (const id of stepIds) {
    const evs = bySteps.get(id);
    const get = (t) => evs.find((e) => e.type === t);
    const dat = (t) => { const e = get(t); return e && e.data && typeof e.data === "object" ? e.data : null; };
    const scan = dat("observe.scan"), cands = dat("decision.candidates"), chosen = dat("decision.chosen");
    const applied = dat("exec.applied"), verify = dat("verify.metrics"), reverted = dat("exec.reverted");
    const tEnd = Math.max(...evs.map((e) => e.t_ms ?? 0));
    if (!chosen || !chosen.action) continue;
    if (chosen.action.op === "stop") { stop = { ms: num(chosen.ms), confidence: num(chosen.confidence), tEnd }; continue; }
    const before = ents;
    const afterApplied = (applied && entitiesOf(applied.state)) || before;
    const after = reverted ? before : afterApplied;
    const errBefore = err, covBefore = cov;
    const vm = (verify && verify.metrics) || {};
    const errShown = (verify && verify.error) || errBefore;  // the map the loop measured for this action
    const covShown = num(vm.coverage) ?? covBefore;
    const covAfter = reverted ? covBefore : covShown;
    const errAfter = reverted ? errBefore : errShown;
    const op = chosen.action.op;
    const isSnap = op === "snap";
    // the entity this step added (new in the applied state), else the action itself
    let entity = null;
    if (!isSnap) {
      const old = new Set(before.map(entKey));
      entity = afterApplied.find((e) => !old.has(entKey(e))) || (GEOMETRIC.has(op) ? { op, params: chosen.action.params } : null);
    }
    const all = cands && Array.isArray(cands.candidates) ? cands.candidates : [];
    const geo = all.map((c, k) => ({ c, k })).filter(({ c }) => c && c.action && GEOMETRIC.has(c.action.op));
    // ghosts: the best few candidates, the chosen one always among them; drawn lowest score first
    const chosenKey = JSON.stringify(chosen.action);
    let ghosts = geo.filter(({ c }) => JSON.stringify(c.action) !== chosenKey).slice(0, MAX_GHOSTS - 1).map(({ c }) => c);
    ghosts.sort((a, b) => (a.score ?? 0) - (b.score ?? 0));
    const meta = chosen.meta || {};
    const rmsMm = num(meta.fit_rms);
    steps.push({
      id, op, isSnap, reverted: !!reverted, label: chosen.label || op,
      action: chosen.action, params: chosen.action.params || {},
      confidence: num(chosen.confidence), score: num(chosen.score),
      rmsPx: rmsMm !== null && s ? rmsMm / s : null,
      ms: { observe: scan ? num(scan.ms) : null, decide: num(chosen.ms), exec: applied ? num(applied.ms) : null, verify: verify ? num(verify.ms) : null },
      candidatesTotal: all.length, candidatesShown: entity ? ghosts.length + 1 : 0,
      ghosts: entity ? ghosts : [], entity,
      before, after, afterApplied, errBefore, errShown, errAfter, covBefore, covShown, covAfter,
      scanT: scan ? (get("observe.scan").t_ms ?? 0) : null,
      realEnd: clamp(tEnd - loopT0, 0, totalMs),
    });
    ents = after; err = errAfter; cov = covAfter;
  }

  // segments: fit holds every step up to the last fitted entity; the snap steps after it are constraints
  let lastFit = -1;
  steps.forEach((st, i) => { if (!st.isSnap) lastFit = i; });
  const fitSteps = steps.slice(0, lastFit + 1), conSteps = steps.slice(lastFit + 1);
  const nFit = fitSteps.length;
  // snap groups: consecutive constraint steps of one kind (axis x4, weld x8, ... are one group each)
  const groups = [];
  for (const st of conSteps) {
    const kind = String((st.params && st.params.kind) || st.op);
    const last = groups[groups.length - 1];
    if (last && last.kind === kind) last.steps.push(st); else groups.push({ kind, steps: [st] });
  }
  const beat = nFit ? (nFit * SEG.beat > SEG.fitMax ? Math.max(SEG.beatMin, SEG.fitMax / nFit) : SEG.beat) : 0;
  const segs = [];
  let t = 0;
  const push = (id, dur) => { if (dur > 0) { segs.push({ id, label: SEG_LABEL[id], t0: t, t1: t + dur }); t += dur; } };
  push("intro", SEG.intro);
  push("scan", SEG.scan);
  push("fit", nFit * beat);
  push("constraints", groups.length ? Math.min(CON_MAX, Math.max(SEG.constraints, GROUP_BEAT * groups.length)) : 0);
  push("export", SEG.export);
  const seg = Object.fromEntries(segs.map((g) => [g.id, g]));
  fitSteps.forEach((st, i) => { st.t0 = seg.fit.t0 + i * beat; st.t1 = st.t0 + beat; st.seg = "fit"; });
  // each group an equal slot, its steps sharing the slot; its entities lit from the slot's start
  // for at least GROUP_BEAT (past the slot's end when more than CON_MAX / GROUP_BEAT groups share it)
  const slot = groups.length ? (seg.constraints.t1 - seg.constraints.t0) / groups.length : 0;
  groups.forEach((g, gi) => {
    g.t0 = seg.constraints.t0 + gi * slot; g.t1 = g.t0 + slot; g.hold = Math.max(g.t1, g.t0 + GROUP_BEAT);
    const d = slot / g.steps.length;
    g.steps.forEach((st, j) => { st.t0 = g.t0 + j * d; st.t1 = st.t0 + d; st.seg = "constraints"; st.group = g; });
  });
  steps.forEach((st, i) => { st.index = i; });

  // real clock: the scan segment shows step 0's observe time; each beat runs to its step's last event;
  // the last beat runs to the loop total (a trailing stop decision is part of the loop)
  const scanReal = steps.length && steps[0].scanT !== null ? clamp(steps[0].scanT - loopT0, 0, totalMs) : 0;
  let prev = scanReal;
  steps.forEach((st, i) => {
    st.real0 = prev;
    st.real1 = i === steps.length - 1 ? totalMs : Math.max(prev, st.realEnd);
    prev = st.real1;
  });
  const loopShown = (seg.scan ? seg.scan.t1 - seg.scan.t0 : 0) + (seg.fit ? seg.fit.t1 - seg.fit.t0 : 0)
    + (seg.constraints ? seg.constraints.t1 - seg.constraints.t0 : 0);
  const slowdown = totalMs > 0 ? (loopShown * 1000) / totalMs : null;

  // regions (stroke centre lines) of the first scan
  const regions = firstScan && Array.isArray(firstScan.data.regions)
    ? firstScan.data.regions.filter((r) => r && Array.isArray(r.points) && r.points.length >= 2)
      .map((r) => ({ pts: r.points.filter((q) => Array.isArray(q) && q.length >= 2), kind: r.kind, bbox: r.bbox }))
    : [];
  const nLoops = firstScan && Array.isArray(firstScan.data.regions) ? firstScan.data.regions.length : 0;

  const ed = (end && end.data) || {};
  const program = Array.isArray(ed.program) ? ed.program.filter((e) => e && GEOMETRIC.has(e.op)) : null;
  const finalEnts = program && program.length ? program : ents;
  const finalMetrics = ed.metrics || {};
  const finalCov = num(finalMetrics.coverage) ?? cov;

  // view extent: the work image in mm (as the analysis viewer does)
  let extent = null;
  if (s && wp) extent = [0, 0, wp[0] * s, wp[1] * s];
  if (!extent) {
    const ap = events.find((e) => e.type === "exec.applied" && e.data && e.data.state && Array.isArray(e.data.state.bounds));
    if (ap) extent = ap.data.state.bounds.slice(0, 4);
  }
  const content = bboxOf([...regions.map((r) => r.pts), ...finalEnts.map(samplePts)]);
  if (!extent) extent = content ? [content[0] - 10, content[1] - 10, content[2] + 10, content[3] + 10] : [0, 0, 100, 100];

  // dimensions from the final program
  const fb = bboxOf(finalEnts.map(samplePts));
  let big = null;
  for (const e of finalEnts) if (e.op === "circle" && (!big || e.params.r > big.params.r)) big = e;
  if (!big) for (const e of finalEnts) if (e.op === "arc" && (!big || e.params.r > big.params.r)) big = e;

  const outputs = Array.isArray(reel.outputs) && reel.outputs.length
    ? reel.outputs.filter((o) => o && typeof o.name === "string").map((o) => ({ name: base(o.name), bytes: num(o.bytes) }))
    : Object.entries(ed.outputs || {}).filter(([k]) => k !== "trace" && k !== "input").map(([, v]) => ({ name: base(v), bytes: null }));
  outputs.sort((a, b) => (a.name === "part.dxf" ? -1 : 0) - (b.name === "part.dxf" ? -1 : 0));

  const target = sd.target && sd.target.kind === "image" ? sd.target : null;
  const src = reel.source || {};
  const fileName = base(src.file) || base(input.path) || "sketch.png";
  const W = (src.width ?? input.w ?? (target && target.w)) || null, H = (src.height ?? input.h ?? (target && target.h)) || null;
  return {
    s, extent, content, steps, fitSteps, conSteps, groups, segs, seg, beat, duration: t, totalMs, slowdown, scanReal,
    regions, nLoops, initCov: num(initMetrics.coverage) ?? 0, initErr: (init && init.data && init.data.error) || null,
    finalEnts, finalCov, finalErr: err, status: ed.status || ed.summary_status || null, stop,
    dims: { bbox: fb, big }, outputs, target, fileName, imgW: W, imgH: H,
    credit: typeof src.credit === "string" ? src.credit : "",
    rectified: !!(input.rectify && input.rectify.applied),
  };
}

// ------------------------------------------------------------------ images (decoded once, before ready)

function canvasOf(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}

// the scan: dark pencil on light paper -> light graphite on transparent (same pixels, inverted)
function graphite(bitmap) {
  const c = canvasOf(bitmap.width, bitmap.height);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const img = ctx.getImageData(0, 0, c.width, c.height), d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const g = (d[i] * 0.299 + d[i + 1] * 0.587 + d[i + 2] * 0.114);
    const a = clamp((232 - g) / 170);
    d[i] = C.graphite[0]; d[i + 1] = C.graphite[1]; d[i + 2] = C.graphite[2]; d[i + 3] = Math.round(255 * Math.pow(a, 0.85));
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

// error map -> residual heat: missing ink in the ramp colour of the residual share, spurious ink in the cut colour
function heat(bitmap, residual) {
  const c = canvasOf(bitmap.width, bitmap.height);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const img = ctx.getImageData(0, 0, c.width, c.height), d = img.data;
  // the ramp position follows the residual share; capped below the yellow end so heat never reads as amber
  const hot = rampColour(0.36 + 0.36 * clamp(residual));
  const near = (i, rgb) => Math.abs(d[i] - rgb[0]) + Math.abs(d[i + 1] - rgb[1]) + Math.abs(d[i + 2] - rgb[2]) < 24;
  for (let i = 0; i < d.length; i += 4) {
    let out = null;
    if (near(i, ERR_MISSING)) out = [hot[0], hot[1], hot[2], 235];
    else if (near(i, ERR_FAR)) out = [C.cut[0], C.cut[1], C.cut[2], 200];
    if (out) { d[i] = out[0]; d[i + 1] = out[1]; d[i + 2] = out[2]; d[i + 3] = out[3]; } else d[i + 3] = 0;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

async function prepareImages(model) {
  const out = { raster: null, heat: new Map() };
  if (model.target) {
    const bm = await decodeImage(model.target);
    if (bm) out.raster = graphite(bm);
  }
  const jobs = [[model.initErr, model.initCov]];
  for (const st of model.steps) { jobs.push([st.errShown, st.covShown]); jobs.push([st.errAfter, st.covAfter]); }
  for (const [p, cov] of jobs) {
    if (!p || p.kind !== "image" || out.heat.has(p)) continue;
    const bm = await decodeImage(p);
    out.heat.set(p, bm ? heat(bm, 1 - cov) : null);
  }
  return out;
}

// ------------------------------------------------------------------ the stage

function createSketchStage(host, reel, opts = {}) {
  const model = buildModel(reel || {});
  const canvas = document.createElement("canvas");
  canvas.style.position = "absolute";
  canvas.style.left = "0"; canvas.style.top = "0";
  canvas.style.width = "100%"; canvas.style.height = "100%";
  canvas.style.display = "block";
  host.appendChild(canvas);
  let images = null, disposed = false;
  const ready = prepareImages(model).then((im) => { images = im; }, () => { images = { raster: null, heat: new Map() }; });

  // ---------------------------------------------------------------- view transform
  function layout() {
    const W = Math.max(1, host.clientWidth || 1280), H = Math.max(1, host.clientHeight || 720);
    const k = Math.min(W / 1280, H / 720);
    // the area left free by the shell: metric strip on top, bottom line, program column on the right
    const R = { x: W * 0.025, y: H * 0.1, w: W * 0.77 - W * 0.025, h: H * 0.83 };
    const ex = model.extent;
    const cb = model.content || ex;
    const m = 0.13 * Math.max(cb[2] - cb[0], cb[3] - cb[1]);
    const v = [Math.max(ex[0], cb[0] - m), Math.max(ex[1], cb[1] - m), Math.min(ex[2], cb[2] + m), Math.min(ex[3], cb[3] + m)];
    const bw = Math.max(v[2] - v[0], 1e-6), bh = Math.max(v[3] - v[1], 1e-6);
    const sc = Math.min(R.w / bw, R.h / bh);
    const mx = (v[0] + v[2]) / 2, my = (v[1] + v[3]) / 2;
    const cx = R.x + R.w / 2, cy = R.y + R.h / 2;
    const X = (x) => cx + (x - mx) * sc, Y = (y) => cy - (y - my) * sc;
    const sheet = { x: X(v[0]), y: Y(v[3]), w: bw * sc, h: bh * sc };
    return { W, H, k, R, sc, X, Y, sheet };
  }

  function sizeCanvas() {
    const dpr = (globalThis.devicePixelRatio || 1);
    const W = Math.max(1, host.clientWidth || 1280), H = Math.max(1, host.clientHeight || 720);
    const pw = Math.round(W * dpr), ph = Math.round(H * dpr);
    if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
    return dpr;
  }

  // ---------------------------------------------------------------- where is t
  function locate(t) {
    t = clamp(t, 0, model.duration);
    let g = model.segs[model.segs.length - 1];
    for (const s of model.segs) if (t < s.t1) { g = s; break; }
    let step = null;
    if (g.id === "fit" || g.id === "constraints") {
      for (const st of model.steps) if (st.seg === g.id && t >= st.t0) step = st;
    }
    return { t, g, u: (t - g.t0) / Math.max(g.t1 - g.t0, 1e-9), step, su: step ? (t - step.t0) / Math.max(step.t1 - step.t0, 1e-9) : 0 };
  }
  const exportT0 = () => model.seg.export.t0;

  // coverage shown at t (rolls during the verify part of a beat)
  function coverageAt(L) {
    const st = L.step;
    if (L.g.id === "export") return model.finalCov;
    if (!st) {
      if (L.g.id === "constraints" || L.g.id === "fit") return model.steps.length ? model.steps[model.steps.length - 1].covAfter : model.initCov;
      return model.initCov;
    }
    const u = ease(ramp01(L.su, 0.65, 0.95));
    if (st.reverted) { const up = lerp(st.covBefore, st.covShown, u); return L.su > 0.95 ? st.covBefore : up; }
    return lerp(st.covBefore, st.covAfter, u);
  }

  function realAt(L) {
    if (L.g.id === "intro") return 0;
    if (L.g.id === "scan") return lerp(0, model.scanReal, ease(ramp01(L.u, 0.05, 0.95)));
    if (L.g.id === "export") return model.totalMs;
    const st = L.step;
    if (!st) return model.scanReal;
    return lerp(st.real0, st.real1, clamp(L.su));
  }

  // ---------------------------------------------------------------- drawing primitives
  function path(ctx, V, pts) {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(V.X(x), V.Y(y)) : ctx.moveTo(V.X(x), V.Y(y))));
  }
  function strokePts(ctx, V, pts, colour, alpha, width, dash) {
    if (alpha <= 0.001 || pts.length < 2) return;
    ctx.save();
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.strokeStyle = rgba(colour, alpha); ctx.lineWidth = width;
    if (dash) ctx.setLineDash(dash);
    path(ctx, V, pts);
    ctx.stroke();
    ctx.restore();
  }
  function glowPts(ctx, V, pts, colour, alpha, width) {
    strokePts(ctx, V, pts, colour, alpha * 0.18, width * 4);
    strokePts(ctx, V, pts, colour, alpha * 0.35, width * 2.2);
    strokePts(ctx, V, pts, colour, alpha, width);
  }
  function nodes(ctx, V, e, colour, alpha, r) {
    if (alpha <= 0.001) return;
    ctx.save();
    ctx.fillStyle = rgba(colour, alpha);
    ctx.strokeStyle = rgba(C.bgTop, alpha);
    ctx.lineWidth = 1.2 * V.k;
    for (const [x, y] of endPoints(e)) { ctx.beginPath(); ctx.arc(V.X(x), V.Y(y), r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
    ctx.restore();
  }
  function drawEntity(ctx, V, e, colour, alpha, width, nodeAlpha) {
    strokePts(ctx, V, samplePts(e), colour, alpha, width);
    nodes(ctx, V, e, C.white, nodeAlpha ?? alpha, 2.6 * V.k);
  }

  function drawGrid(ctx, V, alphaMinor, alphaMajor) {
    if (alphaMinor <= 0.001 && alphaMajor <= 0.001) return;
    const ex = model.extent;
    const step = [1, 2, 5, 10, 20, 50].find((s) => s * V.sc >= 16 * V.k) || 50;
    for (let pass = 0; pass < 2; pass++) {
      const a = pass ? alphaMajor : alphaMinor;
      if (a <= 0.001) continue;
      ctx.strokeStyle = rgba(C.gridMinor, a);
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = Math.ceil(ex[0] / step) * step; x <= ex[2] + 1e-9; x += step) {
        if ((Math.round(x / step) % 5 === 0) !== !!pass) continue;
        const px = Math.round(V.X(x)) + 0.5;
        ctx.moveTo(px, V.Y(ex[1])); ctx.lineTo(px, V.Y(ex[3]));
      }
      for (let y = Math.ceil(ex[1] / step) * step; y <= ex[3] + 1e-9; y += step) {
        if ((Math.round(y / step) % 5 === 0) !== !!pass) continue;
        const py = Math.round(V.Y(y)) + 0.5;
        ctx.moveTo(V.X(ex[0]), py); ctx.lineTo(V.X(ex[2]), py);
      }
      ctx.stroke();
    }
  }

  function drawImageOnExtent(ctx, V, img, alpha) {
    if (!img || alpha <= 0.001) return;
    const ex = model.extent;
    ctx.save();
    ctx.globalAlpha = clamp(alpha);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, V.X(ex[0]), V.Y(ex[3]), (ex[2] - ex[0]) * V.sc, (ex[3] - ex[1]) * V.sc);
    ctx.restore();
  }

  // ---------------------------------------------------------------- constraint glyphs
  function relatedEntities(st, list) {
    const ids = Array.isArray(st.params.ids) ? st.params.ids : [];
    return ids.map((i) => list[i]).filter(Boolean);
  }

  function glyph(ctx, V, kind, list, ents, colour, alpha, scale) {
    if (alpha <= 0.001) return;
    const k = V.k * scale;
    ctx.save();
    ctx.strokeStyle = rgba(colour, alpha);
    ctx.fillStyle = rgba(colour, alpha);
    ctx.lineWidth = 2 * V.k;
    ctx.lineCap = "round";
    const outward = (e) => {
      // a point just outside the entity, at its middle, and the unit normal there (screen space)
      const pts = samplePts(e);
      const q = partial(pts, 0.5), p1 = q[q.length - 1], p0 = q.length > 1 ? q[q.length - 2] : pts[0];
      let tx = V.X(p1[0]) - V.X(p0[0]), ty = V.Y(p1[1]) - V.Y(p0[1]);
      const tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
      let nx = -ty, ny = tx;
      if (e.op === "circle" || e.op === "arc") {
        const cx = V.X(e.params.cx), cy = V.Y(e.params.cy);
        const d = Math.hypot(V.X(p1[0]) - cx, V.Y(p1[1]) - cy) || 1;
        nx = (V.X(p1[0]) - cx) / d; ny = (V.Y(p1[1]) - cy) / d;
      }
      return { x: V.X(p1[0]) + nx * 14 * k, y: V.Y(p1[1]) + ny * 14 * k, tx, ty, nx, ny };
    };
    if (kind === "equal_radius" || kind === "equal_length" || kind === "equal") {
      for (const e of ents) {
        const o = outward(e);
        for (const s of [-1, 1]) {
          const ox = o.x + o.nx * s * 3 * k, oy = o.y + o.ny * s * 3 * k;
          ctx.beginPath(); ctx.moveTo(ox - o.tx * 6 * k, oy - o.ty * 6 * k); ctx.lineTo(ox + o.tx * 6 * k, oy + o.ty * 6 * k); ctx.stroke();
        }
      }
    } else if (kind === "concentric") {
      const cs = ents.filter((e) => e.op === "circle" || e.op === "arc");
      if (cs.length) {
        const cx = cs.reduce((a, e) => a + e.params.cx, 0) / cs.length, cy = cs.reduce((a, e) => a + e.params.cy, 0) / cs.length;
        const x = V.X(cx), y = V.Y(cy);
        ctx.beginPath(); ctx.arc(x, y, 4 * k, 0, 2 * Math.PI); ctx.stroke();
        ctx.beginPath(); ctx.arc(x, y, 9 * k, 0, 2 * Math.PI); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x - 13 * k, y); ctx.lineTo(x + 13 * k, y); ctx.moveTo(x, y - 13 * k); ctx.lineTo(x, y + 13 * k); ctx.stroke();
      }
    } else if (kind === "axis" || kind === "parallel" || kind === "horizontal" || kind === "vertical") {
      for (const e of ents) {
        const o = outward(e);
        for (const s of [-1, 1]) {
          const ox = o.x + o.tx * s * 3.5 * k, oy = o.y + o.ty * s * 3.5 * k;
          // two short bars across the line direction, slanted like a parallel sign
          const bx = o.nx * 0.85 + o.tx * 0.5, by = o.ny * 0.85 + o.ty * 0.5;
          ctx.beginPath(); ctx.moveTo(ox - bx * 6 * k, oy - by * 6 * k); ctx.lineTo(ox + bx * 6 * k, oy + by * 6 * k); ctx.stroke();
        }
      }
    } else {
      // weld, close, tangent and others: rings on the end points the pass made coincide
      const pts = ents.flatMap(endPoints);
      const tol = Math.max(0.5, (4 * V.k) / Math.max(V.sc, 1e-9));
      const done = [];
      for (let i = 0; i < pts.length; i++) {
        const shared = pts.some((q, j) => j !== i && Math.hypot(q[0] - pts[i][0], q[1] - pts[i][1]) <= tol);
        if (!shared || done.some((q) => Math.hypot(q[0] - pts[i][0], q[1] - pts[i][1]) <= tol)) continue;
        done.push(pts[i]);
        const x = V.X(pts[i][0]), y = V.Y(pts[i][1]);
        if (kind === "tangent") {
          ctx.beginPath(); ctx.arc(x, y, 6 * k, 0, 2 * Math.PI); ctx.stroke();
        } else {
          ctx.strokeRect(x - 5 * k, y - 5 * k, 10 * k, 10 * k);
        }
      }
    }
    ctx.restore();
  }

  // ---------------------------------------------------------------- dimensions (export)
  function dimensionPlan(V) {
    const out = [];
    const bb = model.dims.bbox;
    if (!bb) return out;
    const k = V.k, gap = 26 * k;
    const x0 = V.X(bb[0]), x1 = V.X(bb[2]), yTop = V.Y(bb[3]), yBot = V.Y(bb[1]);
    out.push({ kind: "h", a: [x0, yBot], b: [x1, yBot], at: yBot + gap, text: `${f1(bb[2] - bb[0])} mm` });
    out.push({ kind: "v", a: [x0, yTop], b: [x0, yBot], at: x0 - gap, text: `${f1(bb[3] - bb[1])} mm` });
    const big = model.dims.big;
    if (big) {
      const p = big.params;
      const samples = model.finalEnts.flatMap(samplePts).map(([x, y]) => [V.X(x), V.Y(y)]);
      let best = null;
      for (const deg of [45, 135, -45, -135, 20, 160, -20, -160]) {
        if (big.op === "arc") {
          const rel = ((((deg - p.a0) % 360) + 360) % 360);
          if (rel > arcSweep(p)) continue;
        }
        const a = (deg * Math.PI) / 180;
        const ex = V.X(p.cx + p.r * Math.cos(a)), ey = V.Y(p.cy + p.r * Math.sin(a));
        const ux = Math.cos(a), uy = -Math.sin(a);
        const lx = ex + ux * 30 * k, ly = ey + uy * 30 * k;
        const hits = samples.filter(([x, y]) => Math.hypot(x - lx, y - ly) < 40 * k).length;
        const inside = lx > V.R.x && lx < V.R.x + V.R.w && ly > V.R.y + 20 * k && ly < V.R.y + V.R.h - 20 * k ? 0 : 1000;
        const score = hits + inside;
        if (!best || score < best.score) best = { score, cx: V.X(p.cx), cy: V.Y(p.cy), ex, ey, lx, ly, ux };
      }
      if (best) out.push({ kind: "r", ...best, text: `R ${f1(p.r)} mm` });
    }
    return out;
  }

  function label(ctx, V, x, y, text, alpha, align) {
    const k = V.k;
    ctx.save();
    ctx.font = `600 ${Math.round(16 * k)}px ${MONO}`;
    ctx.textBaseline = "middle";
    const w = ctx.measureText(text).width, h = 22 * k, pad = 7 * k;
    let bx = x - w / 2 - pad;
    if (align === "left") bx = x;
    if (align === "right") bx = x - w - 2 * pad;
    ctx.fillStyle = rgba(C.blueprint, 0.92 * alpha);
    ctx.strokeStyle = rgba(C.dim, 0.35 * alpha);
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(bx, y - h / 2, w + 2 * pad, h, 4 * k); else ctx.rect(bx, y - h / 2, w + 2 * pad, h);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = rgba(C.white, alpha);
    ctx.fillText(text, bx + pad, y + 0.5);
    ctx.restore();
    return { x: bx, y: y - h / 2, w: w + 2 * pad, h };
  }

  function arrow(ctx, x, y, dx, dy, s) {
    const l = Math.hypot(dx, dy) || 1; dx /= l; dy /= l;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x - dx * s - dy * s * 0.4, y - dy * s + dx * s * 0.4);
    ctx.lineTo(x - dx * s + dy * s * 0.4, y - dy * s - dx * s * 0.4);
    ctx.closePath(); ctx.fill();
  }

  function drawDimensions(ctx, V, alpha) {
    if (alpha <= 0.001) return;
    const k = V.k;
    ctx.save();
    ctx.strokeStyle = rgba(C.dim, 0.75 * alpha);
    ctx.fillStyle = rgba(C.dim, 0.85 * alpha);
    ctx.lineWidth = 1.2 * k;
    for (const d of dimensionPlan(V)) {
      if (d.kind === "h") {
        ctx.beginPath();
        ctx.moveTo(d.a[0], d.a[1] + 4 * k); ctx.lineTo(d.a[0], d.at + 6 * k);
        ctx.moveTo(d.b[0], d.b[1] + 4 * k); ctx.lineTo(d.b[0], d.at + 6 * k);
        ctx.moveTo(d.a[0], d.at); ctx.lineTo(d.b[0], d.at);
        ctx.stroke();
        arrow(ctx, d.a[0], d.at, -1, 0, 9 * k); arrow(ctx, d.b[0], d.at, 1, 0, 9 * k);
        label(ctx, V, (d.a[0] + d.b[0]) / 2, d.at, d.text, alpha);
      } else if (d.kind === "v") {
        ctx.beginPath();
        ctx.moveTo(d.a[0] - 4 * k, d.a[1]); ctx.lineTo(d.at - 6 * k, d.a[1]);
        ctx.moveTo(d.b[0] - 4 * k, d.b[1]); ctx.lineTo(d.at - 6 * k, d.b[1]);
        ctx.moveTo(d.at, d.a[1]); ctx.lineTo(d.at, d.b[1]);
        ctx.stroke();
        arrow(ctx, d.at, d.a[1], 0, -1, 9 * k); arrow(ctx, d.at, d.b[1], 0, 1, 9 * k);
        label(ctx, V, d.at, (d.a[1] + d.b[1]) / 2, d.text, alpha);
      } else if (d.kind === "r") {
        ctx.beginPath(); ctx.moveTo(d.cx, d.cy); ctx.lineTo(d.lx, d.ly); ctx.stroke();
        arrow(ctx, d.ex, d.ey, d.ex - d.cx, d.ey - d.cy, 9 * k);
        ctx.beginPath(); ctx.arc(d.cx, d.cy, 2.2 * k, 0, 2 * Math.PI); ctx.fill();
        label(ctx, V, d.lx + (d.ux >= 0 ? 4 * k : -4 * k), d.ly, d.text, alpha, d.ux >= 0 ? "left" : "right");
      }
    }
    ctx.restore();
  }

  // ---------------------------------------------------------------- the frame
  function draw(t) {
    if (disposed) return;
    const dpr = sizeCanvas();
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const V = layout();
    const { W, H, k } = V;
    const L = locate(t);
    t = L.t;
    const seg = L.g.id;
    const tExp = exportT0();
    const ue = seg === "export" ? clamp((t - tExp) / SEG.export) : 0;

    // background
    const g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, rgba(C.bgTop)); g.addColorStop(1, rgba(C.bgBottom));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);

    const intro = seg === "intro" ? ease(L.u / 0.8) : 1;
    // the sheet window: a dark desk plane that turns into blueprint paper at the export
    const bp = ease(ramp01(ue, 0.05, 0.5));
    ctx.save();
    ctx.beginPath();
    const S = V.sheet;
    if (ctx.roundRect) ctx.roundRect(S.x, S.y, S.w, S.h, 10 * k); else ctx.rect(S.x, S.y, S.w, S.h);
    ctx.fillStyle = rgba(mix(C.sheet, C.blueprint, bp), intro);
    ctx.fill();
    ctx.strokeStyle = rgba(C.white, 0.08 * intro);
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.clip();
    drawGrid(ctx, V, (0.035 + 0.09 * bp) * intro, (0.07 + 0.16 * bp) * intro);

    // the scanned sketch
    const rasterA = 0.9 * intro * (1 - 0.45 * ease(ramp01(t, model.seg.scan.t1, model.seg.scan.t1 + 0.4))) * (1 - ease(ramp01(ue, 0, 0.5)));
    drawImageOnExtent(ctx, V, images && images.raster, rasterA);

    // residual heat (verify.metrics error maps)
    const heatOf = (p) => (images && p ? images.heat.get(p) || null : null);
    const heatFade = 1 - ease(ramp01(ue, 0, 0.45));
    if (seg === "scan") {
      drawImageOnExtent(ctx, V, heatOf(model.initErr), 0.55 * ease(ramp01(L.u, 0.75, 1)));
    } else if (seg === "fit" || seg === "constraints") {
      const st = L.step;
      if (st) {
        const u = ease(ramp01(L.su, 0.65, 0.95));
        drawImageOnExtent(ctx, V, heatOf(st.errBefore), 0.5 * (1 - u));
        drawImageOnExtent(ctx, V, heatOf(st.reverted ? st.errBefore : st.errAfter), 0.5 * u);
      }
    } else if (seg === "export") {
      drawImageOnExtent(ctx, V, heatOf(model.finalErr), 0.55 * heatFade);
    }

    // stroke centre lines, lit by the scan line
    const scanX = seg === "intro" ? -1e9 : seg === "scan" ? lerp(S.x - 20 * k, S.x + S.w + 20 * k, ease(ramp01(L.u, 0.05, 0.9))) : 1e9;
    const lineA = seg === "scan" ? 1 : seg === "export" ? 0.2 * (1 - ease(ramp01(ue, 0, 0.3))) : lerp(1, 0.2, ease(ramp01(t, model.seg.scan.t1, model.seg.scan.t1 + 0.3)));
    if (lineA > 0.001 && scanX > -1e8) {
      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, Math.max(0, scanX), H); ctx.clip();
      for (const r of model.regions) glowPts(ctx, V, r.pts, C.cyan, lineA * 0.9, 1.6 * k);
      ctx.restore();
    }
    if (seg === "scan" && L.u > 0.02 && L.u < 0.95) {
      const band = ctx.createLinearGradient(scanX - 90 * k, 0, scanX, 0);
      band.addColorStop(0, rgba(C.cyan, 0)); band.addColorStop(1, rgba(C.cyan, 0.16));
      ctx.fillStyle = band;
      ctx.fillRect(scanX - 90 * k, S.y, 90 * k, S.h);
      ctx.fillStyle = rgba(C.cyan, 0.95);
      ctx.fillRect(scanX - 1 * k, S.y, 2 * k, S.h);
    }
    ctx.restore(); // sheet clip

    // ------------------------------------------------------------ entities
    const st = L.step;
    const wide = 2.2 * k;
    if (seg === "fit" || seg === "constraints") {
      const list = st ? st.before : [];
      // committed entities (white), snap steps switch to the snapped geometry halfway
      const shown = st && st.isSnap && L.su >= 0.5 ? st.after : list;
      for (const e of shown) drawEntity(ctx, V, e, C.white, 0.92, wide, 0.9);
      if (st && !st.isSnap && st.entity) drawFitBeat(ctx, V, st, L.su);
    } else if (seg === "export") {
      for (const e of model.finalEnts) drawEntity(ctx, V, e, C.white, 1, wide, 1);
    }

    // constraint glyphs: each snap's glyph pops in on its beat and stays until the export clears it
    if (seg === "fit" || seg === "constraints" || seg === "export") {
      const glyphFade = seg === "export" ? 1 - ease(ramp01(ue, 0, 0.35)) : 1;
      const cur = seg === "export" ? model.finalEnts : (st ? (st.isSnap && L.su >= 0.5 ? st.after : st.before) : []);
      // the entities a snap group joins flash amber together (cut colour for a reverted snap)
      if (seg !== "export") {
        model.groups.forEach((g) => {
          const flash = groupFlash(g, t);
          if (flash <= 0.001) return;
          const seen = new Set();
          for (const s2 of g.steps) {
            for (const e of relatedEntities(s2, cur.length ? cur : s2.after)) {
              const key = entKey(e) + (s2.reverted ? "r" : "");
              if (seen.has(key)) continue;
              seen.add(key);
              glowPts(ctx, V, samplePts(e), s2.reverted ? C.cut : C.amber, 0.9 * flash, 2.4 * k);
            }
          }
        });
      }
      for (const s2 of model.steps) {
        if (!s2.isSnap || t < s2.t0) continue;
        const age = t - (s2.t0 + 0.25 * (s2.t1 - s2.t0));
        const kind = String(s2.params.kind || "");
        const rel = relatedEntities(s2, cur.length ? cur : s2.after);
        if (age < 0) continue;
        const pop = ease(age / 0.12);
        let a = glyphFade * pop, col = mix(C.amber, C.white, ease(age / 0.4));
        if (s2.reverted) { col = C.cut; a *= Math.max(0, 1 - age / 0.4); }
        glyph(ctx, V, kind, cur, rel, col, a * 0.95, 0.6 + 0.4 * pop);
      }
    }

    if (seg === "export") drawDimensions(ctx, V, ease(ramp01(ue, 0.3, 0.6)));

    // intro: the whole frame fades in from black
    if (seg === "intro" && L.u < 0.5) {
      ctx.fillStyle = rgba([0, 0, 0], 1 - ease(L.u / 0.5));
      ctx.fillRect(0, 0, W, H);
    }
  }

  // how lit the entities of snap group g are at t: in over FLASH_IN, on until g.hold, out over FLASH_OUT
  function groupFlash(g, t) {
    if (t < g.t0) return 0;
    if (t < g.t0 + FLASH_IN) return ease((t - g.t0) / FLASH_IN);
    if (t <= g.hold) return 1;
    return Math.max(0, 1 - (t - g.hold) / FLASH_OUT);
  }

  // one fit beat: ghosts, lock in amber, drawn along its length, settles to white with nodes
  function drawFitBeat(ctx, V, st, u) {
    const k = V.k;
    const ghosts = st.ghosts;
    const m = ghosts.length + 1;
    const all = [...ghosts.map((c) => ({ op: c.action.op, params: c.action.params })), st.entity];
    all.forEach((e, i) => {
      const chosen = i === all.length - 1;
      const a0 = 0.04 + (0.34 * i) / m;
      if (u < a0) return;
      let a = 0.5 + 0.5 * Math.max(0, 1 - (u - a0) / 0.12);
      if (!chosen) a *= 1 - ease(ramp01(u, 0.4, 0.46));
      else if (u >= 0.4) return;
      if (a > 0.001) {
        const pts = samplePts(e);
        strokePts(ctx, V, pts, C.white, a * 0.25, 7 * k);
        strokePts(ctx, V, pts, C.white, a, 2.2 * k, [7 * k, 5 * k]);
      }
    });
    if (u < 0.4) return;
    const pts = samplePts(st.entity);
    const flash = 1 - ease(ramp01(u, 0.4, 0.55));
    // the full outline flashes amber, then the entity is drawn along its length
    strokePts(ctx, V, pts, C.amber, 0.25 + 0.55 * flash, 2 * k);
    const p = ease(ramp01(u, 0.45, 0.8));
    const settle = ease(ramp01(u, 0.8, 1));
    let col = mix(C.amber, C.white, settle), a = 1;
    if (st.reverted) { col = mix(C.amber, C.cut, settle); a = 1 - ease(ramp01(u, 0.85, 1)); }
    glowPts(ctx, V, partial(pts, p), col, a, 2.6 * k);
    if (!st.reverted) nodes(ctx, V, st.entity, C.white, settle, 2.8 * k);
  }

  // ---------------------------------------------------------------- hud(t)
  function chipFor(st, alpha, V) {
    if (!st || !st.entity || alpha <= 0.001) return null;
    const pts = samplePts(st.entity);
    let [x, y] = midPoint(pts);
    if (st.entity.op === "circle") { x = st.entity.params.cx; y = st.entity.params.cy + st.entity.params.r; }
    const parts = [];
    if (st.confidence !== null) parts.push(`margin ${st.confidence.toFixed(3)}`);
    if (st.rmsPx !== null) parts.push(`fit ${st.rmsPx.toFixed(2)} px`);
    return { x: clamp(V.X(x) / V.W), y: clamp(V.Y(y) / V.H), text: parts.join("  "), kind: "entity", alpha: clamp(alpha) };
  }

  function hud(t) {
    const L = locate(t);
    t = L.t;
    const seg = L.g.id;
    const V = layout();
    const st = L.step;
    const steps = model.steps;
    const realMs = realAt(L);
    const value = coverageAt(L);

    // program column: one line per step that has reached its lock beat
    const program = [];
    for (const s2 of steps) {
      if (t < s2.t0) break;
      const su = (t - s2.t0) / Math.max(s2.t1 - s2.t0, 1e-9);
      const lock = s2.isSnap ? 0.2 : 0.4;
      if (su < lock && s2 === st) continue;
      const typing = ramp01(su, lock, s2.isSnap ? 0.7 : 0.8);
      const text = s2.isSnap ? s2.label.replace(/_/g, " ") : s2.label;
      let state = typing < 1 && s2 === st ? "typing" : "done", progress = s2 === st ? typing : 1;
      if (s2.reverted && (s2 !== st || su >= 0.85)) { state = "struck"; progress = s2 === st ? ramp01(su, 0.85, 1) : 1; }
      program.push({ text, sign: s2.isSnap ? "~" : "+", state, progress });
    }

    // the metric and its history (coverage after each finished step)
    const history = [model.initCov];
    for (const s2 of steps) if (t >= s2.t1) history.push(s2.covAfter);
    let delta = null;
    for (const s2 of steps) {
      const age = t - (s2.t0 + 0.95 * (s2.t1 - s2.t0));
      if (age >= 0 && age < 0.6 && seg !== "export") {
        const dv = s2.covShown - s2.covBefore;
        if (Math.abs(dv) >= 5e-4) delta = { value: dv, alpha: clamp(1 - age / 0.6) };
      }
    }

    // entities so far
    let ents = [];
    if (seg === "export") ents = model.finalEnts;
    else if (st) ents = !st.isSnap && L.su >= 0.8 ? (st.reverted ? st.before : st.after) : st.before;
    else if (seg === "constraints" || seg === "fit") ents = steps.length ? steps[steps.length - 1].after : [];

    let phase = null;
    if (seg === "scan") phase = "observe";
    else if (seg === "export") phase = "export";
    else if (st) {
      const u = L.su;
      phase = st.isSnap ? (u < 0.25 ? "decide" : u < 0.8 ? "execute" : "verify")
        : u < 0.4 ? "decide" : u < 0.55 ? "decide" : u < 0.8 ? "execute" : "verify";
    }

    const loops = seg === "intro" ? 0 : seg === "scan"
      ? model.regions.filter((r) => { const b = bboxOf([r.pts]); return b && V.X(b[0]) <= lerp(V.sheet.x - 20 * V.k, V.sheet.x + V.sheet.w + 20 * V.k, ease(ramp01(L.u, 0.05, 0.9))); }).length
      : model.nLoops;
    const counters = seg === "intro"
      ? [{ label: "input", value: `${model.fileName}  ${model.imgW ?? "?"} x ${model.imgH ?? "?"} px` },
        { label: "scale", value: model.s ? `${model.s.toFixed(3)} mm per pixel` : "?" }]
      : [{ label: "loops", value: loops }, { label: "entities", value: ents.length }];

    // chips: the current entity, and the previous one while the next step is still deciding
    const chips = [];
    if (st && !st.isSnap) {
      const c = chipFor(st, ease(ramp01(L.su, 0.45, 0.6)), V);
      if (c) chips.push(c);
      const prev = steps[st.index - 1];
      if (prev && !prev.isSnap && L.su < 0.45) { const p = chipFor(prev, 1 - ease(ramp01(L.su, 0.25, 0.45)), V); if (p) chips.push(p); }
    } else if (seg === "constraints" && model.fitSteps.length) {
      const last = model.fitSteps[model.fitSteps.length - 1];
      const p = chipFor(last, 1 - ease(ramp01(t, model.seg.constraints.t0, model.seg.constraints.t0 + 0.2)), V);
      if (p && p.alpha > 0) chips.push(p);
    }

    const factor = model.slowdown;
    const clockText = (seg === "export" ? `real time ${fmtMs(model.totalMs)} ms` : `real time ${fmtMs(realMs)} ms of ${fmtMs(model.totalMs)} ms`)
      + (factor !== null ? `, shown ${fmtFactor(factor >= 1 ? factor : 1 / factor)} x ${factor >= 1 ? "slower" : "faster"}` : "");

    // badges: files of the run, part.dxf first, 120 ms apart
    const badges = [];
    if (seg === "export") {
      const te = t - exportT0();
      model.outputs.forEach((o, i) => {
        const a = ease(ramp01(te, 0.3 + 0.12 * i, 0.42 + 0.12 * i));
        if (a <= 0) return;
        const sub = [o.bytes !== null ? fmtBytes(o.bytes) : "", o.name.endsWith(".dxf") ? `${model.finalEnts.length} entities` : ""].filter(Boolean).join(", ");
        badges.push({ text: o.name, sub, alpha: a, scale: 0.85 + 0.15 * a });
      });
    }

    const endA = ease(ramp01(t, model.duration - 0.3, model.duration - 0.12));
    const endcard = endA > 0 ? {
      command: "cadflash sketch2dxf photo.png",
      lines: [
        `this sketch: ${model.finalEnts.length} entities, coverage ${model.finalCov.toFixed(3)}, loop ${fmtMs(model.totalMs)} ms`,
        "no LLM, no cloud, laptop CPU",
      ],
      alpha: endA,
    } : null;

    const headA = seg === "intro" ? ease(L.u / 0.35) : seg === "scan" ? 1 - ease(L.u / 0.4) : 0;

    const stepHud = st ? {
      index: st.index, count: steps.length, label: st.isSnap ? st.label.replace(/_/g, " ") : st.label,
      mode: st.isSnap ? "other" : "add",
      confidence: st.confidence, confidenceShown: st.confidence !== null ? st.confidence * ease(ramp01(L.su, 0.4, 0.6)) : null,
      score: st.score, ms: { ...st.ms }, candidatesShown: st.candidatesShown, candidatesTotal: st.candidatesTotal,
    } : null;

    return {
      segment: seg,
      phase,
      headline: headA > 0 ? { text: "Sketch in. Clean DXF out.", alpha: headA } : null,
      step: stepHud,
      metric: { name: "coverage", value, delta, history },
      ops: ents.length,
      counters,
      clock: { realMs, totalMs: model.totalMs, slowdown: factor, text: clockText },
      program,
      programShift: 0,
      chips,
      edit: null,
      badges,
      code: null,
      status: seg === "export" ? model.status : null,
      endcard,
      dim: endcard ? 0.6 * endA : 0,
      credit: model.credit,
      note: "",
    };
  }

  // ---------------------------------------------------------------- interface
  const stage = {
    kind: "sketch",
    canvas,
    duration: model.duration,
    segments: model.segs.map((g) => ({ ...g })),
    ready,
    render(t) {
      if (images) { draw(t); return Promise.resolve(); }
      return ready.then(() => draw(t));
    },
    hud,
    resize() { if (images) sizeCanvas(); },
    // for tests: how lit each snap group's entities are at t (the amber flash), in group order
    snapFlash(t) { return model.groups.map((g) => groupFlash(g, t)); },
    setParam() { return Promise.resolve({ ms: null, source: null }); },
    dispose() { disposed = true; if (canvas.parentNode) canvas.parentNode.removeChild(canvas); },
    // for tests and for the recording's provenance: what the timeline was built from
    info() {
      return {
        steps: model.steps.length, fitSteps: model.fitSteps.length, constraintSteps: model.conSteps.length,
        snapGroups: model.groups.map((g) => ({ kind: g.kind, steps: g.steps.length, t0: g.t0, t1: g.t1, hold: g.hold })),
        beat: model.beat, totalMs: model.totalMs, slowdown: model.slowdown, finalCoverage: model.finalCov,
        entities: model.finalEnts.length, loops: model.nLoops,
      };
    },
  };
  void opts;
  return stage;
}

globalThis.__showcaseStages = globalThis.__showcaseStages || {};
globalThis.__showcaseStages.sketch = createSketchStage;
