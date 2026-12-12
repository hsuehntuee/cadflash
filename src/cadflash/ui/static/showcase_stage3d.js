// cadflash showcase: the mesh stage (plan sections 3 and 6, decisions 0046 and 0048).
// One canvas, one WebGL2 context, two viewports (target with residual heat on the left, rebuild on
// the right) under one orbiting camera. render(t) and hud(t) depend only on the reel, t and (in a
// live edit) the server's answers: no clock, no random number, no style-sheet motion.
import { mat4LookAt, mat4Perspective } from "./gl.js";
import { boxLines, groundGrid, meshGeometry } from "./geometry.js";
import { b64ToBytes, decodeMesh } from "./trace.js";
import { AXIS, COLOR, Renderer, clamp01, cornerHeat, easeInOut, easeOut, edgeDifference, lerp, planeCorners, pulse, smooth, vertexBounds, win } from "./showcase_fx.js";

// ---------------------------------------------------------------- timeline (plan section 6.3)

const INTRO = 1.2, SCAN = 1.3, CLEANUP = 1.2, EDIT_FIRST = 1.8, EDIT_SECOND = 1.2, EXPORT = 0.8, END = 0.8;
const BUILD_MAX = 9.0, STEP_SLOW = 0.9, STEP_FAST = 0.5, STEP_MIN = 0.3, SLOW_STEPS = 3;
// beats of a step as shares of its length (plan section 3.1)
const B_CAND = 0.18, B_LOCK = 0.5, B_APPLY = 0.65, B_VERIFY = 0.93;
const r6 = (x) => Math.round(x * 1e6) / 1e6;

export function stepLengths(n) {
  const lens = [];
  for (let i = 0; i < n; i++) lens.push(i < SLOW_STEPS ? STEP_SLOW : STEP_FAST);
  const sum = lens.reduce((a, b) => a + b, 0);
  if (sum > BUILD_MAX && n > SLOW_STEPS) {
    const head = lens.slice(0, SLOW_STEPS).reduce((a, b) => a + b, 0);
    const each = Math.max(STEP_MIN, (BUILD_MAX - head) / (n - SLOW_STEPS));
    for (let i = SLOW_STEPS; i < n; i++) lens[i] = each;
  }
  return lens;
}

// The drag of one sweep in shares of its window (decision 0054 item 9): the slider holds its first
// value while the camera eases to the edited feature (EDIT_EASE seconds), is dragged to the last
// stop, holds there, and comes back to about 60%.
export const EDIT_EASE = 0.4;
export function dragShares(d) {
  const s0 = Math.min(0.5, Math.max(0.18, (EDIT_EASE + 0.02) / Math.max(d, 1e-6)));
  const s1 = Math.max(0.5, s0 + 0.25);
  const s2 = Math.min(0.95, s1 + 0.1);
  const s3 = Math.max(s2, Math.min(0.92, s2 + 0.25));
  return [s0, s1, s2, s3];
}

// a sweep is usable when it has at least two stops with one mesh each
export function usableSweeps(reel) {
  const sw = reel && reel.edit && Array.isArray(reel.edit.sweeps) ? reel.edit.sweeps : [];
  return sw.filter((s) => s && Array.isArray(s.values) && Array.isArray(s.meshes) && s.values.length >= 2 &&
    s.meshes.length === s.values.length && typeof s.param === "string").slice(0, 2);
}

export function meshTimeline(reel) {
  const steps = Array.isArray(reel.steps) ? reel.steps : [];
  const sweeps = usableSweeps(reel);
  const segments = [];
  let t = 0;
  const add = (id, label, d) => {
    if (!(d > 0)) return null;
    const s = { id, label, t0: r6(t), t1: r6(t + d) };
    segments.push(s);
    t += d;
    return s;
  };
  add("intro", "intro", INTRO);
  add("scan", "scan", SCAN);
  const lens = stepLengths(steps.length);
  const buildStart = t;
  const stepWins = [];
  let acc = buildStart;
  for (const d of lens) { stepWins.push({ t0: r6(acc), t1: r6(acc + d), d }); acc += d; }
  add("build", "build", lens.reduce((a, b) => a + b, 0));
  add("cleanup", "clean-up", CLEANUP);
  const editStart = t;
  const sweepWins = [];
  sweeps.forEach((s, k) => {
    const d = k === 0 ? EDIT_FIRST : EDIT_SECOND;
    const t0 = editStart + sweepWins.reduce((a, w) => a + w.d, 0);
    sweepWins.push({ t0: r6(t0), t1: r6(t0 + d), d, sweep: s });
  });
  add("edit", "edit", sweepWins.reduce((a, w) => a + w.d, 0));
  add("export", "export", EXPORT);
  add("end", "end", END);
  return { segments, steps: stepWins, sweeps: sweepWins, duration: r6(t), buildSeconds: lens.reduce((a, b) => a + b, 0) };
}

// ---------------------------------------------------------------- formatting (no locale)

export function fmtInt(x) {
  const n = Math.round(Math.abs(x)).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return (x < -0.5 ? "-" : "") + n;
}
const fmtMs = (x) => (x < 10 ? (Math.round(x * 10) / 10).toFixed(1) : fmtInt(x));
const fmtFactor = (x) => (x < 10 ? x.toFixed(1) : fmtInt(x));
const fmtScore = (x) => { const a = Math.abs(x); return a === 0 ? "0" : a < 0.01 ? x.toPrecision(2) : a < 1 ? x.toFixed(3) : a < 10 ? x.toFixed(2) : a < 1000 ? x.toFixed(1) : fmtInt(x); };
const num = (x) => typeof x === "number" && isFinite(x);
export function fmtBytes(b) {
  if (!num(b)) return "";
  if (b < 1024) return `${fmtInt(b)} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(b < 10240 ? 1 : 0)} KB`;
  return `${(b / 1048576).toFixed(1)} MB`;
}
const signOf = (mode) => (mode === "add" ? "+" : mode === "cut" ? "-" : "~");
const fmtValue = (v, span) => (span >= 20 ? v.toFixed(1) : span >= 2 ? v.toFixed(2) : v.toFixed(3));

// ---------------------------------------------------------------- camera

const FOV = (28 * Math.PI) / 180;
const EL0 = 42;      // degrees
const AZ0 = -55;     // degrees, the viewer's default
const ORBIT = 50;    // degrees over scan + build (decision 0048 item 5)
const FILL = 1.0;    // of the bounding-box corners; the part itself lies inside its box, so it stays in view
const RESERVE_BOTTOM = 0.16, RESERVE_TOP = 0.07; // shares of a view's height kept for the heads-up display
const DEG = Math.PI / 180;

function basis(az, el) {
  const a = az * DEG, e = el * DEG;
  const back = [Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)];
  let right = [-back[1], back[0], 0];
  const l = Math.hypot(right[0], right[1]) || 1;
  right = [right[0] / l, right[1] / l, 0];
  const up = [back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2], back[0] * right[1] - back[1] * right[0]];
  return { back, right, up };
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

// ---------------------------------------------------------------- the edited feature (D2 item 1)

const FEAT_FILL = 0.65;    // share of the view the changed box fills in the binding direction
const FEAT_MIN_H = 0.32;    // ... and at least this share of the view's height (plan: at least a quarter)
const FEAT_EL = [20, 35, 50, 65];
const FEAT_AZ_STEP = 15;
const FEAT_SIDE = 0.12;    // the window that picks the side: the feature's box, at least this share of the diagonal
const FEAT_CONTEXT = 0.3;  // the view shows at least a sphere of this share of the diagonal around the feature
const FEAT_RES = 64;       // pixels per side of the depth images that pick the side

// one key per triangle: its three corners rounded to 1 micrometre, in sorted order
function triKeys(m) {
  const v = m.vertices, f = m.faces, out = new Array(f.length / 3);
  const corner = (j) => `${Math.round(v[3 * j] * 1000)},${Math.round(v[3 * j + 1] * 1000)},${Math.round(v[3 * j + 2] * 1000)}`;
  for (let i = 0; i < f.length; i += 3) out[i / 3] = [corner(f[i]), corner(f[i + 1]), corner(f[i + 2])].sort().join("|");
  return out;
}

// per triangle of m: unit normal, plane offset, and the three inward edge planes (16 numbers)
function triTable(m) {
  const v = m.vertices, f = m.faces, n = f.length / 3, T = new Float64Array(n * 16);
  for (let i = 0; i < n; i++) {
    const P = [0, 1, 2].map((k) => { const j = f[3 * i + k]; return [v[3 * j], v[3 * j + 1], v[3 * j + 2]]; });
    const u = [P[1][0] - P[0][0], P[1][1] - P[0][1], P[1][2] - P[0][2]], w = [P[2][0] - P[0][0], P[2][1] - P[0][1], P[2][2] - P[0][2]];
    const nn = norm([u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]);
    T.set([nn[0], nn[1], nn[2], dot(nn, P[0])], i * 16);
    for (let e = 0; e < 3; e++) {
      const a = P[e], b = P[(e + 1) % 3], d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const en = norm([nn[1] * d[2] - nn[2] * d[1], nn[2] * d[0] - nn[0] * d[2], nn[0] * d[1] - nn[1] * d[0]]);
      T.set([en[0], en[1], en[2], dot(en, a)], i * 16 + 4 + 4 * e);
    }
  }
  return T;
}

// is the point p within tol of a triangle of the table T?
function onSurface(T, p, tol) {
  for (let i = 0; i < T.length; i += 16) {
    const dn = T[i] * p[0] + T[i + 1] * p[1] + T[i + 2] * p[2] - T[i + 3];
    if (dn > tol || dn < -tol) continue;
    let inside = true;
    for (let o = i + 4; o < i + 16; o += 4) if (T[o] * p[0] + T[o + 1] * p[1] + T[o + 2] * p[2] - T[o + 3] < -tol) { inside = false; break; }
    if (inside) return true;
  }
  return false;
}

// triangles of mesh m that the other stop does not have: their key is not in `other` and their
// centroid does not lie on the other stop's surface (a face only cut into new triangles is not a
// change). [{p (corners), n (unit), area, cen, mesh}]
function changedTris(m, keys, other, otherTable, tol) {
  const v = m.vertices, f = m.faces, out = [];
  for (let i = 0; i < keys.length; i++) {
    if (other.has(keys[i])) continue;
    const p = [0, 1, 2].map((k) => { const j = f[3 * i + k]; return [v[3 * j], v[3 * j + 1], v[3 * j + 2]]; });
    const u = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]], w = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    const c = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const l = Math.hypot(c[0], c[1], c[2]);
    if (!(l > 0)) continue;
    const cen = [(p[0][0] + p[1][0] + p[2][0]) / 3, (p[0][1] + p[1][1] + p[2][1]) / 3, (p[0][2] + p[1][2] + p[2][2]) / 3];
    if (onSurface(otherTable, cen, tol)) continue;
    out.push({ p, n: [c[0] / l, c[1] / l, c[2] / l], area: l / 2, cen, mesh: m });
  }
  return out;
}

// Depth image of mesh m, seen along -back (orthographic), N x N pixels over the square of half
// size `half` around c in the (right, up) plane: per pixel the largest depth along back (the
// surface nearest the eye), -Infinity where the mesh does not cover it.
function depthImage(m, c, back, right, up, half, N) {
  const v = m.vertices, f = m.faces, nv = v.length / 3;
  const X = new Float64Array(nv), Y = new Float64Array(nv), Z = new Float64Array(nv);
  const k = N / (2 * half);
  for (let i = 0; i < nv; i++) {
    const p = [v[3 * i] - c[0], v[3 * i + 1] - c[1], v[3 * i + 2] - c[2]];
    X[i] = (dot(p, right) + half) * k; Y[i] = (half - dot(p, up)) * k; Z[i] = dot(p, back);
  }
  const D = new Float64Array(N * N).fill(-Infinity);
  for (let i = 0; i < f.length; i += 3) {
    const a = f[i], b = f[i + 1], cc = f[i + 2];
    const area = (X[b] - X[a]) * (Y[cc] - Y[a]) - (Y[b] - Y[a]) * (X[cc] - X[a]);
    if (Math.abs(area) < 1e-12) continue;
    const x0 = Math.max(0, Math.floor(Math.min(X[a], X[b], X[cc]))), x1 = Math.min(N - 1, Math.ceil(Math.max(X[a], X[b], X[cc])));
    const y0 = Math.max(0, Math.floor(Math.min(Y[a], Y[b], Y[cc]))), y1 = Math.min(N - 1, Math.ceil(Math.max(Y[a], Y[b], Y[cc])));
    for (let y = y0; y <= y1; y++) {
      const py = y + 0.5;
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5;
        const w0 = ((X[b] - px) * (Y[cc] - py) - (Y[b] - py) * (X[cc] - px)) / area;
        const w1 = ((X[cc] - px) * (Y[a] - py) - (Y[cc] - py) * (X[a] - px)) / area;
        const w2 = 1 - w0 - w1;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        const z = w0 * Z[a] + w1 * Z[b] + w2 * Z[cc];
        if (z > D[y * N + x]) D[y * N + x] = z;
      }
    }
  }
  return D;
}

// ---------------------------------------------------------------- the stage

class MeshStage {
  constructor(host, reel, opts) {
    this.host = host;
    this.reel = reel;
    this.opts = opts || {};
    this.live = this.opts.live && typeof this.opts.live.execute === "function" ? this.opts.live : null;
    const tl = meshTimeline(reel);
    this.tl = tl;
    this.duration = tl.duration;
    this.segments = tl.segments.map((s) => ({ ...s }));
    this.ticks = tl.steps.map((w) => w.t0);
    this.seg = Object.fromEntries(tl.segments.map((s) => [s.id, s]));
    this.steps = Array.isArray(reel.steps) ? reel.steps : [];
    this.final = reel.final || {};
    this.timing = reel.timing || {};
    this.source = reel.source || {};
    const b = reel.bounds;
    this.bounds = Array.isArray(b) && b.length === 2 ? [...b[0], ...b[1]] : null;

    this.canvas = document.createElement("canvas");
    this.canvas.className = "sc-canvas";
    host.appendChild(this.canvas);
    const gl = this.canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true });
    if (!gl) { this.canvas.remove(); throw new Error("WebGL2 is not available in this browser"); }
    this.gl = gl;
    this.r = new Renderer(gl);
    this.cache = new Map();          // name -> GPU object (lazily built, kept until dispose)
    this.liveCache = new Map();      // value key -> {obj, ms, volume} | null (failed)
    this.liveOrder = [];
    this.livePending = new Map();
    this.liveChain = Promise.resolve();
    this.liveTicket = 0;
    this.liveError = null;
    this.override = null;
    this.userAz = 0;
    this.userEl = 0;
    this.lastCams = [null, null]; // the cameras of the last draw, for tests (probe)

    this.target = this.buildTarget();
    if (!this.bounds) this.bounds = this.target ? this.target.bounds : [-1, -1, -1, 1, 1, 1];
    const B = this.bounds;
    this.center = [(B[0] + B[3]) / 2, (B[1] + B[4]) / 2, (B[2] + B[5]) / 2];
    this.diag = Math.hypot(B[3] - B[0], B[4] - B[1], B[5] - B[2]) || 1;
    this.radius = this.diag / 2;
    this.ground = B[2] - this.diag * 0.002;
    this.buildEnvironment();
    this.resize();
  }

  // ------------------------------------------------------------ data -> GPU

  buildTarget() {
    const t = this.reel.target;
    const m = t && decodeMesh(t.mesh);
    if (!m) return null;
    const geom = meshGeometry(m.vertices, m.faces);
    const obj = this.r.meshObject(geom, true);
    return { obj, faces: m.faces, bounds: vertexBounds(m.vertices), heatKey: null, corner: new Map() };
  }

  heatBytes(k) {
    // k = -1: before step 0; k >= 0: after step k; null: no heat
    if (k === null) return null;
    const src = k < 0 ? this.reel.target && this.reel.target.heat0 : this.steps[k] && this.steps[k].heat;
    if (typeof src !== "string") return null;
    const key = "bytes" + k;
    if (!this.cache.has(key)) this.cache.set(key, b64ToBytes(src));
    return this.cache.get(key);
  }

  cornerHeatOf(k) {
    const T = this.target;
    const key = String(k);
    if (!T.corner.has(key)) T.corner.set(key, cornerHeat(this.heatBytes(k), T.faces));
    return T.corner.get(key);
  }

  bindHeat(a, b) {
    const T = this.target;
    const key = `${a}|${b}`;
    if (T.heatKey === key) return;
    this.r.update(T.obj.surf, 2, this.cornerHeatOf(a));
    this.r.update(T.obj.surf, 3, this.cornerHeatOf(b));
    T.heatKey = key;
  }

  meshObj(key, payload) {
    if (this.cache.has(key)) return this.cache.get(key);
    let out = null;
    const m = payload && decodeMesh(payload);
    if (m) {
      const geom = meshGeometry(m.vertices, m.faces);
      out = { ...this.r.meshObject(geom), bounds: vertexBounds(m.vertices), edgesRaw: geom.edges };
    }
    this.cache.set(key, out);
    return out;
  }

  state(i) { return i < 0 ? null : this.meshObj("state" + i, this.steps[i] && this.steps[i].state); }
  finalObj() { return this.meshObj("final", this.final.mesh) || this.state(this.steps.length - 1); }
  ghost(i, j) {
    const c = this.candidates(i)[j];
    return c && c.ghost ? this.meshObj(`ghost${i}.${j}`, c.ghost) : null;
  }
  stopObj(sweep, idx) { return this.meshObj(`stop:${sweep.param}:${idx}`, sweep.meshes[idx]); }

  candidates(i) { const s = this.steps[i]; return s && Array.isArray(s.candidates) ? s.candidates : []; }
  chosenIndex(i) {
    const s = this.steps[i], c = this.candidates(i);
    if (s && s.chosen && Number.isInteger(s.chosen.candidate) && c[s.chosen.candidate]) return s.chosen.candidate;
    const k = c.findIndex((x) => x && x.chosen);
    return k >= 0 ? k : null;
  }

  // edges that step i removes (prev not in new) and adds (new not in prev); for steps without a tool solid
  edgeDiff(i) {
    const key = "ediff" + i;
    if (this.cache.has(key)) return this.cache.get(key);
    const a = this.state(i - 1), b = this.state(i);
    let out = null;
    if (a && b) {
      const q = this.diag * 2e-3;
      out = { removed: this.r.linesObject(edgeDifference(a.edgesRaw, b.edgesRaw, q)),
        added: this.r.linesObject(edgeDifference(b.edgesRaw, a.edgesRaw, q)) };
    } else if (b) out = { removed: null, added: b.edges };
    this.cache.set(key, out);
    return out;
  }

  regionBoxes(i) {
    const key = "regions" + i;
    if (this.cache.has(key)) return this.cache.get(key);
    const s = this.steps[i];
    // boxes are drawn inside the target's bounds (grown by 4%): a scan region is a part of the part
    const B = this.bounds, g = this.diag * 0.04;
    const list = (s && Array.isArray(s.regions) ? s.regions : [])
      .filter((b) => Array.isArray(b) && b.length === 6 && b.every(num)).slice(0, 16)
      .map((b) => b.map((x, k) => (k < 3 ? Math.max(x, B[k] - g) : Math.min(x, B[k] + g))))
      .filter((b) => b[0] < b[3] && b[1] < b[4] && b[2] < b[5])
      .map((b) => ({ box: b, obj: this.r.linesObject(boxLines(b)) }));
    this.cache.set(key, list);
    return list;
  }

  buildEnvironment() {
    const B = this.bounds, r = this.r;
    const g = groundGrid(B);
    this.grid = { minor: r.linesObject(g.minor), major: r.linesObject(g.major), radius: g.radius, center: g.center };
    const dx = B[3] - B[0], dy = B[4] - B[1], m = 0.3 * Math.max(dx, dy);
    const cx = this.center[0], cy = this.center[1], z = this.ground + this.diag * 0.0005;
    const corners = [[B[0] - m, B[1] - m, z], [B[3] + m, B[1] - m, z], [B[3] + m, B[4] + m, z], [B[0] - m, B[4] + m, z]];
    this.shadow = { obj: r.quadObject(corners, corners.map((p) => [p[0] - cx, p[1] - cy])), half: [dx / 2, dy / 2], soft: 0.22 * Math.max(dx, dy) };
    this.bbox = r.linesObject(boxLines(B));
    this.planes = [0, 1, 2].map((axis) => {
      const c = planeCorners(B, axis, 0, 0.08);
      const loop = new Float32Array(24);
      for (let k = 0; k < 4; k++) { loop.set(c[k], k * 6); loop.set(c[(k + 1) % 4], k * 6 + 3); }
      return { quad: r.quadObject(c, [[0, 0], [1, 0], [1, 1], [0, 1]]), border: r.linesObject(loop) };
    });
  }

  // ------------------------------------------------------------ camera

  azAt(t) {
    const S = this.seg;
    const scanT0 = S.scan ? S.scan.t0 : INTRO;
    const buildT1 = S.build ? S.build.t1 : S.scan ? S.scan.t1 : scanT0 + 1;
    const rate = ORBIT / Math.max(buildT1 - scanT0, 1e-3);
    if (t < scanT0) return AZ0 - 20 * (1 - easeOut(t / scanT0));
    const orbitEnd = S.cleanup ? S.cleanup.t1 : buildT1;
    if (t <= orbitEnd) return AZ0 + rate * (t - scanT0);
    let az = AZ0 + rate * (orbitEnd - scanT0);
    if (S.edit) {
      const dec = Math.min(0.6, S.edit.t1 - S.edit.t0);
      const tau = Math.min(Math.max(t, S.edit.t0), S.edit.t1) - S.edit.t0;
      az += rate * (tau < dec ? tau - (tau * tau) / (2 * dec) : dec / 2);
      if (t <= S.edit.t1) return az;
    }
    if (S.export) {
      az += 30 * easeInOut(win(t, S.export.t0, S.export.t1));
      if (t <= S.export.t1) return az;
    }
    return az;
  }

  // azimuth range of the scripted camera over [t0, t1]
  sampleAz(t0 = 0, t1 = this.duration) {
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k <= 240; k++) {
      const a = this.azAt(t0 + ((t1 - t0) * k) / 240);
      lo = Math.min(lo, a); hi = Math.max(hi, a);
    }
    return [lo, hi];
  }

  // Camera distance at t: the bounds must fit at every azimuth the scripted camera shows within
  // one second of t (a windowed maximum), smoothed over one second so that the zoom is slow. The
  // average of window maxima is never below the need at t, so the part never leaves the view.
  distanceAt(t, aspect) {
    const key = aspect.toFixed(5);
    if (!this.fits || this.fits.key !== key) {
      const dt = 0.05, n = Math.ceil(this.duration / dt) + 1;
      const need = [];
      for (let k = 0; k < n; k++) { const a = this.azAt(k * dt); need.push(this.fitDistance(aspect, [a, a])); }
      const W = Math.round(1 / dt), M = Math.round(0.5 / dt);
      const mx = need.map((_, k) => { let m = 0; for (let q = Math.max(0, k - W); q <= Math.min(n - 1, k + W); q++) m = Math.max(m, need[q]); return m; });
      const sm = mx.map((_, k) => { let a = 0, c = 0; for (let q = k - M; q <= k + M; q++) { a += mx[Math.max(0, Math.min(n - 1, q))]; c++; } return a / c; });
      this.fits = { key, dt, sm };
    }
    const { dt, sm } = this.fits;
    const x = Math.max(0, Math.min(sm.length - 1, t / dt)), k = Math.floor(x), f = x - k;
    return k + 1 < sm.length ? lerp(sm[k], sm[k + 1], f) : sm[k];
  }

  // distance at which the bounds fit every view direction of the scripted orbit
  fitDistance(aspect, azRange) {
    const B = this.bounds, c = this.center;
    const corners = [];
    for (const x of [B[0], B[3]]) for (const y of [B[1], B[4]]) for (const z of [B[2], B[5]]) corners.push([x - c[0], y - c[1], z - c[2]]);
    const tanH = Math.tan(FOV / 2);
    const fy = (1 - RESERVE_BOTTOM - RESERVE_TOP) * FILL, fx = FILL;
    let need = this.radius * 1.2;
    const [lo, hi] = azRange;
    const steps = hi > lo ? 24 : 0;
    for (let k = 0; k <= steps; k++) {
      const { back, right, up } = basis(lo + ((hi - lo) * k) / Math.max(steps, 1), EL0);
      for (const p of corners) {
        const z = dot(p, back), x = Math.abs(dot(p, right)), y = dot(p, up);
        // NDC y after the shift must stay inside [-fy, fy] around the shifted centre
        need = Math.max(need, z + x / (tanH * aspect * fx), z + Math.abs(y) / (tanH * fy));
      }
    }
    return need;
  }

  // ------------------------------------------------------------ edit camera (D2 item 1)

  // the triangles that differ between the first and the last stop of sweep k, and their box
  changedOf(k) {
    const key = "changed" + k;
    if (this.cache.has(key)) return this.cache.get(key);
    let out = null;
    const W = this.tl.sweeps[k];
    const sw = W && W.sweep;
    const a = sw && decodeMesh(sw.meshes[0]), b = sw && decodeMesh(sw.meshes[sw.meshes.length - 1]);
    if (a && b) {
      const ka = triKeys(a), kb = triKeys(b), tol = this.diag * 1e-4;
      const tris = [...changedTris(a, ka, new Set(kb), triTable(b), tol), ...changedTris(b, kb, new Set(ka), triTable(a), tol)];
      if (tris.length) {
        // the feature is the largest group (by area) of changed triangles whose boxes touch: a hole
        // through two lugs is two features, and the camera looks at one of them
        const boxOf = (list) => {
          const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
          for (const t of list) for (const p of t.p) for (let q = 0; q < 3; q++) { box[q] = Math.min(box[q], p[q]); box[q + 3] = Math.max(box[q + 3], p[q]); }
          return box;
        };
        const g = this.diag * 0.01, n = tris.length, parent = tris.map((_, i) => i);
        const find = (i) => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
        const tb = tris.map((t) => boxOf([t]));
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
          const a = tb[i], b = tb[j];
          if (a[0] <= b[3] + g && b[0] <= a[3] + g && a[1] <= b[4] + g && b[1] <= a[4] + g && a[2] <= b[5] + g && b[2] <= a[5] + g) {
            const ri = find(i), rj = find(j);
            if (ri !== rj) parent[Math.max(ri, rj)] = Math.min(ri, rj);
          }
        }
        const byRoot = new Map();
        tris.forEach((t, i) => { const r = find(i); if (!byRoot.has(r)) byRoot.set(r, { area: 0, tris: [], first: i }); const G = byRoot.get(r); G.area += t.area; G.tris.push(t); });
        const groups = [...byRoot.values()].sort((x, y) => (y.area - x.area) || (x.first - y.first)).slice(0, 4);
        for (const G of groups) G.box = boxOf(G.tris);
        out = { groups, nGroups: byRoot.size, all: tris, allBox: boxOf(tris) };
      }
    }
    this.cache.set(key, out);
    return out;
  }

  // Where the camera looks during sweep k: one group of changed triangles (a feature), from the
  // direction in which the first and the last stop differ on the most pixels around it (depth
  // images of both stops, occlusion included): the side on which the change is largest on screen.
  // Ties go to the side nearest the orbit at the edit's start. Of the (at most four largest)
  // groups, the one that shows the most change wins.
  featurePose(k) {
    const key = "pose" + k;
    if (this.cache.has(key)) return this.cache.get(key);
    let out = null;
    const ch = this.changedOf(k);
    const W = this.tl.sweeps[k];
    const A = ch && decodeMesh(W.sweep.meshes[0]), Bm = ch && decodeMesh(W.sweep.meshes[W.sweep.meshes.length - 1]);
    const az0 = this.seg.edit ? this.azAt(this.seg.edit.t0) : AZ0;
    const tol = this.diag * 1e-3, N = FEAT_RES;
    for (const G of ch && A && Bm ? ch.groups : []) {
      const B = G.box;
      const center = [(B[0] + B[3]) / 2, (B[1] + B[4]) / 2, (B[2] + B[5]) / 2];
      const m = FEAT_SIDE * this.diag;
      const frame = [0, 1, 2].map((q) => Math.max(B[q + 3] - B[q], m) / 2);
      const half = 1.2 * Math.hypot(frame[0], frame[1], frame[2]);
      const scores = [];
      let best = null;
      for (const el of FEAT_EL) {
        for (let az = 0; az < 360; az += FEAT_AZ_STEP) {
          const { back, right, up } = basis(az, el);
          const da = depthImage(A, center, back, right, up, half, N), db = depthImage(Bm, center, back, right, up, half, N);
          let n = 0;
          for (let i = 0; i < N * N; i++) {
            const a = da[i], b = db[i];
            if (a === -Infinity ? b !== -Infinity : b === -Infinity || Math.abs(a - b) > tol) n++;
          }
          const dz = (((az - az0) % 360) + 540) % 360 - 180;
          const s = (n / (N * N)) * (1 + 0.15 * Math.cos(dz * DEG));
          scores.push([az, el, Math.round(s * 10000) / 10000]);
          if (!best || s > best.s + 1e-9) best = { s, az: az0 + dz, el };
        }
      }
      if (best) G.best = { s: Math.round(best.s * 10000) / 10000, az: best.az, el: best.el };
      if (best && best.s > 0 && (!out || best.s > out.score + 1e-9)) {
        out = { center, box: B, az: best.az, el: best.el, score: best.s, dists: new Map(), scores, triangles: G.tris.length };
      }
    }
    this.cache.set(key, out);
    return out;
  }

  // for tests and the report: what the edit camera looks at, per sweep
  featureInfo() {
    return this.tl.sweeps.map((W, k) => {
      const ch = this.changedOf(k), p = this.featurePose(k);
      return { param: W.sweep.param, triangles: ch ? ch.all.length : 0, groups: ch ? ch.nGroups : 0, featureTriangles: p ? p.triangles : 0,
        box: p ? p.box.slice() : null, allBox: ch ? ch.allBox.slice() : null,
        az: p ? p.az : null, el: p ? p.el : null, scores: p ? p.scores : null,
        candidates: ch ? ch.groups.map((G) => ({ triangles: G.tris.length, area: Math.round(G.area * 10) / 10, box: G.box.map((x) => Math.round(x * 100) / 100), best: G.best || null })) : [] };
    });
  }

  // distance at which the changed box fills FEAT_FILL of the view (both ways) and at least
  // FEAT_MIN_H of its height
  featureDist(pose, aspect) {
    const key = aspect.toFixed(5);
    if (pose.dists.has(key)) return pose.dists.get(key);
    const B = pose.box, c = pose.center;
    const { back, right, up } = basis(pose.az, pose.el);
    const pts = [];
    for (const x of [B[0], B[3]]) for (const y of [B[1], B[4]]) for (const z of [B[2], B[5]]) {
      const p = [x - c[0], y - c[1], z - c[2]];
      pts.push({ z: dot(p, back), x: dot(p, right), y: dot(p, up) });
    }
    const tanH = Math.tan(FOV / 2), fy = 1 - RESERVE_BOTTOM - RESERVE_TOP;
    const zmax = Math.max(...pts.map((p) => p.z));
    let d = zmax + this.diag * 0.02;
    for (const p of pts) d = Math.max(d, p.z + Math.abs(p.x) / (tanH * aspect * FEAT_FILL), p.z + Math.abs(p.y) / (tanH * fy * FEAT_FILL));
    // some of the part around the feature, unless that leaves the feature under FEAT_MIN_H of the height
    d = Math.max(d, (0.5 * FEAT_CONTEXT * this.diag) / (tanH * Math.min(fy, aspect) * FEAT_FILL));
    const share = (D) => { const ys = pts.map((p) => p.y / ((D - p.z) * tanH)); return (Math.max(...ys) - Math.min(...ys)) / 2; };
    if (share(d) < FEAT_MIN_H) {
      let lo = zmax + this.diag * 0.02, hi = d;
      if (share(lo) >= FEAT_MIN_H) {
        for (let it = 0; it < 50; it++) { const m = (lo + hi) / 2; if (share(m) >= FEAT_MIN_H) lo = m; else hi = m; }
        d = lo;
      }
    }
    pose.dists.set(key, d);
    return d;
  }

  // {from, to, k} of the edit camera at t: from/to are poses (null = the scripted orbit), k the
  // eased share between them; null when the edit camera is not in use
  editBlend(t) {
    const S = this.seg, W = this.tl.sweeps;
    if (!S.edit || !W.length || t < S.edit.t0) return null;
    if (S.export && t >= S.export.t0) {
      const k = easeInOut(win(t, S.export.t0, S.export.t0 + EDIT_EASE));
      if (k >= 1) return null;
      return { from: this.featurePose(W.length - 1), to: null, k };
    }
    if (t >= S.edit.t1) return null;
    let i = W.length - 1;
    for (let q = 0; q < W.length; q++) if (t < W[q].t1) { i = q; break; }
    const k = easeInOut(win(t, W[i].t0, W[i].t0 + EDIT_EASE));
    return { from: i > 0 ? this.featurePose(i - 1) : null, to: this.featurePose(i), k };
  }

  camera(t, rect) {
    const blend = this.editBlend(t);
    if (blend && (blend.from || blend.to)) return this.cameraBlend(t, rect, blend);
    const az = this.azAt(t) + this.userAz;
    const el = Math.max(-75, Math.min(80, EL0 + this.userEl));
    const { back, right, up } = basis(az, el);
    const aspect = rect.w / Math.max(rect.h, 1);
    const dist = this.distanceAt(t, aspect);
    const c = this.center;
    return this.cameraAt(back, right, up, dist, c, aspect);
  }

  cameraBlend(t, rect, blend) {
    const aspect = rect.w / Math.max(rect.h, 1);
    const orbit = () => ({ az: this.azAt(t), el: EL0, c: this.center, dist: this.distanceAt(t, aspect) });
    const of = (p) => (p ? { az: p.az, el: p.el, c: p.center, dist: this.featureDist(p, aspect) } : orbit());
    const A = of(blend.from), Bp = of(blend.to), k = blend.k;
    const da = (((Bp.az - A.az) % 360) + 540) % 360 - 180;
    const az = A.az + da * k + this.userAz;
    const el = Math.max(-75, Math.min(80, lerp(A.el, Bp.el, k) + this.userEl));
    const c = [lerp(A.c[0], Bp.c[0], k), lerp(A.c[1], Bp.c[1], k), lerp(A.c[2], Bp.c[2], k)];
    // the distance blends in log space, so a zoom reads as an even move
    const dist = Math.exp(lerp(Math.log(A.dist), Math.log(Bp.dist), k));
    const { back, right, up } = basis(az, el);
    return this.cameraAt(back, right, up, dist, c, aspect);
  }

  cameraAt(back, right, up, dist, c, aspect) {
    const eye = [c[0] + dist * back[0], c[1] + dist * back[1], c[2] + dist * back[2]];
    const near = Math.max(dist - this.radius * 3, dist * 0.05), far = dist + this.radius * 4;
    const proj = mat4Perspective(FOV, aspect, near, far);
    const ty = RESERVE_BOTTOM - RESERVE_TOP;
    for (const k of [1, 5, 9, 13]) proj[k] += ty * proj[k + 2];
    const view = mat4LookAt(eye, c, [0, 0, 1]);
    const vp = mul(proj, view);
    const key = norm([-0.45 * right[0] + 0.75 * up[0] + 0.55 * back[0], -0.45 * right[1] + 0.75 * up[1] + 0.55 * back[1], -0.45 * right[2] + 0.75 * up[2] + 0.55 * back[2]]);
    const fill = norm([0.7 * right[0] - 0.1 * up[0] + 0.4 * back[0], 0.7 * right[1] - 0.1 * up[1] + 0.4 * back[1], 0.7 * right[2] - 0.1 * up[2] + 0.4 * back[2]]);
    return { vp, eye, key, fill };
  }

  // views in CSS pixels of the host
  views() {
    const W = this.size.w, H = this.size.h;
    const gap = Math.round((W * 16) / 984);
    const vw = (W - gap) / 2;
    return [{ x: 0, y: 0, w: vw, h: H }, { x: vw + gap, y: 0, w: vw, h: H }];
  }

  // world point -> 0..1 of the host box (y down), for chips
  project(t, viewIndex, p) {
    const rect = this.views()[viewIndex];
    const { vp } = this.camera(t, rect);
    const x = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
    const y = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
    const w = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
    if (!(w > 1e-9)) return null;
    const nx = x / w, ny = y / w;
    return { x: (rect.x + (nx * 0.5 + 0.5) * rect.w) / this.size.w, y: (rect.y + (0.5 - ny * 0.5) * rect.h) / this.size.h };
  }

  orbit(dAz, dEl) {
    this.userAz += dAz;
    this.userEl = Math.max(-60, Math.min(50, this.userEl + dEl));
  }

  resize() {
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.size = { w, h, dpr };
    const W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (this.canvas.width !== W) this.canvas.width = W;
    if (this.canvas.height !== H) this.canvas.height = H;
  }

  // ------------------------------------------------------------ where are we

  at(t) {
    const segs = this.segments;
    let s = segs[segs.length - 1];
    for (const x of segs) if (t < x.t1) { s = x; break; }
    const out = { seg: s, id: s.id, t };
    if (s.id === "build") {
      const W = this.tl.steps;
      let i = W.length - 1;
      for (let k = 0; k < W.length; k++) if (t < W[k].t1) { i = k; break; }
      out.step = i;
      out.u = clamp01((t - W[i].t0) / W[i].d);
    } else if (s.id === "edit") {
      const W = this.tl.sweeps;
      let k = W.length - 1;
      for (let q = 0; q < W.length; q++) if (t < W[q].t1) { k = q; break; }
      out.sweep = k;
      out.u = clamp01((t - W[k].t0) / W[k].d);
    } else out.u = win(t, s.t0, s.t1);
    return out;
  }

  // geometry of the apply beat of step i: the moving plane, or null for a cross-fade
  applyPlane(i) {
    const s = this.steps[i], ch = s && s.chosen;
    if (!ch || !Number.isInteger(ch.axis) || ch.axis < 0 || ch.axis > 2) return null;
    const a = ch.axis, B = this.bounds;
    let span = Array.isArray(ch.span) && ch.span.length === 2 && ch.span.every(num) ? ch.span.slice() : [B[a], B[a + 3]];
    if (span[0] > span[1]) span = [span[1], span[0]];
    const m = (span[1] - span[0]) * 0.02 + this.diag * 0.002;
    const mode = ch.mode === "cut" ? "cut" : ch.mode === "add" ? "add" : null;
    if (!mode) return null;
    return { axis: a, lo: span[0] - m, hi: span[1] + m, mode };
  }

  // scripted slider value of a sweep at local u of a window of d seconds (plan section 3:
  // value0 -> last stop -> about 60%; dragShares keeps it still while the camera moves)
  editPath(sweep, u, d) {
    const v = sweep.values, lo = v[0], hi = v[v.length - 1];
    const v0 = Math.min(hi, Math.max(lo, num(sweep.value0) ? sweep.value0 : lo));
    const v60 = lo + 0.6 * (hi - lo);
    const [s0, s1, s2, s3] = dragShares(d);
    let value = v0;
    if (u >= s0 && u < s1) value = lerp(v0, hi, easeInOut(win(u, s0, s1)));
    else if (u >= s1 && u < s2) value = hi;
    else if (u >= s2) value = lerp(hi, v60, easeInOut(win(u, s2, s3)));
    return value;
  }

  // per sweep: when the drag leaves the first value (the camera has settled), when it reaches the
  // last stop, and when it leaves it again
  editMarks() {
    return this.tl.sweeps.map((W) => {
      const [s0, s1, s2] = dragShares(W.d);
      return { param: W.sweep.param, start: r6(W.t0 + s0 * W.d), end: r6(W.t0 + s1 * W.d), release: r6(W.t0 + s2 * W.d) };
    });
  }

  nearestStop(sweep, value) {
    let best = 0;
    for (let k = 1; k < sweep.values.length; k++) if (Math.abs(sweep.values[k] - value) < Math.abs(sweep.values[best] - value)) best = k;
    return best;
  }

  liveKey(sweep, value) {
    const v = sweep.values, span = v[v.length - 1] - v[0] || 1;
    const q = Math.round(((value - v[0]) / span) * 200);
    return { key: `${sweep.param}:${q}`, value: v[0] + (q / 200) * span };
  }

  editState(t) {
    const a = this.at(t);
    if (a.id !== "edit") return null;
    const W = this.tl.sweeps[a.sweep];
    const sweep = W.sweep;
    const value = this.editPath(sweep, a.u, W.d);
    if (this.live && !this.liveError) {
      const lk = this.liveKey(sweep, value);
      const hit = this.liveCache.get(lk.key);
      if (hit) return { sweep, index: a.sweep, u: a.u, value: lk.value, obj: hit.obj, ms: hit.ms, source: "live", key: lk };
      const idx = this.nearestStop(sweep, value);
      return { sweep, index: a.sweep, u: a.u, value, obj: this.stopObj(sweep, idx), ms: null, source: "pending", key: lk };
    }
    const idx = this.nearestStop(sweep, value);
    const ms = Array.isArray(sweep.ms) && num(sweep.ms[idx]) ? sweep.ms[idx] : null;
    return { sweep, index: a.sweep, u: a.u, value: sweep.values[idx], obj: this.stopObj(sweep, idx), ms, source: "recorded" };
  }

  fetchLive(sweep, lk) {
    if (this.liveCache.has(lk.key)) return Promise.resolve();
    if (this.livePending.has(lk.key)) return this.livePending.get(lk.key);
    const ticket = ++this.liveTicket;
    const p = this.liveChain.then(async () => {
      if (ticket !== this.liveTicket || this.liveCache.has(lk.key) || this.disposed) return; // superseded while playing
      const res = await this.live.execute({ [sweep.param]: lk.value });
      if (this.disposed) return;
      const m = res && res.mesh;
      const obj = this.meshObjUncached(m);
      if (!obj) throw new Error("the server answered without a mesh");
      this.liveCache.set(lk.key, { obj, ms: res.ms, volume: res.volume_mm3 });
      this.liveOrder.push(lk.key);
      while (this.liveOrder.length > 48) {
        const old = this.liveCache.get(this.liveOrder.shift());
        if (old && old.obj) { this.r.free(old.obj.surf); this.r.free(old.obj.edges); }
      }
    }).catch((e) => { this.liveError = String(e && e.message ? e.message : e); });
    this.liveChain = p;
    this.livePending.set(lk.key, p);
    p.then(() => this.livePending.delete(lk.key));
    return p;
  }

  meshObjUncached(payload) {
    const m = payload && decodeMesh(payload);
    if (!m) return null;
    const geom = meshGeometry(m.vertices, m.faces);
    return { ...this.r.meshObject(geom), bounds: vertexBounds(m.vertices), edgesRaw: geom.edges };
  }

  async setParam(name, value) {
    if (!num(value)) throw new Error("value must be a number");
    if (this.live && !this.liveError) {
      const res = await this.live.execute({ [name]: value });
      const obj = this.meshObjUncached(res && res.mesh);
      if (!obj) throw new Error("the server answered without a mesh");
      this.clearOverride();
      this.override = { obj, ms: res.ms, source: "live", own: true };
      return { ms: res.ms, source: "live" };
    }
    const sweep = usableSweeps(this.reel).find((s) => s.param === name);
    if (!sweep) throw new Error(`no recorded stops for ${name}`);
    const idx = this.nearestStop(sweep, value);
    const ms = Array.isArray(sweep.ms) && num(sweep.ms[idx]) ? sweep.ms[idx] : null;
    this.clearOverride();
    this.override = { obj: this.stopObj(sweep, idx), ms, source: "recorded", own: false };
    return { ms, source: "recorded" };
  }

  clearOverride() {
    if (this.override && this.override.own) { this.r.free(this.override.obj.surf); this.r.free(this.override.obj.edges); }
    this.override = null;
  }

  // ------------------------------------------------------------ render

  render(t) {
    if (this.disposed) return Promise.resolve();
    this.lastT = t;
    this.draw(t);
    const es = this.live && !this.liveError ? this.editState(t) : null;
    if (!es || es.source !== "pending") return Promise.resolve();
    return this.fetchLive(es.sweep, es.key).then(() => { if (this.lastT === t && !this.disposed) this.draw(t); });
  }

  draw(t) {
    const gl = this.gl;
    const { w, h, dpr } = this.size;
    const W = this.canvas.width, H = this.canvas.height;
    gl.viewport(0, 0, W, H);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(COLOR.bg[0], COLOR.bg[1], COLOR.bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const a = this.at(t);
    const views = this.views();
    views.forEach((rect, vi) => {
      const x = Math.round(rect.x * dpr), y = Math.round((h - rect.y - rect.h) * dpr);
      const vw = Math.round(rect.w * dpr), vh = Math.round(rect.h * dpr);
      gl.viewport(x, y, vw, vh);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(x, y, vw, vh);
      gl.clearColor(COLOR.panel[0], COLOR.panel[1], COLOR.panel[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const cam = this.camera(t, rect);
      this.lastCams[vi] = { t, vp: Array.from(cam.vp), eye: cam.eye.slice(), rect: { ...rect } };
      this.r.begin({ ...cam, w: vw, h: vh });
      if (vi === 0) this.drawTarget(a, t);
      else this.drawRebuild(a, t);
    });
    gl.disable(gl.SCISSOR_TEST);
    void w;
  }

  drawGround(alpha, radiusShare) {
    const g = this.grid;
    const fade = { center: g.center, radius: Math.max(1e-6, g.radius * radiusShare) };
    const off = [0, 0, this.ground - this.bounds[2]];
    this.r.lines(g.minor, { color: COLOR.white, alpha: 0.045 * alpha, fade, offset: off });
    this.r.lines(g.major, { color: COLOR.white, alpha: 0.1 * alpha, fade, offset: off });
  }

  drawShadow(alpha) {
    if (alpha <= 0) return;
    const s = this.shadow;
    this.r.quad(s.obj, { mode: 1, color: [0, 0, 0, 0.55 * alpha], half: s.half, soft: s.soft });
  }

  sweepPos(axis, k) {
    const B = this.bounds, lo = B[axis], hi = B[axis + 3], m = (hi - lo) * 0.04 + this.diag * 0.004;
    return lerp(lo - m, hi + m, easeInOut(k));
  }

  drawSweepPlane(axis, pos, alpha) {
    if (alpha <= 0) return;
    const off = [0, 0, 0];
    off[axis] = pos;
    const P = this.planes[axis];
    this.r.quad(P.quad, { mode: 0, color: [...COLOR.scan, 0.3 * alpha], offset: off });
    this.r.lines(P.border, { color: COLOR.scan, alpha: 0.85 * alpha, offset: off, width: 2 });
  }

  drawRegions(i, axis, pos, fadeOut) {
    if (fadeOut <= 0) return;
    const ext = (this.bounds[axis + 3] - this.bounds[axis]) || 1;
    for (const { box, obj } of this.regionBoxes(i)) {
      const a = smooth((pos - box[axis]) / (0.08 * ext)) * fadeOut;
      if (a <= 0.002) continue;
      this.r.lines(obj, { color: COLOR.scan, alpha: 0.35 * a, xray: true });
      this.r.lines(obj, { color: COLOR.scan, alpha: 0.95 * a, width: 2 });
    }
  }

  // ------------------------------------------------------------ left view: the target and its residual

  drawTarget(A, t) {
    const T = this.target;
    const S = this.seg;
    const id = A.id;
    let alpha = 1, gridShare = 1, heat = null, band = null;
    let sweep = null; // {axis, pos, alpha}
    let regions = null; // {i, axis, pos, fade}
    const nSteps = this.steps.length;
    const lastHeat = nSteps ? nSteps - 1 : -1;
    if (id === "intro") {
      alpha = smooth(t / 0.5);
      gridShare = 0.15 + 0.85 * easeOut(t / 0.9);
    } else if (id === "scan") {
      const l = t - S.scan.t0;
      const parts = [[0, 0.4], [0.4, 0.8], [0.8, 1.3]];
      let k = parts.findIndex(([p0, p1]) => l < p1);
      if (k < 0) k = 2;
      const [p0, p1] = parts[k];
      const pos = this.sweepPos(k, win(l, p0, p1));
      sweep = { axis: k, pos, alpha: pulse(l, p0, p1, 0.06, 0.06) };
      if (nSteps) {
        const yPos = k === 1 ? pos : k > 1 ? Infinity : -Infinity;
        regions = { i: 0, axis: 1, pos: yPos, fade: 1 - smooth((l - 0.95) / 0.3) };
      }
      if (k === 2) heat = { a: -1, b: -1, on: 1, mix: 0, reveal: { axis: AXIS[2], pos, width: this.diag * 0.03 } };
    } else if (id === "build") {
      const i = A.step, u = A.u;
      const ap = this.applyPlane(i);
      const axis = ap ? ap.axis : 2;
      if (u < B_CAND) {
        const pos = this.sweepPos(axis, win(u, 0, B_CAND));
        sweep = { axis, pos, alpha: pulse(u, 0, B_CAND, 0.03, 0.03) };
        regions = { i, axis, pos, fade: 1 };
      } else regions = { i, axis, pos: Infinity, fade: 1 - smooth(win(u, 0.4, 0.55)) };
      const p = easeInOut(win(u, B_APPLY, B_VERIFY));
      const before = i - 1;
      if (ap) {
        const s = ap.mode === "add" ? lerp(ap.lo, ap.hi, p) : lerp(ap.hi, ap.lo, p);
        const range = ap.mode === "add" ? [ap.lo, s] : [s, ap.hi];
        heat = { a: before, b: i, on: 1, mix: smooth(win(u, 0.86, 1)), split: u >= B_APPLY ? { axis: AXIS[ap.axis], range } : null };
      } else heat = { a: before, b: i, on: 1, mix: p };
    } else if (id === "export") {
      heat = { a: lastHeat, b: lastHeat, on: 1 - smooth(A.u / 0.8), mix: 0 };
    } else if (id === "end") {
      heat = null;
    } else {
      heat = { a: lastHeat, b: lastHeat, on: 1, mix: 0 };
    }
    this.drawGround(alpha, gridShare);
    if (!T) return;
    this.drawShadow(alpha);
    const surf = { alpha: 1 };
    if (alpha < 1) { surf.ditherMode = 1; surf.dither = alpha; }
    if (heat) {
      this.bindHeat(heat.a, heat.b);
      surf.heat = heat;
    }
    if (sweep && sweep.alpha > 0) {
      band = { axis: AXIS[sweep.axis], pos: sweep.pos, width: this.diag * 0.02, color: COLOR.scan };
      surf.band = band;
    }
    this.r.surface(T.obj.surf, surf);
    this.r.lines(T.obj.edges, { color: COLOR.edge, alpha: 0.55 * alpha, ditherMode: surf.ditherMode, dither: surf.dither });
    if (regions) this.drawRegions(regions.i, regions.axis, regions.pos, regions.fade);
    if (sweep) this.drawSweepPlane(sweep.axis, sweep.pos, sweep.alpha);
  }

  // ------------------------------------------------------------ right view: the rebuild

  solid(obj, o = {}) {
    if (!obj) return;
    this.r.surface(obj.surf, o);
    this.r.lines(obj.edges, { color: o.edgeColor || COLOR.edge, alpha: (o.edgeAlpha ?? 0.6), clip: o.clip, offset: o.offset,
      ditherMode: o.ditherMode, dither: o.dither, width: o.edgeWidth || 1 });
  }

  drawRebuild(A, t) {
    const id = A.id;
    const S = this.seg;
    const nSteps = this.steps.length;
    const bboxAlpha = id === "intro" ? 0.3 * smooth(win(t, 0.4, 1.0)) : id === "scan" ? 0.3 : id === "build" ? 0.14 : 0;
    this.drawGround(id === "intro" ? smooth(t / 0.6) : 1, id === "intro" ? 0.15 + 0.85 * easeOut(t / 0.9) : 1);
    if (bboxAlpha > 0) this.r.lines(this.bbox, { color: COLOR.white, alpha: bboxAlpha });
    if (id === "intro" || id === "scan") return;
    if (id === "build") return this.drawStep(A.step, A.u);
    const last = this.state(nSteps - 1);
    const fin = this.finalObj();
    if (this.override) {
      this.drawShadow(1);
      this.solid(this.override.obj);
      return;
    }
    if (id === "cleanup") {
      this.drawShadow(1);
      const u = A.u;
      const k = win(u, 0.08, 0.3);
      if (k <= 0 || !fin) this.solid(last || fin);
      else if (k >= 1 || !last) this.solid(fin);
      else {
        this.solid(last, { ditherMode: 2, dither: k });
        this.solid(fin, { ditherMode: 1, dither: k });
      }
      const sw = win(u, 0.35, 0.8);
      if (sw > 0 && sw < 1 && fin) {
        const B = this.bounds;
        const axis = B[3] - B[0] >= B[4] - B[1] ? 0 : 1;
        const pos = lerp(B[axis] - this.diag * 0.05, B[axis + 3] + this.diag * 0.05, easeInOut(sw));
        this.r.lines(fin.edges, { color: COLOR.white, alpha: 0.95, width: 2, band: { axis: AXIS[axis], pos, width: this.diag * 0.12 } });
      }
      return;
    }
    if (id === "edit") {
      const es = this.editState(t);
      this.drawShadow(1);
      this.solid(es && es.obj ? es.obj : fin);
      return;
    }
    this.drawShadow(1);
    this.solid(fin);
  }

  drawStep(i, u) {
    const prev = this.state(i - 1), next = this.state(i);
    const cands = this.candidates(i);
    const chosen = this.chosenIndex(i);
    const ap = this.applyPlane(i);
    if (prev || next) this.drawShadow(prev ? 1 : smooth(win(u, B_APPLY, 1)));
    const chosenGhost = chosen !== null ? this.ghost(i, chosen) : null;
    const step = this.steps[i];
    const mode = step && step.chosen ? step.chosen.mode : null;
    const modeColor = mode === "cut" ? COLOR.cut : mode === "add" ? COLOR.add : COLOR.chosen;
    // the solid
    if (u < B_APPLY || !next) this.solid(prev);
    else {
      const p = easeInOut(win(u, B_APPLY, B_VERIFY));
      if (ap && prev && p < 1) {
        const s = ap.mode === "add" ? lerp(ap.lo, ap.hi, p) : lerp(ap.hi, ap.lo, p);
        const axis = AXIS[ap.axis];
        const cap = ap.mode === "add" ? COLOR.add : COLOR.cut;
        // add: the new solid below the plane, the old one above; cut: the new one behind (above) the plane
        const signNew = ap.mode === "add" ? 1 : -1;
        this.solid(next, { clip: { axis, pos: s, sign: signNew, cap },
          band: { axis, pos: s, width: this.diag * 0.012, color: cap } });
        this.solid(prev, { clip: { axis, pos: s, sign: -signNew, cap } });
      } else if (ap && !prev && p < 1) {
        const s = lerp(ap.lo, ap.hi, p);
        const axis = AXIS[ap.axis];
        this.solid(next, { clip: { axis, pos: s, sign: ap.mode === "cut" ? -1 : 1, cap: modeColor },
          band: { axis, pos: s, width: this.diag * 0.012, color: modeColor } });
      } else if (!ap && prev && p < 1) {
        this.solid(prev, { ditherMode: 2, dither: p });
        this.solid(next, { ditherMode: 1, dither: p });
      } else this.solid(next);
    }
    // edge glow for steps without a tool solid (fillet, chamfer) or without a ghost
    if (chosenGhost === null && u >= B_CAND) {
      const d = this.edgeDiff(i);
      if (d) {
        const glowIn = smooth(win(u, B_CAND, B_CAND + 0.12));
        if (u < B_APPLY && d.removed) this.r.lines(d.removed, { color: COLOR.chosen, alpha: 0.95 * glowIn, width: 3 });
        if (u >= B_APPLY && d.added) this.r.lines(d.added, { color: COLOR.chosen, alpha: 0.95 * (1 - smooth(win(u, 0.85, 1))), width: 2 });
      }
    }
    // ghosts: candidates in score order, lowest first, the best last
    const n = cands.length;
    if (!n) return;
    for (let j = n - 1; j >= 0; j--) {
      const g = this.ghost(i, j);
      if (!g) continue;
      const a = this.ghostAlpha(i, j, u);
      if (a <= 0.002) continue;
      const isChosen = j === chosen;
      let color = COLOR.ghost, tintAmt = 0, glow = 0, offset = [0, 0, 0], edgeColor = COLOR.white, edgeWidth = 1;
      let sAlpha = 0.16, eAlpha = 0.6;
      if (isChosen && u >= B_LOCK) {
        const flash = pulse(u, B_LOCK, B_APPLY + 0.04, 0.02, 0.1);
        color = u < B_APPLY ? COLOR.chosen : modeColor;
        tintAmt = 0.6;
        glow = 0.5 * flash;
        edgeColor = u < B_APPLY ? COLOR.chosen : modeColor;
        edgeWidth = 2;
        sAlpha = 0.2 + 0.18 * flash;
        eAlpha = 1;
        if (u >= B_APPLY && ap && ap.mode === "cut") {
          const p = easeInOut(win(u, B_APPLY, B_VERIFY));
          offset[ap.axis] = (1 - p) * (ap.hi - ap.lo);
        }
      }
      this.r.surface(g.surf, { color, alpha: sAlpha * a, rim: 0.9, tint: color, tintAmt, glow, offset });
      this.r.lines(g.edges, { color: edgeColor, alpha: eAlpha * a, width: edgeWidth, offset });
    }
  }

  // when candidate j of step i appears (share of the step): lowest score first, the best last
  appearAt(i, j) {
    const n = this.candidates(i).length;
    return B_CAND + (n - 1 - j) * this.slot(i);
  }

  slot(i) { return ((B_LOCK - B_CAND) * 0.85) / Math.max(this.candidates(i).length, 1); }

  // visibility of ghost j of step i at local u
  ghostAlpha(i, j, u) {
    const chosen = this.chosenIndex(i);
    const slot = this.slot(i);
    const a0 = this.appearAt(i, j);
    if (u < a0) return 0;
    let a = smooth((u - a0) / Math.max(slot * 0.8, 0.02));
    if (j === chosen) {
      if (u >= B_APPLY) a *= 1 - smooth(win(u, 0.82, 1));
    } else a *= 1 - smooth(win(u, B_LOCK, B_LOCK + 0.4 * (B_APPLY - B_LOCK)));
    return a;
  }

  // ------------------------------------------------------------ heads-up display (plan section 6.2)

  hud(t) {
    const A = this.at(t);
    const id = A.id, u = A.u, S = this.seg;
    const steps = this.steps, n = steps.length, F = this.final, T = this.timing;
    const loopMs = num(T.loop_ms) && T.loop_ms > 0 ? T.loop_ms : null;
    const src = this.source;
    const fileChip = src.file ? `${src.file}${num(src.triangles) ? `  ${fmtInt(src.triangles)} triangles` : ""}` : "";
    const h = {
      segment: id, phase: null, headline: null, step: null,
      metric: { name: "IoU (loop)", value: 0, delta: null, history: [] },
      ops: 0, counters: [], clock: { realMs: 0, totalMs: loopMs, slowdown: null, text: "" },
      program: [], programShift: 0, chips: [], edit: null, badges: [], code: null, status: null,
      endcard: null, dim: 0, credit: src.credit || "", note: "solids drawn with the exact kernel",
      // additions to the contract: the shell uses them when present
      file: fileChip, strip: 1, blackout: 0, title: this.reel.title || "",
    };
    const ious = steps.map((s) => (num(s.iou) ? s.iou : 0));
    const realOf = (i, k) => {
      const s = steps[i];
      if (!s || !num(s.t0_ms) || !num(s.t1_ms)) return 0;
      return lerp(s.t0_ms, s.t1_ms, k);
    };
    const buildClock = (real) => {
      const c = { realMs: real, totalMs: loopMs, slowdown: null, text: `real time ${fmtInt(real)} ms` };
      if (loopMs) {
        c.slowdown = (this.tl.buildSeconds * 1000) / loopMs;
        const s = c.slowdown;
        c.text = `real time ${fmtInt(real)} ms of ${fmtInt(loopMs)} ms, shown ${s >= 1 ? fmtFactor(s) + " x slower" : fmtFactor(1 / s) + " x faster"}`;
      }
      return c;
    };
    const lastIou = n ? ious[n - 1] : 0;
    const exact = num(F.exact_iou) ? F.exact_iou : null;
    const finalLines = Array.isArray(F.lines) ? F.lines.map((l) => ({ text: String(l.text ?? ""), sign: signOf(l.mode), state: "done", progress: 1 })) : [];
    const stepLines = (upto) => steps.slice(0, upto).map((s) => ({ text: (s.chosen && s.chosen.label) || "?", sign: signOf(s.chosen && s.chosen.mode), state: "done", progress: 1 }));
    const opsFinal = Number.isInteger(F.ops) ? F.ops : finalLines.length;
    const countersOf = (i) => {
      const c = steps[i] && steps[i].counts;
      if (!c) return [];
      const out = [];
      if (num(c.regions)) out.push({ label: "regions", value: fmtInt(c.regions) });
      if (num(c.features)) out.push({ label: "features", value: fmtInt(c.features) });
      return out;
    };

    if (id === "intro") {
      h.strip = smooth(win(t, 0.9, 1.2));
      h.blackout = 1 - smooth(t / 0.4);
      const ha = pulse(t, 0.35, 1.2, 0.2, 0.14);
      if (ha > 0) h.headline = { text: "STL in. Editable CAD out.", alpha: ha };
      h.clock = { realMs: 0, totalMs: loopMs, slowdown: null, text: num(T.pre_ms) ? `load, repair, align, voxelise: ${fmtMs(T.pre_ms)} ms (measured)` : "" };
      h.clockAlpha = smooth(win(t, 0.4, 0.8));
    } else if (id === "scan") {
      const l = t - S.scan.t0;
      h.phase = "observe";
      h.counters = l >= 0.4 ? countersOf(0) : [];
      h.clock = buildClock(0);
      h.clock.slowdown = null;
      h.clock.text = loopMs ? `real time 0 ms of ${fmtInt(loopMs)} ms` : "real time 0 ms";
    } else if (id === "build") {
      const i = A.step, s = steps[i], ch = (s && s.chosen) || {};
      h.phase = u < B_CAND ? "observe" : u < B_APPLY ? "decide" : u < B_VERIFY ? "execute" : "verify";
      const roll = smooth(win(u, B_APPLY, 1));
      const prevIou = i > 0 ? ious[i - 1] : 0;
      const value = lerp(prevIou, ious[i], roll);
      h.metric.value = value;
      h.metric.history = [...ious.slice(0, i), value];
      if (u >= 0.7 && num(s.d_iou)) h.metric.delta = { value: s.d_iou, alpha: smooth(win(u, 0.7, 0.8)) };
      else if (i > 0 && u < 0.45 && num(steps[i - 1].d_iou)) h.metric.delta = { value: steps[i - 1].d_iou, alpha: 1 - smooth(u / 0.45) };
      h.ops = i + (u >= B_VERIFY ? 1 : 0);
      h.counters = countersOf(i);
      h.clock = buildClock(realOf(i, u));
      const cands = this.candidates(i);
      const shown = cands.filter((_, j) => this.appearAt(i, j) <= Math.min(u, B_LOCK)).length;
      const locked = u >= B_LOCK;
      const ms = s.ms || {};
      h.step = {
        index: i, count: n, label: ch.label || "?", mode: ch.mode || "other",
        confidence: num(ch.confidence) ? ch.confidence : null,
        confidenceShown: num(ch.confidence) ? ch.confidence * easeOut(win(u, B_LOCK, B_APPLY)) : null,
        score: num(ch.score) ? ch.score : null,
        ms: { observe: ms.observe ?? null, decide: ms.decide ?? null, exec: ms.exec ?? null, verify: ms.verify ?? null },
        candidatesShown: u < B_CAND ? 0 : shown, candidatesTotal: s.counts && num(s.counts.candidates) ? s.counts.candidates : cands.length,
        locked,
      };
      // program: done lines, the current one typing from the lock beat on
      h.program = stepLines(i);
      if (u >= B_LOCK) {
        const pr = win(u, B_LOCK, 0.82);
        h.program.push({ text: ch.label || "?", sign: signOf(ch.mode), state: pr >= 1 ? "done" : "typing", progress: pr });
      }
      h.chips = this.chipsFor(i, u, t);
    } else if (id === "cleanup") {
      h.phase = "clean-up";
      const switched = u >= 0.5;
      h.metric = switched
        ? { name: "exact IoU", value: exact !== null ? lerp(num(F.loop_iou) ? F.loop_iou : lastIou, exact, smooth(win(u, 0.5, 0.75))) : lastIou, delta: null, history: ious.slice() }
        : { name: "IoU (loop)", value: lastIou, delta: null, history: ious.slice() };
      h.ops = switched ? opsFinal : n;
      const removed = new Set(Array.isArray(F.removed) ? F.removed : []);
      if (!switched) {
        h.program = stepLines(n).map((l, k) => (removed.has(k) ? { ...l, state: "struck", progress: win(u, 0.12, 0.45) } : l));
      } else h.program = finalLines;
      const raw = Number.isInteger(F.ops_raw) ? F.ops_raw : n;
      h.counters = [{ label: "operations", value: switched ? `${fmtInt(raw)} to ${fmtInt(opsFinal)}` : fmtInt(raw) }];
      if (switched && F.status) h.status = String(F.status);
      h.clock = { realMs: loopMs || 0, totalMs: loopMs, slowdown: null, text: num(T.cleanup_ms) ? `clean-up ${fmtMs(T.cleanup_ms)} ms (measured)` : "clean-up" };
    } else if (id === "edit") {
      h.phase = "edit";
      h.metric = { name: "exact IoU", value: exact ?? lastIou, delta: null, history: ious.slice() };
      h.ops = opsFinal;
      h.program = finalLines;
      h.programShift = easeInOut(win(t, S.edit.t0, S.edit.t0 + 0.3));
      if (F.status) h.status = String(F.status);
      const es = this.editState(t);
      const sw = es.sweep;
      // the slider spans the drag: the sweep's first and last stop, not the parameter's own range
      const lo = sw.values[0], hi = sw.values[sw.values.length - 1];
      const pu = es.u;
      const down = pu >= 0.14 && pu < 0.92;
      const lift = pu < 0.14 ? 1 - smooth(pu / 0.14) : pu >= 0.92 ? smooth((pu - 0.92) / 0.08) : 0;
      const source = es.source === "live" ? "live" : "recorded";
      const ms = source === "live" ? es.ms : es.source === "recorded" ? es.ms : null;
      const pos = clamp01((es.value - lo) / ((hi - lo) || 1));
      h.edit = {
        param: sw.param, label: sw.label || sw.param, unit: sw.unit || (this.reel.units || ""),
        value: es.value, valueText: fmtValue(es.value, hi - lo), min: lo, max: hi, minText: fmtValue(lo, hi - lo), maxText: fmtValue(hi, hi - lo), pos, ms, source,
        pointer: { x: pos, y: lift, down, label: es.index === 0 ? "scripted" : null },
        alpha: smooth(win(pu, 0, 0.12)) * (es.index === this.tl.sweeps.length - 1 ? 1 - smooth(win(pu, 0.94, 1)) : 1),
      };
      h.counters = num(F.counts && F.counts.params) ? [{ label: "parameters", value: fmtInt(F.counts.params) }] : [];
      h.clock = { realMs: loopMs || 0, totalMs: loopMs, slowdown: null,
        text: source === "live" ? (num(ms) ? `live edit, exact rebuild ${fmtMs(ms)} ms` : "live edit")
          : num(ms) ? `recorded edit, rebuilt in ${fmtMs(ms)} ms when recorded` : "recorded edit" };
      h.note = source === "live" ? "live: the local server rebuilds the exact solid" : "recorded edit: stops built with the exact kernel";
    } else if (id === "export" || id === "end") {
      h.metric = { name: "exact IoU", value: exact ?? lastIou, delta: null, history: ious.slice() };
      h.ops = opsFinal;
      h.program = finalLines;
      h.programShift = S.edit ? 1 : easeInOut(win(t, S.export.t0, S.export.t0 + 0.3));
      if (F.status) h.status = String(F.status);
      const outs = Array.isArray(F.outputs) ? F.outputs : [];
      const le = t - S.export.t0;
      const endFade = id === "end" ? 1 - smooth(win(t, S.end.t0, S.end.t0 + 0.2)) : 1;
      const gap = Math.min(0.12, 0.36 / Math.max(outs.length, 1));
      h.badges = outs.map((o, k) => {
        const a0 = 0.08 + gap * k;
        const k1 = win(le, a0, a0 + 0.1);
        return { text: String(o.name), sub: fmtBytes(o.bytes), alpha: smooth(k1) * endFade, scale: k1 <= 0 ? 0.8 : 1 + 0.12 * Math.sin(Math.PI * k1) };
      });
      const head = Array.isArray(F.script_head) ? F.script_head.slice(0, 14).map(String) : [];
      if (head.length) h.code = { lines: head, alpha: smooth(win(le, 0.05, 0.25)) * endFade, title: outs.some((o) => o.name === "model.py") ? "model.py" : "program" };
      h.counters = outs.length ? [{ label: "files", value: fmtInt(outs.length) }] : [];
      const total = num(T.total_ms) ? T.total_ms : null;
      h.clock = { realMs: loopMs || 0, totalMs: loopMs, slowdown: null,
        text: [num(T.export_ms) ? `export ${fmtMs(T.export_ms)} ms` : null, total !== null ? `${fmtInt(total)} ms end to end (measured)` : null].filter(Boolean).join(", ") };
      if (id === "end") {
        const ue = t - S.end.t0, d = S.end.t1 - S.end.t0;
        const out = smooth(win(ue, d - 0.2, d));
        h.dim = Math.max(0.65 * smooth(ue / 0.2), out);
        h.blackout = out;
        const lines = ["no LLM, no cloud, laptop CPU"];
        const parts = [`${fmtInt(opsFinal)} operations`];
        if (exact !== null) parts.push(`exact IoU ${exact.toFixed(3)}`);
        if (total !== null) parts.push(`${(total / 1000).toFixed(1)} s end to end`);
        lines.push(`this part: ${parts.join(", ")}`);
        h.endcard = { command: "cadflash convert part.stl", lines, alpha: smooth(ue / 0.2) };
        h.phase = null;
      } else h.phase = "export";
    }
    return h;
  }

  chipsFor(i, u, t) {
    const chips = [];
    if (u < B_CAND || u > B_APPLY + 0.08) return chips;
    const cands = this.candidates(i);
    const chosen = this.chosenIndex(i);
    const step = this.steps[i];
    const fadeApply = 1 - smooth(win(u, B_APPLY, B_APPLY + 0.08));
    for (let j = cands.length - 1; j >= 0; j--) {
      const c = cands[j];
      const g = this.ghost(i, j);
      if (!g) continue;
      const a = this.ghostAlpha(i, j, Math.min(u, B_APPLY)) * fadeApply;
      if (a <= 0.02) continue;
      const b = g.bounds;
      const p = this.project(t, 1, [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, b[5]]);
      if (!p) continue;
      if (j === chosen && u >= B_LOCK) {
        const ms = step.ms && num(step.ms.decide) ? `, decide ${fmtMs(step.ms.decide)} ms` : "";
        const conf = num(c.confidence) ? `margin ${(c.confidence * easeOut(win(u, B_LOCK, B_APPLY))).toFixed(2)}` : "chosen";
        chips.push({ x: p.x, y: p.y, text: conf + ms, kind: "chosen", alpha: a, order: j });
      } else if (num(c.score)) chips.push({ x: p.x, y: p.y, text: `score ${fmtScore(c.score)}`, kind: "candidate", alpha: a, order: j });
    }
    if (chosen === null || !this.ghost(i, chosen)) {
      // edge-glow variant: the chip sits over the part
      if (u >= B_LOCK) {
        const B = this.bounds;
        const p = this.project(t, 1, [this.center[0], this.center[1], B[5]]);
        const ms = step.ms && num(step.ms.decide) ? `decide ${fmtMs(step.ms.decide)} ms` : "chosen";
        const conf = step.chosen && num(step.chosen.confidence) ? `margin ${step.chosen.confidence.toFixed(2)}, ` : "";
        if (p) chips.push({ x: p.x, y: p.y, text: conf + ms, kind: "chosen", alpha: smooth(win(u, B_LOCK, B_LOCK + 0.05)) * fadeApply, order: -1 });
      }
    }
    return chips;
  }

  dispose() {
    this.disposed = true;
    this.clearOverride();
    for (const v of this.liveCache.values()) if (v && v.obj) { this.r.free(v.obj.surf); this.r.free(v.obj.edges); }
    this.r.dispose();
    const ext = this.gl.getExtension("WEBGL_lose_context");
    if (ext) ext.loseContext();
    this.canvas.remove();
  }
}

function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}

export function createMeshStage(host, reel, opts) { return new MeshStage(host, reel, opts); }

globalThis.__showcaseStages = globalThis.__showcaseStages || {};
globalThis.__showcaseStages.mesh = createMeshStage;
