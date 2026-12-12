// cadflash viewer: trace parsing (schema v1, decision 0011), payload decoding, frame building.
// Unknown event types and unknown keys are ignored.

export function parseTrace(text) {
  const events = [];
  let bad = 0;
  for (const line of text.split(/\r?\n/)) {
    const s = line.trim();
    if (!s) continue;
    try {
      const ev = JSON.parse(s);
      if (ev && typeof ev === "object" && typeof ev.type === "string") events.push(ev);
      else bad++;
    } catch (e) { bad++; }
  }
  events.sort((a, b) => (a.seq ?? 0) - (b.seq ?? 0));
  return { events, bad };
}

export function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// np.packbits order: most significant bit first, C order (x slowest, z fastest)
function unpackBits(b64, n) {
  const bytes = b64ToBytes(b64);
  const out = new Uint8Array(n);
  const full = Math.min(n >> 3, bytes.length);
  for (let i = 0; i < full; i++) {
    const v = bytes[i];
    if (!v) continue;
    const o = i << 3;
    out[o] = (v >> 7) & 1; out[o + 1] = (v >> 6) & 1; out[o + 2] = (v >> 5) & 1; out[o + 3] = (v >> 4) & 1;
    out[o + 4] = (v >> 3) & 1; out[o + 5] = (v >> 2) & 1; out[o + 6] = (v >> 1) & 1; out[o + 7] = v & 1;
  }
  for (let i = full << 3; i < n && (i >> 3) < bytes.length; i++) out[i] = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
  return out;
}

const cache = new WeakMap();
function cached(p, fn) {
  if (!p || typeof p !== "object") return null;
  if (cache.has(p)) return cache.get(p);
  const r = fn(p);
  cache.set(p, r);
  return r;
}

function validShape(s) { return Array.isArray(s) && s.length === 3 && s.every((x) => Number.isInteger(x) && x > 0 && x <= 1024); }

export function decodeVoxels(p) {
  return cached(p, () => {
    if ((p.kind !== "voxels" && p.kind !== "voxels_pair") || p.encoding !== "bitpack-b64" || !validShape(p.shape)) return null;
    const n = p.shape[0] * p.shape[1] * p.shape[2];
    const head = { shape: p.shape, origin: p.origin || [0, 0, 0], pitch: p.pitch || 1 };
    if (p.kind === "voxels") {
      const grid = unpackBits(p.data || "", n);
      let count = 0;
      for (let i = 0; i < n; i++) count += grid[i];
      return { ...head, grid, count };
    }
    return { ...head, missing: unpackBits(p.missing || "", n), extra: unpackBits(p.extra || "", n) };
  });
}

export function decodeMesh(p) {
  return cached(p, () => {
    if (p.kind !== "mesh" || p.encoding !== "f32-u32-b64") return null;
    const vb = b64ToBytes(p.vertices || ""), fb = b64ToBytes(p.faces || "");
    if (vb.length !== p.n_vertices * 12 || fb.length !== p.n_faces * 12 || !p.n_faces) return null;
    const vertices = new Float32Array(vb.buffer, vb.byteOffset, p.n_vertices * 3);
    const faces = new Uint32Array(fb.buffer, fb.byteOffset, p.n_faces * 3);
    for (let i = 0; i < faces.length; i++) if (faces[i] >= p.n_vertices) return null;
    return { vertices, faces, nVertices: p.n_vertices, nFaces: p.n_faces };
  });
}

// image payload -> Promise<ImageBitmap|null>; no URL is created, so nothing touches the network
export function decodeImage(p) {
  return cached(p, () => {
    if (p.kind !== "image" || p.encoding !== "png-b64" || !p.data) return Promise.resolve(null);
    const blob = new Blob([b64ToBytes(p.data)], { type: "image/png" });
    return createImageBitmap(blob).catch(() => null);
  });
}

export function primaryOf(metrics) {
  if (!metrics) return ["metric", null];
  for (const k of ["iou", "coverage", "f1", "score"]) if (typeof metrics[k] === "number") return [k, metrics[k]];
  for (const [k, v] of Object.entries(metrics)) if (typeof v === "number") return [k, v];
  return ["metric", null];
}

const f1 = (x) => (typeof x === "number" ? (Math.round(x * 10) / 10).toString() : "?");

// Short human text for an action, mirroring track_a.ops.action_label; falls back to op + params.
export function actionLabel(a) {
  if (!a || typeof a !== "object") return "?";
  const p = a.params || {};
  if (a.op === "extrude" && p.profile) {
    const pr = p.profile;
    let desc = pr.type;
    if (pr.type === "rect") desc = `rect ${f1(pr.w)}x${f1(pr.h)}` + (pr.rot ? ` @${Math.round(pr.rot)}deg` : "");
    else if (pr.type === "circle") desc = `circle r=${f1(pr.r)}`;
    else if (pr.type === "polygon") desc = `polygon ${(pr.points || []).length}pts`;
    return `${p.mode === "cut" ? "cut" : "add"} ${desc} on ${p.plane} [${f1(p.z0)}..${f1(p.z1)}]`;
  }
  if (a.op === "hole") return `hole r=${f1(p.r)} on ${p.plane} ` + (typeof p.z0 === "number" ? `[${f1(p.z0)}..${f1(p.z1)}]` : "thru");
  if (a.op === "fillet") return `fillet step ${p.step} r=${f1(p.r)}`;
  if (a.op === "revolve" && Array.isArray(p.profile)) {
    const rs = p.profile.map((q) => q[0]), hs = p.profile.map((q) => q[1]);
    return `${p.mode === "cut" ? "cut" : "add"} revolve ${p.profile.length}pts r<=${f1(Math.max(...rs))} about ${p.axis} ` +
      `at (${f1(p.cx)}, ${f1(p.cy)}) [${f1(Math.min(...hs))}..${f1(Math.max(...hs))}]`;
  }
  if (a.op === "circle") return `circle r=${f1(p.r)}`;
  if (a.op === "line") return `line ${f1(Math.hypot((p.x2 ?? 0) - (p.x1 ?? 0), (p.y2 ?? 0) - (p.y1 ?? 0)))} mm`;
  if (a.op === "arc") return `arc r=${f1(p.r)}`;
  const nums = Object.entries(p).filter(([, v]) => typeof v === "number").slice(0, 3).map(([k, v]) => `${k}=${f1(v)}`);
  return [a.op, ...nums].join(" ");
}

// The few parameters worth showing on a step card.
export function keyParams(a) {
  if (!a || !a.params) return [];
  const p = a.params, out = [];
  const add = (k, v) => { if (v !== undefined && v !== null) out.push([k, typeof v === "number" ? f1(v) : String(v)]); };
  if (a.op === "extrude") {
    const pr = p.profile || {};
    add("plane", p.plane);
    if (pr.type === "rect") { add("w", pr.w); add("h", pr.h); add("c", `${f1(pr.cx)},${f1(pr.cy)}`); }
    else if (pr.type === "circle") { add("r", pr.r); add("c", `${f1(pr.cx)},${f1(pr.cy)}`); }
    else if (pr.type === "polygon") add("pts", (pr.points || []).length);
    add("z", `${f1(p.z0)}..${f1(p.z1)}`);
  } else if (a.op === "hole") {
    add("plane", p.plane); add("r", p.r); add("c", `${f1(p.cx)},${f1(p.cy)}`);
  } else if (a.op === "revolve") {
    const pr = Array.isArray(p.profile) ? p.profile : [];
    add("axis", p.axis); add("c", `${f1(p.cx)},${f1(p.cy)}`);
    if (pr.length) add("r", Math.max(...pr.map((q) => q[0])));
    add("pts", pr.length);
  } else if (a.op === "circle") {
    add("r", p.r); add("c", `${f1(p.cx)},${f1(p.cy)}`);
  } else if (a.op === "arc") {
    add("r", p.r); add("a", `${f1(p.a0)}..${f1(p.a1)}`);
  } else if (a.op === "line") {
    add("from", `${f1(p.x1)},${f1(p.y1)}`); add("to", `${f1(p.x2)},${f1(p.y2)}`);
  } else {
    for (const [k, v] of Object.entries(p)) if (typeof v === "number" || typeof v === "string") add(k, v);
  }
  return out.slice(0, 4);
}

// One frame for the start, one per step, one for the end.
export function buildFrames(events) {
  const start = events.find((e) => e.type === "run.start") || null;
  const end = [...events].reverse().find((e) => e.type === "run.end") || null;
  const t0 = start ? start.t_ms || 0 : events.length ? events[0].t_ms || 0 : 0;
  const frames = [];
  let state = null, error = null, metrics = null, initT = t0;
  const bySteps = new Map();
  const logs = [];
  for (const ev of events) {
    if (ev.type === "log" && ev.data) logs.push(ev.data);
    if (typeof ev.step !== "number" || ev.step < 0) {
      if (ev.type === "verify.metrics" && ev.data && !bySteps.size) {
        error = ev.data.error || null; metrics = ev.data.metrics || null; initT = ev.t_ms ?? t0;
      }
      continue;
    }
    if (!bySteps.has(ev.step)) bySteps.set(ev.step, []);
    bySteps.get(ev.step).push(ev);
  }
  frames.push({ kind: "start", step: -1, state, error, metrics, t: initT - t0 });
  for (const step of [...bySteps.keys()].sort((a, b) => a - b)) {
    const evs = bySteps.get(step);
    const get = (t) => evs.find((e) => e.type === t);
    const d = (t) => { const e = get(t); return e && e.data && typeof e.data === "object" ? e.data : null; };
    const chosen = d("decision.chosen"), applied = d("exec.applied"), verify = d("verify.metrics");
    const reverted = d("exec.reverted"), scan = d("observe.scan"), feats = d("feature.detected"), cands = d("decision.candidates");
    const before = { state, error, metrics };
    if (applied && verify && !reverted) { state = applied.state || state; error = verify.error || error; metrics = verify.metrics || metrics; }
    const isStop = !!(chosen && chosen.action && chosen.action.op === "stop");
    frames.push({
      kind: "step", step, before, state, error, metrics,
      scan: scan ? { regions: Array.isArray(scan.regions) ? scan.regions : [], ms: scan.ms } : null,
      features: feats && Array.isArray(feats.features) ? feats.features : [],
      candidates: cands && Array.isArray(cands.candidates) ? cands.candidates : [],
      candidatesMs: cands ? cands.ms : null,
      chosen, applied, verify, reverted, stop: isStop,
      label: chosen ? chosen.label || actionLabel(chosen.action) : "",
      fallback: !!(chosen && chosen.meta && chosen.meta.fallback),
      t: Math.max(...evs.map((e) => e.t_ms || 0)) - t0,
    });
  }
  if (end) {
    frames.push({ kind: "end", step: -1, state, error, metrics: end.data.metrics || metrics, end: end.data, t: (end.t_ms || 0) - t0 });
  }
  return { start, end, frames, logs };
}

// Real time figures straight from the trace.
export function traceTiming(built) {
  const end = built.end ? built.end.data : null;
  const timing = (end && end.timing) || {};
  const sum = (k) => (timing[k] && typeof timing[k].sum === "number" ? timing[k].sum : null);
  const steps = built.frames.filter((f) => f.kind === "step");
  const lastStep = steps.length ? steps[steps.length - 1].t : 0;
  const firstT = built.frames.length ? built.frames[0].t : 0;
  return {
    observe: sum("observe_ms"), decide: sum("decide_ms"), exec: sum("exec_ms"), verify: sum("verify_ms"),
    loop: sum("total_ms"),
    stepsWall: Math.max(0, lastStep - firstT), // t_ms from the first verify to the last step event
    run: built.end ? built.frames[built.frames.length - 1].t : lastStep,
  };
}
