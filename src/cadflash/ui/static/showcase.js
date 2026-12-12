// cadflash showcase: the shell (plan sections 4 and 6.4, decision 0046).
// It loads reels, lays out the 1280 x 720 design scaled to the window, runs the clock and draws
// every text from stage.hud(t). requestAnimationFrame only advances t; every pixel is a function
// of (reel, t). The page loads nothing from outside: reels are embedded, served by the local
// server (/api/reel), or dropped on the page.
import { createMeshStage } from "./showcase_stage3d.js";
import { b64ToBytes } from "./trace.js";

void createMeshStage; // the import registers the mesh stage in globalThis.__showcaseStages

const params = new URLSearchParams(location.search);
const CAPTURE = params.get("capture") === "1";
const LOOP = params.get("loop") !== "0";
const AUTOPLAY = params.get("autoplay") === "1";

const state = {
  reels: [], fromServer: false, health: null, stage: null, lastHud: null, seekToken: 0,
  lastNow: 0, raf: 0, frames: 0, about: null, scale: 1, narrow: false, layout: "design",
};

// what the margin is (decision 0054 item 9): the About drawer always carries this line
const MARGIN_NOTE = "margin, on the step card and the chips: in a mesh run it is the chosen candidate's score as a share "
  + "of the summed score of the candidates the search verified at that step; in a sketch run it is the fit quality "
  + "times the chosen primitive's score lead (in fit cost) over the runner-up. It compares candidates with each other: "
  + "it is not a probability that the choice is right.";

const S = {
  ready: false, error: null, capture: CAPTURE, live: false, reels: [], index: -1,
  duration: 0, segments: [], time: 0, playing: false, frames: 0,
  load, seek, play, pause, setParam,
  hud: () => state.lastHud,
  // for tests: the cameras of the last drawn frame and the views they drew (CSS pixels of the host)
  probe: () => {
    const st = state.stage;
    const r = host.getBoundingClientRect();
    return { layout: state.layout, scale: state.scale, host: { x: r.left, y: r.top, w: r.width, h: r.height },
      cams: st && st.lastCams ? st.lastCams : null, views: st && st.views ? st.views() : null,
      marks: st && st.editMarks ? st.editMarks() : null,
      features: st && st.featureInfo ? st.featureInfo() : null };
  },
  // for tests: the heads-up state at any t without drawing (stage.hud is pure)
  hudAt: (t) => (state.stage ? state.stage.hud(Math.max(0, Math.min(S.duration, Number(t) || 0))) : null),
};
window.__showcase = S;

// ---------------------------------------------------------------- DOM

const PAGE = `
<div id="sc-stage">
  <div id="sc-host"></div>
  <div id="h-brand" data-hud>cadflash</div>
  <div id="h-file" data-hud></div>
  <div id="h-credit" data-hud></div>
  <div id="h-metrics">
    <span id="h-metric-name" class="lab" data-hud></span>
    <span id="h-metric-value" class="big" data-hud></span>
    <span id="h-metric-delta" data-hud></span>
    <svg id="h-spark" viewBox="0 0 64 24" preserveAspectRatio="none"><polyline points=""/></svg>
    <span id="h-ops-label" class="lab" data-hud>ops</span>
    <span id="h-ops" class="big" data-hud></span>
    <span id="h-real-label" class="lab" data-hud>real</span>
    <span id="h-real" class="big" data-hud></span>
  </div>
  <div id="h-title-target" class="viewtitle" data-hud>target</div>
  <div id="h-counters" data-hud></div>
  <div id="h-legend" data-hud><span>residual</span><span class="ramp"></span><span class="lab">none to all</span></div>
  <div id="h-note" data-hud></div>
  <div id="h-title-rebuild" class="viewtitle" data-hud>rebuild</div>
  <div id="h-phase" class="pill" data-hud></div>
  <div id="h-status" class="pill status" data-hud></div>
  <div id="h-headline" data-hud></div>
  <div id="h-step" data-box>
    <div class="row"><span id="st-index" data-hud></span><span id="st-cands" data-hud></span></div>
    <div class="row"><span id="st-label" data-hud></span></div>
    <div class="row"><span class="bar"><i id="st-bar"></i></span><span id="st-conf" data-hud></span><span id="st-ms" data-hud></span></div>
  </div>
  <div id="h-chips"></div>
  <div id="h-program" data-hud data-box><div class="head">program</div><div class="lines"><div class="scroll"></div></div></div>
  <div id="h-param" data-box>
    <div class="head"><span id="pa-label" data-hud></span><span id="pa-source" class="tag" data-hud></span></div>
    <div id="pa-value" class="big" data-hud></div>
    <div class="spacer"></div>
    <div class="slider"><div class="track"><i id="pa-fill"></i></div><div id="pa-knob"></div></div>
    <div class="range"><span id="pa-min" data-hud></span><span id="pa-max" data-hud></span></div>
    <div id="pa-ms" data-hud></div>
  </div>
  <div id="h-pointer"><svg viewBox="0 0 24 24"><path d="M3 2 L3 19 L7.5 14.8 L10.6 21.5 L13.6 20.1 L10.6 13.6 L16.5 13.4 Z"/></svg></div>
  <div id="h-pointer-label" data-hud></div>
  <div id="h-badges"></div>
  <div id="h-code" data-hud data-box><div class="head"></div><div class="body"></div></div>
  <div id="sc-dim"></div>
  <div id="h-endcard" data-hud><div class="cmd"></div><div class="lines"></div></div>
  <div id="sc-bottom">
    <button id="sc-play" type="button" title="play / pause (space)"><svg viewBox="0 0 16 16"><path id="sc-play-icon" d="M4 2 L13 8 L4 14 Z"/></svg></button>
    <select id="sc-picker" title="part"></select>
    <button id="sc-about-btn" type="button">About</button>
    <button id="sc-program-btn" type="button" aria-pressed="false">program</button>
    <div id="sc-timeline"><div class="track"><div class="ticks"></div><div class="fill"></div><div class="head"></div></div></div>
    <div id="h-clock" data-hud></div>
  </div>
  <div id="sc-black"></div>
</div>
<div id="sc-drop" hidden><div class="box"><div class="big">cadflash showcase</div><div>Drop a <b>.reel.json</b> file here, or</div><label class="btn">choose a file<input id="sc-file" type="file" accept=".json"></label><div class="lab">Make one with: cadflash reel RUN_DIR -o part.reel.json</div></div></div>
<div id="sc-about" hidden><button id="sc-about-close" type="button">close</button><div class="content"></div></div>
<div id="sc-error" hidden></div>`;

document.body.insertAdjacentHTML("beforeend", PAGE);
document.body.classList.add("showcase");
if (CAPTURE) document.body.classList.add("capture");
const $ = (id) => document.getElementById(id);
const stageEl = $("sc-stage"), host = $("sc-host");

// text and style setters that touch the DOM only when the value changes
const memo = new WeakMap();
function setText(el, text) {
  const m = memo.get(el) || {};
  if (m.text !== text) { el.textContent = text; m.text = text; memo.set(el, m); }
}
function setAlpha(el, a) {
  const m = memo.get(el) || {};
  const v = a <= 0.01 ? 0 : a >= 0.999 ? 1 : Math.round(a * 1000) / 1000;
  if (m.alpha !== v) {
    el.style.opacity = String(v);
    el.style.visibility = v === 0 ? "hidden" : "";
    m.alpha = v;
    memo.set(el, m);
  }
}
function setClass(el, name, on) { el.classList.toggle(name, !!on); }

// ---------------------------------------------------------------- layout

// Three layouts of one design: the 1280 x 720 recording layout scaled to the window; a phone held
// sideways (wider than high, at most 560 px high), 1120 x 520 design pixels scaled to the height
// so that 15 design pixels stay at least 11 CSS pixels, the program column behind a button; and
// under 900 px of width a 640 px wide column that scrolls.
function layout() {
  const W = window.innerWidth, H = window.innerHeight;
  const phone = W > H && H <= 560;
  const narrow = !phone && W < 900;
  const dw = phone ? 1120 : narrow ? 640 : 1280, dh = phone ? 520 : narrow ? 900 : 720;
  const s = narrow ? W / dw : Math.min(W / dw, H / dh);
  state.scale = s;
  state.narrow = narrow;
  state.layout = phone ? "phone" : narrow ? "narrow" : "design";
  document.body.classList.toggle("narrow", narrow);
  document.body.classList.toggle("phone", phone);
  stageEl.style.setProperty("--s", String(s));
  stageEl.style.width = `${dw * s}px`;
  stageEl.style.height = `${dh * s}px`;
  stageEl.style.left = `${Math.max(0, (W - dw * s) / 2)}px`;
  stageEl.style.top = narrow ? "0px" : `${Math.max(0, (H - dh * s) / 2)}px`;
  if (state.stage) {
    state.stage.resize();
    if (!S.playing) drawNow(S.time);
  }
}
window.addEventListener("resize", layout);

// ---------------------------------------------------------------- heads-up display

const fmtIou = (x) => (typeof x === "number" && isFinite(x) ? x.toFixed(3) : "");
const fmtIntS = (x) => Math.round(x).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const PHASE_CLASS = { observe: "observe", decide: "decide", execute: "execute", verify: "verify", "clean-up": "verify", edit: "decide", export: "verify" };

function applyHud(h) {
  state.lastHud = h;
  const seg = h.segment;
  setText($("h-file"), h.file || "");
  setText($("h-credit"), h.credit || "");
  setAlpha($("h-file"), h.file ? 1 : 0);
  setAlpha($("h-credit"), h.credit ? 1 : 0);

  // metric strip
  const metrics = $("h-metrics");
  setAlpha(metrics, h.strip ?? 1);
  setText($("h-metric-name"), h.metric ? h.metric.name : "");
  setText($("h-metric-value"), h.metric ? fmtIou(h.metric.value) : "");
  const d = h.metric && h.metric.delta;
  const dEl = $("h-metric-delta");
  setText(dEl, d ? `${d.value >= 0 ? "+" : ""}${d.value.toFixed(3)}` : "");
  setAlpha(dEl, d ? d.alpha : 0);
  setClass(dEl, "neg", d && d.value < 0);
  setSpark(h.metric ? h.metric.history : []);
  setText($("h-ops"), String(h.ops ?? 0));
  setText($("h-real"), `${fmtIntS(h.clock ? h.clock.realMs || 0 : 0)} ms`);

  // view furniture; while the edit camera is close to the part, the view texts get a dark backing
  const heatShown = seg !== "intro" && seg !== "end";
  const onPart = seg === "edit" || seg === "export";
  for (const id of ["h-title-target", "h-title-rebuild", "h-counters", "h-legend", "h-note", "h-credit"]) setClass($(id), "on-part", onPart);
  setAlpha($("h-legend"), heatShown ? 1 : 0);
  setText($("h-note"), seg === "intro" ? "" : h.note || "");
  setAlpha($("h-note"), seg === "intro" || !h.note ? 0 : 1);
  setText($("h-counters"), (h.counters || []).map((c) => `${c.label} ${c.value}`).join("    "));
  setAlpha($("h-counters"), h.counters && h.counters.length ? 1 : 0);
  const ph = $("h-phase");
  setText(ph, h.phase || "");
  setAlpha(ph, h.phase ? 1 : 0);
  for (const c of ["observe", "decide", "execute", "verify"]) setClass(ph, c, PHASE_CLASS[h.phase] === c);
  const st = $("h-status");
  setText(st, h.status || "");
  setAlpha(st, h.status ? 1 : 0);
  setClass(st, "ok", h.status === "converged");
  const hl = $("h-headline");
  setText(hl, h.headline ? h.headline.text : "");
  setAlpha(hl, h.headline ? h.headline.alpha : 0);

  // step card
  const sc = $("h-step");
  if (h.step) {
    const s = h.step;
    setText($("st-index"), `step ${s.index + 1} of ${s.count}`);
    setText($("st-cands"), s.candidatesTotal > 0 ? `${s.candidatesShown} of ${s.candidatesTotal} candidates` : "no candidates");
    setText($("st-label"), s.locked ? `${s.mode === "add" ? "+" : s.mode === "cut" ? "-" : "~"} ${s.label}` : "deciding");
    setClass($("st-label"), "add", s.locked && s.mode === "add");
    setClass($("st-label"), "cut", s.locked && s.mode === "cut");
    setClass($("st-label"), "dim", !s.locked);
    const conf = s.confidenceShown ?? 0;
    $("st-bar").style.width = `${Math.round(Math.max(0, Math.min(1, conf)) * 1000) / 10}%`;
    setText($("st-conf"), s.locked && s.confidence !== null ? `margin ${conf.toFixed(2)}` : "");
    setText($("st-ms"), s.locked && typeof s.ms.decide === "number" ? `decide ${s.ms.decide < 10 ? s.ms.decide.toFixed(1) : fmtIntS(s.ms.decide)} ms` : "");
    setAlpha(sc, 1);
  } else setAlpha(sc, 0);

  // program column
  drawProgram(h.program || [], h.programShift || 0);

  // edit card and pointer
  drawEdit(h.edit);

  // badges and code card
  drawBadges(h.badges || []);
  const cc = $("h-code");
  if (h.code && h.code.lines && h.code.lines.length) {
    setText(cc.querySelector(".head"), h.code.title || "model.py");
    const body = cc.querySelector(".body");
    const key = h.code.lines.join("\n");
    if (memo.get(body) !== key) {
      body.replaceChildren(...h.code.lines.map((l) => { const e = document.createElement("div"); e.textContent = l; return e; }));
      memo.set(body, key);
    }
    setAlpha(cc, h.code.alpha);
  } else setAlpha(cc, 0);

  // end card, dim, black
  const ec = $("h-endcard");
  if (h.endcard) {
    setText(ec.querySelector(".cmd"), h.endcard.command);
    const lines = ec.querySelector(".lines");
    const key = h.endcard.lines.join("\n");
    if (memo.get(lines) !== key) {
      lines.replaceChildren(...h.endcard.lines.map((l) => { const e = document.createElement("div"); e.textContent = l; return e; }));
      memo.set(lines, key);
    }
    setAlpha(ec, h.endcard.alpha);
  } else setAlpha(ec, 0);
  $("sc-dim").style.opacity = String(Math.round((h.dim || 0) * 1000) / 1000);
  $("sc-black").style.opacity = String(Math.round((h.blackout || 0) * 1000) / 1000);

  // bottom line
  setText($("h-clock"), h.clock ? h.clock.text || "" : "");
  setAlpha($("h-clock"), h.clock && h.clock.text ? h.clockAlpha ?? 1 : 0);
  drawTimeline();

  // chips last: they avoid everything above
  drawChips(h.chips || []);
}

function setSpark(hist) {
  const pl = $("h-spark").firstElementChild;
  const n = hist.length;
  let pts = "";
  if (n === 1) pts = `0,${(24 - hist[0] * 22 - 1).toFixed(2)} 64,${(24 - hist[0] * 22 - 1).toFixed(2)}`;
  else if (n > 1) pts = hist.map((v, k) => `${((k / (n - 1)) * 64).toFixed(2)},${(24 - Math.max(0, Math.min(1, v)) * 22 - 1).toFixed(2)}`).join(" ");
  if (pl.getAttribute("points") !== pts) pl.setAttribute("points", pts);
  setAlpha($("h-spark"), n ? 1 : 0);
}

function drawProgram(lines, shift) {
  const col = $("h-program");
  const scroll = col.querySelector(".scroll");
  while (scroll.children.length < lines.length) {
    const row = document.createElement("div");
    row.className = "pl";
    row.innerHTML = '<span class="sign"></span><span class="txt"></span><i class="strike"></i>';
    scroll.appendChild(row);
  }
  while (scroll.children.length > lines.length) scroll.lastElementChild.remove();
  lines.forEach((l, k) => {
    const row = scroll.children[k];
    const sign = row.children[0], txt = row.children[1], strike = row.children[2];
    setText(sign, l.sign || "");
    const shown = l.state === "typing" ? l.text.slice(0, Math.ceil(l.text.length * Math.max(0, Math.min(1, l.progress)))) : l.text;
    setText(txt, shown.length > 23 ? shown.replace(/\s*\[[^\]]*\]?$/, "") : shown);
    const cls = `pl ${l.sign === "+" ? "add" : l.sign === "-" ? "cut" : "other"} ${l.state}`;
    if (row.className !== cls) row.className = cls;
    strike.style.width = l.state === "struck" ? `${Math.round(l.progress * 1000) / 10}%` : "0%";
  });
  // keep the newest line visible
  const box = col.querySelector(".lines");
  const lh = scroll.firstElementChild ? scroll.firstElementChild.offsetHeight : 0;
  const raw = Math.max(0, lines.length * lh - box.clientHeight);
  const over = raw > 0.5 && lh > 0 ? Math.ceil(raw / lh - 1e-6) * lh : 0; // whole lines: none is cut in half
  scroll.style.transform = `translateY(${-over}px)`;
  col.style.transform = shift > 0 ? `translateX(${(shift * 280 * state.scale).toFixed(2)}px)` : "";
  setAlpha(col, lines.length ? 1 - shift : 0);
}

function drawEdit(e) {
  const card = $("h-param"), ptr = $("h-pointer");
  if (!e) { setAlpha(card, 0); setAlpha(ptr, 0); setAlpha($("h-pointer-label"), 0); return; }
  setText($("pa-label"), e.label);
  setText($("pa-source"), e.source);
  setClass($("pa-source"), "live", e.source === "live");
  setText($("pa-value"), `${e.valueText ?? e.value} ${e.unit || ""}`.trim());
  setText($("pa-min"), e.minText ?? String(e.min));
  setText($("pa-max"), e.maxText ?? String(e.max));
  setText($("pa-ms"), typeof e.ms === "number" ? `exact rebuild ${e.ms < 10 ? e.ms.toFixed(1) : fmtIntS(e.ms)} ms` : "exact rebuild");
  const pos = Math.max(0, Math.min(1, e.pos));
  $("pa-fill").style.width = `${Math.round(pos * 10000) / 100}%`;
  const knob = $("pa-knob");
  knob.style.left = `${Math.round(pos * 10000) / 100}%`;
  setClass(knob, "down", e.pointer && e.pointer.down);
  setAlpha(card, e.alpha ?? 1);
  if (e.pointer) {
    // the pointer is drawn by the page at the knob, lifted by `y` (0 on the knob, 1 = 40 design px above)
    const sr = stageEl.getBoundingClientRect(), kr = knob.getBoundingClientRect();
    const x = kr.left + kr.width / 2 - sr.left, y = kr.top + kr.height / 2 - sr.top - e.pointer.y * 40 * state.scale;
    ptr.style.transform = `translate(${x.toFixed(2)}px, ${y.toFixed(2)}px)`;
    setAlpha(ptr, (e.alpha ?? 1));
    // the label stays in the empty row above the slider, centred on the knob, inside the card
    const lab = $("h-pointer-label");
    setText(lab, e.pointer.label || "");
    setAlpha(lab, e.pointer.label ? (e.alpha ?? 1) : 0);
    if (e.pointer.label) {
      const cr = card.getBoundingClientRect();
      const lw = lab.offsetWidth, lh = lab.offsetHeight;
      const lx = Math.max(cr.left - sr.left + 8 * state.scale, Math.min(cr.right - sr.left - 8 * state.scale - lw, x - lw / 2));
      const ly = kr.top - sr.top - lh - 4 * state.scale;
      lab.style.transform = `translate(${lx.toFixed(2)}px, ${ly.toFixed(2)}px)`;
    }
  } else { setAlpha(ptr, 0); setAlpha($("h-pointer-label"), 0); }
}

function drawBadges(badges) {
  const box = $("h-badges");
  while (box.children.length < badges.length) {
    const b = document.createElement("div");
    b.className = "badge";
    b.setAttribute("data-hud", "");
    b.innerHTML = '<div class="name"></div><div class="sub"></div>';
    box.appendChild(b);
  }
  while (box.children.length > badges.length) box.lastElementChild.remove();
  badges.forEach((bd, k) => {
    const el = box.children[k];
    setText(el.children[0], bd.text);
    setText(el.children[1], bd.sub || "");
    setAlpha(el, bd.alpha);
    el.style.transform = `scale(${(bd.scale ?? 1).toFixed(3)})`;
  });
}

// Chips come in 0..1 of the host box. They are placed above their anchor, kept inside the view
// they belong to, and pushed down (then up) past every visible text box placed before them.
function drawChips(chips) {
  const box = $("h-chips");
  const sorted = chips.slice().sort((a, b) => (a.y - b.y) || (a.x - b.x) || ((a.order ?? 0) - (b.order ?? 0)));
  while (box.children.length < sorted.length) {
    const c = document.createElement("div");
    c.className = "chip";
    c.setAttribute("data-hud", "");
    box.appendChild(c);
  }
  while (box.children.length > sorted.length) box.lastElementChild.remove();
  if (!sorted.length) return;
  const sr = stageEl.getBoundingClientRect(), hr = host.getBoundingClientRect();
  const s = state.scale;
  const obstacles = [];
  for (const el of stageEl.querySelectorAll("[data-hud], [data-box]")) {
    if (el.closest("#h-chips") || el.closest("#sc-bottom")) continue;
    if (getComputedStyle(el).visibility === "hidden" || el.offsetParent === null) continue;
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) obstacles.push({ l: r.left - sr.left, t: r.top - sr.top, r: r.right - sr.left, b: r.bottom - sr.top });
  }
  const hx = hr.left - sr.left, hy = hr.top - sr.top, W = hr.width, H = hr.height;
  const gap = Math.round((W * 16) / 984), vw = (W - gap) / 2;
  const pad = 6 * s;
  sorted.forEach((c, k) => {
    const el = box.children[k];
    setText(el, c.text);
    const cls = `chip ${c.kind}`;
    if (el.className !== cls) el.className = cls;
    setAlpha(el, c.alpha);
    const w = el.offsetWidth, h = el.offsetHeight;
    const right = c.x >= vw / W;
    const x0 = hx + (right ? vw + gap : 0) + pad, x1 = hx + (right ? W : vw) - pad;
    const y0 = hy + 40 * s, y1 = hy + H - pad;
    let x = hx + c.x * W - w / 2, y = hy + c.y * H - h - 10 * s;
    x = Math.max(x0, Math.min(x1 - w, x));
    y = Math.max(y0, Math.min(y1 - h, y));
    const hits = (yy) => obstacles.find((o) => x < o.r + 2 * s && x + w > o.l - 2 * s && yy < o.b + 2 * s && yy + h > o.t - 2 * s);
    let yy = y, hit, guard = 0;
    while ((hit = hits(yy)) && guard++ < 40) yy = hit.b + 3 * s;
    if (yy + h > y1) {
      yy = y; guard = 0;
      while ((hit = hits(yy)) && guard++ < 40) yy = hit.t - h - 3 * s;
      if (yy < y0) yy = Math.max(y0, Math.min(y1 - h, y));
    }
    el.style.transform = `translate(${x.toFixed(2)}px, ${yy.toFixed(2)}px)`;
    obstacles.push({ l: x, t: yy, r: x + w, b: yy + h });
  });
}

function drawTimeline() {
  const tl = $("sc-timeline");
  const f = S.duration > 0 ? S.time / S.duration : 0;
  const pct = `${Math.round(Math.max(0, Math.min(1, f)) * 10000) / 100}%`;
  tl.querySelector(".fill").style.width = pct;
  tl.querySelector(".head").style.left = pct;
}

function buildTicks(stage) {
  const ticks = $("sc-timeline").querySelector(".ticks");
  ticks.replaceChildren();
  const D = stage.duration || 1;
  const add = (t, cls) => {
    const i = document.createElement("i");
    i.className = cls;
    i.style.left = `${(t / D) * 100}%`;
    ticks.appendChild(i);
  };
  for (const s of stage.segments || []) if (s.t0 > 0) add(s.t0, "seg");
  for (const t of stage.ticks || []) add(t, "step");
}

// ---------------------------------------------------------------- clock

function nextFrame() { return new Promise((res) => requestAnimationFrame(() => res())); }

function drawNow(t) {
  const st = state.stage;
  if (!st) return null;
  let p = null;
  try { p = st.render(t); } catch (e) { fail(e); return null; }
  applyHud(st.hud(t));
  return p;
}

async function seek(t) {
  const st = state.stage;
  if (!st) throw new Error("no reel loaded");
  const tt = Math.max(0, Math.min(S.duration, Number(t) || 0));
  S.time = tt;
  if (st.clearOverride) st.clearOverride();
  ++state.seekToken;
  await st.render(tt);
  applyHud(st.hud(tt));
  await nextFrame();
}

function frame(now) {
  if (!S.playing) return;
  const dt = Math.max(0, (now - state.lastNow) / 1000);
  state.lastNow = now;
  let t = S.time + dt;
  if (t >= S.duration) {
    if (LOOP) t = S.duration > 0 ? t % S.duration : 0;
    else { t = S.duration; S.playing = false; }
  }
  S.time = t;
  const p = drawNow(t);
  if (p && p.catch) p.catch((e) => fail(e));
  S.frames = ++state.frames;
  updatePlayIcon();
  if (S.playing) state.raf = requestAnimationFrame(frame);
}

function play() {
  if (!state.stage || S.playing) return;
  if (state.stage.clearOverride) state.stage.clearOverride();
  if (S.time >= S.duration) S.time = 0;
  S.playing = true;
  state.lastNow = performance.now();
  state.raf = requestAnimationFrame(frame);
  updatePlayIcon();
}

function pause() {
  S.playing = false;
  cancelAnimationFrame(state.raf);
  updatePlayIcon();
}

function updatePlayIcon() {
  $("sc-play-icon").setAttribute("d", S.playing ? "M3 2 H6.5 V14 H3 Z M9.5 2 H13 V14 H9.5 Z" : "M4 2 L13 8 L4 14 Z");
}

async function setParam(name, value) {
  const st = state.stage;
  if (!st || !st.setParam) throw new Error("this reel has no editable parameters");
  pause();
  const r = await st.setParam(name, value);
  await st.render(S.time);
  applyHud(st.hud(S.time));
  await nextFrame();
  return r;
}

// ---------------------------------------------------------------- loading

async function inflate(b64) {
  if (typeof DecompressionStream === "undefined") throw new Error("this browser cannot inflate the embedded reel (no DecompressionStream)");
  const stream = new Blob([b64ToBytes(b64)]).stream().pipeThrough(new DecompressionStream("gzip"));
  return await new Response(stream).text();
}

async function readEmbedded() {
  const out = [];
  for (const el of document.querySelectorAll("script.showcase-reel")) {
    const enc = el.dataset.encoding || "json";
    const raw = el.textContent.trim();
    const text = enc === "gzip-b64" ? await inflate(raw) : raw;
    out.push(JSON.parse(text));
  }
  return out;
}

function readAbout() {
  const el = $("showcase-about");
  if (!el) return null;
  try { return JSON.parse(el.textContent); } catch (e) { return null; }
}

function liveFor(reel, index) {
  if (!state.fromServer || index !== 0 || !state.health || !state.health.ok) return null;
  const final = reel.final || {};
  if (!Array.isArray(final.program)) return null;
  return {
    async execute(values) {
      const t0 = performance.now();
      const r = await fetch("/api/execute", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ program: final.program, params: final.params ?? null, values, preview: "mesh", fast: true }),
      });
      const body = await r.json();
      const ms = performance.now() - t0;
      if (!r.ok) throw new Error(body && body.error ? body.error : `server answered ${r.status}`);
      return { mesh: body.mesh, ms, volume_mm3: body.volume_mm3 };
    },
  };
}

async function load(i) {
  const idx = Number(i);
  const reel = state.reels[idx];
  if (!reel) throw new Error(`no reel ${i}`);
  pause();
  if (state.stage) { try { state.stage.dispose(); } catch (e) { /* already gone */ } state.stage = null; }
  host.replaceChildren();
  if (reel.reel !== 1) throw new Error(`reel version ${reel.reel} is not supported by this page (expects 1); rebuild it with cadflash reel`);
  const stages = globalThis.__showcaseStages || {};
  const factory = stages[reel.kind];
  if (typeof factory !== "function") throw new Error(`this page has no stage for reels of kind "${reel.kind}"`);
  const live = liveFor(reel, idx);
  // one view (a sketch): the stage spans the width the second view would take (D2 item 6)
  document.body.classList.toggle("one-view", reel.kind === "sketch");
  S.index = idx;
  state.stage = await factory(host, reel, { capture: CAPTURE, live });
  S.live = !!live;
  S.duration = state.stage.duration;
  S.segments = state.stage.segments.map((s) => ({ ...s }));
  S.time = 0;
  buildTicks(state.stage);
  // a sketch reel has one view: the drawing with its fit on top
  setText($("h-title-target"), reel.kind === "sketch" ? "sketch and fit" : "target");
  setAlpha($("h-title-rebuild"), reel.kind === "sketch" ? 0 : 1);
  $("sc-picker").value = String(idx);
  document.title = reel.title ? `cadflash showcase: ${reel.title}` : "cadflash showcase";
  await seek(0);
}

function fail(e) {
  const msg = e && e.message ? e.message : String(e);
  S.error = msg;
  S.ready = false;
  pause();
  const box = $("sc-error");
  box.textContent = msg;
  box.hidden = false;
}

function setReels(reels) {
  state.reels = reels;
  S.reels = reels.map((r) => ({ name: r.name, title: r.title, kind: r.kind }));
  const pk = $("sc-picker");
  pk.replaceChildren(...reels.map((r, k) => { const o = document.createElement("option"); o.value = String(k); o.textContent = r.title || r.name || `reel ${k + 1}`; return o; }));
  document.body.classList.toggle("multi", reels.length > 1);
}

function pickIndex() {
  const want = params.get("reel");
  if (want === null) return 0;
  const byName = state.reels.findIndex((r) => r.name === want);
  if (byName >= 0) return byName;
  const n = Number(want);
  return Number.isInteger(n) && n >= 0 && n < state.reels.length ? n : 0;
}

async function start(reels) {
  setReels(reels);
  await load(pickIndex());
  const t = Number(params.get("t"));
  if (params.has("t") && isFinite(t)) await seek(t);
  S.ready = true;
  if (AUTOPLAY) play();
}

async function openFile(file) {
  if (!file) return;
  try {
    const reel = JSON.parse(await file.text());
    $("sc-drop").hidden = true;
    $("sc-error").hidden = true;
    S.error = null;
    state.fromServer = false;
    await start([reel]);
  } catch (e) { fail(e); }
}

function showAbout(on) {
  const d = $("sc-about");
  if (on) {
    const a = state.about || { heading: "cadflash showcase", lines: [], links: [] };
    const c = d.querySelector(".content");
    c.replaceChildren();
    if (a.heading) { const h = document.createElement("h2"); h.textContent = a.heading; c.appendChild(h); }
    const lines = [...(a.lines || [])];
    if (!document.body.hasAttribute("data-public-demo")) lines.push(MARGIN_NOTE);
    for (const l of lines) { const p = document.createElement("p"); p.textContent = l; c.appendChild(p); }
    for (const l of a.links || []) {
      const p = document.createElement("p"), x = document.createElement("a");
      x.textContent = l.text; x.href = l.href; x.rel = "noopener"; x.target = "_blank";
      p.appendChild(x); c.appendChild(p);
    }
  }
  d.hidden = !on;
}

function installControls() {
  $("sc-play").addEventListener("click", () => (S.playing ? pause() : play()));
  $("sc-picker").addEventListener("change", (e) => { load(e.target.value).catch(fail); });
  $("sc-about-btn").addEventListener("click", () => showAbout($("sc-about").hidden));
  $("sc-about-close").addEventListener("click", () => showAbout(false));
  $("sc-program-btn").addEventListener("click", () => {
    const on = !document.body.classList.contains("show-program");
    document.body.classList.toggle("show-program", on);
    $("sc-program-btn").setAttribute("aria-pressed", String(on));
    if (!S.playing) drawNow(S.time);
  });
  document.addEventListener("keydown", (e) => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
    if (e.code === "Space") { e.preventDefault(); S.playing ? pause() : play(); }
    else if (e.code === "ArrowRight") seek(S.time + 0.5).catch(fail);
    else if (e.code === "ArrowLeft") seek(S.time - 0.5).catch(fail);
    else if (e.code === "Home") seek(0).catch(fail);
    else if (e.code === "Escape") showAbout(false);
  });
  // timeline scrub
  const tl = $("sc-timeline");
  let scrub = false;
  const scrubTo = (e) => {
    const r = tl.getBoundingClientRect();
    seek(((e.clientX - r.left) / Math.max(r.width, 1)) * S.duration).catch(fail);
  };
  tl.addEventListener("pointerdown", (e) => { scrub = true; tl.setPointerCapture(e.pointerId); scrubTo(e); });
  tl.addEventListener("pointermove", (e) => { if (scrub) scrubTo(e); });
  tl.addEventListener("pointerup", () => { scrub = false; });
  // orbit
  let drag = null;
  host.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; host.setPointerCapture(e.pointerId); });
  host.addEventListener("pointermove", (e) => {
    if (!drag || !state.stage || !state.stage.orbit) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag = { x: e.clientX, y: e.clientY };
    state.stage.orbit(-dx * 0.35, dy * 0.25);
    if (!S.playing) drawNow(S.time);
  });
  host.addEventListener("pointerup", () => { drag = null; });
  // drop target
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => { e.preventDefault(); openFile(e.dataTransfer && e.dataTransfer.files[0]); });
  $("sc-file").addEventListener("change", (e) => openFile(e.target.files[0]));
}

async function init() {
  layout();
  installControls();
  state.about = readAbout();
  // the drawer always has the margin note, so the About button is always there (not in capture)
  document.body.classList.add("has-about");
  try {
    let reels = await readEmbedded();
    if (!reels.length && (location.protocol === "http:" || location.protocol === "https:")) {
      try {
        const r = await fetch("/api/reel", { cache: "no-store" });
        if (r.ok) {
          reels = [await r.json()];
          state.fromServer = true;
          try {
            const h = await fetch("/api/health", { cache: "no-store" });
            state.health = h.ok ? await h.json() : null;
          } catch (e) { state.health = null; }
        }
      } catch (e) { /* no server: fall through to the drop target */ }
    }
    if (!reels.length) {
      $("sc-drop").hidden = false;
      return;
    }
    await start(reels);
  } catch (e) { fail(e); }
}

init();
