// cadflash viewer: a small WebGL2 CAD viewport. Orbit camera shared between panes, flat or smooth
// lambert surfaces, feature-edge lines, translucent overlays, wireframe boxes, ground grid.
import { compileProgram, createVao, deleteVao, mat4LookAt, mat4Mul, mat4Perspective } from "./gl.js";

const SURFACE_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec2 aUv;
uniform mat4 uVP;
out vec3 vN; out vec2 vUv; out vec3 vW;
void main() { vN = aNrm; vUv = aUv; vW = aPos; gl_Position = uVP * vec4(aPos, 1.0); }`;

const SURFACE_FS = `#version 300 es
precision highp float;
in vec3 vN; in vec2 vUv; in vec3 vW;
uniform vec3 uColor; uniform float uAlpha; uniform float uEdgeDark; uniform int uFlat;
uniform vec3 uEye; uniform vec3 uKey; uniform vec3 uFill; uniform vec3 uSky; uniform vec3 uGround;
uniform float uSpec;
out vec4 o;
void main() {
  vec3 n = uFlat == 1 ? normalize(cross(dFdx(vW), dFdy(vW))) : normalize(vN);
  vec3 V = normalize(uEye - vW);
  if (dot(n, V) < 0.0) n = -n;
  float k = max(dot(n, uKey), 0.0), f = max(dot(n, uFill), 0.0);
  vec3 amb = mix(uGround, uSky, 0.5 + 0.5 * n.z);
  vec3 H = normalize(uKey + V);
  float sp = pow(max(dot(n, H), 0.0), 40.0) * uSpec;
  vec3 c = uColor * (amb * 0.95 + k * 0.55 + f * 0.18) + sp;
  if (uEdgeDark > 0.0) {
    vec2 e2 = min(vUv, 1.0 - vUv);
    float e = min(e2.x, e2.y);
    float w = fwidth(e);
    // only when a voxel face spans enough pixels; small faces would alias into moire
    float fade = 1.0 - smoothstep(0.05, 0.14, w);
    c *= 1.0 - fade * uEdgeDark * (1.0 - smoothstep(0.0, 1.5 * w + 0.02, e));
  }
  o = vec4(c, uAlpha);
}`;

const LINE_VS = `#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uVP; uniform vec2 uOffset;
out vec3 vW;
void main() {
  vW = aPos;
  gl_Position = uVP * vec4(aPos, 1.0);
  gl_Position.xy += uOffset * gl_Position.w; // screen-space shift: thick lines are drawn as several 1 px passes
}`;

const LINE_FS = `#version 300 es
precision highp float;
in vec3 vW;
uniform vec4 uColor; uniform vec3 uFadeC; uniform float uFadeR;
out vec4 o;
void main() {
  float a = uColor.a;
  if (uFadeR > 0.0) a *= 1.0 - smoothstep(uFadeR * 0.35, uFadeR, length(vW.xy - uFadeC.xy));
  o = vec4(uColor.rgb, a);
}`;

const BG_VS = `#version 300 es
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.999, 1.0);
}`;

const BG_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform vec3 uTop; uniform vec3 uBottom;
out vec4 o;
void main() {
  vec3 c = mix(uBottom, uTop, smoothstep(0.0, 1.0, vUv.y));
  float v = length((vUv - vec2(0.5, 0.55)) * vec2(1.0, 1.25));
  c *= 1.0 - 0.18 * smoothstep(0.35, 0.95, v);
  o = vec4(c, 1.0);
}`;

const THIN = [[0, 0]];
const THICK2 = [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]];
const THICK3 = [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [-0.7, -0.7], [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7]];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const comb = (...terms) => {
  const o = [0, 0, 0];
  for (const [k, v] of terms) { o[0] += k * v[0]; o[1] += k * v[1]; o[2] += k * v[2]; }
  return o;
};

export class OrbitCamera {
  constructor() {
    this.target = [0, 0, 0];
    this.az = (-55 * Math.PI) / 180;
    this.el = (28 * Math.PI) / 180;
    this.dist = 200;
    this.radius = 50;
    this.fov = (30 * Math.PI) / 180;
    this.listeners = new Set();
  }
  fit(b, keepAngles = true) {
    if (!b) return;
    this.target = [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2];
    this.radius = 0.5 * Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]) || 1;
    this.dist = (this.radius / Math.sin(this.fov / 2)) * 0.92;
    if (!keepAngles) { this.az = (-55 * Math.PI) / 180; this.el = (28 * Math.PI) / 180; }
    this.changed();
  }
  eye() {
    const ce = Math.cos(this.el);
    return [this.target[0] + this.dist * ce * Math.cos(this.az), this.target[1] + this.dist * ce * Math.sin(this.az),
      this.target[2] + this.dist * Math.sin(this.el)];
  }
  basis() {
    const back = norm(sub(this.eye(), this.target));
    const right = norm(cross([0, 0, 1], back));
    const up = cross(back, right);
    return { back, right, up };
  }
  matrices(aspect) {
    const eye = this.eye();
    const near = Math.max(this.dist - this.radius * 4, this.dist * 0.02), far = this.dist + this.radius * 6;
    const view = mat4LookAt(eye, this.target, [0, 0, 1]);
    const proj = mat4Perspective(this.fov, aspect, near, far);
    // fit the bounding sphere in narrow panes too
    if (aspect < 1) { proj[0] *= aspect; proj[5] *= aspect; }
    return { vp: mat4Mul(proj, view), eye, view };
  }
  orbit(dx, dy) {
    this.az -= dx * 0.008;
    this.el = Math.max(-1.45, Math.min(1.45, this.el + dy * 0.008));
    this.changed();
  }
  pan(dx, dy, h) {
    const { right, up } = this.basis();
    const s = (2 * this.dist * Math.tan(this.fov / 2)) / Math.max(h, 1);
    this.target = comb([1, this.target], [-dx * s, right], [dy * s, up]);
    this.changed();
  }
  zoom(f) { this.dist = Math.max(this.radius * 0.2, Math.min(this.radius * 40, this.dist * f)); this.changed(); }
  changed() { for (const fn of this.listeners) fn(); }
}

export class Viewport {
  constructor(container, camera, theme) {
    this.el = container;
    this.camera = camera;
    this.theme = theme;
    this.canvas = document.createElement("canvas");
    this.canvas.className = "gl";
    this.overlay = document.createElement("canvas");
    this.overlay.className = "gl-overlay";
    container.append(this.canvas, this.overlay);
    const gl = this.canvas.getContext("webgl2", { antialias: true, alpha: false });
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    this.gl = gl;
    this.surf = compileProgram(gl, SURFACE_VS, SURFACE_FS);
    this.line = compileProgram(gl, LINE_VS, LINE_FS);
    this.bg = compileProgram(gl, BG_VS, BG_FS);
    this.emptyVao = gl.createVertexArray();
    this.layers = new Map();
    this.pending = false;
    this.renders = 0;
    this.waiters = [];
    camera.listeners.add(() => this.requestRender());
    this.installControls();
    new ResizeObserver(() => this.requestRender()).observe(container);
  }

  installControls() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.button === 1 || e.shiftKey };
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) this.camera.pan(dx, dy, c.clientHeight);
      else this.camera.orbit(dx, dy);
    });
    const end = () => { drag = null; };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("wheel", (e) => { e.preventDefault(); this.camera.zoom(Math.exp(e.deltaY * 0.0012)); }, { passive: false });
    c.addEventListener("dblclick", () => this.onRefit && this.onRefit());
  }

  // spec: {type: 'surface', pos, nrm, uv?, index?, color, alpha, edgeDark, flat, order}
  //    or {type: 'lines', pos, color, alpha, mode: 'depth'|'xray'|'grid', fade: {center, radius}}
  set(name, spec) {
    this.clear(name);
    if (!spec || !spec.pos || !spec.pos.length) return;
    const gl = this.gl;
    const attribs = { 0: [spec.pos, 3] };
    if (spec.type === "surface") {
      attribs[1] = [spec.nrm, 3];
      if (spec.uv) attribs[2] = [spec.uv, 2];
    }
    const vao = createVao(gl, attribs, spec.index || null);
    this.layers.set(name, { ...spec, vao, hasUv: !!spec.uv, pos: null, nrm: null, uv: null, index: null });
    this.requestRender();
  }
  clear(name) {
    const L = this.layers.get(name);
    if (L) { deleteVao(this.gl, L.vao); this.layers.delete(name); this.requestRender(); }
  }
  clearAll() { for (const k of [...this.layers.keys()]) this.clear(k); }
  setVisible(name, on) { const L = this.layers.get(name); if (L && !L.hidden !== !!on) { L.hidden = !on; this.requestRender(); } }

  requestRender() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this.render(); });
  }
  afterRender() { return new Promise((res) => { this.waiters.push(res); this.requestRender(); }); }

  color(c) { return typeof c === "string" ? this.theme.rgb(c) : c; }

  render() {
    const gl = this.gl, c = this.canvas, dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(this.el.clientWidth * dpr)), h = Math.max(1, Math.round(this.el.clientHeight * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h);
    const { vp, eye } = this.camera.matrices(w / h);
    const { back, right, up } = this.camera.basis();
    const key = norm(comb([0.45, right], [0.8, up], [0.55, back]));
    const fill = norm(comb([-0.6, right], [-0.2, up], [0.5, back]));

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(this.bg.program);
    gl.uniform3fv(this.bg.uniforms.uTop, this.theme.rgb("bgTop"));
    gl.uniform3fv(this.bg.uniforms.uBottom, this.theme.rgb("bgBottom"));
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.clear(gl.DEPTH_BUFFER_BIT);

    const layers = [...this.layers.values()].filter((L) => !L.hidden).sort((a, b) => (a.order || 0) - (b.order || 0));
    const grids = layers.filter((L) => L.type === "lines" && L.mode === "grid");
    const opaque = layers.filter((L) => L.type === "surface" && (L.alpha ?? 1) >= 1);
    const edges = layers.filter((L) => L.type === "lines" && (L.mode || "depth") === "depth");
    const glass = layers.filter((L) => L.type === "surface" && (L.alpha ?? 1) < 1);
    const xray = layers.filter((L) => L.type === "lines" && L.mode === "xray");

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.depthMask(false);
    for (const L of grids) this.drawLines(L, vp);

    gl.depthMask(true);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1, 1);
    for (const L of opaque) this.drawSurface(L, vp, eye, key, fill);
    gl.disable(gl.POLYGON_OFFSET_FILL);

    gl.depthMask(false);
    for (const L of edges) this.drawLines(L, vp);

    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    for (const L of glass) this.drawSurface(L, vp, eye, key, fill);
    gl.disable(gl.CULL_FACE);

    for (const L of xray) {
      gl.depthFunc(gl.GREATER);
      this.drawLines(L, vp, 0.28);
      gl.depthFunc(gl.LEQUAL);
      this.drawLines(L, vp);
    }
    gl.depthMask(true);
    gl.bindVertexArray(null);
    this.drawTriad(dpr);
    this.renders++;
    const ws = this.waiters; this.waiters = [];
    for (const r of ws) r();
  }

  drawSurface(L, vp, eye, key, fill) {
    const gl = this.gl, u = this.surf.uniforms;
    gl.useProgram(this.surf.program);
    gl.uniformMatrix4fv(u.uVP, false, vp);
    gl.uniform3fv(u.uColor, this.color(L.color));
    gl.uniform1f(u.uAlpha, L.alpha ?? 1);
    gl.uniform1f(u.uEdgeDark, L.hasUv ? L.edgeDark || 0 : 0);
    gl.uniform1i(u.uFlat, L.flat ? 1 : 0);
    gl.uniform1f(u.uSpec, L.spec ?? 0.12);
    gl.uniform3fv(u.uEye, eye);
    gl.uniform3fv(u.uKey, key);
    gl.uniform3fv(u.uFill, fill);
    gl.uniform3fv(u.uSky, this.theme.rgb("sky"));
    gl.uniform3fv(u.uGround, this.theme.rgb("ground"));
    gl.bindVertexArray(L.vao.vao);
    if (L.vao.indexed) gl.drawElements(gl.TRIANGLES, L.vao.count, gl.UNSIGNED_INT, 0);
    else gl.drawArrays(gl.TRIANGLES, 0, L.vao.count);
  }

  drawLines(L, vp, alphaScale = 1) {
    const gl = this.gl, u = this.line.uniforms;
    gl.useProgram(this.line.program);
    gl.uniformMatrix4fv(u.uVP, false, vp);
    const c = this.color(L.color);
    const alpha = L.alpha ?? (typeof L.color === "string" ? this.theme.alpha(L.color) : 1);
    gl.uniform4f(u.uColor, c[0], c[1], c[2], alpha * alphaScale);
    gl.uniform3fv(u.uFadeC, L.fade ? L.fade.center : [0, 0, 0]);
    gl.uniform1f(u.uFadeR, L.fade ? L.fade.radius : 0);
    gl.bindVertexArray(L.vao.vao);
    const w = L.width || 1;
    const offs = w >= 3 ? THICK3 : w >= 2 ? THICK2 : THIN;
    const sx = 2 / this.canvas.width, sy = 2 / this.canvas.height, dpr = window.devicePixelRatio || 1;
    for (const [ox, oy] of offs) {
      gl.uniform2f(u.uOffset, ox * sx * dpr, oy * sy * dpr);
      gl.drawArrays(gl.LINES, 0, L.vao.count);
    }
  }

  drawTriad(dpr) {
    const o = this.overlay, W = this.el.clientWidth, H = this.el.clientHeight;
    if (o.width !== Math.round(W * dpr) || o.height !== Math.round(H * dpr)) { o.width = Math.round(W * dpr); o.height = Math.round(H * dpr); }
    const ctx = o.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const { right, up } = this.camera.basis();
    const cx = 34, cy = H - 34, len = 20;
    const axes = [["X", [1, 0, 0], "axisX"], ["Y", [0, 1, 0], "axisY"], ["Z", [0, 0, 1], "axisZ"]];
    ctx.lineWidth = 2; ctx.lineCap = "round";
    ctx.font = "600 10px ui-monospace, 'Cascadia Mono', Consolas, monospace";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const [name, a, role] of axes) {
      const x = a[0] * right[0] + a[1] * right[1] + a[2] * right[2];
      const y = a[0] * up[0] + a[1] * up[1] + a[2] * up[2];
      ctx.strokeStyle = ctx.fillStyle = this.theme.css(role);
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + x * len, cy - y * len); ctx.stroke();
      ctx.fillText(name, cx + x * (len + 9), cy - y * (len + 9));
    }
  }
}

// Draw every viewport continuously for `ms` and report frames per second (used by the docs).
export function measureFps(viewports, ms = 2000) {
  return new Promise((resolve) => {
    let n = 0;
    const t0 = performance.now();
    const cam = viewports[0].camera;
    const tick = () => {
      cam.az += 0.01;
      for (const v of viewports) v.render();
      n++;
      const t = performance.now() - t0;
      if (t < ms) requestAnimationFrame(tick);
      else resolve({ frames: n, ms: t, fps: (n * 1000) / t });
    };
    requestAnimationFrame(tick);
  });
}
