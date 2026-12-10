// cadflash showcase: shaders, GPU buffers and the small math the mesh stage uses for its effects.
// Every effect is a set of uniforms that the stage computes from (reel, t) (decision 0048); nothing
// in this file reads a clock or draws a random number.
import { compileProgram, hexToRgb } from "./gl.js";

// ---------------------------------------------------------------- colours (decision 0048 item 1)

export const COLOR = {
  bg: hexToRgb("#0a0d13"),
  panel: hexToRgb("#0e131c"),
  part: hexToRgb("#c9d2e0"),
  edge: hexToRgb("#05070b"),
  scan: hexToRgb("#35d0ff"),
  ghost: [1, 1, 1],
  chosen: hexToRgb("#ffb020"),
  add: hexToRgb("#3ee08a"),
  cut: hexToRgb("#ff6a3d"),
  rim: hexToRgb("#9fc3ff"),
  white: [1, 1, 1],
};

// ---------------------------------------------------------------- easing and time windows

export const clamp01 = (x) => (x <= 0 ? 0 : x >= 1 ? 1 : x);
export const lerp = (a, b, k) => a + (b - a) * k;
export const smooth = (x) => { const k = clamp01(x); return k * k * (3 - 2 * k); };
export const easeOut = (x) => { const k = clamp01(x); return 1 - (1 - k) * (1 - k) * (1 - k); };
export const easeInOut = (x) => { const k = clamp01(x); return k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2; };
// position of t in the window [a, b] as 0..1
export const win = (t, a, b) => (b > a ? clamp01((t - a) / (b - a)) : t >= b ? 1 : 0);
// 0 -> 1 over [a, a + fin], held, 1 -> 0 over [b - fout, b]; 0 outside [a, b]
export function pulse(t, a, b, fin, fout) {
  if (t < a || t > b) return 0;
  return Math.min(fin > 0 ? smooth((t - a) / fin) : 1, fout > 0 ? smooth((b - t) / fout) : 1);
}

// ---------------------------------------------------------------- shaders

const SURF_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in float aHeatA;
layout(location=3) in float aHeatB;
uniform mat4 uVP; uniform vec3 uOffset;
out vec3 vW; out vec3 vN; out float vHA; out float vHB;
void main() {
  vec3 p = aPos + uOffset;
  vW = p; vN = aNrm; vHA = aHeatA; vHB = aHeatB;
  gl_Position = uVP * vec4(p, 1.0);
}`;

// The residual ramp of decision 0048: #1b2233 (none), #7a2cff, #ff3d6e, #ffd23d (all). Brightness
// rises with the value as well as hue, so the story reads without colour vision.
const SURF_FS = `#version 300 es
precision highp float;
in vec3 vW; in vec3 vN; in float vHA; in float vHB;
uniform vec3 uEye; uniform vec3 uKey; uniform vec3 uFill;
uniform vec3 uColor; uniform float uAlpha; uniform float uRim; uniform vec3 uRimColor;
uniform vec3 uTint; uniform float uTintAmt; uniform float uGlow;
uniform int uDitherMode; uniform float uDither;
uniform vec4 uClip; uniform float uClipPos; uniform float uClipSign; uniform vec3 uCapColor;
uniform vec4 uBand; uniform float uBandPos; uniform float uBandW; uniform vec3 uBandColor;
uniform float uHeatOn; uniform float uHeatMix;
uniform vec4 uHeatSplit; uniform vec2 uHeatRange;
uniform vec4 uReveal; uniform float uRevealPos; uniform float uRevealW;
out vec4 o;
const float BAYER[16] = float[16](0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
float bayer(vec2 p) { ivec2 q = ivec2(mod(floor(p), 4.0)); return (BAYER[q.x + q.y * 4] + 0.5) / 16.0; }
vec3 ramp(float h) {
  vec3 c0 = vec3(0.106, 0.133, 0.2), c1 = vec3(0.478, 0.173, 1.0), c2 = vec3(1.0, 0.239, 0.431), c3 = vec3(1.0, 0.824, 0.239);
  if (h < 0.34) return mix(c0, c1, h / 0.34);
  if (h < 0.67) return mix(c1, c2, (h - 0.34) / 0.33);
  return mix(c2, c3, (h - 0.67) / 0.33);
}
void main() {
  if (uDitherMode != 0) {
    float b = bayer(gl_FragCoord.xy);
    if (uDitherMode == 1 ? b >= uDither : b < uDither) discard;
  }
  bool clipped = uClip.w > 0.5;
  if (clipped && uClipSign * (dot(vW, uClip.xyz) - uClipPos) > 0.0) discard;
  vec3 V = normalize(uEye - vW);
  vec3 n = normalize(vN);
  if (dot(n, V) < 0.0) n = -n;
  float k = max(dot(n, uKey), 0.0), f = max(dot(n, uFill), 0.0);
  float hemi = 0.5 + 0.5 * n.z;
  vec3 c = uColor * (0.2 + 0.12 * hemi + 0.64 * k + 0.16 * f);
  vec3 H = normalize(uKey + V);
  c += vec3(0.16) * pow(max(dot(n, H), 0.0), 48.0);
  float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);
  c += uRimColor * rim * uRim;
  if (uHeatOn > 0.0) {
    float s = uHeatMix;
    if (uHeatSplit.w > 0.5) {
      float x = dot(vW, uHeatSplit.xyz);
      s = max(s, step(uHeatRange.x, x) * step(x, uHeatRange.y));
    }
    float h = mix(vHA, vHB, s);
    if (uReveal.w > 0.5) h *= 1.0 - smoothstep(uRevealPos - uRevealW, uRevealPos, dot(vW, uReveal.xyz));
    h *= uHeatOn;
    float a = smoothstep(0.03, 0.28, h);
    vec3 hc = ramp(h) * (0.62 + 0.42 * k + 0.16 * hemi);
    c = mix(c, hc, a * 0.94);
  }
  c = mix(c, uTint, uTintAmt);
  c += uTint * uGlow * (0.35 + 0.65 * rim);
  if (uBand.w > 0.5) {
    float d = abs(dot(vW, uBand.xyz) - uBandPos);
    // the band marks where the plane cuts the surface; a face lying in the plane is not flooded
    float across = 1.0 - pow(abs(dot(n, uBand.xyz)), 6.0);
    float wide = (1.0 - smoothstep(0.0, uBandW, d)) * across;
    float core = (1.0 - smoothstep(0.0, uBandW * 0.22, d)) * across;
    c = mix(c, uBandColor * 0.9, wide * 0.5) + uBandColor * core * 0.75;
  }
  if (clipped && !gl_FrontFacing) c = uCapColor * (0.45 + 0.5 * k);
  o = vec4(c, uAlpha);
}`;

const LINE_VS = `#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uVP; uniform vec2 uShift; uniform vec3 uOffset;
out vec3 vW;
void main() {
  vec3 p = aPos + uOffset;
  vW = p;
  gl_Position = uVP * vec4(p, 1.0);
  gl_Position.xy += uShift * gl_Position.w;
  gl_Position.z -= 0.0004 * gl_Position.w;
}`;

const LINE_FS = `#version 300 es
precision highp float;
in vec3 vW;
uniform vec4 uColor; uniform vec3 uFadeC; uniform float uFadeR;
uniform vec4 uClip; uniform float uClipPos; uniform float uClipSign;
uniform vec4 uBand; uniform float uBandPos; uniform float uBandW;
uniform int uDitherMode; uniform float uDither;
out vec4 o;
const float BAYER[16] = float[16](0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
float bayer(vec2 p) { ivec2 q = ivec2(mod(floor(p), 4.0)); return (BAYER[q.x + q.y * 4] + 0.5) / 16.0; }
void main() {
  if (uDitherMode != 0) {
    float b = bayer(gl_FragCoord.xy);
    if (uDitherMode == 1 ? b >= uDither : b < uDither) discard;
  }
  if (uClip.w > 0.5 && uClipSign * (dot(vW, uClip.xyz) - uClipPos) > 0.0) discard;
  float a = uColor.a;
  if (uFadeR > 0.0) a *= 1.0 - smoothstep(uFadeR * 0.3, uFadeR, length(vW.xy - uFadeC.xy));
  if (uBand.w > 0.5) a *= 0.2 + 0.8 * (1.0 - smoothstep(0.0, uBandW, abs(dot(vW, uBand.xyz) - uBandPos)));
  o = vec4(uColor.rgb, a);
}`;

// Flat quads: sweep planes (mode 0) and the soft contact shadow (mode 1).
const QUAD_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec2 aUv;
uniform mat4 uVP; uniform vec3 uOffset;
out vec2 vUv;
void main() { vUv = aUv; gl_Position = uVP * vec4(aPos + uOffset, 1.0); }`;

const QUAD_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform int uMode; uniform vec4 uColor; uniform vec2 uHalf; uniform float uSoft;
out vec4 o;
void main() {
  if (uMode == 0) {
    vec2 d = abs(vUv - 0.5) * 2.0;
    float e = max(d.x, d.y);
    float a = uColor.a * (0.16 + 0.84 * pow(e, 10.0));
    o = vec4(uColor.rgb, a);
  } else {
    vec2 q = abs(vUv) - uHalf;
    float sd = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    float a = uColor.a * (1.0 - smoothstep(-uSoft * 0.35, uSoft, sd));
    o = vec4(uColor.rgb, a);
  }
}`;

// ---------------------------------------------------------------- renderer

const THICK = { 1: [[0, 0]], 2: [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]],
  3: [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [-0.7, -0.7], [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7]] };

const OFF4 = [0, 0, 0, 0];

export class Renderer {
  constructor(gl) {
    this.gl = gl;
    this.pSurf = compileProgram(gl, SURF_VS, SURF_FS);
    this.pLine = compileProgram(gl, LINE_VS, LINE_FS);
    this.pQuad = compileProgram(gl, QUAD_VS, QUAD_FS);
    this.objects = new Set();
    this.view = null;
  }

  // one VAO; attribs {loc: [Float32Array, size, dynamic?]}
  vao(attribs, count) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buffers = {};
    for (const [loc, [data, size, dynamic]] of Object.entries(attribs)) {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, dynamic ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
      gl.enableVertexAttribArray(Number(loc));
      gl.vertexAttribPointer(Number(loc), size, gl.FLOAT, false, 0, 0);
      buffers[loc] = b;
    }
    gl.bindVertexArray(null);
    const obj = { vao, buffers, count };
    this.objects.add(obj);
    return obj;
  }

  update(obj, loc, data) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, obj.buffers[loc]);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
  }

  free(obj) {
    if (!obj || !this.objects.has(obj)) return;
    const gl = this.gl;
    for (const b of Object.values(obj.buffers)) gl.deleteBuffer(b);
    gl.deleteVertexArray(obj.vao);
    this.objects.delete(obj);
  }

  dispose() { for (const o of [...this.objects]) this.free(o); }

  // geometry from meshGeometry(): {pos, nrm, edges}; heat adds two dynamic float attributes
  meshObject(geom, heat = false) {
    const n = geom.pos.length / 3;
    const attribs = { 0: [geom.pos, 3], 1: [geom.nrm, 3] };
    if (heat) { attribs[2] = [new Float32Array(n), 1, true]; attribs[3] = [new Float32Array(n), 1, true]; }
    const surf = this.vao(attribs, n);
    const edges = geom.edges && geom.edges.length ? this.vao({ 0: [geom.edges, 3] }, geom.edges.length / 3) : null;
    return { surf, edges, triangles: n / 3 };
  }

  linesObject(pos) { return pos && pos.length ? this.vao({ 0: [pos, 3] }, pos.length / 3) : null; }

  quadObject(corners, uvs) {
    const pos = new Float32Array(18), uv = new Float32Array(12);
    [0, 1, 2, 0, 2, 3].forEach((c, i) => { pos.set(corners[c], i * 3); uv.set(uvs[c], i * 2); });
    return this.vao({ 0: [pos, 3], 1: [uv, 2] }, 6);
  }

  // view: {vp, eye, key, fill, w, h} in device pixels
  begin(view) { this.view = view; }

  surface(obj, o = {}) {
    if (!obj) return;
    const gl = this.gl, P = this.pSurf, u = P.uniforms, v = this.view;
    gl.useProgram(P.program);
    gl.uniformMatrix4fv(u.uVP, false, v.vp);
    gl.uniform3fv(u.uEye, v.eye);
    gl.uniform3fv(u.uKey, v.key);
    gl.uniform3fv(u.uFill, v.fill);
    gl.uniform3fv(u.uOffset, o.offset || [0, 0, 0]);
    gl.uniform3fv(u.uColor, o.color || COLOR.part);
    gl.uniform1f(u.uAlpha, o.alpha ?? 1);
    gl.uniform1f(u.uRim, o.rim ?? 0.35);
    gl.uniform3fv(u.uRimColor, COLOR.rim);
    gl.uniform3fv(u.uTint, o.tint || [1, 1, 1]);
    gl.uniform1f(u.uTintAmt, o.tintAmt || 0);
    gl.uniform1f(u.uGlow, o.glow || 0);
    gl.uniform1i(u.uDitherMode, o.ditherMode || 0);
    gl.uniform1f(u.uDither, o.dither ?? 1);
    const clip = o.clip;
    gl.uniform4fv(u.uClip, clip ? [...clip.axis, 1] : OFF4);
    gl.uniform1f(u.uClipPos, clip ? clip.pos : 0);
    gl.uniform1f(u.uClipSign, clip ? clip.sign : 1);
    gl.uniform3fv(u.uCapColor, (clip && clip.cap) || COLOR.part);
    const band = o.band;
    gl.uniform4fv(u.uBand, band ? [...band.axis, 1] : OFF4);
    gl.uniform1f(u.uBandPos, band ? band.pos : 0);
    gl.uniform1f(u.uBandW, band ? band.width : 1);
    gl.uniform3fv(u.uBandColor, band ? band.color : COLOR.scan);
    const heat = o.heat;
    gl.uniform1f(u.uHeatOn, heat ? heat.on : 0);
    gl.uniform1f(u.uHeatMix, heat ? heat.mix : 0);
    gl.uniform4fv(u.uHeatSplit, heat && heat.split ? [...heat.split.axis, 1] : OFF4);
    gl.uniform2fv(u.uHeatRange, heat && heat.split ? heat.split.range : [0, 0]);
    gl.uniform4fv(u.uReveal, heat && heat.reveal ? [...heat.reveal.axis, 1] : OFF4);
    gl.uniform1f(u.uRevealPos, heat && heat.reveal ? heat.reveal.pos : 0);
    gl.uniform1f(u.uRevealW, heat && heat.reveal ? heat.reveal.width : 1);
    const translucent = (o.alpha ?? 1) < 1;
    if (translucent) { gl.enable(gl.BLEND); gl.depthMask(false); } else { gl.disable(gl.BLEND); gl.depthMask(true); }
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1, 1);
    gl.bindVertexArray(obj.vao);
    if (!obj.buffers[2]) { gl.disableVertexAttribArray(2); gl.vertexAttrib1f(2, 0); gl.disableVertexAttribArray(3); gl.vertexAttrib1f(3, 0); }
    gl.drawArrays(gl.TRIANGLES, 0, obj.count);
    gl.bindVertexArray(null);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.depthMask(true);
  }

  lines(obj, o = {}) {
    if (!obj || (o.alpha ?? 1) <= 0.002) return;
    const gl = this.gl, P = this.pLine, u = P.uniforms, v = this.view;
    gl.useProgram(P.program);
    gl.uniformMatrix4fv(u.uVP, false, v.vp);
    gl.uniform3fv(u.uOffset, o.offset || [0, 0, 0]);
    const c = o.color || COLOR.edge;
    gl.uniform4f(u.uColor, c[0], c[1], c[2], o.alpha ?? 1);
    gl.uniform3fv(u.uFadeC, o.fade ? o.fade.center : [0, 0, 0]);
    gl.uniform1f(u.uFadeR, o.fade ? o.fade.radius : 0);
    const clip = o.clip;
    gl.uniform4fv(u.uClip, clip ? [...clip.axis, 1] : OFF4);
    gl.uniform1f(u.uClipPos, clip ? clip.pos : 0);
    gl.uniform1f(u.uClipSign, clip ? clip.sign : 1);
    const band = o.band;
    gl.uniform4fv(u.uBand, band ? [...band.axis, 1] : OFF4);
    gl.uniform1f(u.uBandPos, band ? band.pos : 0);
    gl.uniform1f(u.uBandW, band ? band.width : 1);
    gl.uniform1i(u.uDitherMode, o.ditherMode || 0);
    gl.uniform1f(u.uDither, o.dither ?? 1);
    gl.enable(gl.BLEND);
    gl.depthMask(false);
    if (o.xray) gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(obj.vao);
    for (const [dx, dy] of THICK[o.width || 1]) {
      gl.uniform2f(u.uShift, (2 * dx) / v.w, (2 * dy) / v.h);
      gl.drawArrays(gl.LINES, 0, obj.count);
    }
    gl.bindVertexArray(null);
    if (o.xray) gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
  }

  quad(obj, o = {}) {
    if (!obj || (o.color && o.color[3] <= 0.002)) return;
    const gl = this.gl, P = this.pQuad, u = P.uniforms, v = this.view;
    gl.useProgram(P.program);
    gl.uniformMatrix4fv(u.uVP, false, v.vp);
    gl.uniform3fv(u.uOffset, o.offset || [0, 0, 0]);
    gl.uniform1i(u.uMode, o.mode || 0);
    gl.uniform4fv(u.uColor, o.color || [1, 1, 1, 0.2]);
    gl.uniform2fv(u.uHalf, o.half || [1, 1]);
    gl.uniform1f(u.uSoft, o.soft || 1);
    gl.enable(gl.BLEND);
    gl.depthMask(false);
    gl.bindVertexArray(obj.vao);
    gl.drawArrays(gl.TRIANGLES, 0, obj.count);
    gl.bindVertexArray(null);
    gl.depthMask(true);
  }
}

// ---------------------------------------------------------------- mesh helpers

// Per-corner heat (meshGeometry un-indexes the mesh) from one byte per vertex.
export function cornerHeat(bytes, faces, out) {
  const n = faces.length;
  const a = out || new Float32Array(n);
  if (!bytes) { a.fill(0); return a; }
  for (let i = 0; i < n; i++) { const b = bytes[faces[i]]; a[i] = b === undefined ? 0 : b / 255; }
  return a;
}

// Edges of mesh A that mesh B does not have (feature-edge segments, endpoints quantised).
export function edgeDifference(edgesA, edgesB, quantum) {
  const q = (x) => Math.round(x / quantum);
  const key = (e, i) => {
    const a = `${q(e[i])},${q(e[i + 1])},${q(e[i + 2])}`, b = `${q(e[i + 3])},${q(e[i + 4])},${q(e[i + 5])}`;
    return a < b ? a + "|" + b : b + "|" + a;
  };
  const inB = new Set();
  for (let i = 0; i + 5 < edgesB.length; i += 6) inB.add(key(edgesB, i));
  const out = [];
  for (let i = 0; i + 5 < edgesA.length; i += 6) if (!inB.has(key(edgesA, i))) for (let k = 0; k < 6; k++) out.push(edgesA[i + k]);
  return new Float32Array(out);
}

export function vertexBounds(v) {
  const b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = 0; i < v.length; i += 3) {
    for (let a = 0; a < 3; a++) {
      const x = v[i + a];
      if (x < b[a]) b[a] = x;
      if (x > b[a + 3]) b[a + 3] = x;
    }
  }
  return b;
}

// Square cross-section of the bounds at `pos` along `axis` (grown by `grow`), as a quad.
export function planeCorners(bounds, axis, pos, grow) {
  const u = (axis + 1) % 3, v = (axis + 2) % 3;
  const gu = (bounds[u + 3] - bounds[u]) * grow, gv = (bounds[v + 3] - bounds[v]) * grow;
  const lo = [bounds[u] - gu, bounds[v] - gv], hi = [bounds[u + 3] + gu, bounds[v + 3] + gv];
  return [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]].map(([a, b]) => {
    const p = [0, 0, 0];
    p[axis] = pos; p[u] = a; p[v] = b;
    return p;
  });
}

export const AXIS = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
