// cadflash viewer: geometry builders (voxel surfaces, triangle meshes, boxes, grid, sketch outlines).
// All output is plain typed arrays in world millimetres; the renderer uploads them.

// plane -> [u axis, v axis, normal axis] (same table as cadflash.track_a.ops.PLANE_AXES)
export const PLANE_AXES = { XY: [0, 1, 2], XZ: [0, 2, 1], YZ: [1, 2, 0] };

class FloatList {
  constructor(n = 1024) { this.a = new Float32Array(n); this.n = 0; }
  push3(x, y, z) {
    if (this.n + 3 > this.a.length) { const b = new Float32Array(this.a.length * 2); b.set(this.a); this.a = b; }
    this.a[this.n++] = x; this.a[this.n++] = y; this.a[this.n++] = z;
  }
  out() { return this.a.slice(0, this.n); }
}

// Exposed faces of a voxel grid (C order, x slowest) with flat normals, per-face uv for edge
// darkening, and crease lines along the outline of every planar region.
export function voxelSurface(grid, shape, origin, pitch, withEdges = true) {
  const [nx, ny, nz] = shape;
  const sx = ny * nz, sy = nz;
  const filled = (i, j, k) => i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && grid[i * sx + j * sy + k] === 1;
  let faces = 0;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
    if (grid[i * sx + j * sy + k] !== 1) continue;
    if (!filled(i - 1, j, k)) faces++;
    if (!filled(i + 1, j, k)) faces++;
    if (!filled(i, j - 1, k)) faces++;
    if (!filled(i, j + 1, k)) faces++;
    if (!filled(i, j, k - 1)) faces++;
    if (!filled(i, j, k + 1)) faces++;
  }
  const pos = new Float32Array(faces * 12), nrm = new Float32Array(faces * 12), uv = new Float32Array(faces * 8);
  const index = new Uint32Array(faces * 6);
  const edges = new FloatList(withEdges ? faces * 6 : 3);
  const ex = nx + 1, ey = ny + 1, ez = nz + 1;
  const seen = withEdges ? new Uint8Array(ex * ey * ez * 3) : null;
  const c = [0, 0, 0];
  const corner = [0, 0, 0];
  let f = 0;
  const at = (p) => filled(p[0], p[1], p[2]);
  const emitEdge = (a, s, d, t) => {
    // edge of face (c, axis a, side s) towards in-plane axis d, side t; it runs along axis o
    const o = 3 - a - d;
    corner[0] = c[0]; corner[1] = c[1]; corner[2] = c[2];
    if (s > 0) corner[a] += 1;
    if (t > 0) corner[d] += 1;
    const key = ((corner[0] * ey + corner[1]) * ez + corner[2]) * 3 + o;
    if (seen[key]) return;
    seen[key] = 1;
    const x0 = origin[0] + corner[0] * pitch, y0 = origin[1] + corner[1] * pitch, z0 = origin[2] + corner[2] * pitch;
    edges.push3(x0, y0, z0);
    edges.push3(x0 + (o === 0 ? pitch : 0), y0 + (o === 1 ? pitch : 0), z0 + (o === 2 ? pitch : 0));
  };
  const nb = [0, 0, 0], nb2 = [0, 0, 0];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
    if (grid[i * sx + j * sy + k] !== 1) continue;
    c[0] = i; c[1] = j; c[2] = k;
    for (let a = 0; a < 3; a++) {
      for (let s = -1; s <= 1; s += 2) {
        nb[0] = i; nb[1] = j; nb[2] = k; nb[a] += s;
        if (at(nb)) continue;
        const b = (a + 1) % 3, cc = (a + 2) % 3;
        const base = f * 4;
        const plane = c[a] + (s > 0 ? 1 : 0);
        const quad = s > 0 ? [[0, 0], [1, 0], [1, 1], [0, 1]] : [[0, 0], [0, 1], [1, 1], [1, 0]];
        for (let q = 0; q < 4; q++) {
          const p = [0, 0, 0];
          p[a] = plane; p[b] = c[b] + quad[q][0]; p[cc] = c[cc] + quad[q][1];
          const vi = (base + q) * 3;
          pos[vi] = origin[0] + p[0] * pitch; pos[vi + 1] = origin[1] + p[1] * pitch; pos[vi + 2] = origin[2] + p[2] * pitch;
          nrm[vi] = a === 0 ? s : 0; nrm[vi + 1] = a === 1 ? s : 0; nrm[vi + 2] = a === 2 ? s : 0;
          uv[(base + q) * 2] = quad[q][0]; uv[(base + q) * 2 + 1] = quad[q][1];
        }
        const ii = f * 6;
        index[ii] = base; index[ii + 1] = base + 1; index[ii + 2] = base + 2;
        index[ii + 3] = base; index[ii + 4] = base + 2; index[ii + 5] = base + 3;
        f++;
        if (!withEdges) continue;
        for (const d of [b, cc]) {
          for (let t = -1; t <= 1; t += 2) {
            nb[0] = i; nb[1] = j; nb[2] = k; nb[d] += t;
            nb2[0] = nb[0]; nb2[1] = nb[1]; nb2[2] = nb[2]; nb2[a] += s;
            if (at(nb) && !at(nb2)) continue; // the same planar region continues
            emitEdge(a, s, d, t);
          }
        }
      }
    }
  }
  return { pos, nrm, uv, index, edges: edges.out(), faces };
}

export function occupiedBounds(grid, shape, origin, pitch) {
  const [nx, ny, nz] = shape;
  let lo = [nx, ny, nz], hi = [-1, -1, -1];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const row = (i * ny + j) * nz;
    for (let k = 0; k < nz; k++) {
      if (grid[row + k] !== 1) continue;
      if (i < lo[0]) lo[0] = i; if (j < lo[1]) lo[1] = j; if (k < lo[2]) lo[2] = k;
      if (i > hi[0]) hi[0] = i; if (j > hi[1]) hi[1] = j; if (k > hi[2]) hi[2] = k;
    }
  }
  if (hi[0] < 0) return null;
  return [origin[0] + lo[0] * pitch, origin[1] + lo[1] * pitch, origin[2] + lo[2] * pitch,
    origin[0] + (hi[0] + 1) * pitch, origin[1] + (hi[1] + 1) * pitch, origin[2] + (hi[2] + 1) * pitch];
}

export function meshBounds(v) {
  const b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = 0; i < v.length; i += 3) {
    for (let a = 0; a < 3; a++) {
      if (v[i + a] < b[a]) b[a] = v[i + a];
      if (v[i + a] > b[a + 3]) b[a + 3] = v[i + a];
    }
  }
  return b;
}

// Triangle mesh -> unindexed positions, crease-aware smooth normals (or flat), feature edges.
export function meshGeometry(vertices, faces, { creaseDeg = 32, featureDeg = 32, flat = false } = {}) {
  const m = faces.length / 3, nv = vertices.length / 3;
  const fn = new Float32Array(m * 3), fu = new Float32Array(m * 3);
  for (let f = 0; f < m; f++) {
    const a = faces[3 * f] * 3, b = faces[3 * f + 1] * 3, c = faces[3 * f + 2] * 3;
    const ux = vertices[b] - vertices[a], uy = vertices[b + 1] - vertices[a + 1], uz = vertices[b + 2] - vertices[a + 2];
    const vx = vertices[c] - vertices[a], vy = vertices[c + 1] - vertices[a + 1], vz = vertices[c + 2] - vertices[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    fn[3 * f] = x; fn[3 * f + 1] = y; fn[3 * f + 2] = z;
    const l = Math.hypot(x, y, z) || 1;
    fu[3 * f] = x / l; fu[3 * f + 1] = y / l; fu[3 * f + 2] = z / l;
  }
  const pos = new Float32Array(m * 9), nrm = new Float32Array(m * 9);
  for (let f = 0; f < m; f++) for (let q = 0; q < 3; q++) {
    const v = faces[3 * f + q] * 3;
    pos[9 * f + 3 * q] = vertices[v]; pos[9 * f + 3 * q + 1] = vertices[v + 1]; pos[9 * f + 3 * q + 2] = vertices[v + 2];
  }
  if (flat) {
    for (let f = 0; f < m; f++) for (let q = 0; q < 3; q++) nrm.set(fu.subarray(3 * f, 3 * f + 3), 9 * f + 3 * q);
  } else {
    const deg = new Uint32Array(nv + 1);
    for (let i = 0; i < faces.length; i++) deg[faces[i] + 1]++;
    for (let i = 0; i < nv; i++) deg[i + 1] += deg[i];
    const fill = deg.slice(0, nv), adj = new Uint32Array(faces.length);
    for (let f = 0; f < m; f++) for (let q = 0; q < 3; q++) adj[fill[faces[3 * f + q]]++] = f;
    const cosC = Math.cos((creaseDeg * Math.PI) / 180);
    for (let f = 0; f < m; f++) {
      const ax = fu[3 * f], ay = fu[3 * f + 1], az = fu[3 * f + 2];
      for (let q = 0; q < 3; q++) {
        const v = faces[3 * f + q];
        let x = 0, y = 0, z = 0;
        for (let e = deg[v]; e < deg[v + 1]; e++) {
          const g = adj[e];
          if (fu[3 * g] * ax + fu[3 * g + 1] * ay + fu[3 * g + 2] * az >= cosC) {
            x += fn[3 * g]; y += fn[3 * g + 1]; z += fn[3 * g + 2];
          }
        }
        const l = Math.hypot(x, y, z) || 1;
        nrm[9 * f + 3 * q] = x / l; nrm[9 * f + 3 * q + 1] = y / l; nrm[9 * f + 3 * q + 2] = z / l;
      }
    }
  }
  // feature edges: dihedral angle above featureDeg, plus open boundary edges
  const cosF = Math.cos((featureDeg * Math.PI) / 180);
  const firstFace = new Map();
  const edges = new FloatList(4096);
  const seg = (a, b) => {
    edges.push3(vertices[3 * a], vertices[3 * a + 1], vertices[3 * a + 2]);
    edges.push3(vertices[3 * b], vertices[3 * b + 1], vertices[3 * b + 2]);
  };
  for (let f = 0; f < m; f++) for (let q = 0; q < 3; q++) {
    const a = faces[3 * f + q], b = faces[3 * f + ((q + 1) % 3)];
    const key = a < b ? a * nv + b : b * nv + a;
    const g = firstFace.get(key);
    if (g === undefined) { firstFace.set(key, f); continue; }
    firstFace.delete(key);
    const d = fu[3 * f] * fu[3 * g] + fu[3 * f + 1] * fu[3 * g + 1] + fu[3 * f + 2] * fu[3 * g + 2];
    if (d < cosF) seg(a, b);
  }
  for (const key of firstFace.keys()) seg(Math.floor(key / nv), key % nv);
  return { pos, nrm, edges: edges.out(), triangles: m };
}

// bbox [x0,y0,z0,x1,y1,z1] -> 12 line segments
export function boxLines(b) {
  const [x0, y0, z0, x1, y1, z1] = b;
  const P = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
  const E = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  const out = new Float32Array(E.length * 6);
  E.forEach(([a, c], i) => { out.set(P[a], i * 6); out.set(P[c], i * 6 + 3); });
  return out;
}

// Track A scan regions carry `bbox` in sketch-plane coordinates (u, v, along-normal) when they
// name a `plane`; convert to world x/y/z.
export function regionBox(region) {
  const b = region && region.bbox;
  if (!Array.isArray(b) || b.length !== 6 || !b.every((x) => typeof x === "number" && isFinite(x))) return null;
  const axes = PLANE_AXES[region.plane];
  if (!axes || region.frame === "xyz") return b.slice();
  const lo = [0, 0, 0], hi = [0, 0, 0];
  for (let q = 0; q < 3; q++) { lo[axes[q]] = b[q]; hi[axes[q]] = b[q + 3]; }
  return [...lo, ...hi];
}

function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(x)));
  const r = x / p;
  return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * p;
}

// Ground grid under bbox b: minor and major lines; returns {minor, major, step, radius, center}
export function groundGrid(b) {
  const cx = (b[0] + b[3]) / 2, cy = (b[1] + b[4]) / 2, z = b[2];
  const span = Math.max(b[3] - b[0], b[4] - b[1], 1e-3);
  const step = niceStep(span / 8);
  const radius = span * 1.6;
  const minor = new FloatList(), major = new FloatList();
  const x0 = Math.floor((cx - radius) / step) * step, x1 = Math.ceil((cx + radius) / step) * step;
  const y0 = Math.floor((cy - radius) / step) * step, y1 = Math.ceil((cy + radius) / step) * step;
  for (let x = x0; x <= x1 + 1e-9; x += step) {
    const L = Math.abs(Math.round(x / step)) % 5 === 0 ? major : minor;
    L.push3(x, y0, z); L.push3(x, y1, z);
  }
  for (let y = y0; y <= y1 + 1e-9; y += step) {
    const L = Math.abs(Math.round(y / step)) % 5 === 0 ? major : minor;
    L.push3(x0, y, z); L.push3(x1, y, z);
  }
  return { minor: minor.out(), major: major.out(), step, radius, center: [cx, cy, z] };
}

function profileLoop(pr, segments = 64) {
  if (!pr) return null;
  if (pr.type === "circle") {
    const pts = [];
    for (let i = 0; i < segments; i++) {
      const t = (2 * Math.PI * i) / segments;
      pts.push([pr.cx + pr.r * Math.cos(t), pr.cy + pr.r * Math.sin(t)]);
    }
    return pts;
  }
  if (pr.type === "rect") {
    const r = ((pr.rot || 0) * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r);
    return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => {
      const x = (a * pr.w) / 2, y = (b * pr.h) / 2;
      return [pr.cx + c * x - s * y, pr.cy + s * x + c * y];
    });
  }
  if (pr.type === "polygon" && Array.isArray(pr.points)) return pr.points.map((p) => [p[0], p[1]]);
  return null;
}

// axis name of a revolve -> the plane normal to it (cadflash.track_a.ops.REVOLVE_PLANE)
export const REVOLVE_PLANE = { X: "YZ", Y: "XZ", Z: "XY" };

// The tool solid of a revolve as 3D line segments: its (r, h) profile drawn in `meridians` planes
// through the axis and a ring at every profile point off the axis.
export function revolveOutline(action, meridians = 8, segments = 64) {
  const p = action && action.params;
  const axes = p && PLANE_AXES[REVOLVE_PLANE[p.axis]];
  if (!axes || !Array.isArray(p.profile) || p.profile.length < 3) return null;
  const out = new FloatList();
  const w = (r, t, h) => {
    const q = [0, 0, 0];
    q[axes[0]] = p.cx + r * Math.cos(t); q[axes[1]] = p.cy + r * Math.sin(t); q[axes[2]] = h;
    out.push3(q[0], q[1], q[2]);
  };
  const pr = p.profile;
  for (let m = 0; m < meridians; m++) {
    const t = (2 * Math.PI * m) / meridians;
    for (let i = 0; i < pr.length; i++) {
      const a = pr[i], b = pr[(i + 1) % pr.length];
      w(a[0], t, a[1]); w(b[0], t, b[1]);
    }
  }
  for (const [r, h] of pr) {
    if (!(r > 0)) continue;
    for (let i = 0; i < segments; i++) {
      w(r, (2 * Math.PI * i) / segments, h); w(r, (2 * Math.PI * (i + 1)) / segments, h);
    }
  }
  return out.out();
}

// Outline of an extrude, hole or revolve action as 3D line segments: the sketch loop at z0 and z1
// plus a few verticals (a revolve: see revolveOutline). `span` gives [lo, hi] along each world
// axis for through holes.
export function actionOutline(action, span) {
  if (!action || !action.params) return null;
  if (action.op === "revolve") return revolveOutline(action);
  const p = action.params;
  const axes = PLANE_AXES[p.plane];
  if (!axes) return null;
  let loop, z0, z1;
  if (action.op === "extrude") {
    loop = profileLoop(p.profile);
    z0 = p.z0; z1 = p.z1;
  } else if (action.op === "hole") {
    loop = profileLoop({ type: "circle", cx: p.cx, cy: p.cy, r: p.r });
    const n = axes[2];
    z0 = typeof p.z0 === "number" ? p.z0 : span ? span[n] : -1;
    z1 = typeof p.z1 === "number" ? p.z1 : span ? span[n + 3] : 1;
  } else return null;
  if (!loop || typeof z0 !== "number" || typeof z1 !== "number") return null;
  const out = new FloatList();
  const w = (u, v, h) => { const q = [0, 0, 0]; q[axes[0]] = u; q[axes[1]] = v; q[axes[2]] = h; out.push3(q[0], q[1], q[2]); };
  for (const h of [z0, z1]) {
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i], b = loop[(i + 1) % loop.length];
      w(a[0], a[1], h); w(b[0], b[1], h);
    }
  }
  const stride = Math.max(1, Math.floor(loop.length / 8));
  for (let i = 0; i < loop.length; i += stride) { w(loop[i][0], loop[i][1], z0); w(loop[i][0], loop[i][1], z1); }
  return out.out();
}
