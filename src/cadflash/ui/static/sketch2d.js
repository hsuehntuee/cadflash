// cadflash viewer: Track B pane on Canvas 2D (sketch image, recoloured error map, vector entities).
// Same background, grid and colour roles as the 3D panes.

// error-map palette written by cadflash.track_b.metrics.error_image
const ERR_CLASSES = [
  [[250, 250, 250], null],
  [[215, 215, 215], "inkFaint"],
  [[60, 170, 90], "ok"],
  [[225, 50, 50], "missing"],
  [[30, 30, 30], null],
  [[40, 90, 235], "extra"],
];

export class SketchView {
  constructor(container, theme) {
    this.el = container;
    this.theme = theme;
    this.canvas = document.createElement("canvas");
    this.canvas.className = "gl";
    container.appendChild(this.canvas);
    this.scene = null;
    this.recoloured = new WeakMap();
    this.pending = false;
    this.waiters = [];
    this.renders = 0;
    new ResizeObserver(() => this.requestRender()).observe(container);
  }

  // scene: {extent:[x0,y0,x1,y1] mm, image, imageAlpha, errorMap, entities, highlight, ghosts, boxes}
  set(scene) { this.scene = scene; this.requestRender(); }

  requestRender() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this.render(); });
  }
  afterRender() { return new Promise((res) => { this.waiters.push(res); this.requestRender(); }); }

  recolour(bitmap) {
    if (!bitmap) return null;
    const key = bitmap;
    const hit = this.recoloured.get(key);
    if (hit && hit.theme === this.theme.name) return hit.canvas;
    const c = document.createElement("canvas");
    c.width = bitmap.width; c.height = bitmap.height;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    const img = ctx.getImageData(0, 0, c.width, c.height), d = img.data;
    const table = ERR_CLASSES.map(([rgb, role]) => [rgb, role ? this.theme.rgba8(role) : [0, 0, 0, 0]]);
    for (let i = 0; i < d.length; i += 4) {
      let out = [0, 0, 0, 0];
      for (const [rgb, col] of table) {
        if (Math.abs(d[i] - rgb[0]) + Math.abs(d[i + 1] - rgb[1]) + Math.abs(d[i + 2] - rgb[2]) < 24) { out = col; break; }
      }
      d[i] = out[0]; d[i + 1] = out[1]; d[i + 2] = out[2]; d[i + 3] = out[3];
    }
    ctx.putImageData(img, 0, 0);
    this.recoloured.set(key, { theme: this.theme.name, canvas: c });
    return c;
  }

  render() {
    const c = this.canvas, dpr = window.devicePixelRatio || 1;
    const W = Math.max(1, this.el.clientWidth), H = Math.max(1, this.el.clientHeight);
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, this.theme.css("bgTop"));
    g.addColorStop(1, this.theme.css("bgBottom"));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);
    const s = this.scene;
    if (s && s.extent) this.drawScene(ctx, s, W, H);
    this.renders++;
    const ws = this.waiters; this.waiters = [];
    for (const r of ws) r();
  }

  drawScene(ctx, s, W, H) {
    const [x0, y0, x1, y1] = s.extent;
    const bw = Math.max(x1 - x0, 1e-6), bh = Math.max(y1 - y0, 1e-6);
    const pad = 28;
    const k = Math.min((W - 2 * pad) / bw, (H - 2 * pad) / bh);
    const ox = (W - bw * k) / 2, oy = (H - bh * k) / 2;
    const X = (x) => ox + (x - x0) * k, Y = (y) => oy + (y1 - y) * k; // millimetres, Y up

    // drawing grid in millimetres
    const step = [1, 2, 5, 10, 20, 50, 100].find((v) => v * k >= 14) || 100;
    ctx.lineWidth = 1;
    for (let pass = 0; pass < 2; pass++) {
      ctx.strokeStyle = this.theme.css(pass ? "gridMajor" : "gridMinor");
      ctx.beginPath();
      for (let x = Math.ceil(x0 / step) * step; x <= x1 + 1e-9; x += step) {
        if ((Math.round(x / step) % 5 === 0) !== !!pass) continue;
        ctx.moveTo(Math.round(X(x)) + 0.5, Y(y0)); ctx.lineTo(Math.round(X(x)) + 0.5, Y(y1));
      }
      for (let y = Math.ceil(y0 / step) * step; y <= y1 + 1e-9; y += step) {
        if ((Math.round(y / step) % 5 === 0) !== !!pass) continue;
        ctx.moveTo(X(x0), Math.round(Y(y)) + 0.5); ctx.lineTo(X(x1), Math.round(Y(y)) + 0.5);
      }
      ctx.stroke();
    }
    ctx.strokeStyle = this.theme.css("frame");
    ctx.strokeRect(X(x0) + 0.5, Y(y1) + 0.5, bw * k - 1, bh * k - 1);

    if (s.image) {
      ctx.save();
      ctx.globalAlpha = s.imageAlpha ?? 1;
      ctx.shadowColor = "rgba(0,0,0,0.25)"; ctx.shadowBlur = 12; ctx.shadowOffsetY = 3;
      ctx.drawImage(s.image, X(x0), Y(y1), bw * k, bh * k);
      ctx.restore();
    }
    if (s.errorMap) {
      const rc = this.recolour(s.errorMap);
      if (rc) {
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(rc, X(x0), Y(y1), bw * k, bh * k);
        ctx.restore();
      }
    }
    for (const b of s.boxes || []) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = this.theme.css("scan");
      ctx.lineWidth = 1.25;
      ctx.strokeRect(X(b[0]), Y(b[3]), (b[2] - b[0]) * k, (b[3] - b[1]) * k);
      ctx.restore();
    }
    const stroke = (e, color, width, dash) => {
      const p = e.params || {};
      ctx.save();
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round"; ctx.lineJoin = "round";
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      if (e.op === "line") { ctx.moveTo(X(p.x1), Y(p.y1)); ctx.lineTo(X(p.x2), Y(p.y2)); }
      else if (e.op === "circle") ctx.arc(X(p.cx), Y(p.cy), Math.max(0, p.r * k), 0, 2 * Math.PI);
      else if (e.op === "arc") {
        // counter-clockwise from a0 to a1 (degrees, Y up) is clockwise on the Y-down canvas
        ctx.arc(X(p.cx), Y(p.cy), Math.max(0, p.r * k), (-p.a0 * Math.PI) / 180, (-p.a1 * Math.PI) / 180, true);
      }
      ctx.stroke();
      ctx.restore();
    };
    for (const e of s.ghosts || []) stroke(e, this.theme.css("ghost"), 1.5, [4, 4]);
    const hl = new Set(s.highlight || []);
    for (const e of s.entities || []) stroke(e, this.theme.css(hl.has(e) ? "accent" : "stroke"), hl.has(e) ? 2.6 : 1.8);
    ctx.fillStyle = this.theme.css("node");
    for (const e of s.entities || []) {
      const p = e.params || {};
      const pts = e.op === "line" ? [[p.x1, p.y1], [p.x2, p.y2]]
        : e.op === "arc" ? [0, 1].map((i) => { const a = ((i ? p.a1 : p.a0) * Math.PI) / 180; return [p.cx + p.r * Math.cos(a), p.cy + p.r * Math.sin(a)]; })
          : [];
      for (const [x, y] of pts) { ctx.beginPath(); ctx.arc(X(x), Y(y), 2.2, 0, 2 * Math.PI); ctx.fill(); }
    }
  }
}
