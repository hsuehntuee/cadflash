// cadflash viewer: colour roles for the canvases (the page itself uses CSS variables in style.css).
// Light and dark follow prefers-color-scheme; <html data-theme="light|dark"> overrides it.

const PALETTES = {
  dark: {
    bgTop: "#1f242e", bgBottom: "#101318",
    part: "#c2cad6", target: "#a3adba", final: "#a9bdd3", edge: ["#07090c", 0.6], edgeSoft: ["#07090c", 0.35],
    sky: "#5d6473", ground: "#2a2d34",
    missing: "#ff4d5a", extra: "#3d8bff", scan: "#3fc4e8", accent: "#ffb020", cut: "#ff7a45",
    gridMinor: ["#ffffff", 0.045], gridMajor: ["#ffffff", 0.1], frame: ["#ffffff", 0.12],
    axisX: "#ff5f5f", axisY: "#5bd46c", axisZ: "#4f9dff",
    stroke: "#e8ebf0", node: "#ffb020", ghost: ["#3fc4e8", 0.85], inkFaint: ["#ffffff", 0.22], ok: ["#3ecf73", 0.45],
    // residual kinds (contract K15); the same colours as the .kind-* classes of style.css
    kindPrismatic: "#ffc233", kindCone: "#b38cff", kindCurved: "#3dd6c0", kindSmall: "#ff6fc8",
    kindThin: "#9ad13b", kindExtraBody: "#3d8bff", kindUnknown: "#9aa3b0",
  },
  light: {
    bgTop: "#fdfdfe", bgBottom: "#e2e6ec",
    part: "#b4bfcc", target: "#a2acb9", final: "#98afc8", edge: ["#141a26", 0.6], edgeSoft: ["#141a26", 0.3],
    sky: "#c9ced6", ground: "#7c838e",
    missing: "#e5484d", extra: "#2f7cf6", scan: "#0f9fc7", accent: "#e08600", cut: "#e0622a",
    gridMinor: ["#1b2230", 0.06], gridMajor: ["#1b2230", 0.13], frame: ["#1b2230", 0.18],
    axisX: "#d93b3b", axisY: "#2f9e44", axisZ: "#2f6fd6",
    stroke: "#1b2130", node: "#e08600", ghost: ["#0f9fc7", 0.85], inkFaint: ["#1b2130", 0.18], ok: ["#2f9e44", 0.35],
    kindPrismatic: "#c98a00", kindCone: "#8e5bd9", kindCurved: "#0f9b8a", kindSmall: "#d6409f",
    kindThin: "#5b8c00", kindExtraBody: "#2f7cf6", kindUnknown: "#6b7380",
  },
};

function parse(v) {
  const [hex, a] = Array.isArray(v) ? v : [v, 1];
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255, a];
}

export class Theme {
  constructor() {
    this.media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    this.listeners = new Set();
    this.update();
    if (this.media && this.media.addEventListener) this.media.addEventListener("change", () => this.update(true));
  }
  update(notify = false) {
    const forced = document.documentElement.dataset.theme;
    this.name = forced === "light" || forced === "dark" ? forced : this.media && this.media.matches ? "dark" : "light";
    this.p = {};
    for (const [k, v] of Object.entries(PALETTES[this.name])) this.p[k] = parse(v);
    if (notify) for (const fn of this.listeners) fn();
  }
  set(name) { document.documentElement.dataset.theme = name; this.update(true); }
  rgb(role) { const c = this.p[role] || [255, 0, 255, 1]; return [c[0] / 255, c[1] / 255, c[2] / 255]; }
  alpha(role) { return (this.p[role] || [0, 0, 0, 1])[3]; }
  css(role) { const c = this.p[role] || [255, 0, 255, 1]; return `rgba(${c[0]},${c[1]},${c[2]},${c[3]})`; }
  rgba8(role) { const c = this.p[role] || [255, 0, 255, 1]; return [c[0], c[1], c[2], Math.round(c[3] * 255)]; }
}
