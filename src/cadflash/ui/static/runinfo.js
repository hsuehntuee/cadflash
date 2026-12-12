// cadflash viewer: what summary.json says about a run (contracts K9, K14, K15). Pure functions.
// Every key is optional: a trace from M1 or M2 (no regions, bodies or budget) gives null or [] here.

const isNum = (x) => typeof x === "number" && isFinite(x);
const isBox = (b) => Array.isArray(b) && b.length === 3 && b.every(isNum);

// Residual kinds of contract K15, in the order of the legend. `role` is the colour role of
// theme.js (canvas) and the class suffix of style.css (lists): one colour per kind.
export const REGION_KINDS = {
  prismatic: { label: "prismatic", role: "kindPrismatic", hint: "bounded by plane and wall faces: the operation set could make it" },
  cone: { label: "cone", role: "kindCone", hint: "constant-slope faces: chamfer, countersink, cone" },
  curved: { label: "curved", role: "kindCurved", hint: "other curved faces" },
  small_features: { label: "small features", role: "kindSmall", hint: "thinner than the smallest feature kept" },
  thin_wall: { label: "thin wall", role: "kindThin", hint: "a wall too thin for the grid" },
  extra_body: { label: "extra body", role: "kindExtraBody", hint: "program material where the file has no body" },
  unknown: { label: "unknown", role: "kindUnknown", hint: "not classified" },
};
export const KIND_ORDER = Object.keys(REGION_KINDS);

// kinds added after M3 that this legend shows as their M3 kind (contract K15):
// offset_skin, a skin along program faces placed slightly off, is shown as small_features
export const LEGACY_KINDS = { offset_skin: "small_features" };

export function regionKind(kind) {
  if (REGION_KINDS[kind]) return kind;
  return LEGACY_KINDS[kind] || "unknown";
}

// unexplained.regions[] -> [{kind, label, role, hint, sign, volume, frac, min, max}], invalid entries dropped
export function residualRegions(unexplained, limit = 16) {
  const rs = unexplained && Array.isArray(unexplained.regions) ? unexplained.regions : [];
  const out = [];
  for (const r of rs) {
    if (!r || typeof r !== "object") continue;
    const kind = regionKind(r.kind);
    const info = REGION_KINDS[kind];
    out.push({
      kind, label: info.label, role: info.role, hint: info.hint, given: typeof r.kind === "string" ? r.kind : "",
      sign: r.sign === "extra" ? "extra" : r.sign === "missing" ? "missing" : "",
      volume: isNum(r.volume_mm3) ? r.volume_mm3 : null,
      frac: isNum(r.frac) ? r.frac : null,
      min: isBox(r.min) ? r.min : null, max: isBox(r.max) ? r.max : null,
    });
    if (out.length >= limit) break;
  }
  return out;
}

// share of the target volume per kind, largest first: [{kind, label, role, frac, volume, n}]
export function kindTotals(regions) {
  const by = new Map();
  for (const r of regions) {
    const t = by.get(r.kind) || { kind: r.kind, label: r.label, role: r.role, frac: 0, volume: 0, n: 0 };
    t.frac += r.frac || 0;
    t.volume += r.volume || 0;
    t.n += 1;
    by.set(r.kind, t);
  }
  return [...by.values()].sort((a, b) => b.frac - a.frac || b.volume - a.volume);
}

const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const MODES = { whole: "whole file", largest: "largest body", each: "each body", all: "each body" };

// summary.bodies {n, converted, mode, dropped_small, volumes_mm3?, triangles?, selected?} -> view or null
export function bodiesInfo(b) {
  if (!b || typeof b !== "object" || !isNum(b.n)) return null;
  const n = Math.max(0, Math.round(b.n));
  const converted = isNum(b.converted) ? Math.round(b.converted) : n;
  const dropped = isNum(b.dropped_small) ? Math.round(b.dropped_small) : 0;
  const mode = typeof b.mode === "string" ? b.mode : "";
  const left = Math.max(0, n - converted);
  let line = n === 1 ? "1 body" : `${converted} of ${n} bodies converted`;
  if (mode) line += ` (${MODES[mode] || mode})`;
  const notes = [];
  if (left > 0) notes.push(`${plural(left, "body")} left out`.replace("bodys", "bodies"));
  if (dropped > 0) notes.push(`${dropped} small ${dropped === 1 ? "piece" : "pieces"} dropped`);
  const vols = Array.isArray(b.volumes_mm3) ? b.volumes_mm3 : [];
  const tris = Array.isArray(b.triangles) ? b.triangles : [];
  const sel = Array.isArray(b.selected) ? new Set(b.selected.filter(Number.isInteger)) : null;
  const list = [];
  const m = Math.max(vols.length, tris.length);
  for (let i = 0; i < Math.min(m, 32); i++) {
    list.push({ i, volume: isNum(vols[i]) ? vols[i] : null, triangles: isNum(tris[i]) ? tris[i] : null,
      converted: sel ? sel.has(i) : i < converted });
  }
  return { n, converted, dropped, mode, left, line, notes, list, more: Math.max(0, m - list.length), partial: left > 0 };
}

// summary.budget {seconds, exhausted, stage, stages?} -> one sentence, or null when nothing was cut
export function budgetNotice(budget) {
  if (!budget || typeof budget !== "object" || budget.exhausted !== true) return null;
  const what = isNum(budget.seconds) && budget.seconds > 0 ? `the ${+budget.seconds.toFixed(1)} s time budget` : "the time budget";
  const stages = Array.isArray(budget.stages) && budget.stages.length ? budget.stages
    : typeof budget.stage === "string" && budget.stage ? [budget.stage] : [];
  const where = stages.length ? ` at ${stages.map((s) => String(s).replace(/_/g, " ")).join(", ")}` : "";
  return `${what} ran out${where}: the result is what was ready by then`;
}

// the statuses of contract K14; anything else is shown as given, without a colour
export const STATUSES = ["converged", "approximate", "partial", "failed", "incomplete"];
export const statusClass = (s) => (STATUSES.includes(s) ? s : "");
