// cadflash viewer: parameter tables (decision 0027) and the result card's text. Pure functions.

const isNum = (x) => typeof x === "number" && isFinite(x);

// The parameter table carried by run.end.data (from params.json), or null.
export function paramTable(end) {
  const t = end && end.params;
  if (!t || typeof t !== "object" || !Array.isArray(t.params) || !t.params.length) return null;
  if (!t.params.every((p) => p && typeof p.name === "string" && isNum(p.value))) return null;
  const out = { version: t.version ?? 1, params: t.params, refs: Array.isArray(t.refs) ? t.refs : [], groups: Array.isArray(t.groups) ? t.groups : [] };
  if (t.features && typeof t.features === "object" && !Array.isArray(t.features)) out.features = t.features;  // names unlink uses
  return out;
}

// name -> sorted list of the operation indices its references set
export function drivenSteps(table) {
  const out = new Map(table.params.map((p) => [p.name, new Set()]));
  for (const r of table.refs) {
    for (const t of r.terms || []) if (out.has(t[0]) && Number.isInteger(r.step)) out.get(t[0]).add(r.step);
  }
  return new Map([...out].map(([k, s]) => [k, [...s].sort((a, b) => a - b)]));
}

// value = const + sum(coef * values[name] * (cos|sin of a fixed angle)), as in cadflash.track_a.params
export function evaluateRef(ref, values) {
  let s = isNum(ref.const) ? ref.const : 0;
  for (const t of ref.terms || []) {
    let f = 1;
    if (t.length === 4) f = t[2] === "cos" ? Math.cos((t[3] * Math.PI) / 180) : Math.sin((t[3] * Math.PI) / 180);
    s += t[1] * values[t[0]] * f;
  }
  return s;
}

export function recoveredValues(table) {
  const v = {};
  for (const p of table.params) v[p.name] = p.value;
  return v;
}

// Slider range of a parameter: its limits, or a span around the value when it has none.
export function sliderRange(p) {
  const v = p.value, span = Math.max(Math.abs(v) * 0.5, 1);
  const lo = isNum(p.min) ? p.min : v - span, hi = isNum(p.max) ? p.max : v + span;
  return [lo, Math.max(hi, lo + 1e-6)];
}

export function outsideLimits(p, v) {
  return (isNum(p.min) && v < p.min - 1e-9) || (isNum(p.max) && v > p.max + 1e-9);
}

export const fmtNum = (v, d = 3) => (isNum(v) ? String(+v.toFixed(d)) : "-");
const opList = (xs) => xs.map((x) => (Array.isArray(x) ? x.map((i) => `#${i + 1}`).join("/") : `#${x + 1}`)).join(", ");
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;

// The one-line cleanliness summary of decision 0025, with the defects named.
export function cleanlinessLine(rep) {
  if (!rep || typeof rep !== "object") return "";
  const tail = [];
  if (isNum(rep.n_ops)) tail.push(plural(rep.n_ops, "operation"));
  if (isNum(rep.n_params)) tail.push(plural(rep.n_params, "parameter") + (rep.n_shared ? ` (${rep.n_shared} shared)` : ""));
  if (isNum(rep.min_feature_mm)) tail.push(`smallest feature ${fmtNum(rep.min_feature_mm, 2)} mm`);
  const defects = [];
  for (const [k, w] of [["redundant_ops", "redundant"], ["tiny_ops", "tiny"], ["sliver_ops", "sliver"], ["near_coincident", "near-coincident faces"]]) {
    if (Array.isArray(rep[k]) && rep[k].length) defects.push(`${w} ${opList(rep[k])}`);
  }
  if (isNum(rep.bodies_extra) && rep.bodies_extra > 0) defects.push(plural(rep.bodies_extra, "extra body").replace("bodys", "bodies"));
  const clean = rep.clean === true || (rep.clean === undefined && !defects.length);
  const head = clean ? "clean: yes" : `clean: no${defects.length ? ` (${defects.join("; ")})` : ""}`;
  return [head, ...tail].join(", ");
}
