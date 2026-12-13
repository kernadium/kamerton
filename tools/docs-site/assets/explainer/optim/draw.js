// Small drawing helpers for the optimizer scenes, in the site's visual grammar: rounded tinted
// cells with a 1.5px role border, round-capped strokes, tabular numbers, true minus signs.
import { el, Roll } from './scene.js';

export const MINUS = '−';
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };

// Fixed decimals with a true minus sign; never prints "-0".
export function fmt(v, d = 4) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '';
  const s = Math.abs(v).toFixed(d);
  return (v < 0 && Number(s) !== 0 ? MINUS : '') + s;
}
// Significant digits, switching to a × 10ⁿ form for very small or large magnitudes.
export function sig(v, n = 4) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e-3 && a < 1e5) {
    const s = a.toPrecision(n);
    return (v < 0 ? MINUS : '') + (s.includes('e') ? String(Number(s)) : s);
  }
  return sci(v, n);
}
// Rough advance widths for Inter (em units), for laying out chips beside text without measuring.
export function textWidth(str, size, weight = 400) {
  let w = 0;
  for (const ch of str) {
    if ('ijlI.,:;|!\'·'.includes(ch)) w += 0.27;
    else if ('ftr ()[]'.includes(ch)) w += 0.36;
    else if ('mwMW'.includes(ch)) w += 0.88;
    else if (/[A-Z]/.test(ch)) w += 0.68;
    else if (/[0-9]/.test(ch)) w += 0.6;
    else w += 0.56;
  }
  return w * size * (weight >= 600 ? 1.05 : 1);
}
// Shortest exact decimal form of a recorded constant (0.999, 0.1, 1e-8 as 1 × 10⁻⁸), true minus.
export function num(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-4 || a >= 1e6)) return sci(v, 2).replace(/\.0 ×/, ' ×');
  return (v < 0 ? MINUS : '') + String(a);
}
export function sci(v, n = 3) {
  if (!Number.isFinite(v)) return '';
  if (v === 0) return '0';
  const e = Math.floor(Math.log10(Math.abs(v)));
  let m = v / 10 ** e;
  let ee = e;
  if (Math.abs(Number(m.toFixed(n - 1))) >= 10) { m /= 10; ee += 1; }
  return `${fmt(m, n - 1)} × 10${String(ee).split('').map((c) => SUP[c]).join('')}`;
}

// A rounded value cell: background, optional caption above, rolling value. Registers `key` (the
// group) and `key.v` (the value) in the scene.
export function cell(scene, key, parent, { x, y, w, h, role, digits = 4, size = 'o-num', label }) {
  const g = el('g', { class: `r-${role}` }, parent);
  el('rect', { class: 'o-cell-bg o-cell-shadow', x, y, width: w, height: h, rx: 12 }, g);
  if (label) el('text', { class: 'o-caps', x: x + 2, y: y - 10, text: label }, g);
  scene.add(key, g);
  const v = new Roll(parent, { class: `o-mono ${size}`, x: x + w / 2, y: y + h / 2 + 8, 'text-anchor': 'middle' });
  scene.add(`${key}.v`, v);
  return { g, v, x, y, w, h, digits };
}

// A highlight ring around a cell (registered separately so it can pulse on and off).
export function ring(scene, key, parent, { x, y, w, h, role }) {
  const r = el('rect', { class: `o-cell-hi r-${role}`, x: x - 4, y: y - 4, width: w + 8, height: h + 8, rx: 15 }, parent);
  scene.add(key, r);
  return r;
}

// A pill-shaped chip with text; width from a character estimate (Inter ~0.56em per char).
export function chip(scene, key, parent, { x, y, text, role = 'n', size = 17, anchor = 'start', mono = false, h = 34 }) {
  const g = el('g', { class: `r-${role}` }, parent);
  const w = Math.round((mono ? text.length * size * 0.62 : textWidth(text, size)) + 30);
  const x0 = anchor === 'end' ? x - w : anchor === 'middle' ? x - w / 2 : x;
  el('rect', { class: 'o-chip-bg', x: x0, y: y - h / 2, width: w, height: h, rx: h / 2 }, g);
  el('text', { class: mono ? 'o-mono' : '', x: x0 + w / 2, y: y + size * 0.36, 'text-anchor': 'middle', 'font-size': size, text }, g);
  scene.add(key, g);
  return { g, w, x0 };
}

// Plain text node registered under a key.
export function text(scene, key, parent, attrs) {
  const t = el('text', attrs, parent);
  scene.add(key, t);
  return t;
}

// A rolling text registered under a key.
export function roll(scene, key, parent, attrs) {
  const r = new Roll(parent, attrs);
  scene.add(key, r);
  return r;
}

// Horizontal arrow drawn as a body rect plus head polygon, both inside one group whose length is
// set with attributes (so it tweens cleanly): body width = len - head.
export function harrow(scene, key, parent, { role, y = 0, thick = 6, head = 14, cls = '' }) {
  const g = el('g', { class: `r-${role} ${cls}` }, parent);
  const body = el('rect', { class: 'o-fill', x: 0, y: y - thick / 2, width: 0, height: thick, rx: thick / 2 }, g);
  const tip = el('polygon', { class: 'o-head', points: `0,${y - head * 0.62} ${head},${y} 0,${y + head * 0.62}` }, g);
  scene.add(key, g);
  scene.add(`${key}.body`, body);
  scene.add(`${key}.tip`, tip);
  return { g, body, tip, head, thick, y };
}
// Spec entries for an arrow from x0 to x1 at height y (direction from the sign).
export function harrowSpec(key, x0, x1, y, { o = 1, head = 14, thick = 6 } = {}) {
  const dir = x1 >= x0 ? 1 : -1;
  const len = Math.abs(x1 - x0);
  const bodyLen = Math.max(0, len - head * 0.85);
  return {
    [key]: { o, x: x0, y },
    [`${key}.body`]: { a: { x: dir > 0 ? 0 : -bodyLen, width: bodyLen, y: -thick / 2 } },
    [`${key}.tip`]: { x: dir * Math.max(0, len - head), s: dir },
  };
}

export { el, Roll };
