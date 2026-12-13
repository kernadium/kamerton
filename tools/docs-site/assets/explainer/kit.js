// Explainer kit: the shared drawing and motion vocabulary of the explainer videos.
//
// Conventions (shared with the optimizer scenes):
// - Every actor is an SVG <g> whose placement is the canonical transform attribute
//   `translate(x y) scale(s)` and whose visibility is style.opacity. `pose()` sets both instantly
//   (used by state()); `tween()` adds explicit from/to tweens to an Anime.js timeline (used by play()).
//   Poses chain through a build-time "virtual pose", so a timeline is deterministic in both
//   directions whatever the DOM shows while it is being seeked.
// - Numbers never interpolate. A changed number rolls: the old value slides out, the recorded new
//   value slides in, so no frame shows a value that is not in the trace.
// - Colours are CSS classes that resolve to the site's tokens (xk-role-act, -w, -gate, -grad, -opt,
//   -loss), so both themes work and a theme change needs no redraw.
function animeLib() {
  const lib = globalThis.anime;
  if (!lib || typeof lib.createTimeline !== 'function' || typeof lib.morphTo !== 'function') {
    throw new Error('explainer: anime.js vendor library is not loaded');
  }
  return lib;
}

export function createTimeline(options) { return animeLib().createTimeline(options); }
export function morphTo(target, precision) { return animeLib().morphTo(target, precision); }
export const NS = 'http://www.w3.org/2000/svg';
export const XHTML = 'http://www.w3.org/1999/xhtml';

// ---------- elements ----------
export function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'text') n.textContent = v; else n.setAttribute(k, String(v));
  }
  if (parent) parent.append(n);
  return n;
}

export function html(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'text') n.textContent = v; else if (k === 'html') n.innerHTML = v; else n.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children) if (c !== null && c !== undefined) n.append(c);
  return n;
}

// ---------- numbers ----------
const MINUS = '−';
/** Fixed decimals with a true minus sign; −0.0000 prints as 0.0000. */
export function fmt(v, d = 4) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return String(v);
  const s = Math.abs(v).toFixed(d);
  return (v < 0 && Number(s) !== 0 ? MINUS : '') + s;
}
/** Short scientific form for tiny optimizer quantities, e.g. 4.78 × 10⁻⁵. */
export function sci(v, d = 2) {
  if (!Number.isFinite(v) || v === 0) return fmt(v, d);
  const e = Math.floor(Math.log10(Math.abs(v)));
  if (e >= -2 && e <= 3) return fmt(v, Math.max(d, 2 - e + 1));
  const m = v / 10 ** e;
  const sup = String(e).replace('-', '⁻').replace(/\d/g, (c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]);
  return `${fmt(m, d)} × 10${sup}`;
}
export const vec = (a, d = 4) => '[' + a.map((v) => fmt(v, d)).join(', ') + ']';

// ---------- poses ----------
const r3 = (v) => Math.round(v * 1000) / 1000;
/** Accept an element or any kit item that wraps one in `.g` (cells, vectors, boxes, formulas). */
export const G = (x) => (x && !(x instanceof Element) && x.g instanceof Element ? x.g : x);
export const tf = (p) => `translate(${r3(p.x ?? 0)} ${r3(p.y ?? 0)}) scale(${r3(p.s ?? 1)})`;

/** A positioned group. Its home pose is what reset() restores; hidden (o = 0) unless given. */
export function actor(parent, { x = 0, y = 0, s = 1, o = 0, cls, label } = {}, registry) {
  const g = el('g', { class: cls }, parent);
  if (label) g.dataset.label = label;
  g._home = { x, y, s, o };
  pose(g, g._home);
  registry?.push(g);
  return g;
}

/** Instant pose (merged into the current one). */
function parseTf(t) {
  const m = /translate\(\s*([-\d.e]+)[ ,]+([-\d.e]+)\s*\)(?:\s*scale\(\s*([-\d.e]+)\s*\))?/.exec(t || '');
  return m ? { x: +m[1], y: +m[2], s: m[3] === undefined ? 1 : +m[3] } : { x: 0, y: 0, s: 1 };
}
export function pose(g, p = {}) {
  g = G(g);
  // Anything posed gets a home first, so reset() can always restore it.
  if (!g._home) g._home = { ...parseTf(g.getAttribute('transform')), o: g.style.opacity === '' ? 1 : +g.style.opacity };
  const n = { x: 0, y: 0, s: 1, o: 1, ...(g._pose || g._home || {}), ...p };
  g._pose = n;
  g.setAttribute('transform', tf(n));
  g.style.opacity = String(n.o);
  return g;
}
export const show = (g, o = 1) => pose(g, { o });
export const hide = (g) => pose(g, { o: 0 });
export const home = (g) => { g._pose = null; return pose(g, { ...g._home }); };

/** Tween from the virtual pose to `p`. Returns the end time. */
export function tween(tl, g, p, at = 0, { dur = 640, ease = 'inOutCubic', fade, fadeEase = 'linear' } = {}) {
  g = G(g);
  const a = { x: 0, y: 0, s: 1, o: 1, ...(g._pose || {}) };
  const b = { ...a, ...p };
  if (tf(a) !== tf(b)) tl.add(g, { transform: [tf(a), tf(b)], duration: dur, ease }, at);
  if (a.o !== b.o) tl.add(g, { opacity: [a.o, b.o], duration: fade ?? Math.min(dur, 360), ease: fadeEase }, at);
  g._pose = b;
  return at + dur;
}

export function fadeIn(tl, gs, at = 0, { dur = 360, stagger = 0, rise = 0, ease = 'outCubic' } = {}) {
  let end = at;
  [].concat(gs).map(G).forEach((g, i) => {
    const t = at + i * stagger;
    if (rise) { const p = g._pose; pose_virtual(g, { y: p.y + rise }); tl.add(g, { transform: [tf(g._pose), tf({ ...g._pose, y: p.y })], duration: dur + 160, ease }, t); g._pose = { ...g._pose, y: p.y }; }
    tl.add(g, { opacity: [g._pose?.o ?? 0, 1], duration: dur, ease: 'linear' }, t);
    g._pose = { ...g._pose, o: 1 };
    end = Math.max(end, t + dur);
  });
  return end;
}
function pose_virtual(g, p) { g._pose = { ...g._pose, ...p }; }

export function fadeOut(tl, gs, at = 0, { dur = 300, stagger = 0 } = {}) {
  let end = at;
  [].concat(gs).map(G).forEach((g, i) => {
    const t = at + i * stagger;
    tl.add(g, { opacity: [g._pose?.o ?? 1, 0], duration: dur, ease: 'linear' }, t);
    g._pose = { ...g._pose, o: 0 };
    end = Math.max(end, t + dur);
  });
  return end;
}

/** Pop in: scale from 0.6 with a soft overshoot while fading in. */
export function pop(tl, gs, at = 0, { dur = 520, stagger = 90, from = 0.6 } = {}) {
  let end = at;
  [].concat(gs).map(G).forEach((g, i) => {
    const t = at + i * stagger;
    const b = { ...g._pose, o: 1 };
    tl.add(g, { transform: [tf({ ...b, s: (b.s ?? 1) * from }), tf(b)], duration: dur, ease: 'outBack(1.7)' }, t);
    tl.add(g, { opacity: [g._pose?.o ?? 0, 1], duration: Math.min(220, dur), ease: 'linear' }, t);
    g._pose = b;
    end = Math.max(end, t + dur);
  });
  return end;
}

/** A pulse: scale up and back, for "this one now". */
export function pulse(tl, g, at = 0, { dur = 520, k = 1.12 } = {}) {
  g = G(g);
  const a = g._pose;
  tl.add(g, { transform: [tf(a), tf({ ...a, s: a.s * k })], duration: dur * 0.4, ease: 'outCubic' }, at);
  tl.add(g, { transform: [tf({ ...a, s: a.s * k }), tf(a)], duration: dur * 0.6, ease: 'inOutCubic' }, at + dur * 0.4);
  return at + dur;
}

/** Draw a stroke in (pathLength 1). state() side: setDrawn(path, f). */
export function setDrawn(path, f = 1) {
  path.setAttribute('pathLength', '1');
  path.setAttribute('stroke-dasharray', '1 2');
  path.setAttribute('stroke-dashoffset', String(r3(1 - f)));
  path._draw = f;
}
export function draw(tl, path, at = 0, { dur = 800, ease = 'inOutSine', to = 1, from } = {}) {
  from = from ?? path._draw ?? 0;
  if (path.getAttribute('pathLength') !== '1') setDrawn(path, from);
  tl.add(path, { 'stroke-dashoffset': [r3(1 - from), r3(1 - to)], duration: dur, ease }, at);
  path._draw = to;
  return at + dur;
}

/** Tween an attribute between explicit values (rects, circles, path data with the same template). */
export function attr(tl, node, name, from, to, at = 0, { dur = 640, ease = 'inOutCubic' } = {}) {
  tl.add(node, { [name]: [from, to], duration: dur, ease }, at);
  return at + dur;
}

/** Shape morph with Anime's morphTo: `node` (path/polygon) takes the geometry of `target`. */
export function morph(tl, node, target, at = 0, { dur = 760, ease = 'inOutCubic', precision = 0.5 } = {}) {
  tl.add(node, { d: morphTo(target, precision), duration: dur, ease }, at);
  return at + dur;
}

/** Rounded rectangle as path data with a fixed command template, so any two morph point by point. */
export function rrect(x, y, w, h, r = 8) {
  r = Math.max(0, Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2));
  const R = r3, x2 = x + w, y2 = y + h;
  return `M${R(x + r)} ${R(y)}H${R(x2 - r)}A${R(r)} ${R(r)} 0 0 1 ${R(x2)} ${R(y + r)}V${R(y2 - r)}A${R(r)} ${R(r)} 0 0 1 ${R(x2 - r)} ${R(y2)}H${R(x + r)}A${R(r)} ${R(r)} 0 0 1 ${R(x)} ${R(y2 - r)}V${R(y + r)}A${R(r)} ${R(r)} 0 0 1 ${R(x + r)} ${R(y)}Z`;
}

// ---------- rolling numbers ----------
/**
 * A number that changes by rolling. `set()` is the instant (state) side; `roll()` adds the tween.
 * Each roll brings in a fresh text node carrying the next recorded value; set() removes them again.
 */
export class Num {
  constructor(parent, { x = 0, y = 0, value = null, digits = 4, cls = '', anchor = 'middle', format, dy = 0.6 } = {}) {
    this.g = el('g', { class: `xk-num ${cls}` }, parent);
    this.g._home = { x, y, s: 1, o: 1 };
    pose(this.g, this.g._home);
    this.digits = digits; this.anchor = anchor; this.format = format; this.dyEm = dy;
    this.main = el('text', { 'text-anchor': anchor, class: 'xk-num-t' }, this.g);
    this.ghosts = [];
    this._home = value;
    this.g._num = this;
    this.set(value);
  }
  text(v) { return v === null || v === undefined ? '' : typeof v === 'string' ? v : this.format ? this.format(v) : fmt(v, this.digits); }
  set(v) {
    for (const t of this.ghosts) t.remove();
    this.ghosts = [];
    this.value = v; this.cur = this.main;
    this.main.textContent = this.text(v);
    this.main.style.opacity = '1';
    this.main.setAttribute('transform', 'translate(0 0)');
  }
  roll(tl, v, at = 0, { dur = 460, dir = -1 } = {}) {
    const size = parseFloat(getComputedStyle(this.main).fontSize) || 40;
    const d = size * this.dyEm * dir;
    const next = el('text', { 'text-anchor': this.anchor, class: 'xk-num-t', 'aria-hidden': 'true', transform: `translate(0 ${r3(-d)})` }, this.g);
    next.textContent = this.text(v);
    next.style.opacity = '0';
    this.ghosts.push(next);
    const prev = this.cur;
    tl.add(prev, { opacity: [1, 0], transform: ['translate(0 0)', `translate(0 ${r3(d)})`], duration: dur * 0.8, ease: 'inQuad' }, at);
    tl.add(next, { opacity: [0, 1], transform: [`translate(0 ${r3(-d)})`, 'translate(0 0)'], duration: dur, ease: 'outCubic' }, at + dur * 0.15);
    this.cur = next; this.value = v;
    return at + dur;
  }
}

// ---------- building blocks ----------
/** A number cell: rounded tile tinted by role, a rolling number, an optional caption under it. */
export function cell(parent, { x = 0, y = 0, w = 220, h = 96, r = 18, value = null, digits = 4, role = 'act', size = 44, label, sub, cls = '', o = 0 } = {}, registry) {
  const g = actor(parent, { x, y, o, cls: `xk-cell xk-role-${role} ${cls}` }, registry);
  const body = el('path', { class: 'xk-cell-body', d: rrect(-w / 2, -h / 2, w, h, r) }, g);
  const ring = el('path', { class: 'xk-cell-ring', d: rrect(-w / 2 - 6, -h / 2 - 6, w + 12, h + 12, r + 5) }, g);
  ring.style.opacity = '0';
  const num = new Num(g, { y: size * 0.35, value, digits, cls: 'xk-cell-num' });
  num.main.style.fontSize = `${size}px`;
  num.g.style.fontSize = `${size}px`;
  let lab = null;
  if (label) lab = el('text', { class: 'xk-cell-label', y: -h / 2 - 16, 'text-anchor': 'middle', text: label }, g);
  let subEl = null;
  if (sub) subEl = el('text', { class: 'xk-cell-sub', y: h / 2 + 34, 'text-anchor': 'middle', text: sub }, g);
  return { g, body, ring, num, lab, subEl, w, h, x, y, role };
}

/** A row (or column) of cells. */
export function vector(parent, { x = 0, y = 0, values = [], role = 'act', w = 220, h = 96, gap = 18, dir = 'row', digits = 4, size = 44, label, o = 0, cls = '', bracket = true } = {}, registry) {
  const g = actor(parent, { x, y, o, cls: `xk-vec xk-role-${role} ${cls}` }, registry);
  const n = values.length;
  const span = dir === 'row' ? n * w + (n - 1) * gap : n * h + (n - 1) * gap;
  const cells = values.map((v, i) => {
    const cx = dir === 'row' ? -span / 2 + w / 2 + i * (w + gap) : 0;
    const cy = dir === 'row' ? 0 : -span / 2 + h / 2 + i * (h + gap);
    return cell(g, { x: cx, y: cy, w, h, value: v, digits, role, size, o: 1 });
  });
  let lab = null;
  if (label) {
    lab = el('text', { class: 'xk-vec-label', 'text-anchor': dir === 'row' ? 'end' : 'middle',
      x: dir === 'row' ? -span / 2 - 28 : 0, y: dir === 'row' ? size * 0.36 : -span / 2 - 30 }, g);
    lab.innerHTML = label;
  }
  let br = null;
  if (bracket) {
    const pad = 12, bw = 14;
    const bx = dir === 'row' ? span / 2 + pad : w / 2 + pad, by = dir === 'row' ? h / 2 + pad : span / 2 + pad;
    br = el('path', { class: 'xk-bracket', d: `M${-bx + bw} ${-by}H${-bx}V${by}H${-bx + bw}M${bx - bw} ${-by}H${bx}V${by}H${bx - bw}` }, g);
  }
  return { g, cells, lab, br, span, w, h, gap, dir, n };
}

/** A matrix of cells: rows × cols, row-major values. */
export function matrix(parent, { x = 0, y = 0, rows = [], role = 'w', w = 200, h = 86, gap = 14, digits = 4, size = 38, label, o = 0, cls = '' } = {}, registry) {
  const g = actor(parent, { x, y, o, cls: `xk-mat xk-role-${role} ${cls}` }, registry);
  const R = rows.length, C = rows[0]?.length ?? 0;
  const W = C * w + (C - 1) * gap, H = R * h + (R - 1) * gap;
  const rowsG = rows.map((row, i) => {
    const rg = actor(g, { x: 0, y: -H / 2 + h / 2 + i * (h + gap), o: 1, cls: 'xk-mat-row' });
    const cells = row.map((v, j) => cell(rg, { x: -W / 2 + w / 2 + j * (w + gap), y: 0, w, h, value: v, digits, role, size, o: 1 }));
    return { g: rg, cells };
  });
  const pad = 14, bw = 16;
  const br = el('path', { class: 'xk-bracket', d: `M${-W / 2 - pad + bw} ${-H / 2 - pad}H${-W / 2 - pad}V${H / 2 + pad}H${-W / 2 - pad + bw}M${W / 2 + pad - bw} ${-H / 2 - pad}H${W / 2 + pad}V${H / 2 + pad}H${W / 2 + pad - bw}` }, g);
  let lab = null;
  if (label) { lab = el('text', { class: 'xk-vec-label', 'text-anchor': 'middle', x: 0, y: -H / 2 - 34 }, g); lab.innerHTML = label; }
  return { g, rows: rowsG, br, lab, W, H, w, h, gap, R, C };
}

/** A diagram node: rounded box with a title and an optional sub-line, tinted by role. */
export function box(parent, { x = 0, y = 0, w = 320, h = 180, r = 26, role = 'act', title, sub, o = 0, cls = '', titleSize = 44, subSize = 28 } = {}, registry) {
  const g = actor(parent, { x, y, o, cls: `xk-box xk-role-${role} ${cls}` }, registry);
  const body = el('path', { class: 'xk-box-body', d: rrect(-w / 2, -h / 2, w, h, r) }, g);
  const ring = el('path', { class: 'xk-box-ring', d: rrect(-w / 2 - 8, -h / 2 - 8, w + 16, h + 16, r + 6) }, g);
  ring.style.opacity = '0';
  const face = actor(g, { o: 1, cls: 'xk-box-face' });
  let t = null, s = null;
  if (title) { t = el('text', { class: 'xk-box-title', 'text-anchor': 'middle', y: sub ? -6 : titleSize * 0.36 }, face); t.style.fontSize = `${titleSize}px`; t.innerHTML = title; }
  if (sub) { s = el('text', { class: 'xk-box-sub', 'text-anchor': 'middle', y: subSize + 22 }, face); s.style.fontSize = `${subSize}px`; s.innerHTML = sub; }
  return { g, body, ring, face, t, s, w, h, x, y };
}

/** Horizontal-tangent cubic. */
export function cubic(x1, y1, x2, y2, bend) {
  const dx = bend ?? Math.max(30, Math.abs(x2 - x1) * 0.5);
  return `M${r3(x1)} ${r3(y1)}C${r3(x1 + dx)} ${r3(y1)} ${r3(x2 - dx)} ${r3(y2)} ${r3(x2)} ${r3(y2)}`;
}
/** Vertical-tangent cubic. */
export function vcubic(x1, y1, x2, y2, bend) {
  const dy = bend ?? Math.max(30, Math.abs(y2 - y1) * 0.5);
  return `M${r3(x1)} ${r3(y1)}C${r3(x1)} ${r3(y1 + dy)} ${r3(x2)} ${r3(y2 - dy)} ${r3(x2)} ${r3(y2)}`;
}

/** A connector with an arrowhead aligned to the end tangent and an optional label. */
export function arrow(parent, { d, role = 'ink', label, labelAt = 0.5, labelDx = 0, labelDy = -16, width = 3.5, head = 13, o = 0, cls = '', dashed = false } = {}, registry) {
  const g = actor(parent, { o, cls: `xk-arrow xk-role-${role} ${cls}` }, registry);
  const path = el('path', { class: 'xk-arrow-path' + (dashed ? ' xk-dashed' : ''), d }, g);
  path.style.strokeWidth = `${width}px`;
  const len = path.getTotalLength();
  const end = path.getPointAtLength(len);
  const pre = path.getPointAtLength(Math.max(0, len - 4));
  const ang = Math.atan2(end.y - pre.y, end.x - pre.x);
  const L = head, W = head * 0.55;
  const bx = end.x - L * Math.cos(ang), by = end.y - L * Math.sin(ang);
  const pts = [[end.x, end.y], [bx + W * Math.sin(ang), by - W * Math.cos(ang)], [bx - W * Math.sin(ang), by + W * Math.cos(ang)]];
  const hd = el('polygon', { class: 'xk-arrow-head', points: pts.map((q) => q.map(r3).join(',')).join(' ') }, g);
  let text = null;
  if (label) {
    const m = path.getPointAtLength(len * labelAt);
    text = el('text', { class: 'xk-arrow-label', x: r3(m.x + labelDx), y: r3(m.y + labelDy), 'text-anchor': 'middle' }, g);
    text.innerHTML = label;
  }
  return { g, path, head: hd, text, len };
}

/** Draw an arrow in: the stroke draws, then the head appears. */
export function drawArrow(tl, a, at = 0, { dur = 700 } = {}) {
  tl.add(a.g, { opacity: [a.g._pose?.o ?? 0, 1], duration: 1, ease: 'linear' }, at);
  a.g._pose = { ...a.g._pose, o: 1 };
  draw(tl, a.path, at, { dur, from: 0 });
  tl.add(a.head, { opacity: [1, 0], duration: 1, ease: 'linear' }, at);
  tl.add(a.head, { opacity: [0, 1], duration: 160, ease: 'linear' }, at + dur * 0.85);
  return at + dur;
}
export function arrowState(a, on = true) {
  pose(a.g, { o: on ? 1 : 0 });
  setDrawn(a.path, on ? 1 : 0);
  a.head.style.opacity = on ? '1' : '0';
}

/** A dot that travels along a path (data moving). The dot's position is a pure function of progress. */
export class Pulse {
  constructor(parent, { r = 9, role = 'act' } = {}) {
    this.c = el('circle', { r, class: `xk-pulse xk-role-${role}`, cx: -9999, cy: -9999 }, parent);
    this.c.style.opacity = '0';
    this.p = { t: 0 };
  }
  reset() { this.c.style.opacity = '0'; }
  run(tl, path, at = 0, { dur = 900, ease = 'inOutSine', reverse = false } = {}) {
    const len = path.getTotalLength();
    const proxy = { t: 0 };
    const c = this.c;
    tl.add(proxy, {
      t: [0, 1], duration: dur, ease,
      modifier: (t) => { const q = path.getPointAtLength((reverse ? 1 - t : t) * len); c.setAttribute('cx', r3(q.x)); c.setAttribute('cy', r3(q.y)); c.style.opacity = String(r3(Math.min(1, Math.sin(Math.PI * t) * 2.2))); return t; },
    }, at);
    return at + dur;
  }
}

// ---------- formulas (semantic HTML inside the scene) ----------
/**
 * A formula block: HTML inside a foreignObject, so it scales with the camera and stays real text.
 * Terms are `<span class="t" data-k="key">…</span>`; formulaMorph() moves matching keys (FLIP).
 */
export function formula(parent, { x = 0, y = 0, w = 1200, h = 120, html: markup = '', size = 44, align = 'left', o = 0, cls = '', label } = {}, registry) {
  const g = actor(parent, { x, y, o, cls: `xk-formula-g ${cls}` }, registry);
  const fo = el('foreignObject', { x: align === 'center' ? -w / 2 : align === 'right' ? -w : 0, y: -h / 2, width: w, height: h, class: 'xk-fo' }, g);
  const div = document.createElementNS(XHTML, 'div');
  div.setAttribute('class', `xk-formula xk-align-${align}`);
  div.style.fontSize = `${size}px`;
  div.style.height = `${h}px`;
  if (label) div.setAttribute('aria-label', label);
  div.innerHTML = markup;
  fo.append(div);
  return { g, fo, div };
}
export function formulaReset(f) {
  for (const s of f.div.querySelectorAll('.t')) s.removeAttribute('style');
}
function termBoxes(f) {
  const m = new Map();
  for (const s of f.div.querySelectorAll('.t[data-k]')) m.set(s.dataset.k, { el: s, x: s.offsetLeft, y: s.offsetTop });
  return m;
}
/** Term-matched FLIP from formula A to formula B (both built, B hidden).
 * The terms are HTML spans; Anime never writes their styles. One progress proxy drives every term, and
 * each span's style is written whole (or removed), so any frame is a pure function of the progress. */
const easeIO = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
function spanStyle(el, tx, ty, o) {
  const parts = [];
  if (tx !== 0 || ty !== 0) parts.push(`transform: translate(${r3(tx)}px, ${r3(ty)}px)`);
  if (o !== 1) parts.push(`opacity: ${r3(o)}`);
  if (parts.length) el.setAttribute('style', parts.join('; ')); else el.removeAttribute('style');
}
export function formulaMorph(tl, A, B, at = 0, { dur = 900 } = {}) {
  const pa = A.g._pose, pb = B.g._pose;
  const ta = termBoxes(A), tb = termBoxes(B);
  const ox = (pa.x - pb.x), oy = (pa.y - pb.y);
  const foA = { x: +A.fo.getAttribute('x'), y: +A.fo.getAttribute('y') }, foB = { x: +B.fo.getAttribute('x'), y: +B.fo.getAttribute('y') };
  tl.add(B.g, { opacity: [0, 1], duration: 1, ease: 'linear' }, at);
  B.g._pose = { ...pb, o: 1 };
  const moves = [], fadesIn = [], outsA = [], matchedA = [];
  for (const [k, b] of tb) {
    const a = ta.get(k);
    if (a) { moves.push({ el: b.el, dx: a.x + foA.x + ox - b.x - foB.x, dy: a.y + foA.y + oy - b.y - foB.y }); matchedA.push(a.el); }
    else fadesIn.push(b.el);
  }
  for (const [k, a] of ta) if (!tb.has(k)) outsA.push(a.el);
  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  tl.add({ u: 0 }, {
    u: [0, 1], duration: dur, ease: 'linear',
    modifier: (u) => {
      const e = easeIO(u);
      for (const m of moves) spanStyle(m.el, m.dx * (1 - e), m.dy * (1 - e), 1);
      for (const el of fadesIn) spanStyle(el, 0, 0, clamp01((u - 0.45) / 0.5));
      for (const el of outsA) spanStyle(el, 0, 0, 1 - clamp01(u / 0.35));
      for (const el of matchedA) spanStyle(el, 0, 0, 0);
      return u;
    },
  }, at);
  tl.add(A.g, { opacity: [pa.o, 0], duration: 1, ease: 'linear' }, at + dur);
  A.g._pose = { ...pa, o: 0 };
  return at + dur;
}

// ---------- background ----------
/** A dotted grid filling a panel, drawn in the panel's own coordinates (it zooms with the camera). */
export function grid(parent, { x = 0, y = 0, w = 1600, h = 900, cls = '' } = {}) {
  return el('rect', { x, y, width: w, height: h, class: `xk-grid ${cls}`, fill: 'url(#xp-dots)' }, parent);
}

/** A 16:9 panel: a nested coordinate frame (local 1600 × 900) placed on a world rectangle. */
export function panel(parent, rect, { cls = '', grid: withGrid = false } = {}) {
  const s = rect.w / 1600;
  const g = el('g', { class: `xk-panel ${cls}`, transform: `translate(${r3(rect.x)} ${r3(rect.y)}) scale(${s})` }, parent);
  if (withGrid) grid(g);
  const toWorld = (lx, ly) => ({ x: rect.x + lx * s, y: rect.y + ly * s });
  return {
    g, rect, s,
    toWorld,
    /** Camera on a local region (x, y, w) keeping 16:9; centred on (cx, cy) when given. */
    cam(lx = 0, ly = 0, lw = 1600) { return { x: rect.x + lx * s, y: rect.y + ly * s, w: lw * s, h: lw * s * 9 / 16 }; },
    camAt(cx, cy, lw) { const lh = lw * 9 / 16; return { x: rect.x + (cx - lw / 2) * s, y: rect.y + (cy - lh / 2) * s, w: lw * s, h: lh * s }; },
    /** A child panel on a local rectangle. */
    sub(lx, ly, lw, opts) { return panel(g, { x: lx, y: ly, w: lw, h: lw * 9 / 16 }, opts); },
    world(lx, ly, lw) { return { x: rect.x + lx * s, y: rect.y + ly * s, w: lw * s, h: lw * s * 9 / 16 }; },
  };
}

/** Child panel whose camera rectangle is known in world space (for nested zooms). */
export function nested(parentPanel, lx, ly, lw, opts) {
  const p = panel(parentPanel.g, { x: lx, y: ly, w: lw, h: lw * 9 / 16 }, opts);
  const wr = parentPanel.world(lx, ly, lw);
  return { ...p, rect: wr, cam: (x = 0, y = 0, w = 1600) => ({ x: wr.x + x * wr.w / 1600, y: wr.y + y * wr.w / 1600, w: w * wr.w / 1600, h: w * wr.w / 1600 * 9 / 16 }),
    camAt: (cx, cy, w) => { const h = w * 9 / 16; const k = wr.w / 1600; return { x: wr.x + (cx - w / 2) * k, y: wr.y + (cy - h / 2) * k, w: w * k, h: h * k }; },
    toWorld: (x, y) => ({ x: wr.x + x * wr.w / 1600, y: wr.y + y * wr.w / 1600 }),
    world: (x, y, w) => { const k = wr.w / 1600; return { x: wr.x + x * k, y: wr.y + y * k, w: w * k, h: w * k * 9 / 16 }; } };
}

// ---------- neuron views ----------
// Inputs on the left, units on the right, one wire per connection; every wire passes through a chip that
// shows its weight. Chips and node values are rolling numbers read from the trace by the caller.

/** A node of a neuron view: a tinted circle, a rolling value inside, an optional label beside it. */
export function node(parent, { x = 0, y = 0, r = 56, role = 'act', value = null, digits = 3, size = 34, label, labelAt = 'left', labelCls = 'xg-name', gap = 22, o = 0, cls = '' } = {}) {
  const g = actor(parent, { x, y, o, cls: `xk-node xk-role-${role} ${cls}` });
  const body = el('circle', { r, class: 'xk-node-body' }, g);
  const ring = el('circle', { r: r + 9, class: 'xk-node-ring' }, g);
  ring.style.opacity = '0';
  const num = new Num(g, { y: size * 0.35, value, digits, cls: 'xk-node-num' });
  num.main.style.fontSize = `${size}px`;
  num.g.style.fontSize = `${size}px`;
  let lab = null;
  if (label) {
    const at = { left: [-r - gap, 11, 'end'], right: [r + gap, 11, 'start'], above: [0, -r - gap, 'middle'], below: [0, r + gap + 26, 'middle'] }[labelAt];
    lab = el('text', { x: at[0], y: at[1], 'text-anchor': at[2], class: labelCls }, g);
    lab.innerHTML = label;
  }
  return { g, body, ring, num, lab, x, y, r, role };
}

/** A weight chip: a small pill with a rolling value (the weight), tinted by role. */
export function chip(parent, { x = 0, y = 0, w = 150, h = 50, value = null, digits = 3, size = 28, role = 'w', o = 1, cls = '' } = {}) {
  const g = actor(parent, { x, y, o, cls: `xk-chip xk-role-${role} ${cls}` });
  const body = el('path', { class: 'xk-chip-body', d: rrect(-w / 2, -h / 2, w, h, h / 2) }, g);
  const ring = el('path', { class: 'xk-cell-ring', d: rrect(-w / 2 - 5, -h / 2 - 5, w + 10, h + 10, h / 2 + 5) }, g);
  ring.style.opacity = '0';
  const num = new Num(g, { y: size * 0.36, value, digits, cls: 'xk-chip-num' });
  num.main.style.fontSize = `${size}px`;
  num.g.style.fontSize = `${size}px`;
  return { g, body, ring, num, x, y, w, h, role };
}

/** A short label on a background pill (it masks the wire it sits on). anchor: start | middle | end. */
export function tag(parent, { x = 0, y = 0, html: markup = '', size = 28, anchor = 'middle', w, cls = 'xk-tag', o = 0 } = {}) {
  const g = actor(parent, { x, y, o, cls });
  const width = w ?? estimateWidth(markup.replace(/<[^>]+>/g, ''), size) * 1.08 + size * 1.1;
  const x0 = anchor === 'end' ? -width : anchor === 'middle' ? -width / 2 : 0;
  el('path', { class: 'xk-tag-bg', d: rrect(x0, -size * 0.78, width, size * 1.42, size * 0.5) }, g);
  const t = el('text', { x: x0 + width / 2, y: size * 0.34, 'text-anchor': 'middle', class: 'xk-tag-t' }, g);
  t.style.fontSize = `${size}px`;
  t.innerHTML = markup;
  return { g, t, w: width };
}

/** Rough advance width of Inter text (tabular digits), for laying labels out without measuring. */
export function estimateWidth(s, size) {
  let w = 0;
  for (const ch of String(s)) {
    if ('ijlI.,:;|!\'·'.includes(ch)) w += 0.27;
    else if ('ftr ()[]'.includes(ch)) w += 0.34;
    else if ('mwMW'.includes(ch)) w += 0.86;
    else if (/[A-Z]/.test(ch)) w += 0.66;
    else if (/[0-9]/.test(ch)) w += 0.6;
    else if ('−+×=÷'.includes(ch)) w += 0.62;
    else w += 0.55;
  }
  return w * size;
}

/**
 * A wire from a source point to a target point through a weight chip: two horizontal-tangent cubics
 * (source → chip, chip → target), a glow copy for "lit", and an invisible track for pulses. The chip sits
 * on the wire at (chipX, chipY). Returns { g, a, b, glow, track, chip }.
 */
export function wire(parent, { from, to, chipX, chipY, w = 150, h = 50, value = null, digits = 3, size = 28, role = 'w', chipRole, width = 3.5, o = 1, cls = '' } = {}) {
  const g = actor(parent, { o, cls: `xk-wire xk-role-${role} ${cls}` });
  const cl = chipX - w / 2, cr = chipX + w / 2;
  const dA = cubic(from.x, from.y, cl, chipY), dB = cubic(cr, chipY, to.x, to.y);
  const glow = actor(g, { o: 0, cls: 'xk-wire-glow' });
  el('path', { d: dA, class: 'xk-wire-glow-p' }, glow);
  el('path', { d: dB, class: 'xk-wire-glow-p' }, glow);
  const a = el('path', { d: dA, class: 'xk-wire-p' }, g);
  const b = el('path', { d: dB, class: 'xk-wire-p' }, g);
  a.style.strokeWidth = `${width}px`; b.style.strokeWidth = `${width}px`;
  const track = el('path', { d: `${dA}L${r3(cr)} ${r3(chipY)}${dB.replace(/^M[^C]*/, '')}`, class: 'xk-wire-track' }, g);
  const c = chip(g, { x: chipX, y: chipY, w, h, value, digits, size, role: chipRole ?? 'w' });
  return { g, a, b, glow, track, chip: c, from, to, chipX, chipY, cl, cr };
}

/** The scene's default timeline: paused, driven only by seek(). */
export function timeline() {
  return createTimeline({ autoplay: false, defaults: { ease: 'inOutCubic', duration: 600 } });
}

/** Ensure a timeline has at least `ms` of duration (a hold at the end). */
export function hold(tl, ms) {
  tl.add({ duration: Math.max(1, ms) }, 0);
  return tl;
}

/** Restore every actor, number, stroke, morphable path and formula under `root` to its home state. */
export function resetTree(root) {
  // Every piece of build-time ("virtual") state that a timeline reads as its from-value is restored
  // here together with the DOM it mirrors, so state() is a pure function of the step: _pose with the
  // transform and opacity, _d with the path data, _draw with the dash offset, a number's current node.
  for (const g of root.querySelectorAll('*')) if (g._home) { g._pose = null; pose(g, { ...g._home }); }
  for (const g of root.querySelectorAll('.xk-num')) g._num?.set(g._num._home);
  for (const p of root.querySelectorAll('.xk-arrow-path')) setDrawn(p, 1);
  for (const h of root.querySelectorAll('.xk-arrow-head')) h.style.opacity = '1';
  for (const p of root.querySelectorAll('[data-d0]')) setShape(p, p.dataset.d0);
  for (const p of root.querySelectorAll('[data-draw0]')) setDrawn(p, +p.dataset.draw0);
  for (const d of root.querySelectorAll('.xk-formula')) for (const t of d.querySelectorAll('.t')) t.removeAttribute('style');
  for (const c of root.querySelectorAll('.xk-cell-ring, .xk-box-ring, .xk-node-ring')) c.style.opacity = '0';
  for (const c of root.querySelectorAll('.xk-pulse')) { c.style.opacity = '0'; c.setAttribute('cx', '-9999'); c.setAttribute('cy', '-9999'); }
}

/** A path whose `d` is tweened between shapes; reset() restores its first shape. */
export function shape(parent, d, cls = '') {
  const p = el('path', { d, class: cls }, parent);
  p.dataset.d0 = d;
  p._d = d;
  return p;
}
/** Tween a shape() path to new path data with the same command template. */
export function reshape(tl, p, d, at = 0, { dur = 700, ease = 'inOutCubic' } = {}) {
  tl.add(p, { d: [p._d ?? p.getAttribute('d'), d], duration: dur, ease }, at);
  p._d = d;
  return at + dur;
}
export function setShape(p, d) { p.setAttribute('d', d); p._d = d; }

/** Glow ring on a cell or box: on at `at`, off after `hold` (or stays on when hold is null). */
export function ring(tl, item, at = 0, { hold = 900, dur = 220 } = {}) {
  const r = item.ring;
  tl.add(r, { opacity: [0, 1], duration: dur, ease: 'linear' }, at);
  if (hold !== null) tl.add(r, { opacity: [1, 0], duration: dur * 1.6, ease: 'linear' }, at + dur + hold);
  return at + dur + (hold ?? 0);
}

/** Resolved narration duration (ms) for the active step, or `fallback` when unavailable. */
export const narrMs = (ctx, fallback = 0) => (Number.isFinite(ctx?.narrMs) && ctx.narrMs > 0 ? ctx.narrMs : fallback);
/** Place a mid-step beat at `frac` of `dur`, clamped to `[minAt, dur - tail]`, or null when too short. */
export const beatAt = (dur, frac, minAt, tail = 1400) => (dur > minAt + tail ? Math.round(Math.max(minAt, Math.min(dur - tail, dur * frac))) : null);

export const kit = {
  el, html, fmt, sci, vec, tf, actor, pose, show, hide, home, tween, fadeIn, fadeOut, pop, pulse, setDrawn, draw, attr, morph, rrect,
  G, Num, cell, vector, matrix, box, cubic, vcubic, arrow, drawArrow, arrowState, Pulse, formula, formulaReset, formulaMorph, grid, panel, nested,
  timeline, hold, createTimeline, morphTo, resetTree, shape, reshape, setShape, ring, narrMs, beatAt,
  node, chip, tag, wire, estimateWidth,
};
export default kit;
