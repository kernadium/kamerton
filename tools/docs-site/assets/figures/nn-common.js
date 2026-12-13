// Shared helpers for the Neural-networks figures (nn-block, nn-train, nn-adamw).
// One visual grammar: rounded tinted nodes, cubic Bézier connectors with small arrowheads,
// flow particles, a stepper and hover/focus highlighting. Colours come only from CSS tokens.
const NS = 'http://www.w3.org/2000/svg';

export function ensureStyle() {
  // The page's one stylesheet already carries these figures' styles (bundled at build time).
}

export function svgEl(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) n.setAttribute(k, v);
  if (parent) parent.append(n);
  return n;
}

export function htmlEl(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'text') n.textContent = v; else n.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children) if (c) n.append(c);
  return n;
}

// Signed number with a true minus sign and fixed decimals.
export function fmt(v, d = 3) {
  if (!Number.isFinite(v)) return String(v);
  const s = Math.abs(v).toFixed(d);
  return (v < 0 && Number(s) !== 0 ? '−' : '') + s;
}
export const vec = (a, d = 3) => '[' + a.map((v) => fmt(v, d)).join(', ') + ']';

// A binary32 value as the short decimal it was written as (0.8999999761581421 -> "0.9"), true minus sign.
export function short(v) {
  const s = String(Number(Math.abs(v).toPrecision(7)));
  return (v < 0 ? '−' : '') + s;
}
export const vecShort = (a) => '[' + a.map(short).join(', ') + ']';
export const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
// 1e-08 -> "10⁻⁸" (for constants read from the data).
export function pow10(v) {
  const n = Math.round(Math.log10(v));
  return '10' + String(n).replace(/[-0-9]/g, (c) => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(c)]);
}
// Smallest number of decimals (from `tries`) for which a shown calculation, redone with the shown
// (rounded) operands, gives the shown (rounded) result; `check(d)` returns true when it does.
export function digitsFor(check, tries = [2, 3, 4, 5]) {
  for (const d of tries) if (check(d)) return d;
  return tries[tries.length - 1];
}
export const round = (v, d) => Number(v.toFixed(d));

let uid = 0;
export const nextId = (p) => `${p}-${++uid}`;

// Per-role vertical tint gradients and a soft shadow filter, defined once per SVG.
export function defineRoles(svg, roles) {
  const id = nextId('nnf');
  const defs = svgEl('defs', {}, svg);
  const ids = {};
  for (const role of roles) {
    const g = svgEl('linearGradient', { id: `${id}-${role}`, x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
    svgEl('stop', { offset: '0%', class: `nnf-stop-top nnf-role-${role}` }, g);
    svgEl('stop', { offset: '100%', class: `nnf-stop-bottom nnf-role-${role}` }, g);
    ids[role] = `url(#${id}-${role})`;
  }
  return ids;
}

// A rounded node: title, value lines and an optional sub-label. Focusable, with a tooltip text.
export function node(parent, { x, y, w, h, role, title, lines = [], sub, subRole, fills, label, tip }) {
  const g = svgEl('g', { class: `nnf-node nnf-role-${role}`, transform: `translate(${x},${y})`, tabindex: 0, role: 'img', 'aria-label': label || title }, parent);
  svgEl('rect', { class: 'nnf-body', width: w, height: h, rx: 12, fill: fills[role] }, g);
  svgEl('rect', { class: 'nnf-ring', x: -3, y: -3, width: w + 6, height: h + 6, rx: 15 }, g);
  svgEl('circle', { class: 'nnf-dot', cx: 16, cy: 20, r: 4 }, g);
  const t = svgEl('text', { class: 'nnf-title', x: 28, y: 24 }, g);
  t.textContent = title;
  const valueEls = lines.map((line, i) => {
    const v = svgEl('text', { class: i === 0 ? 'nnf-value' : 'nnf-value nnf-value-2', x: 16, y: 50 + i * 21 }, g);
    v.textContent = line;
    return v;
  });
  let subEl = null;
  if (sub) {
    if (subRole) svgEl('rect', { class: `nnf-swatch nnf-role-${subRole}`, x: 16, y: h - 21, width: 10, height: 10, rx: 3 }, g);
    subEl = svgEl('text', { class: 'nnf-sub', x: subRole ? 32 : 16, y: h - 12 }, g);
    subEl.textContent = sub;
  }
  g.__tip = tip;
  return { g, valueEls, subEl, x, y, w, h };
}

// Horizontal-tangent cubic from (x1,y1) to (x2,y2); `bend` overrides the control offset.
export function cubic(x1, y1, x2, y2, bend) {
  const dx = bend ?? Math.max(24, Math.abs(x2 - x1) * 0.5);
  return `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`;
}

// A connector with an arrowhead polygon aligned to the path's end tangent.
export function edge(parent, d, role, { label, labelAt = 0.5, labelDy = -8, dashed = false } = {}) {
  const g = svgEl('g', { class: `nnf-edge nnf-role-${role}` }, parent);
  const p = svgEl('path', { d, class: dashed ? 'nnf-path nnf-dashed' : 'nnf-path' }, g);
  const len = p.getTotalLength();
  const end = p.getPointAtLength(len);
  const pre = p.getPointAtLength(Math.max(0, len - 6));
  const ang = Math.atan2(end.y - pre.y, end.x - pre.x);
  const L = 8, W = 4.5;
  const bx = end.x - L * Math.cos(ang), by = end.y - L * Math.sin(ang);
  const pts = [[end.x, end.y], [bx + W * Math.sin(ang), by - W * Math.cos(ang)], [bx - W * Math.sin(ang), by + W * Math.cos(ang)]];
  svgEl('polygon', { class: 'nnf-head', points: pts.map((q) => q.join(',')).join(' ') }, g);
  let text = null;
  if (label) {
    const m = p.getPointAtLength(len * labelAt);
    text = svgEl('text', { class: 'nnf-edge-label', x: m.x, y: m.y + labelDy, 'text-anchor': 'middle' }, g);
    text.textContent = label;
  }
  return { g, path: p, len, text };
}

// Flow particles along a set of paths; returns stop(). No-op under reduced motion.
export function flow(layer, paths, { reducedMotion, duration = 1400, count = 3 } = {}) {
  if (reducedMotion || !paths.length) return () => {};
  const dots = [];
  for (const { path, role } of paths) {
    const len = path.getTotalLength();
    for (let i = 0; i < count; i++) dots.push({ c: svgEl('circle', { r: 3.2, class: `nnf-particle nnf-role-${role}` }, layer), path, len, off: i / count });
  }
  let raf = 0;
  const t0 = performance.now();
  const tick = (now) => {
    const t = ((now - t0) % duration) / duration;
    for (const d of dots) {
      const u = (t + d.off) % 1;
      const pt = d.path.getPointAtLength(u * d.len);
      d.c.setAttribute('cx', pt.x);
      d.c.setAttribute('cy', pt.y);
      d.c.setAttribute('opacity', Math.sin(Math.PI * u).toFixed(3));
    }
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
  return () => { cancelAnimationFrame(raf); for (const d of dots) d.c.remove(); };
}

// Tooltip bound to a positioned wrapper; nodes carry `__tip` (string or function).
export function hoverLayer(wrap, svg, nodes) {
  const tip = htmlEl('div', { class: 'nnf-tip', role: 'tooltip', hidden: true });
  wrap.append(tip);
  const show = (n) => {
    const text = typeof n.g.__tip === 'function' ? n.g.__tip() : n.g.__tip;
    if (!text) return;
    tip.textContent = text;
    tip.hidden = false;
    const r = n.g.getBoundingClientRect();
    const w = wrap.getBoundingClientRect();
    tip.style.left = `${Math.max(4, Math.min(w.width - 260, r.left - w.left))}px`;
    tip.style.top = `${r.bottom - w.top + 8}px`;
    wrap.dataset.focus = '';
    for (const o of nodes) o.g.classList.toggle('is-focus', o === n);
  };
  const hide = () => {
    tip.hidden = true;
    delete wrap.dataset.focus;
    for (const o of nodes) o.g.classList.remove('is-focus');
  };
  for (const n of nodes) {
    n.g.addEventListener('pointerenter', () => show(n));
    n.g.addEventListener('pointerleave', hide);
    n.g.addEventListener('focus', () => show(n));
    n.g.addEventListener('blur', hide);
  }
  return { hide };
}

// Stepper: previous / play-pause / next, step dots and keyboard arrows on the figure root.
export function stepper(root, { steps, onStep, reducedMotion, interval = 2600, autoplay = false, after = null }) {
  const bar = htmlEl('div', { class: 'nnf-stepper' });
  const prev = htmlEl('button', { type: 'button', class: 'nnf-btn', 'aria-label': 'Previous step' });
  prev.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m15 18-6-6 6-6"/></svg>';
  const play = htmlEl('button', { type: 'button', class: 'nnf-btn nnf-play', 'aria-label': 'Play' });
  const next = htmlEl('button', { type: 'button', class: 'nnf-btn', 'aria-label': 'Next step' });
  next.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>';
  const dots = htmlEl('div', { class: 'nnf-dots', role: 'group', 'aria-label': 'Steps' });
  const label = htmlEl('span', { class: 'nnf-step-label', 'aria-live': 'polite' });
  const dotBtns = steps.map((s, i) => {
    const b = htmlEl('button', { type: 'button', class: 'nnf-stepdot', 'aria-label': `Step ${i + 1}: ${s}` });
    b.addEventListener('click', () => { stop(); go(i); });
    dots.append(b);
    return b;
  });
  bar.append(prev, play, next, dots, label);
  if (after) after.after(bar); else root.append(bar);
  let i = 0, timer = 0;
  const setPlay = (on) => {
    play.setAttribute('aria-label', on ? 'Pause' : 'Play');
    play.setAttribute('aria-pressed', on ? 'true' : 'false');
    play.innerHTML = on
      ? '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>'
      : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5v14l11-7z"/></svg>';
  };
  const go = (k) => {
    i = (k + steps.length) % steps.length;
    dotBtns.forEach((b, j) => { b.classList.toggle('is-current', j === i); b.classList.toggle('is-done', j < i); b.setAttribute('aria-current', j === i ? 'step' : 'false'); });
    label.textContent = `Step ${i + 1} of ${steps.length} · ${steps[i]}`;
    onStep(i);
  };
  const stop = () => { clearInterval(timer); timer = 0; setPlay(false); };
  const start = () => { if (reducedMotion) return; stop(); setPlay(true); timer = setInterval(() => go(i + 1), interval); };
  prev.addEventListener('click', () => { stop(); go(i - 1); });
  next.addEventListener('click', () => { stop(); go(i + 1); });
  play.addEventListener('click', () => (timer ? stop() : start()));
  root.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea')) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); stop(); go(i + 1); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); stop(); go(i - 1); }
  });
  setPlay(false);
  if (reducedMotion) play.disabled = true;
  go(reducedMotion ? steps.length - 1 : 0);
  if (autoplay && !reducedMotion) {
    // Start only when the figure is on screen, so the page does not move on its own elsewhere.
    const io = new IntersectionObserver((es) => { for (const e of es) if (e.isIntersecting) { start(); io.disconnect(); } }, { threshold: 0.4 });
    io.observe(root);
  }
  return { go, stop, get index() { return i; } };
}

// Smoothly tween a text node's number (formatted) towards a target value.
export function tweenNumber(textEl, from, to, format, reducedMotion, ms = 220) {
  if (reducedMotion || from === to || !Number.isFinite(from)) { textEl.textContent = format(to); return; }
  const t0 = performance.now();
  const step = (now) => {
    const u = Math.min(1, (now - t0) / ms);
    const e = 1 - Math.pow(1 - u, 3);
    textEl.textContent = format(from + (to - from) * e);
    if (u < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
