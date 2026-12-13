// Scene machinery for the optimizer chapter.
//
// Every scene is a fixed set of keyed SVG nodes. A step is described by a *spec*: for each visible
// key, its opacity, transform, attributes and text. Specs are cumulative (step j = step j-1 plus a
// delta), so `state(j)` is one instant, idempotent `apply(spec[j])`. `play(j)` first applies
// spec[j-1], then builds an Anime.js timeline with explicit from/to values for every property that
// differs between the two specs. Seeking that timeline is therefore deterministic in both directions
// and its last frame equals `state(j)`. Numbers never interpolate: a changed number rolls (the old
// digits slide out, the new ones slide in), so no frame ever shows a value that is not in the trace.
import { createTimeline, morphTo, narrMs, beatAt } from '../kit.js';

export const SVGNS = 'http://www.w3.org/2000/svg';

export function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'text') n.textContent = v; else n.setAttribute(k, String(v));
  }
  if (parent) parent.append(n);
  return n;
}

const tf = (p) => `translate(${r3(p.x ?? 0)} ${r3(p.y ?? 0)}) scale(${r3(p.s ?? 1)})`;
const r3 = (v) => Math.round(v * 1000) / 1000;

// A number (or any short text) that changes by rolling: two stacked <text> nodes, A shows the
// committed value, B carries the incoming one during a tween.
export class Roll {
  constructor(parent, attrs) {
    const { dy = 14, ...rest } = attrs;
    this.g = el('g', {}, parent);
    this.a = el('text', rest, this.g);
    this.b = el('text', { ...rest, 'aria-hidden': 'true' }, this.g);
    this.b.style.opacity = '0';
    this.dy = dy;
  }
  set(text) {
    this.a.textContent = text;
    this.a.style.opacity = '1';
    this.a.setAttribute('transform', 'translate(0 0)');
    this.b.style.opacity = '0';
    this.b.textContent = '';
  }
  tween(tl, from, to, at, dur) {
    this.a.textContent = from;
    this.b.textContent = to;
    const d = this.dy;
    tl.add(this.a, { opacity: [1, 0], transform: ['translate(0 0)', `translate(0 ${-d})`], duration: dur, ease: 'inOutQuad' }, at);
    tl.add(this.b, { opacity: [0, 1], transform: [`translate(0 ${d})`, 'translate(0 0)'], duration: dur, ease: 'outCubic' }, at);
  }
}

export class Scene {
  constructor(parent, attrs) {
    this.g = el('g', attrs, parent);
    this.nodes = new Map();
  }
  // Register an element (or a Roll) under a key. `kind` is 'el' or 'roll'.
  add(key, node) {
    if (this.nodes.has(key)) throw new Error(`optim scene: duplicate key ${key}`);
    const kind = node instanceof Roll ? 'roll' : 'el';
    const target = kind === 'roll' ? node.g : node;
    this.nodes.set(key, { kind, node, target });
    target.style.opacity = '0';
    return node;
  }
  has(key) { return this.nodes.has(key); }
  // A hidden <path> holding a morph target outline (one per key, rewritten per timeline build).
  morphTarget(key, d) {
    this.targets ??= new Map();
    if (!this.defs) this.defs = el('defs', {}, this.g);
    let p = this.targets.get(key);
    if (!p) { p = el('path', {}, this.defs); this.targets.set(key, p); }
    p.setAttribute('d', d);
    return p;
  }
  apply(spec) {
    for (const [key, n] of this.nodes) {
      const p = spec[key];
      if (!p) { n.target.style.opacity = '0'; continue; }
      n.target.style.opacity = String(p.o ?? 1);
      n.target.setAttribute('transform', tf(p));
      if (p.a) for (const [k, v] of Object.entries(p.a)) n.target.setAttribute(k, String(v));
      if (p.draw !== undefined) setDraw(n.target, p.draw);
      if (n.kind === 'roll') n.node.set(p.text ?? '');
      else if (p.text !== undefined) n.target.textContent = p.text;
    }
  }
  // Timeline from spec A to spec B. `plan` is a list of [patterns, {at, dur, ease, stagger, enter}].
  timeline(A, B, plan = [], { defaultAt = 0, defaultDur = 520 } = {}) {
    const tl = createTimeline({ autoplay: false });
    const counters = new Map();
    let end = 0;
    for (const [key, n] of this.nodes) {
      const a = A[key], b = B[key];
      if (!a && !b) continue;
      if (a && b && same(a, b)) continue;
      const hit = plan.findIndex(([pats]) => matches(pats, key));
      const opt = hit >= 0 ? plan[hit][1] : {};
      const idx = counters.get(hit) ?? 0;
      counters.set(hit, idx + 1);
      const at = (opt.at ?? defaultAt) + (opt.stagger ?? 0) * idx;
      const dur = opt.dur ?? defaultDur;
      const ease = opt.ease ?? 'inOutCubic';
      const t = n.target;
      // Text roll for persistent nodes; entering or leaving nodes simply carry their own text.
      if (a && b) {
        if (n.kind === 'roll' && (a.text ?? '') !== (b.text ?? '')) n.node.tween(tl, a.text ?? '', b.text ?? '', at + (opt.rollDelay ?? 0), opt.rollDur ?? Math.min(dur, 480));
        else if (n.kind === 'el' && b.text !== undefined && a.text !== b.text) t.textContent = b.text;
        const oa = a.o ?? 1, ob = b.o ?? 1;
        if (oa !== ob) tl.add(t, { opacity: [oa, ob], duration: opt.fadeDur ?? Math.min(dur, 420), ease: 'linear' }, at);
        if (tf(a) !== tf(b)) tl.add(t, { transform: [tf(a), tf(b)], duration: dur, ease }, at);
        if (opt.morph && t.tagName === 'path' && a.a?.d !== undefined && b.a?.d !== undefined && String(a.a.d) !== String(b.a.d)) {
          // Shape morph with Anime's morphTo (precision 0: point-for-point, both outlines share one structure).
          t.setAttribute('d', a.a.d);
          tl.add(t, { d: morphTo(this.morphTarget(key, b.a.d), 0), duration: dur, ease }, at);
          const { d: _d, ...rest } = b.a;
          const { d: _a, ...restA } = a.a;
          tweenAttrs(tl, t, restA, rest, at, dur, ease);
        } else tweenAttrs(tl, t, a.a, b.a, at, dur, ease);
        if ((a.draw ?? 1) !== (b.draw ?? 1)) tl.add(t, { 'stroke-dasharray': [dash(a.draw ?? 1), dash(b.draw ?? 1)], duration: dur, ease }, at);
        end = Math.max(end, at + dur);
      } else if (b) {
        // Entering: optional pop/rise/draw, then fade in.
        const enter = opt.enter ?? 'fade';
        if (n.kind === 'roll') n.node.set(b.text ?? '');
        else if (b.text !== undefined) t.textContent = b.text;
        const startA = { ...(b.a || {}), ...(opt.from?.a || {}) };
        for (const [k, v] of Object.entries(startA)) t.setAttribute(k, String(v));
        const ob = b.o ?? 1;
        tl.add(t, { opacity: [0, ob], duration: enter === 'draw' ? 160 : (opt.fadeDur ?? Math.min(dur, 420)), ease: 'linear' }, at);
        if (enter === 'pop') tl.add(t, { transform: [tf({ ...b, s: (b.s ?? 1) * 0.82 }), tf(b)], duration: dur, ease: 'outBack(1.6)' }, at);
        else if (enter === 'rise') tl.add(t, { transform: [tf({ ...b, y: (b.y ?? 0) + (opt.rise ?? 14) }), tf(b)], duration: dur, ease: 'outCubic' }, at);
        else if (enter === 'slide') tl.add(t, { transform: [tf({ ...b, x: (b.x ?? 0) + (opt.dx ?? -40), y: (b.y ?? 0) + (opt.dy ?? 0) }), tf(b)], duration: dur, ease: 'outCubic' }, at);
        else { t.setAttribute('transform', tf(b)); tl.add(t, { transform: [tf(b), tf(b)], duration: 1 }, at); }
        if (enter === 'draw') { setDraw(t, 0); tl.add(t, { 'stroke-dasharray': [dash(0), dash(b.draw ?? 1)], duration: dur, ease: opt.ease ?? 'inOutSine' }, at); }
        else if (b.draw !== undefined) setDraw(t, b.draw);
        if (opt.from && opt.from.a) tweenAttrs(tl, t, opt.from.a, b.a, at, dur, ease);
        end = Math.max(end, at + dur);
      } else {
        const oa = a.o ?? 1;
        tl.add(t, { opacity: [oa, 0], duration: opt.fadeDur ?? Math.min(dur, 360), ease: 'linear' }, at);
        end = Math.max(end, at + Math.min(dur, 360));
      }
    }
    if (end === 0) tl.add({ duration: 400 });
    return tl;
  }
}

function tweenAttrs(tl, t, aa = {}, ba = {}, at, dur, ease) {
  for (const k of Object.keys(ba || {})) {
    const va = aa?.[k], vb = ba[k];
    if (va !== undefined && String(va) === String(vb)) continue;
    if (va === undefined) tl.add(t, { [k]: [vb, vb], duration: 1 }, at);
    else tl.add(t, { [k]: [va, vb], duration: dur, ease }, at);
  }
}

function setDraw(t, f) {
  t.setAttribute('pathLength', '1');
  t.setAttribute('stroke-dasharray', dash(f));
}
const dash = (f) => `${r3(Math.max(0, Math.min(1, f)))} 2`;

function same(a, b) {
  if ((a.o ?? 1) !== (b.o ?? 1) || tf(a) !== tf(b) || (a.text ?? '') !== (b.text ?? '') || (a.draw ?? 1) !== (b.draw ?? 1)) return false;
  const ka = a.a || {}, kb = b.a || {};
  for (const k of new Set([...Object.keys(ka), ...Object.keys(kb)])) if (String(ka[k]) !== String(kb[k])) return false;
  return true;
}

// Patterns: exact key, 'prefix*', '*suffix', or '*middle*'.
function matches(pats, key) {
  for (const p of [].concat(pats)) {
    if (p === key) return true;
    const head = p.startsWith('*'), tail = p.endsWith('*');
    if (head && tail && p.length > 2 && key.includes(p.slice(1, -1))) return true;
    if (tail && !head && key.startsWith(p.slice(0, -1))) return true;
    if (head && !tail && key.endsWith(p.slice(1))) return true;
  }
  return false;
}

// Cumulative specs: each delta is merged over the previous step; `null` removes a key.
export function accumulate(deltas) {
  const out = [];
  let cur = {};
  for (const d of deltas) {
    cur = { ...cur };
    for (const [k, v] of Object.entries(d)) {
      if (v === null) delete cur[k];
      else cur[k] = cur[k] ? { ...cur[k], ...v, a: v.a ? { ...(cur[k].a || {}), ...v.a } : cur[k].a } : v;
    }
    out.push(cur);
  }
  return out;
}

// Keys of a spec matching a pattern list, for building deltas.
export function pick(spec, pats) {
  return Object.keys(spec).filter((k) => matches(pats, k));
}

export { narrMs, beatAt };
/** Soft opacity pulse on one or more SVG targets (ends at `base`, preserving committed state()). */
export function blink(tl, targets, at, { base = 1, to = 0.28, dur = 900, stagger = 0 } = {}) {
  let end = at;
  [].concat(targets).filter(Boolean).forEach((node, i) => {
    const t = at + i * stagger;
    tl.add(node, { opacity: [base, to], duration: dur * 0.42, ease: 'outQuad' }, t);
    tl.add(node, { opacity: [to, base], duration: dur * 0.58, ease: 'inOutQuad' }, t + dur * 0.42);
    end = Math.max(end, t + dur);
  });
  return end;
}
