// Guided and Expert tracks: helpers shared by the explainer scenes (inference, training and the optimizer
// chapter). It lives in optim/ because that is the scene folder these modules share.
//
// - trackOf(ctx): the current track, 'guided' (the default, for a curious beginner) or 'expert'. ctx.level is
//   the level alias: 'simple' means guided.
// - Data: data/explainer/storyboard.json (the steps of each track, in order), narration.json (the words per
//   track) and glossary.json (full names, symbols, colour tokens). loadGuide(siteCtx) loads them in the
//   browser; in Node (the build's transcript generator) NODE_GUIDE holds them, read from the source tree.
// - captionsFor(): a step's captions from its narration, numbers from the trace, key terms marked with the
//   role colours (the same classes as the visuals).
// - Hud: the "you are here" network map and the compact colour key over the stage (Guided), or the symbol
//   legend (Expert), plus the Guided "So far" recap card. It is plain DOM set by state() and play(), so the
//   stage stays a function of position.
import { resolvePointer, formatNumber } from '../core.js';

export const TRACKS = ['guided', 'expert'];
export const DEFAULT_TRACK = 'guided';

/** The current track. ctx.track wins; otherwise the level alias (simple = guided). */
export function trackOf(ctx) {
  const t = ctx?.track;
  if (t === 'guided' || t === 'expert') return t;
  return ctx?.level === 'expert' ? 'expert' : DEFAULT_TRACK;
}
/** A step without "tracks" plays in both. */
export const inTrack = (step, track) => !step?.tracks || step.tracks.includes(track);

// ---------- data ----------
const DATA_KEYS = [
  ['storyboard', 'explainer-storyboard'],
  ['narration', 'explainer-narration'],
  ['glossary', 'explainer-glossary'],
];

/** Browser: storyboard, narration and glossary through the site's bundled data context. */
export async function loadGuide(ctx, trace) {
  const read = async (key) => {
    if (ctx?.data) return ctx.data(key);
    const bundled = globalThis.KAMERTON?.data;
    if (bundled && key in bundled) return bundled[key];
    return null;
  };
  const out = { trace };
  await Promise.all(DATA_KEYS.map(async ([field, key]) => {
    try { out[field] = await read(key); } catch (err) { out[field] = null; console.warn(`explainer: ${key} not loaded (${err?.message || err})`); }
  }));
  return out;
}

/** Optional guide injection for offline/Node callers without a browser data registry. */
export let NODE_GUIDE = null;
export function setNodeGuide(guide) { NODE_GUIDE = guide; }
export const guideOr = (g) => g ?? NODE_GUIDE;

// ---------- storyboard ----------
/** The steps of one storyboard video in play order (both tracks), each with its chapter id. */
export function storySteps(guide, video) {
  const v = guide?.storyboard?.videos?.[video];
  if (!v) return null;
  return v.chapters.flatMap((c) => c.steps.map((s) => ({ ...s, chapter: c.id })));
}
export function storyChapters(guide, video) {
  const v = guide?.storyboard?.videos?.[video];
  return v ? v.chapters.map((c) => ({ id: c.id, title: c.title })) : null;
}
/** The storyboard's {id -> tracks} for one video (absent = both), or null without a storyboard. */
export function storyTracks(guide, video) {
  const steps = storySteps(guide, video);
  return steps ? Object.fromEntries(steps.map((s) => [s.id, s.tracks ?? null])) : null;
}
/** The storyboard's {id -> focus} for one video (a CSS selector of the scene elements a step is about). */
export function storyFocus(guide, video) {
  const steps = storySteps(guide, video);
  return steps ? Object.fromEntries(steps.filter((s) => s.focus).map((s) => [s.id, s.focus])) : {};
}

// ---------- bridges ----------
// Each chapter ends with a quiet bridge card (storyboard "bridge"): Guided "The same ideas, written as maths"
// leads to the chapter's Expert steps, Expert "The same ideas, in plain words" to its Guided steps.
const BRIDGE_FALLBACK = { guided: 'The same ideas, written as maths', expert: 'The same ideas, in plain words' };
/** A chapter's bridge for one track: { text, to: [step ids of the other track], track: the other track }, or null. */
export function bridgeOf(guide, videos, chapter, track) {
  for (const v of [].concat(videos)) {
    const ch = guide?.storyboard?.videos?.[v]?.chapters?.find((c) => c.id === chapter);
    const b = ch?.bridge?.[track];
    if (b && Array.isArray(b.to) && b.to.length) return { text: b.text || BRIDGE_FALLBACK[track], to: b.to.slice(), track: track === 'expert' ? 'guided' : 'expert' };
  }
  return null;
}
/**
 * The bridge to show at each step, per track: the last step of each chapter in that track carries its
 * chapter's bridge. steps: [{ id, chapter, tracks }]; videoOf(step) names the storyboard video(s) that hold
 * the step's chapter. Returns { guided: Map(id -> bridge), expert: Map(id -> bridge) }.
 */
export function bridgesFor(guide, steps, videoOf) {
  const out = {};
  for (const track of TRACKS) {
    const m = new Map();
    const seq = steps.filter((s) => inTrack(s, track));
    seq.forEach((s, i) => {
      const next = seq[i + 1];
      if (next && next.chapter === s.chapter) return;
      const b = bridgeOf(guide, videoOf(s), s.chapter, track);
      if (b) m.set(s.id, b);
    });
    out[track] = m;
  }
  return out;
}

// ---------- glossary ----------
const term = (guide, key) => guide?.glossary?.terms?.[key] ?? null;
/** Full name of a glossary term (form: name, short or plural). */
export function nameOf(guide, key, form = 'name') {
  const t = term(guide, key);
  return t ? (t[form] ?? t.name) : String(key).replace(/_/g, ' ');
}
export function symbolOf(guide, key) { return term(guide, key)?.symbol ?? nameOf(guide, key); }
export function tokenOf(guide, key) { return term(guide, key)?.token ?? 'act'; }
/** The short label of a colour token (the Guided colour key): "weights", "gradients", ... */
export function tokenLabel(guide, token) { const t = guide?.glossary?.tokens?.[token]; return t?.short ?? t?.label ?? token; }
export function meaningOf(guide, key) { return term(guide, key)?.meaning ?? ''; }
/** A label for the track: the full name in Guided, the symbol in Expert. */
export function labelOf(guide, key, track, form = 'name') { return track === 'expert' ? symbolOf(guide, key) : nameOf(guide, key, form); }

// ---------- narration -> captions ----------
const PH = /\{\{\s*(\/[^|}]*?)\s*(?:\|\s*(\d+)\s*)?\}\}/g;
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export function narrationEntry(guide, group, step, track) {
  const list = guide?.narration?.tracks?.[track]?.[group];
  return Array.isArray(list) ? list.find((e) => e.step === step) ?? null : null;
}
/** Narration text as caption HTML: numbers from the trace (tabular), the first use of each term in its colour. */
export function narrationHTML(entry, trace) {
  const nums = [];
  const raw = entry.text.replace(PH, (_, ptr, d) => { nums.push(formatNumber(resolvePointer(trace, ptr), d === undefined ? 3 : Number(d))); return `\u0000${nums.length - 1}\u0000`; });
  const spans = [];
  const terms = [...(entry.terms || [])].sort((a, b) => b.phrase.length - a.phrase.length);
  for (const t of terms) {
    let from = 0;
    for (;;) {
      const at = raw.indexOf(t.phrase, from);
      if (at < 0) break;
      const end = at + t.phrase.length;
      if (!spans.some((s) => at < s.end && end > s.at) && !raw.slice(at, end).includes('\u0000')) { spans.push({ at, end, token: t.token }); break; }
      from = at + 1;
    }
  }
  spans.sort((a, b) => a.at - b.at);
  let html = '', pos = 0;
  const lit = (s) => esc(s).replace(/\u0000(\d+)\u0000/g, (_, k) => `<span class="n">${nums[+k]}</span>`);
  for (const s of spans) { html += lit(raw.slice(pos, s.at)) + `<span class="xc xc-${s.token}">${lit(raw.slice(s.at, s.end))}</span>`; pos = s.end; }
  return html + lit(raw.slice(pos));
}
/** Captions of one step: simple = the Guided words, expert = the Expert words (each falls back to the other). */
export function captionsFor(guide, group, step) {
  const trace = guide?.trace;
  if (!trace) return null;
  const html = (track) => { const e = narrationEntry(guide, group, step, track); try { return e ? narrationHTML(e, trace) : null; } catch { return null; } };
  const g = html('guided'), x = html('expert');
  if (!g && !x) return null;
  return { simple: g ?? x, expert: x ?? g };
}

// ---------- the HUD: you-are-here map and legend ----------
const NS = 'http://www.w3.org/2000/svg';
export const MAP_PARTS = {
  inference: ['in', 'ip', 'blk', 'fn', 'op', 'out'],
  training: ['in', 'ip', 'blk', 'fn', 'op', 'out', 'loss'],
};
const PART_TERM = { in: 'input', ip: 'input_projection', blk: 'block', fn: 'rmsnorm', op: 'output_projection', out: 'prediction', loss: 'loss' };

function svgEl(tag, attrs, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  parent?.append(n);
  return n;
}

/**
 * One HUD per stage. spec = { at: [part ids], tone: 'act'|'grad'|'opt'|'loss', where: 'text', legend: [glossary keys],
 * recap: 'text', bridge: { text, to, track } }. Guided shows the map, the "where" line, colour-keyed names and the
 * chapter recap ("So far"); Expert shows only the symbol legend (hidden by CSS while the player shows its own
 * symbol key). On the last step of a chapter, both tracks show the chapter's bridge: a quiet button in the panel
 * that opens the same chapter in the other track (the player's own track switch, then a seek).
 */
export class Hud {
  constructor(ctx, guide, video) {
    const host = ctx?.svg?.parentNode;
    this.guide = guide;
    this.ctx = ctx;
    this.parts = MAP_PARTS[video] ?? MAP_PARTS.inference;
    if (!host || typeof document === 'undefined') { this.el = null; return; }
    let el = host.querySelector(':scope > .xg-hud');
    if (el && el.dataset.video !== video) { el.remove(); el = null; }
    if (!el) {
      el = document.createElement('div');
      el.className = 'xg-hud';
      el.dataset.video = video;
      const map = document.createElement('div');
      map.className = 'xg-map';
      map.setAttribute('aria-hidden', 'true');
      const W = 22, H = 13, GAP = 7, n = this.parts.length;
      const svg = svgEl('svg', { viewBox: `-2 -2 ${n * W + (n - 1) * GAP + 4} ${H + 4}`, class: 'xg-map-svg', focusable: 'false' }, map);
      this.parts.forEach((p, i) => {
        const x = i * (W + GAP);
        if (i) svgEl('path', { class: 'xg-link', d: `M${x - GAP + 1} ${H / 2}H${x - 1}` }, svg);
        const g = svgEl('g', { class: 'xg-node', 'data-part': p }, svg);
        svgEl('rect', { x, y: 0, width: W, height: H, rx: 3.5 }, g);
      });
      const where = document.createElement('div');
      where.className = 'xg-where';
      where.setAttribute('aria-hidden', 'true');
      const legend = document.createElement('ul');
      legend.className = 'xg-legend';
      legend.setAttribute('aria-hidden', 'true');
      const bridge = document.createElement('button');
      bridge.type = 'button';
      bridge.className = 'xg-bridge';
      bridge.hidden = true;
      el.append(map, where, legend, bridge);
      host.append(el);
    }
    // The bridge button acts through the player that owns this stage: the same switch as the player's own
    // links, so it keeps playing if the video was playing (failing that, a track switch and a seek).
    const bridge = el.querySelector('.xg-bridge');
    if (bridge && !bridge._wired) {
      bridge._wired = true;
      bridge.addEventListener('click', (e) => {
        e.stopPropagation();
        const b = bridge._spec, api = bridge._ctx?.player;
        if (!b || !api) return;
        if (api.followTo?.(b.track, b.to[0])) return;
        api.setTrack?.(b.track);
        api.seekSid?.(b.to[0]);
      });
    }
    if (bridge) bridge._ctx = ctx;
    // The "So far" recap is its own card in the middle of the stage, over the dimmed scene, so it never
    // hides a label the viewer is meant to read (the subtitles keep the bottom, the panel the top right).
    let card = host.querySelector(':scope > .xg-recap');
    if (!card) {
      card = document.createElement('div');
      card.className = 'xg-recap';
      card.setAttribute('aria-hidden', 'true');
      card.hidden = true;
      host.append(card);
    }
    this.el = el;
    this.map = el.querySelector('.xg-map');
    this.where = el.querySelector('.xg-where');
    this.legend = el.querySelector('.xg-legend');
    this.bridge = el.querySelector('.xg-bridge');
    this.recap = card;
  }

  set(spec, track) {
    if (!this.el) return;
    // Every field is rewritten on every call, hidden or not, so the panel is a function of the step alone
    // (seeking from anywhere leaves the same DOM).
    const s = spec || {};
    this.el.dataset.track = track;
    this.el.hidden = !spec;
    const br = spec?.bridge || null;
    if (this.bridge) {
      this.bridge._spec = br;
      this.bridge.hidden = !br;
      if (br) {
        const other = br.track === 'expert' ? 'Expert' : 'Guided';
        this.bridge.innerHTML = `<span class="xg-bridge-t">${esc(br.text)}</span><span class="xg-bridge-a" aria-hidden="true">→</span>`;
        this.bridge.setAttribute('aria-label', `${br.text}: watch this chapter in the ${other} version`);
        this.bridge.title = `Watch this chapter in the ${other} version`;
        this.el.dataset.bridge = '';
      } else {
        this.bridge.textContent = '';
        this.bridge.removeAttribute('aria-label');
        delete this.el.dataset.bridge;
      }
    }
    const at = new Set(s.at === 'all' ? this.parts : s.at || []);
    this.el.dataset.tone = s.tone || 'act';
    for (const g of this.map.querySelectorAll('.xg-node')) {
      const on = at.has(g.dataset.part);
      if (on) g.setAttribute('data-on', ''); else g.removeAttribute('data-on');
    }
    const guided = track !== 'expert';
    const first = this.parts.find((p) => at.has(p));
    const partName = at.size === this.parts.length ? 'the whole network' : first ? nameOf(this.guide, PART_TERM[first]) : '';
    this.where.innerHTML = guided && (s.where || partName)
      ? `<span class="xg-here">You are here</span><span class="xg-what">${esc(s.where || partName)}</span>`
      : '';
    const keys = (s.legend || []).filter((k) => term(this.guide, k));
    if (guided) {
      // A colour key: each colour on screen once, by its token's short label (the scene labels name the things).
      const toks = [...new Set(keys.map((k) => tokenOf(this.guide, k)))].slice(0, 3);
      this.legend.innerHTML = toks.map((t) => `<li class="xg-key xg-t-${t}"><i class="xg-dot"></i>${esc(tokenLabel(this.guide, t))}</li>`).join('');
    } else {
      this.legend.innerHTML = keys.slice(0, 4).map((k) => `<li class="xg-key xg-t-${tokenOf(this.guide, k)}"><i class="xg-dot"></i><var>${esc(symbolOf(this.guide, k))}</var>${esc(nameOf(this.guide, k))}</li>`).join('');
    }
    const recap = guided && spec && s.recap;
    this.recap.dataset.tone = s.tone || 'act';
    if (recap && s.recapMode) this.recap.dataset.mode = s.recapMode; else delete this.recap.dataset.mode;
    this.recap.innerHTML = recap ? `<span class="xg-recap-k">So far</span><span class="xg-recap-t">${esc(s.recap)}</span>` : '';
    this.recap.hidden = !recap;
  }
}

/** A <title> child gives an SVG label its full name on hover (Expert symbols). */
export function titled(el, text) {
  if (!el || !text || typeof document === 'undefined') return el;
  const t = document.createElementNS(NS, 'title');
  t.textContent = text;
  el.prepend(t);
  return el;
}
