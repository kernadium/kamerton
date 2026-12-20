// Explainer player: a small scene controller for step-by-step maths videos, with narration.
//
// One render path. The playhead is a virtual time `pos` over the whole video; every control (play, pause,
// stop, previous, next, scrub, speed, track, deep link, theme change) only moves `pos` and calls
// renderAt(pos). renderAt finds the step: inside a step's transition it applies the previous step's
// state(), builds that step's play() timeline once (paused) and seeks it; past the transition it applies
// the step's own state(). state() is instant and idempotent, so seeking backwards restores state and
// never replays numerical side effects. Anime.js only ever seeks.
//
// Timeline of one step:  t0 ── animation (anim) ──┐
//                        t0 ── narration (narr) ─────────┐ hold ┐
//                        a step lasts max(anim, narr) + hold. The narration starts with the step, so the
//                        voice leads and the visuals follow; "rest" (t0 + max(anim, narr)) is where step
//                        links land: the committed picture with its narration finished.
// Two tracks: Guided (default) and Expert. A step with `tracks: ['guided']` or `['expert']` belongs to
// that track only. ctx.track is 'guided' or 'expert'; ctx.level exposes 'simple' or 'expert' as an alias.
// The tracks teach the same ideas, paired by the storyboard: each step's compare_with names the other track's
// steps for the same moment. Switching tracks keeps the place (the first compare_with step); a quiet link under
// the controls ("See this in Expert", "Say it in plain words") goes there directly; the transcript ends each
// chapter with its bridge ("The same ideas, written as maths" / "in plain words").
// Audio (narration.js) is slaved to the playhead and starts only from a user action (Play, Next, a
// transcript click); with no manifest the player runs on subtitles alone.
import { el, html, timeline as kitTimeline, kit } from './kit.js';
import * as Cam from './camera.js';
import {
  loadNarration, resolveText, sha256Hex, htmlToNarration, buildCue, chunkCue, chunkAt, sentenceAt, measurer,
  chunkHTML, sentencesHTML, balanceBreak, Voice,
} from './narration.js';

const ICON = {
  play: '<path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z" fill="currentColor" stroke="none"/>',
  pause: '<rect x="6.5" y="5" width="4" height="14" rx="1.2" fill="currentColor" stroke="none"/><rect x="13.5" y="5" width="4" height="14" rx="1.2" fill="currentColor" stroke="none"/>',
  stop: '<rect x="6.25" y="6.25" width="11.5" height="11.5" rx="2.4" fill="currentColor" stroke="none"/>',
  prev: '<path d="M6.5 6v12"/><path d="M18 7.1v9.8a.9.9 0 0 1-1.38.76l-7.7-4.9a.9.9 0 0 1 0-1.52l7.7-4.9A.9.9 0 0 1 18 7.1z" fill="currentColor" stroke="none"/>',
  next: '<path d="M17.5 6v12"/><path d="M6 7.1v9.8a.9.9 0 0 0 1.38.76l7.7-4.9a.9.9 0 0 0 0-1.52l-7.7-4.9A.9.9 0 0 0 6 7.1z" fill="currentColor" stroke="none"/>',
  replay: '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/>',
  vol: '<path d="M4 9.6h3.1L11.5 6v12l-4.4-3.6H4z" fill="currentColor" stroke-linejoin="round"/><path d="M15.2 9.2a4 4 0 0 1 0 5.6"/><path d="M17.9 6.6a7.6 7.6 0 0 1 0 10.8"/>',
  mute: '<path d="M4 9.6h3.1L11.5 6v12l-4.4-3.6H4z" fill="currentColor" stroke-linejoin="round"/><path d="M15.5 9.5l5 5M20.5 9.5l-5 5"/>',
  cc: '<rect x="3" y="5.5" width="18" height="13" rx="3.2"/><path d="M10.6 10.3a2.1 2.1 0 1 0 0 3.4M16.6 10.3a2.1 2.1 0 1 0 0 3.4" stroke-width="1.8"/>',
  whole: '<path d="M4 9V5.5A1.5 1.5 0 0 1 5.5 4H9M15 4h3.5A1.5 1.5 0 0 1 20 5.5V9M20 15v3.5a1.5 1.5 0 0 1-1.5 1.5H15M9 20H5.5A1.5 1.5 0 0 1 4 18.5V15"/>',
  follow: '<circle cx="12" cy="12" r="3.4"/><path d="M12 3.5v3M12 17.5v3M3.5 12h3M17.5 12h3"/>',
  go: '<path d="M5 12h14"/><path d="m13 6 6 6-6 6"/>',
  fsEnter: '<path d="M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7"/>',
  fsExit: '<path d="M14 10h6M14 10V4M14 10l6-6M10 14H4M10 14v6M10 14l-6 6"/>',
};
const svgIcon = (k, cls = 'xp-ico') => `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${ICON[k]}</svg>`;
const SPEEDS = [0.5, 1, 1.5, 2];
export const TRACKS = {
  guided: { label: 'Guided', level: 'simple', hold: 800, hint: 'Guided: slower, plain words, one idea per step' },
  expert: { label: 'Expert', level: 'expert', hold: 550, hint: 'Expert: the dense version, with symbols' },
};
const SIZES = { s: 'small', m: 'medium', l: 'large' };
const KEY = { track: 'xp:track', cc: 'xp:cc', size: 'xp:cc-size', muted: 'xp:muted', volume: 'xp:volume', whole: 'xp:whole' };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode or blocked storage */ } },
};
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const EPS = 0.5; // ms: a playhead this close to a step's end counts as committed (float sums)
const ease = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
const strip = (s) => String(s || '').replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const uniq = (a) => [...new Set(a.filter((x) => x !== null && x !== undefined && x !== ''))];
const fmtTime = (ms) => { const s = Math.max(0, Math.round(ms / 1000)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
/** A step's semantic id: stable across optimizer sequences, used by the transcript and deep links. */
const sidOf = (s) => s.sid ?? s.id;
const inTrack = (s, t) => !Array.isArray(s.tracks) || !s.tracks.length || s.tracks.includes(t);
let popSeq = 0;

/** Camera path between two rectangles of one aspect (h/w, 16:9 by default): log zoom about the fixed point,
 *  pull back on long pans. */
export function cameraAt(a, b, u, aspect = 9 / 16) {
  if (!a) return b;
  const e = ease(clamp(u, 0, 1));
  const ca = { x: a.x + a.w / 2, y: a.y + a.h / 2 }, cb = { x: b.x + b.w / 2, y: b.y + b.h / 2 };
  const r = b.w / a.w;
  let w = Math.abs(Math.log(r)) < 1e-4 ? a.w : a.w * Math.pow(r, e);
  const k = Math.abs(a.w - b.w) > 1e-9 ? (a.w - w) / (a.w - b.w) : e;
  const cx = ca.x + (cb.x - ca.x) * k, cy = ca.y + (cb.y - ca.y) * k;
  const dist = Math.hypot(cb.x - ca.x, cb.y - ca.y);
  const bump = clamp(dist / Math.max(a.w, b.w) - 0.45, 0, 1.4) * 0.8;
  w *= 1 + bump * Math.sin(Math.PI * e);
  const h = w * aspect;
  return { x: cx - w / 2, y: cy - h / 2, w, h };
}

/**
 * Mount a video in a figure stage.
 * video = { id, title, chapters: [{id, title}], steps: [{ id, chapter, title, caption: {simple, expert},
 *           tracks?: ['guided'|'expert'], camera: {x, y, w, h}, state(ctx), play(ctx) => timeline,
 *           layers?: [names], hold?: ms, narrationId?: id }], setup?(ctx), reset?(ctx), hashFor?(i) }
 * opts  = { transcript, trace, provText, resolveHash, onReady, world, narration: { base } }
 */
export function mountPlayer(stage, video, siteCtx, opts = {}) {
  const reducedQ = matchMedia('(prefers-reduced-motion: reduce)');
  const world0 = opts.world || { x: 0, y: 0, w: 1600, h: 900 };
  stage.classList.add('xp-host');
  stage.innerHTML = '';

  // ---------- preferences (localStorage, each read and write inside try/catch) ----------
  const storedTrack = store.get(KEY.track);
  let track = TRACKS[storedTrack] ? storedTrack : (siteCtx?.level === 'expert' ? 'expert' : 'guided');
  let cc = store.get(KEY.cc) !== '0';
  let size = SIZES[store.get(KEY.size)] ? store.get(KEY.size) : 'm';
  let muted = store.get(KEY.muted) === '1';
  let volume = (() => { const v = parseFloat(store.get(KEY.volume)); return Number.isFinite(v) ? clamp(v, 0, 1) : 1; })();

  // ---------- DOM ----------
  const root = html('div', { class: 'xp', 'data-video': video.id, 'data-track': track, 'data-cc': cc ? 'on' : 'off', 'data-cc-size': size });
  const screen = html('div', { class: 'xp-screen', tabindex: '0', role: 'group', 'aria-roledescription': 'explainer video',
    'aria-label': `${video.title}. Space plays or pauses, the arrow keys step, Home goes to the start, End to the last step, M mutes the narration, C turns subtitles on or off, F toggles full screen.` });
  const svg = el('svg', { class: 'xp-svg', viewBox: `${world0.x} ${world0.y} ${world0.w} ${world0.h}`, preserveAspectRatio: 'xMidYMid slice', role: 'img', 'aria-label': video.title });
  const defs = el('defs', {}, svg);
  const dots = el('pattern', { id: 'xp-dots', width: 40, height: 40, patternUnits: 'userSpaceOnUse' }, defs);
  el('circle', { cx: 20, cy: 20, r: 1.7, class: 'xp-dot' }, dots);
  const hatch = el('pattern', { id: 'xp-hatch', width: 14, height: 14, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, defs);
  el('line', { x1: 0, y1: 0, x2: 0, y2: 14, class: 'xp-hatch-line' }, hatch);
  const glow = el('filter', { id: 'xp-glow', x: '-50%', y: '-50%', width: '200%', height: '200%' }, defs);
  el('feGaussianBlur', { stdDeviation: 6, result: 'b' }, glow);
  const fm = el('feMerge', {}, glow); el('feMergeNode', { in: 'b' }, fm); el('feMergeNode', { in: 'SourceGraphic' }, fm);
  const bg = el('g', { class: 'xp-bg' }, svg);
  el('rect', { x: -40000, y: -40000, width: 80000, height: 80000, fill: 'url(#xp-dots)', class: 'xp-bg-grid' }, bg);
  const worldG = el('g', { class: 'xp-world' }, svg);
  const vignette = html('div', { class: 'xp-vignette', 'aria-hidden': 'true' });
  const chip = html('div', { class: 'xp-chip', 'aria-hidden': 'true' });
  const badge = html('div', { class: 'xp-badge', 'aria-hidden': 'true', hidden: true });
  const loading = html('div', { class: 'xp-loading', 'aria-hidden': 'true', hidden: true }, html('span', { class: 'xp-spin' }), 'Loading narration');
  // The cover: the start card (title, length, Play) and the end card (Replay, the other track).
  const cover = html('div', { class: 'xp-cover' });
  const coverEyebrow = html('div', { class: 'xp-cover-eyebrow', 'aria-hidden': 'true' });
  const coverTitle = html('div', { class: 'xp-cover-title', 'aria-hidden': 'true' });
  const big = html('button', { class: 'xp-big', type: 'button', 'aria-label': 'Play' });
  big.innerHTML = svgIcon('play', 'xp-big-ico');
  const coverMeta = html('div', { class: 'xp-cover-meta', 'aria-hidden': 'true' });
  const coverAlt = html('button', { class: 'xp-cover-alt', type: 'button' });
  cover.append(coverEyebrow, coverTitle, big, coverMeta, coverAlt);
  screen.append(svg, vignette, chip, badge, loading, cover);
  // Subtitles: a lower third over the stage (docked under it on narrow screens). A zero-height sibling
  // right after the screen holds the box, so .xp-screen stays a direct child of .xp (figures insert
  // their own controls before it). Screen readers get only its key terms (buttons with definitions);
  // the words themselves are read once, in the transcript.
  const sub = html('div', { class: 'xp-sub', role: 'group', 'aria-label': 'Key terms in the subtitle', 'data-sub': 'off', 'aria-hidden': 'true' });
  const subBox = html('div', { class: 'xp-sub-box' });
  sub.append(subBox);

  const scrub = html('div', { class: 'xp-scrub', role: 'slider', tabindex: '0', 'aria-label': 'Video position (steps)', 'aria-valuemin': '1' });
  const trackEl = html('div', { class: 'xp-track' });
  const head = html('div', { class: 'xp-head', 'aria-hidden': 'true' });
  const tip = html('div', { class: 'xp-tip', 'aria-hidden': 'true', hidden: true });
  const chapLabels = html('div', { class: 'xp-chapters', 'aria-hidden': 'true' });
  scrub.append(trackEl, head, tip, chapLabels);

  const bar = html('div', { class: 'xp-controls' });
  const btn = (k, label, cls = '') => { const b = html('button', { type: 'button', class: `xp-btn ${cls}`, 'aria-label': label, title: label }); b.innerHTML = svgIcon(k); return b; };
  const bStop = btn('stop', 'Stop: back to the start', 'xp-btn-stop');
  const bPrev = btn('prev', 'Previous step (Left arrow)');
  const bPlay = btn('play', 'Play (Space)', 'xp-btn-play');
  const bNext = btn('next', 'Next step (Right arrow)');
  const posText = html('div', { class: 'xp-pos', 'aria-hidden': 'true' });
  const timeText = html('div', { class: 'xp-time', 'aria-hidden': 'true' });
  const spacer = html('div', { class: 'xp-spacer' });
  const extra = html('div', { class: 'xp-extra' });
  const audioGroup = html('div', { class: 'xp-audio', hidden: true });
  const bMute = btn('vol', 'Mute narration (M)', 'xp-btn-mute');
  const vol = html('input', { type: 'range', class: 'xp-vol', min: '0', max: '1', step: '0.05', 'aria-label': 'Narration volume' });
  audioGroup.append(bMute, vol);
  const bCC = btn('cc', 'Subtitles (C)', 'xp-btn-cc');
  const bSize = html('button', { type: 'button', class: 'xp-btn xp-size' });
  bSize.innerHTML = '<span class="xp-aa" aria-hidden="true">A<span>A</span></span>';
  const bSpeed = html('button', { type: 'button', class: 'xp-btn xp-speed', 'aria-label': 'Playback speed 1×. Click to change.', title: 'Playback speed' }, '1×');
  const trackSw = html('div', { class: 'xp-trackset', role: 'radiogroup', 'aria-label': 'Version of the video' });
  const trackThumb = html('span', { class: 'xp-trackset-thumb', 'aria-hidden': 'true' });
  const trackBtns = Object.entries(TRACKS).map(([v, t]) => html('button', { type: 'button', role: 'radio', 'data-track': v, class: 'xp-trk', 'aria-checked': 'false', title: t.hint }, t.label));
  trackSw.append(trackThumb, ...trackBtns);
  // Narrow stages only: the follow camera or the whole scene.
  const bWhole = btn('whole', 'Show the whole scene', 'xp-btn-whole');
  bWhole.hidden = true;
  const bFull = btn('fsEnter', 'Full screen (F)', 'xp-btn-full');
  bFull.hidden = true;
  const right = html('div', { class: 'xp-right' });
  right.append(extra, audioGroup, bWhole, bCC, bSize, bSpeed, trackSw, bFull);
  bar.append(bStop, bPrev, bPlay, bNext, posText, timeText, spacer, right);

  // The step panel: where we are, the step's text with the current sentence lit, provenance, credits.
  const capBox = html('div', { class: 'xp-caption' });
  // Eyebrow and title repeat what the scrubber (aria-valuetext) and the step announcement say: hidden from
  // screen readers so nothing is read twice.
  const capEyebrow = html('div', { class: 'xp-cap-eyebrow', 'aria-hidden': 'true' });
  // The quiet link to the same moment in the other track ("See this in Expert", "Say it in plain words"),
  // at the end of the panel's first line: under the controls, clear of the subtitles and the buttons.
  const capCmp = html('button', { type: 'button', class: 'xp-cmp', hidden: true });
  const capHead = html('div', { class: 'xp-cap-head' });
  capHead.append(capEyebrow, capCmp);
  const capTitle = html('div', { class: 'xp-cap-title', 'aria-hidden': 'true' });
  const capText = html('div', { class: 'xp-cap-text', role: 'group', 'aria-label': 'Key terms in this step' });
  const capSyms = html('div', { class: 'xp-cap-syms', hidden: true });
  const prov = html('div', { class: 'xp-prov', 'aria-hidden': 'true' });
  const credit = html('div', { class: 'xp-credit', hidden: true });
  const capFoot = html('div', { class: 'xp-cap-foot' });
  capFoot.append(prov, credit);
  capBox.append(capHead, capTitle, capText, capSyms, capFoot);
  const live = html('div', { class: 'xp-sr', 'aria-live': 'polite', 'aria-atomic': 'true' });
  const notice = html('div', { class: 'xp-notice', hidden: true });
  root.append(screen, sub, scrub, bar, capBox, notice, live);
  stage.append(root);

  let provDefault = opts.provText || '';
  // Test controls only (api.debug.without): each name removes one feature, so a test can show that its check
  // fails without it. Nothing in the page sets these.
  const disabled = new Set();

  // ---------- context passed to steps ----------
  const layerMap = new Map();
  const ownLayers = new Set();
  const layers = new Proxy({}, {
    get(_, name) {
      if (typeof name !== 'string') return undefined;
      let g = layerMap.get(name);
      if (!g) { g = el('g', { class: `xp-layer xp-layer-${name}`, 'data-layer': name }, worldG); layerMap.set(name, g); }
      return g;
    },
  });
  let camKeys = [];
  let camVirt = null;
  let badges = [];
  let stepNarrMs = 0;
  const ctx = {
    svg, layers, kit, root: worldG, player: null,
    trace: opts.trace, model: opts.model,
    /** 'guided' or 'expert' (the player's track switch). */
    get track() { return track; },
    /** Level alias: 'simple' (guided) or 'expert'. */
    get level() { return TRACKS[track].level; },
    get theme() { return siteCtx?.theme || 'dark'; },
    get reducedMotion() { return reducedQ.matches; },
    /** Narration duration (ms) of the step currently being built or played (0 when unknown). */
    get narrMs() { return stepNarrMs; },
    /** Register a camera move inside a play() timeline (numeric times only). */
    camera(at, to, dur = 1000) { camKeys.push({ t0: at, t1: at + dur, from: camVirt, to }); camVirt = to; return at + dur; },
    /** Show a short on-screen badge during a time range of the current step (e.g. "fast-forward"). */
    badge(at, dur, text) { badges.push({ t0: at, t1: at + dur, text }); return at + dur; },
    notice(text) { notice.textContent = text || ''; notice.hidden = !text; },
  };

  // ---------- term definitions & fullscreen ----------
  const isFullscreen = () => (document.fullscreenElement || document.webkitFullscreenElement || null) === root;
  const fsSupported = () => Boolean(
    (document.fullscreenEnabled || document.webkitFullscreenEnabled)
    && (typeof root.requestFullscreen === 'function' || typeof root.webkitRequestFullscreen === 'function'),
  );
  const TERM = '.xp-term[role="button"], .xp-symkey[data-term-id]';
  const termPop = html('div', { class: 'term-pop xp-termpop', role: 'tooltip', id: `xp-termpop-${++popSeq}`, hidden: true });
  document.body.append(termPop);
  function syncTermPopHost() {
    const host = isFullscreen() ? root : document.body;
    if (host && termPop.parentNode !== host) host.append(termPop);
  }
  let popFor = null, popHideT = 0, popCloseT = 0, lastPointer = 'mouse', tapOpens = false, openedByFocus = false;
  function showTerm(el) {
    syncTermPopHost();
    const g = narr?.term(el.dataset.termId) || null;
    const name = g?.name || el.textContent.replace(/\s+/g, ' ').trim();
    const head = html('strong', {}, name);
    if (track === 'expert' && g?.symbol) head.append(html('span', { class: 'xp-termpop-sym' }, g.symbol));
    termPop.replaceChildren(head, html('div', {}, g?.meaning || el.dataset.termTip || ''));
    cancelHide(); clearTimeout(popCloseT);
    termPop.hidden = false;
    termPop.style.left = '12px';
    termPop.style.top = '8px';
    const vw = typeof innerWidth === 'number' && innerWidth > 0 ? innerWidth : 1024;
    const vh = typeof innerHeight === 'number' && innerHeight > 0 ? innerHeight : 768;
    const r = el.getBoundingClientRect();
    const w = termPop.offsetWidth || Math.min(340, vw - 24);
    const h = termPop.offsetHeight || 0;
    const left = clamp(r.left, 12, Math.max(12, vw - w - 12));
    const below = r.bottom + 8;
    const top = below + h > vh - 8 ? clamp(r.top - h - 8, 8, Math.max(8, vh - h - 8)) : clamp(below, 8, Math.max(8, vh - h - 8));
    termPop.style.left = `${Math.round(left)}px`;
    termPop.style.top = `${Math.round(top)}px`;
    void termPop.offsetWidth; // start the opening transition from the closed style
    termPop.classList.add('is-open');
    if (popFor && popFor !== el) popFor.removeAttribute('aria-describedby');
    popFor = el;
    el.setAttribute('aria-describedby', termPop.id);
  }
  function hideTerm() {
    cancelHide();
    if (!popFor) return;
    termPop.classList.remove('is-open');
    popFor.removeAttribute('aria-describedby');
    popFor = null;
    clearTimeout(popCloseT);
    popCloseT = setTimeout(() => { if (!popFor) termPop.hidden = true; }, 200);
  }
  function cancelHide() { clearTimeout(popHideT); popHideT = 0; }
  function scheduleHide() { cancelHide(); popHideT = setTimeout(hideTerm, 300); }
  termPop.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') cancelHide(); });
  termPop.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') scheduleHide(); });
  function wireTerms(host) {
    const term = (e) => e.target.closest?.(TERM) || null;
    host.addEventListener('pointerover', (e) => { const el = term(e); if (el && e.pointerType === 'mouse') { cancelHide(); if (popFor !== el) showTerm(el); } });
    host.addEventListener('pointerout', (e) => { const el = term(e); if (el && e.pointerType === 'mouse' && !el.contains(e.relatedTarget)) scheduleHide(); });
    host.addEventListener('pointerdown', (e) => { const el = term(e); if (el) { lastPointer = e.pointerType; tapOpens = popFor !== el; openedByFocus = false; } });
    host.addEventListener('focusin', (e) => { const el = term(e); if (el && el.matches(':focus-visible')) { showTerm(el); openedByFocus = true; } });
    host.addEventListener('focusout', (e) => { const el = term(e); if (el && popFor === el && (openedByFocus || lastPointer !== 'mouse')) { openedByFocus = false; hideTerm(); } });
    host.addEventListener('click', (e) => {
      const el = term(e);
      if (!el) return;
      if (e.detail === 0) { if (popFor === el) hideTerm(); else showTerm(el); return; } // keyboard
      if (lastPointer === 'mouse') { if (popFor !== el) showTerm(el); return; } // hover already opened it
      if (tapOpens) showTerm(el); else hideTerm(); // first tap opens, the next tap closes
    });
    host.addEventListener('keydown', (e) => {
      const el = term(e);
      if (!el) return;
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); if (popFor === el) hideTerm(); else showTerm(el); }
      else if (e.key === 'Escape' && popFor) { e.preventDefault(); hideTerm(); }
    });
  }
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && popFor) hideTerm(); });
  addEventListener('scroll', () => { if (popFor) hideTerm(); if (!tip.hidden) tip.hidden = true; }, { passive: true });
  /** Terms inside the player are focusable while paused (the subtitles move while playing). */
  function syncTermFocus() {
    const ti = playing ? -1 : 0;
    for (const el of root.querySelectorAll(TERM)) if (el.tabIndex !== ti) el.tabIndex = ti;
    if (playing && root.contains(document.activeElement) && document.activeElement.matches(TERM)) screen.focus({ preventScroll: true });
  }
  /** Re-render inside `box` without losing the keyboard: focus that was in it moves to the stage. */
  function keepFocus(box, fn) {
    const had = box.contains(document.activeElement);
    if (popFor && box.contains(popFor)) hideTerm();
    fn();
    if (had && !box.contains(document.activeElement)) screen.focus({ preventScroll: true });
  }

  // ---------- video model ----------
  let fullVideo = video; // every step of every track; `steps` is the current track's list
  let steps = [];
  let chapters = [];
  let animMs = [];
  let layout = [];
  let total = 1;
  function stepLayers(s) { return s.layers || null; }

  // Dry run: build every timeline once from its true starting state, to know its length and to
  // catch a broken step before anyone presses play.
  function measureAnims() {
    animMs = [];
    for (let i = 0; i < steps.length; i++) {
      let anim = 0;
      try {
        callState(i - 1);
        camKeys = []; badges = [];
        camVirt = camOf(i - 1) || steps[i].camera;
        stepNarrMs = Math.ceil(cues[i]?.cue.dur || 0);
        const tl = steps[i].play?.(ctx) || kitTimeline();
        anim = Math.max(tl.duration || 0, ...camKeys.map((k) => k.t1), steps[i].camera && camOf(i - 1) && !camKeys.some((k) => k.t0 === 0) ? camDur(i) : 0);
        tl.cancel?.();
      } catch (err) {
        console.error(`explainer ${video.id}: step ${steps[i].id} play() failed`, err);
        anim = 0;
      } finally {
        stepNarrMs = 0;
      }
      animMs.push(Math.max(anim, 1));
    }
  }

  function install(v, keepId, { at = 'rest' } = {}) {
    dispose();
    clearPan();
    video = v;
    fullVideo = v;
    steps = v.steps.filter((s) => inTrack(s, track));
    if (!steps.length) steps = v.steps.slice(); // a video without steps for this track shows them all
    chapters = v.chapters;
    ownLayers.clear();
    for (const s of steps) for (const n of s.layers || []) ownLayers.add(n);
    buildCues();
    measureAnims();
    relayout();
    committed = null;
    shownStep = -1; textKey = ''; subKey = ''; capKey = ''; symsKey = '';
    root.dataset.track = track;
    renderTranscript();
    const j = keepId ? steps.findIndex((s) => s.id === keepId || sidOf(s) === keepId) : -1;
    if (j >= 0) { if (at === 'start') goStart(j); else seekStep(j); }
    else if (keepId && at !== 'zero') seekStep(0);
    else { pause(); ended = false; renderAt(0, { announce: false }); }
  }

  function camOf(i) { return i >= 0 ? steps[i]?.camera || null : null; }
  function camDur(i) { return steps[i].cameraDur ?? 1300; }

  // ---------- narration: text, cues and step lengths ----------
  let narr = null; // NarrationData once loaded
  let trace = opts.trace || null;
  const textSha = new Map(); // "track/video/step" → sha256 of the resolved narration text
  const problems = [];
  let cues = []; // per step: { cue, clip, source }
  const cueCache = new Map();
  // A step names its narration group in `narration` (narration.json: 'inference', 'training',
  // 'optim.<optimizer>', 'optim.race'); otherwise the video id, then the page's optimizer groups.
  const videoKeys = (s) => uniq([typeof s.narration === 'string' ? s.narration : null, s.narrationVideo, fullVideo.narrationId, fullVideo.id,
    fullVideo.sequence ? `optim.${fullVideo.sequence}` : null, s.chapter === 'race' ? 'optim.race' : null]);
  const stepKeys = (s) => uniq([s.narrationId, s.storyboardId, sidOf(s), s.id, `${fullVideo.id}.${s.id}`]);
  function captionOf(s) { const c = s.caption || {}; return c[track] ?? c[TRACKS[track].level] ?? c.simple ?? c.expert ?? ''; }

  // ---------- the two tracks side by side (storyboard compare_with and chapter bridges) ----------
  const otherTrack = (t) => (t === 'expert' ? 'guided' : 'expert');
  /** The other track's steps that teach the same moment as s (storyboard compare_with, the main one first). */
  function compareOf(s) {
    const own = s?.compareWith ?? s?.compare_with;
    if (Array.isArray(own) && own.length) return own;
    return s ? narr?.compareOf?.(videoKeys(s), s.id) || null : null;
  }
  const stepIn = (id, t) => fullVideo.steps.find((x) => (x.id === id || sidOf(x) === id) && inTrack(x, t)) || null;
  const numberIn = (m, t) => fullVideo.steps.filter((x) => inTrack(x, t)).indexOf(m) + 1;
  /** Step s's match in track t: the first compare_with step that t plays, or null. */
  function matchOf(s, t) {
    for (const id of compareOf(s) || []) { const m = stepIn(id, t); if (m) return m; }
    return null;
  }
  /** Where a switch to track t lands from step s: its match; else s itself when t plays it; else the nearest
   *  step after it (then before it) that t plays. Never back to the start, unless that is the match. */
  function landingIn(s, t) {
    if (!s) return null;
    if (disabled.has('keep-place')) return inTrack(s, t) ? s : null; // control: direct track switch without place preservation
    const m = matchOf(s, t);
    if (m) return m;
    if (inTrack(s, t)) return s;
    const all = fullVideo.steps, k = all.indexOf(s);
    for (let j = k + 1; j < all.length; j++) if (inTrack(all[j], t)) return all[j];
    for (let j = k - 1; j >= 0; j--) if (inTrack(all[j], t)) return all[j];
    return null;
  }
  /** The bridge that ends chapter chId in the current track (its last step is `last`): { text, to, track }. */
  function bridgeAt(chId, last) {
    if (disabled.has('bridges') || !last) return null;
    const b = narr?.bridgeOf?.(videoKeys(last), chId, track);
    return b && stepIn(b.to[0], b.track) ? b : null;
  }
  function cueOf(s) {
    const key = `${track}|${fullVideo.id}|${fullVideo.sequence || ''}|${s.id}|${narr ? 1 : 0}`;
    if (cueCache.has(key)) return cueCache.get(key);
    const vk = videoKeys(s), sk = stepKeys(s);
    const entry = narr?.entry(track, vk, sk) || null;
    let text, terms, source;
    if (entry) { text = resolveText(entry.text, trace, problems); terms = entry.terms; source = 'narration'; }
    else { ({ text, terms } = htmlToNarration(captionOf(s))); source = 'caption'; }
    let clip = narr?.hasAudio ? narr.clip(track, vk, sk) : null;
    // The voice must say what the subtitles show: a clip whose text hash does not match the text shown
    // (audio not yet rendered again after a wording change) is not played; the step runs on subtitles.
    const want = entry ? textSha.get(`${track}/${entry.video}/${entry.step}`) : null;
    if (clip && clip.textSha256 && want && clip.textSha256 !== want) { problems.push(`stale audio ${clip.key}`); clip = null; }
    const info = { cue: buildCue({ text, terms, data: narr, clip, key: s.id, videos: uniq([entry?.video, ...vk]), symbols: source === 'caption' }), clip, source, entryKey: entry ? `${track}/${entry.video}/${entry.step}` : null };
    cueCache.set(key, info);
    return info;
  }
  function buildCues() { cues = steps.map((s) => cueOf(s)); }

  function relayout() {
    layout = [];
    let t = 0;
    for (let i = 0; i < steps.length; i++) {
      const anim = animMs[i] ?? 1;
      const narrMs = Math.ceil(cues[i]?.cue.dur || 0);
      const body = Math.max(anim, narrMs);
      // hold_ms (storyboard) marks a key result to dwell on; other steps get the track's short breath.
      const s = steps[i];
      const hold = Number.isFinite(s.hold) ? s.hold : Number.isFinite(s.hold_ms) ? s.hold_ms : Number.isFinite(s.holdMs) ? s.holdMs : TRACKS[track].hold;
      layout.push({ t0: t, anim, narr: narrMs, body, hold, span: body + hold });
      t += body + hold;
    }
    total = Math.max(1, t);
    buildScrubber();
    scrub.setAttribute('aria-valuemax', String(steps.length));
  }

  // ---------- layers and state ----------
  function setLayersFor(i) {
    const own = i >= 0 ? stepLayers(steps[i]) : [];
    const hidden = [];
    for (const [name, g] of layerMap) {
      const visible = i < 0 ? false : own ? own.includes(name) : !ownLayers.has(name);
      g.style.display = visible ? '' : 'none';
      g.style.opacity = '';
      if (!visible) hidden.push(name);
    }
    return hidden;
  }
  // A hidden layer is put in a fixed rest state, so nothing on the stage depends on how we got here:
  // the video's own layers are reset to "before the first step" (video.reset), any other layer to the
  // state of the first step that uses it.
  const ownLayer = (name) => (stepLayers(steps[0]) || []).includes(name);
  function restLayer(name) {
    try {
      if (ownLayer(name)) video.reset?.(ctx);
      else layerMap.get(name).textContent = ''; // a foreign layer rests empty
    } catch (err) { console.error(`explainer ${video.id}: rest state of layer ${name} failed`, err); }
  }
  let stateDirty = true;
  function callState(i) {
    for (const name of setLayersFor(i)) restLayer(name);
    // A foreign layer (scenes this video does not reset itself) is rebuilt by its steps on every
    // state, so it never carries over anything from an earlier position.
    if (i >= 0) for (const name of stepLayers(steps[i]) || []) if (!ownLayer(name) && layerMap.has(name)) layerMap.get(name).textContent = '';
    if (i >= 0) {
      try { steps[i].state(ctx); } catch (err) { console.error(`explainer ${video.id}: step ${steps[i].id} state() failed`, err); }
    }
  }

  // ---------- render at position ----------
  let active = null; // { i, tl, len }
  let committed = null;
  let pos = 0;
  function dispose() { if (active) { try { active.tl.cancel(); } catch { /* already gone */ } active = null; } }
  function locate(p) {
    let i = 0;
    while (i + 1 < layout.length && p >= layout[i + 1].t0) i++;
    return { i, local: p - (layout[i]?.t0 ?? 0) };
  }
  function ensureTimeline(i) {
    if (active && active.i === i) return active;
    dispose();
    callState(i - 1);
    camKeys = []; badges = [];
    const from = camOf(i - 1);
    camVirt = from || steps[i].camera;
    let tl;
    stepNarrMs = Math.ceil(cues[i]?.cue.dur || 0);
    try { tl = steps[i].play?.(ctx) || kitTimeline(); } catch (err) { console.error(err); tl = kitTimeline(); } finally { stepNarrMs = 0; }
    if (from && steps[i].camera && !camKeys.some((k) => k.t0 === 0)) camKeys.unshift({ t0: 0, t1: camDur(i), from, to: steps[i].camera });
    // Layers that this step does not use fade out at its start; the ones it uses become visible.
    const own = stepLayers(steps[i]);
    for (const [name, g] of layerMap) {
      const needed = own ? own.includes(name) : !ownLayers.has(name);
      if (needed) { g.style.display = ''; continue; }
      // Leaving layers stay while the camera starts to glide away, then fade (no empty frame).
      if (g.style.display !== 'none') tl.add(g, { opacity: [1, 0], duration: Math.min(900, camDur(i) * 0.6), ease: 'inQuad' }, Math.min(300, camDur(i) * 0.2));
    }
    const len = Math.max(tl.duration || 0, ...camKeys.map((k) => k.t1), 1);
    active = { i, tl, len, cams: camKeys, badges, lastT: undefined };
    committed = null;
    return active;
  }
  function applyCamera(c) { if (c) svg.setAttribute('viewBox', `${c.x} ${c.y} ${c.w} ${c.h}`); }
  function camFromKeys(keys, t, fallback) {
    let c = fallback;
    for (const k of keys) {
      if (t < k.t0) break;
      c = t >= k.t1 ? k.to : cameraAt(k.from || fallback, k.to, (t - k.t0) / (k.t1 - k.t0));
    }
    return c;
  }
  // ---------- the follow camera (narrow stages) ----------
  // Below Cam.FOLLOW_BELOW px the stage is 4:3 and the camera frames each step's focus at a readable scale
  // (camera.js). The frames come from a plan measured on the committed state of every step, so the camera
  // stays a pure function of the playhead; wider stages keep the desktop composition untouched.
  let camMode = 'scene';
  let wholeView = store.get(KEY.whole) === '1';
  let plan = null;
  let panOff = null; // { i, dx, dy }: a drag, kept until the playhead leaves step i or a seek
  const TITLES = '.xs-title, .xi-hero, .xt-hero, .o-title';
  const SHAPES = new Set(['path', 'rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'image', 'use']);
  const narrowNow = () => (screen.getBoundingClientRect().width || root.getBoundingClientRect().width) < Cam.FOLLOW_BELOW;
  function paintCamMode() {
    root.dataset.cam = camMode === 'scene' ? 'scene' : wholeView ? 'whole' : 'follow';
    bWhole.hidden = camMode === 'scene';
    bWhole.setAttribute('aria-pressed', String(wholeView));
    bWhole.setAttribute('aria-label', wholeView ? 'Follow the action' : 'Show the whole scene');
    bWhole.title = wholeView ? 'Follow the action at a readable size' : 'Show the whole scene';
    bWhole.innerHTML = svgIcon(wholeView ? 'follow' : 'whole');
  }
  function updateCamMode() {
    const m = narrowNow() ? 'follow' : 'scene';
    if (m !== camMode) { camMode = m; plan = null; panOff = null; }
    paintCamMode();
  }
  function clearPan() { panOff = null; }
  function setWhole(on) {
    wholeView = on;
    store.set(KEY.whole, on ? '1' : '0');
    clearPan();
    paintCamMode();
    if (layout.length) renderAt(pos, { announce: false });
  }
  /** The desktop camera at a position: the step's own once committed, its camera keys during the transition. */
  function deskView(i, t, a) {
    return t === null ? steps[i].camera || camOf(i - 1) || world0 : camFromKeys(a.cams, t, camOf(i - 1) || steps[i].camera);
  }
  /** The camera to show: the desktop one on wide stages; on narrow ones the planned frame of the step (the
   *  whole scene at the very start, or when the viewer asks for it), panned from the previous step's frame
   *  in the time the desktop camera takes to move, or 900 ms; a drag offsets it until the step changes. */
  function viewAt(i, t, a) {
    if (camMode === 'scene' || !plan) return deskView(i, t, a);
    const asp = plan.aspect;
    if (wholeView) return Cam.toAspect(deskView(i, t, a), asp);
    if (pos <= EPS) return plan.whole[0];
    let cam = plan.cams[i];
    if (t !== null) {
      const from = i > 0 ? plan.cams[i - 1] : plan.whole[0];
      const glide = a.cams.length ? Math.max(...a.cams.map((k) => k.t1)) : 900;
      cam = cameraAt(from, plan.cams[i], clamp(t / Math.min(a.len, Math.max(300, glide)), 0, 1), asp);
    }
    if (panOff && panOff.i === i) cam = Cam.panned(cam, panOff.dx, panOff.dy, plan.bounds[i]);
    return cam;
  }
  let fontEpoch = 0; // counts font loads that finished after a plan measured while fonts were loading
  document.fonts?.addEventListener?.('loadingdone', () => {
    // Only a provisional plan is measured again. A font that arrives later for other text on the page leaves
    // a final plan alone, so the camera never jumps while someone watches or seeks.
    if (!plan?.pending) return;
    fontEpoch++;
    if (camMode === 'follow' && layout.length) renderAt(pos, { announce: false });
  });
  function planKey() {
    const r = screen.getBoundingClientRect();
    return [track, fullVideo.id, fullVideo.sequence || '', steps.length, steps.map((s) => s.id).join(','), Math.round(r.width), Math.round(r.height), fontEpoch].join('|');
  }
  function ensurePlan() {
    if (camMode !== 'follow' || !steps.length) return;
    const key = planKey();
    if (plan && plan.key === key) return;
    plan = buildPlan(key);
    // Laying out every step can start loading a font the scenes use (italic, monospace): until it arrives the
    // plan is provisional, and it is measured again when loading is done.
    plan.pending = document.fonts?.status === 'loading';
    dispose(); committed = null; stateDirty = true; // the plan rendered every state: render this one afresh
  }
  /** Measure the committed state on screen, the viewBox set to W (the stage's aspect): visible texts with
   *  their smallest font size, every visible graphic's box and look (to see what a step changes), and the
   *  overlays that may hide labels (the you-are-here panel), all in world units. */
  function measureState(W, sr) {
    const k = sr.width / W.w;
    const toWorld = (r) => ({ x0: W.x + (r.left - sr.left) / k, y0: W.y + (r.top - sr.top) / k, x1: W.x + (r.right - sr.left) / k, y1: W.y + (r.bottom - sr.top) / k });
    const grid = W.w / 500;
    const q = (v) => Math.round(v / grid);
    // sig: each visible item's look by node, and by its place in the tree (`byPath`), since some scenes draw
    // every state afresh with new nodes: a step's changes are found against the same node, or else the same place.
    const texts = [], sig = new Map(), rects = new Map(), kinds = new Map(), paths = new Map(), byPath = new Map();
    let content = null;
    const keep = (node, path, entry) => { sig.set(node, entry); paths.set(node, path); byPath.set(path, entry); };
    const look = (node, o, extra, path) => {
      const r = node.getBoundingClientRect();
      if (r.width <= 0 && r.height <= 0) return null;
      const w = toWorld(r);
      rects.set(node, w);
      kinds.set(node, node.localName === 'text' ? 'text' : 'shape');
      keep(node, path, { g: `${q(w.x0)},${q(w.y0)},${q(w.x1)},${q(w.y1)}|${extra}`, o });
      return w;
    };
    const walk = (node, acc, at) => {
      let n = 0;
      for (const ch of node.children) {
        const path = `${at}/${n++}${ch.localName}`;
        const cs = getComputedStyle(ch);
        if (cs.display === 'none' || cs.visibility === 'hidden') continue;
        const op = parseFloat(cs.opacity);
        const o = acc * (Number.isFinite(op) ? op : 1);
        if (o <= 0.05) continue;
        const tag = ch.localName;
        if (tag === 'text') {
          const text = (ch.textContent || '').trim();
          const w = text && look(ch, o, text, path);
          if (!w) continue;
          let fs = parseFloat(cs.fontSize);
          for (const ts of ch.querySelectorAll('tspan')) if ((ts.textContent || '').trim()) fs = Math.min(fs, parseFloat(getComputedStyle(ts).fontSize));
          const m = ch.getScreenCTM();
          texts.push({ ...w, f: (fs * (m ? Math.hypot(m.a, m.b) : 1)) / k, title: ch.matches(TITLES), s: text });
          content = Cam.union(content, w);
        } else if (tag === 'foreignObject') {
          const m = ch.getScreenCTM();
          const sc = m ? Math.hypot(m.a, m.b) : 1;
          let j = 0;
          for (const div of ch.querySelectorAll('.xk-formula')) {
            const dpath = `${path}/f${j++}`;
            const text = (div.textContent || '').trim();
            if (!text) continue;
            const rg = document.createRange();
            rg.selectNodeContents(div);
            const r = rg.getBoundingClientRect();
            if (r.width <= 0) continue;
            let fs = Infinity;
            for (const e of [div, ...div.querySelectorAll('*')]) if ([...e.childNodes].some((n) => n.nodeType === 3 && n.nodeValue.trim())) fs = Math.min(fs, parseFloat(getComputedStyle(e).fontSize));
            const w = toWorld(r);
            texts.push({ ...w, f: (fs * sc) / k, title: false, s: text });
            content = Cam.union(content, w);
            keep(div, dpath, { g: `${q(w.x0)},${q(w.y0)},${q(w.x1)},${q(w.y1)}|${text}`, o });
            rects.set(div, w);
            kinds.set(div, 'text');
          }
        } else if (SHAPES.has(tag)) {
          const w = look(ch, o, tag === 'path' ? String((ch.getAttribute('d') || '').length) : '', path);
          if (w) content = Cam.union(content, w);
        } else if (ch.children.length) walk(ch, o, path);
      }
    };
    walk(worldG, 1, '');
    // Overlays inside the stage that labels must not sit under (shown at settled frames, cover or not).
    const blocks = [];
    for (const ov of screen.querySelectorAll('.xg-hud')) {
      if (ov.hidden || getComputedStyle(ov).display === 'none') continue;
      const r = ov.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) blocks.push({ x0: (r.left - sr.left - 4) / sr.width, y0: (r.top - sr.top - 4) / sr.height, x1: (r.right - sr.left + 4) / sr.width, y1: (r.bottom - sr.top + 4) / sr.height });
    }
    // Cards: shapes that box a label (a cell, a chip, a small matrix), not a panel behind many.
    const cards = [];
    for (const [node, r] of rects) {
      if (kinds.get(node) !== 'shape') continue;
      const a = (r.x1 - r.x0) * (r.y1 - r.y0);
      if (a > 0 && texts.some((t) => { const cx = (t.x0 + t.x1) / 2, cy = (t.y0 + t.y1) / 2; return cx > r.x0 && cx < r.x1 && cy > r.y0 && cy < r.y1 && a <= 25 * (t.x1 - t.x0) * (t.y1 - t.y0); })) cards.push(r);
    }
    return { texts, sig, rects, kinds, content, blocks, paths, byPath, cards };
  }
  // The values a step's narration says aloud (its strongest pointer to what the step is about), and whether a
  // scene text shows one of them at that rounding: "−0.18" matches −0.1811, small whole numbers are skipped.
  const NUMRE = /[\u2212-]?\d+(?:\.\d+)?/g;
  function numbersSaid(cue) {
    const out = [];
    for (const t of cue?.tokens || []) {
      if (!t.num) continue;
      for (const m of t.text.matchAll(NUMRE)) {
        const txt = m[0].replace('\u2212', '-');
        const d = (txt.split('.')[1] || '').length;
        const v = parseFloat(txt);
        if (Number.isFinite(v) && (d >= 1 || Math.abs(v) >= 10)) out.push({ v, d });
      }
    }
    return out;
  }
  /** The first (in narration order) of the said values that a scene text shows, or -1. */
  function firstSaid(text, said) {
    let best = -1;
    for (const m of String(text).matchAll(NUMRE)) {
      const txt = m[0].replace('\u2212', '-');
      const d = (txt.split('.')[1] || '').length;
      const v = parseFloat(txt);
      const k = said.findIndex((n) => d >= n.d && Math.abs(v - n.v) <= 0.5 * 10 ** -n.d + 1e-9);
      if (k >= 0 && (best < 0 || k < best)) best = k;
    }
    return best;
  }
  /** One frame per step: the step's focus at the smallest zoom that keeps every text in view readable. */
  function buildPlan(key) {
    const sr = screen.getBoundingClientRect();
    const stage = { w: sr.width, h: sr.height };
    const aspect = stage.h / stage.w;
    const out = { key, aspect, cams: [], whole: [], bounds: [], focus: [], info: [] };
    let prevSig = new Map(), prevByPath = new Map(), prevC = null, prevTargets = [];
    for (let i = 0; i < steps.length; i++) {
      const C = steps[i].camera || camOf(i - 1) || world0;
      callState(i);
      const W = Cam.toAspect(C, aspect);
      applyCamera(W);
      const m = measureState(W, sr);
      const frameR = Cam.rectOf(C);
      const inFrame = (r) => !!(r && Cam.intersect(r, frameR));
      // Targets, weighted: what the step is about. A step may name its focus (step.focus: a CSS selector of
      // scene elements, each visible match in its frame a target, or a world rect {x, y, w, h}); it then leads
      // and the values the narration says only break ties. Otherwise (or when the selector matches nothing
      // visible): what the step changes, and above all the values its narration says.
      let targets = [];
      let focusBox = null; // the elements a step's focus names, together
      const meta = disabled.has('focus') ? null : typeof steps[i].focus === 'function' ? steps[i].focus(ctx) : steps[i].focus;
      if (meta) {
        if (typeof meta === 'string') {
          // Each visible element it names, whole (shown whole if a readable window can hold it), and its parts:
          // when the focus is larger than a readable window, the window shows as much of it as fits, its
          // labels before its shapes.
          const fs = m.texts.filter(inFrame).map((t) => t.f).sort((x, y) => x - y);
          const typical = fs.length ? fs[Math.floor(fs.length / 2)] : 1;
          let all = null;
          const inside = new Set(), keyOf = (r) => `${r.x0},${r.y0},${r.x1},${r.y1}`;
          for (const el of worldG.querySelectorAll(meta)) {
            let whole = null;
            for (const [node, r] of m.rects) {
              if (!el.contains(node) || !inFrame(r)) continue;
              whole = Cam.union(whole, r);
              inside.add(keyOf(r));
              const t = m.kinds.get(node) === 'text' ? m.texts.find((x) => x.x0 === r.x0 && x.y0 === r.y0 && x.x1 === r.x1 && x.y1 === r.y1) : null;
              targets.push({ ...r, w: 100 * (t ? clamp(t.f / typical, 0.5, 3) : 0.6) });
            }
            if (whole) targets.push({ ...whole, w: 1000 });
            all = Cam.union(all, whole);
          }
          focusBox = all;
          // The labels that sit at its edges (a map's axes and ticks, a card's caption, a curve's end label)
          // belong with it, and with what the camera brings close.
          if (all) {
            const mx = Math.max(all.x1 - all.x0, all.y1 - all.y0) * 0.12;
            for (const t of m.texts) {
              if (inside.has(keyOf(t)) || !inFrame(t)) continue;
              if (t.x1 > all.x0 - mx && t.x0 < all.x1 + mx && t.y1 > all.y0 - mx && t.y0 < all.y1 + mx) {
                targets.push({ ...t, w: 50 * clamp(t.f / typical, 0.5, 3) });
                focusBox = Cam.union(focusBox, t);
              }
            }
          }
        } else targets = [{ ...Cam.rectOf(meta), w: 1000 }];
      }
      const said = numbersSaid(cues[i]?.cue);
      if (targets.length) {
        for (const t of m.texts) if (inFrame(t) && firstSaid(t.s, said) >= 0) targets.push({ ...t, w: 1 });
      } else {
        // A text weighs by its size against the frame's typical text (key values and titles over small notes).
        const fs = m.texts.filter(inFrame).map((t) => t.f).sort((x, y) => x - y);
        const typical = fs.length ? fs[Math.floor(fs.length / 2)] : 1;
        const weigh = (t) => clamp(t.f / typical, 0.5, 3);
        // What appears, moves, changes or brightens, and stays at least half visible; never what only dims.
        for (const [node, now] of m.sig) {
          if (now.o < 0.5) continue;
          const was = prevSig.get(node) ?? prevByPath.get(m.paths.get(node));
          if (was && was.g === now.g && now.o < was.o + 0.15) continue;
          const r = m.rects.get(node);
          if (!inFrame(r)) continue;
          const t = m.kinds.get(node) === 'shape' ? null : m.texts.find((x) => x.x0 === r.x0 && x.y0 === r.y0 && x.x1 === r.x1 && x.y1 === r.y1);
          targets.push({ ...r, w: t ? weigh(t) : 0.6 });
        }
        // Nothing changed (the camera only moved, or the narration goes on): what the frame shows.
        const same = prevC && Math.abs(prevC.x - C.x) + Math.abs(prevC.y - C.y) + Math.abs(prevC.w - C.w) <= C.w * 0.01;
        if (!targets.length) targets = same ? prevTargets : m.texts.filter(inFrame).map((t) => ({ ...t, w: weigh(t) }));
        if (!targets.length) targets = m.texts.filter(inFrame).map((t) => ({ ...t, w: weigh(t) }));
        // The values the narration says aloud lead, in the order it says them (when they do not all fit, the
        // first said is shown), everything else after.
        for (const t of m.texts) {
          const k = inFrame(t) ? firstSaid(t.s, said) : -1;
          if (k >= 0) targets.push({ ...t, w: 1000 * (1 + 0.5 ** k) });
        }
      }
      // The window stays inside the step's desktop frame (a 3 % margin), not in the bands the 4:3 stage adds.
      const bounds = { x0: frameR.x0 - C.w * 0.03, y0: frameR.y0 - C.h * 0.03, x1: frameR.x1 + C.w * 0.03, y1: frameR.y1 + C.h * 0.03 };
      // Every text the window can reach counts: where the window is larger than the frame it is centred and
      // reaches past it (a 4:3 window on a tiny 16:9 frame), so look half a frame further out.
      const reach = { x0: bounds.x0 - C.w * 0.5, y0: bounds.y0 - C.h * 0.5, x1: bounds.x1 + C.w * 0.5, y1: bounds.y1 + C.h * 0.5 };
      const within = (t) => t.x1 > reach.x0 && t.x0 < reach.x1 && t.y1 > reach.y0 && t.y0 < reach.y1;
      const near = m.texts.filter(within);
      const s0 = stage.w / W.w;
      // A named focus smaller than the view is brought closer, until it fills about 70 % of it (a small focus, two
      // bars, is not left in an empty frame); the readable floor may bring it closer still.
      const sFill = focusBox ? Math.min(stage.w * 0.72 / Math.max(1e-9, focusBox.x1 - focusBox.x0), stage.h * 0.72 / Math.max(1e-9, focusBox.y1 - focusBox.y0)) : 0;
      const frameFrom = (start) => Cam.frame({ targets, bounds, texts: near, cards: m.cards.filter(within), stage, blocks: m.blocks, s0: start, sMax: s0 * 12 });
      let f = frameFrom(clamp(sFill, s0, s0 * 12));
      // Closer is only better when nothing gets cut or hidden there.
      if (sFill > s0 && (f.cuts || f.covered)) { const g = frameFrom(s0); if (g.cuts + g.covered < f.cuts + f.covered) f = g; }
      out.cams.push({ x: f.x, y: f.y, w: f.w, h: f.h });
      out.whole.push(W);
      out.bounds.push(bounds);
      out.focus.push(targets);
      out.info.push({ id: steps[i].id, zoom: Math.round((f.s / s0) * 100) / 100, cuts: f.cuts, covered: f.covered, targets: targets.length });
      prevSig = m.sig; prevByPath = m.byPath; prevC = C; prevTargets = targets;
    }
    return out;
  }

  function commit(i) {
    if (committed === i && !stateDirty) return;
    dispose();
    callState(i);
    committed = i;
    stateDirty = false;
    showBadge(null);
  }
  let shownStep = -1;
  function renderAt(p, { announce = true } = {}) {
    if (!layout.length) return;
    ensurePlan();
    pos = clamp(p, 0, total);
    const { i, local } = locate(pos);
    const L = layout[i];
    root.dataset.pos = `${i + 1}:${Math.round(Math.min(local, L.anim))}/${Math.round(L.anim)}`;
    if (reducedQ.matches || local >= L.anim - EPS) {
      commit(i);
      // Reduced motion: the camera cuts to the step's frame. (Control "reduced-cut": it pans instead.)
      const glide = reducedQ.matches && disabled.has('reduced-cut') && local < L.anim - EPS && camMode === 'follow' && plan && !wholeView && pos > EPS && i > 0
        ? cameraAt(plan.cams[i - 1], plan.cams[i], local / L.anim, plan.aspect) : null;
      applyCamera(glide || viewAt(i, null, null));
      if (announce) announceStep(i);
    } else {
      let a = ensureTimeline(i);
      let t = (local / L.anim) * a.len;
      // A seek backwards inside the step rebuilds the timeline from state(i - 1): Anime renders a
      // not-yet-started tween at its from-value after a backward jump, which can differ (invisibly)
      // from the fresh state. Rebuilding keeps the stage a pure function of the position.
      if (a.lastT !== undefined && t < a.lastT - 1e-9) { dispose(); a = ensureTimeline(i); t = (local / L.anim) * a.len; }
      try { a.tl.seek(Math.min(t, a.tl.duration || 0)); } catch (err) { console.error(err); }
      a.lastT = t;
      applyCamera(viewAt(i, t, a));
      const b = a.badges.find((x) => t >= x.t0 && t < x.t1);
      showBadge(b ? b.text : null);
      stateDirty = true;
    }
    if (shownStep !== i) { shownStep = i; showCaption(i); }
    renderText(i, local);
    paintScrub();
  }

  // ---------- playback ----------
  // `clock` is swappable so tests can drive time by hand (api.debug.useClock).
  let clock = { now: () => performance.now(), raf: (f) => requestAnimationFrame(f), caf: (id) => cancelAnimationFrame(id) };
  let playing = false, raf = 0, last = 0, stopAt = null, speed = 1, ended = false;
  let loadingSince = 0, isLoading = false;
  const voice = new Voice({ onChange: () => { if (playing && !raf) raf = clock.raf(frame); } });
  const narrationOn = () => !!narr?.hasAudio && !muted;
  function syncVoice(now = clock.now()) {
    if (!layout.length) return { audible: false, blocking: false, audioMs: null };
    const { i, local } = locate(pos);
    return voice.sync({ clip: narr?.hasAudio ? cues[i]?.clip : null, offsetMs: local, playing, rate: speed, muted, volume, now });
  }
  function setLoading(on) {
    if (on === isLoading) return;
    isLoading = on;
    loading.hidden = !on;
    root.classList.toggle('is-loading', on);
    screen.setAttribute('aria-busy', String(on));
  }
  function frame(now) {
    raf = 0;
    if (!playing) return;
    const dt = Math.min(100, Math.max(0, now - last));
    last = now;
    const r = syncVoice(now);
    if (r.blocking) {
      // Hold the playhead while the step's voice loads: the narration leads, the visuals wait.
      if (!loadingSince) loadingSince = now;
      if (now - loadingSince > 180) setLoading(true);
    } else {
      loadingSince = 0; setLoading(false);
      let p = pos + dt * speed;
      if (r.audioMs !== null && r.audioMs !== undefined) {
        // Lock to the voice: the playhead follows the audio clock of the current step, never backwards.
        const { i } = locate(pos);
        const target = layout[i].t0 + r.audioMs;
        const err = target - p;
        p = Math.abs(err) > 250 ? target : p + err * 0.15;
        p = Math.max(pos, p);
      }
      if (stopAt !== null && p >= stopAt) { renderAt(stopAt); pause(); return; }
      if (p >= total) { renderAt(total); pause(); ended = true; paintPlay(true); return; }
      renderAt(p);
      const { i } = locate(pos);
      if (i !== lastWarmStep) { lastWarmStep = i; warmAhead(); }
    }
    if (playing && !raf) raf = clock.raf(frame);
  }
  /** Start playback (always from a user action). Play keeps the position; at the end it starts over. */
  function play({ until = null } = {}) {
    if (!layout.length) return;
    if (ended || pos >= total - 0.5) { ended = false; renderAt(0); }
    stopAt = until;
    playing = true; ended = false;
    voice.gesture();
    last = clock.now();
    if (raf) clock.caf(raf);
    raf = clock.raf(frame);
    // Start the voice inside the user's gesture (browsers allow audio only from a user action).
    syncVoice(last);
    paintPlay(true);
    warmAhead();
  }
  function pause() {
    playing = false; stopAt = null;
    if (raf) { clock.caf(raf); raf = 0; }
    syncVoice();
    loadingSince = 0; setLoading(false);
    paintPlay();
  }
  function toggle() { if (playing) pause(); else play(); userMoved(); }
  /** Stop: pause, silence the voice and go back to the start of the video. */
  function stop() {
    pause();
    voice.reset();
    ended = false;
    clearPan();
    renderAt(0, { announce: false });
    lastAnn = -1;
    clearHash();
    paintPlay(true);
  }

  function committedIndex() { const { i, local } = locate(pos); return local >= layout[i].anim - EPS ? i : i - 1; }
  function restPos(i) { return layout[i].t0 + layout[i].body; }
  /** Show step i's committed picture with its narration finished (where step links land); paused. */
  function seekStep(i, { announce = true } = {}) {
    if (!steps.length) return;
    i = clamp(i, 0, steps.length - 1);
    pause();
    ended = false;
    clearPan();
    renderAt(restPos(i), { announce });
  }
  /** The start of step i: the picture before its transition, its narration about to begin. */
  function goStart(i) { clearPan(); renderAt(layout[clamp(i, 0, steps.length - 1)].t0); }
  /** Jump to step i: playing → from its start, still playing; paused → its committed picture. */
  function jumpTo(i) {
    const was = playing && stopAt === null;
    if (was) { goStart(i); play(); } else seekStep(i);
  }
  function next() {
    if (!steps.length) return;
    const { i, local } = locate(pos);
    const target = local <= EPS ? i : i + 1;
    if (target >= steps.length) return;
    const continuous = playing && stopAt === null;
    // Paused: play exactly one step (its transition and its narration), then stop on it.
    goStart(target);
    play({ until: continuous ? null : restPos(target) });
    userMoved();
  }
  function prev() {
    if (!steps.length) return;
    const { i, local } = locate(pos);
    if (playing) {
      // Media convention: more than a moment into a step replays it, otherwise the step before.
      const continuous = stopAt === null;
      const target = local > 1500 ? i : Math.max(0, i - 1);
      goStart(target);
      play({ until: continuous ? null : restPos(target) });
    } else {
      // Paused: the step shown (its number is in the panel) steps back to the one before, at rest;
      // from the first step, back to the start.
      const target = pos <= EPS ? -1 : i - 1;
      if (target < 0) { ended = false; renderAt(0); } else seekStep(target);
    }
    userMoved();
  }
  function home() { const was = playing && stopAt === null; pause(); ended = false; clearPan(); renderAt(0); if (was) play(); userMoved(); }
  function playFrom(i, offset = 0) {
    i = clamp(i, 0, steps.length - 1);
    pause(); ended = false; clearPan();
    renderAt(layout[i].t0 + clamp(offset, 0, layout[i].span - 1));
    play();
    userMoved();
  }
  function warmAhead() {
    if (!narrationOn()) return;
    const { i } = locate(pos);
    voice.warm(cues.slice(i, i + 4).map((c) => c?.clip).filter(Boolean));
  }
  let lastWarmStep = -1;

  // ---------- UI painting ----------
  let playKey = '';
  let playIcon = 'play';
  let bigIcon = 'play';
  function paintPlay(force = false) {
    const atStart = !playing && pos <= EPS;
    const atEnd = !playing && (ended || pos >= total - 0.5);
    const key = `${playing}|${atStart}|${atEnd}|${track}|${narr?.hasAudio ? 1 : 0}`;
    if (key === playKey && !force) return;
    playKey = key;
    syncTermFocus();
    const wantPlay = playing ? 'pause' : 'play';
    if (wantPlay !== playIcon) { playIcon = wantPlay; bPlay.innerHTML = svgIcon(wantPlay); }
    bPlay.setAttribute('aria-label', playing ? 'Pause (Space)' : 'Play (Space)');
    bPlay.title = playing ? 'Pause (Space)' : 'Play (Space)';
    root.classList.toggle('is-playing', playing);
    cover.hidden = !(atStart || atEnd);
    cover.classList.toggle('is-end', atEnd);
    root.classList.toggle('has-cover', atStart || atEnd);
    const wantBig = atEnd ? 'replay' : 'play';
    if (wantBig !== bigIcon) { bigIcon = wantBig; big.innerHTML = svgIcon(wantBig, 'xp-big-ico'); }
    big.setAttribute('aria-label', atEnd ? 'Replay from the beginning' : 'Play');
    big.classList.toggle('is-replay', atEnd);
    const n = steps.length;
    coverEyebrow.textContent = atEnd ? 'The end' : `${TRACKS[track].label} · ${n} step${n === 1 ? '' : 's'} · ${fmtTime(total)}`;
    coverTitle.textContent = strip(fullVideo.coverTitle ?? steps[0]?.title ?? video.title ?? '');
    coverMeta.textContent = atEnd ? 'Replay, or watch the other version.' : narr?.hasAudio ? 'Narrated · subtitles on or off with CC' : 'With subtitles';
    const other = track === 'guided' ? 'expert' : 'guided';
    coverAlt.textContent = atEnd ? `Watch the ${TRACKS[other].label} version` : `Or watch the ${TRACKS[other].label} version`;
    coverAlt.dataset.track = other;
    bStop.setAttribute('aria-disabled', String(atStart));
    bPrev.setAttribute('aria-disabled', String(atStart));
  }
  function buildScrubber() {
    trackEl.innerHTML = '';
    chapLabels.innerHTML = '';
    const segs = [];
    chapters.forEach((c) => {
      const idx = steps.map((s, i) => (s.chapter === c.id ? i : -1)).filter((i) => i >= 0);
      if (!idx.length) return;
      const t0 = layout[idx[0]].t0;
      const lastL = layout[idx[idx.length - 1]];
      const t1 = lastL.t0 + lastL.span;
      const seg = html('div', { class: 'xp-seg' });
      seg.style.flexGrow = String(t1 - t0);
      const fill = html('div', { class: 'xp-seg-fill' });
      seg.append(fill);
      idx.slice(1).forEach((i) => { const tk = html('span', { class: 'xp-tick' }); tk.style.left = `${((layout[i].t0 - t0) / (t1 - t0)) * 100}%`; seg.append(tk); });
      trackEl.append(seg);
      const lab = html('div', { class: 'xp-chap' }, c.title);
      lab.style.flexGrow = String(t1 - t0);
      chapLabels.append(lab);
      segs.push({ c, t0, t1, fill, lab, seg, idx });
    });
    trackEl._segs = segs;
  }
  let scrubKey = '';
  function paintScrub() {
    const segs = trackEl._segs || [];
    for (const s of segs) {
      const f = clamp((pos - s.t0) / (s.t1 - s.t0), 0, 1);
      s.fill.style.transform = `scaleX(${f})`;
      const cur = pos >= s.t0 && (pos < s.t1 || s === segs[segs.length - 1]);
      s.seg.classList.toggle('is-current', cur);
      s.lab.classList.toggle('is-current', cur);
    }
    head.style.left = `${(pos / total) * 100}%`;
    timeText.textContent = `${fmtTime(pos)} / ${fmtTime(total)}`;
    const c = Math.max(0, committedIndex());
    const { i } = locate(pos);
    const key = `${c}|${i}|${steps.length}|${track}`;
    if (key !== scrubKey) {
      scrubKey = key;
      const s = steps[i];
      scrub.setAttribute('aria-valuenow', String(c + 1));
      scrub.setAttribute('aria-valuetext', `Step ${c + 1} of ${steps.length}: ${strip(steps[c].title)}`);
      const ch = chapters.find((x) => x.id === s.chapter);
      const chN = chapters.filter((x) => steps.some((y) => y.chapter === x.id)).indexOf(ch) + 1;
      posText.innerHTML = `<span class="xp-pos-n">${i + 1}<span class="xp-pos-of"> / ${steps.length}</span></span><span class="xp-pos-ch">${ch ? esc(ch.title) : ''}</span>`;
      chip.innerHTML = ch ? `<span class="xp-chip-n">${String(chN).padStart(2, '0')}</span>${esc(ch.title)}` : '';
      bNext.setAttribute('aria-disabled', String(i >= steps.length - 1 && locate(pos).local > EPS));
    }
    paintPlay();
  }
  function showBadge(text) { badge.hidden = !text; badge.textContent = text || ''; }

  // ---------- captions, subtitles, transcript, announcements ----------
  const transcript = opts.transcript || null;
  const tipsMode = () => track; // term tooltips: Guided full name and meaning; Expert adds the symbol
  function showCaption(i) {
    const s = steps[i];
    const ch = chapters.find((x) => x.id === s.chapter);
    capEyebrow.textContent = `${ch ? ch.title : ''} · Step ${i + 1} of ${steps.length}`;
    capTitle.innerHTML = s.title || '';
    paintCompare(s);
    prov.textContent = s.prov ?? provDefault;
    prov.classList.toggle('is-derived', !!s.provDerived);
    root.dataset.step = String(i + 1);
    // The stage names the step only; its words are in the transcript (read once).
    svg.setAttribute('aria-label', `${strip(video.title)}, step ${i + 1} of ${steps.length}: ${strip(s.title)}`);
    if (transcript) {
      const sid = sidOf(s);
      transcript.querySelectorAll('li[data-sid]').forEach((li) => {
        const on = li.dataset.sid === sid && +li.dataset.i === i;
        li.classList.toggle('is-current', on);
        if (on) li.setAttribute('aria-current', 'step'); else li.removeAttribute('aria-current');
      });
    }
  }
  /** The per-step link to the same moment in the other track; none where the step is its own match (a step
   *  both tracks share). Keyboard focus that was on it moves to the stage when it goes away. */
  function paintCompare(s) {
    const t = otherTrack(track);
    const list = disabled.has('step-links') ? null : compareOf(s);
    const m = list && list[0] !== s.id && list[0] !== sidOf(s) ? matchOf(s, t) : null;
    capCmp._to = m;
    if (!m) {
      const had = document.activeElement === capCmp;
      // A hidden link keeps nothing of the step it served: the panel is a function of the position alone.
      capCmp.hidden = true;
      capCmp.textContent = '';
      for (const a of ['aria-label', 'title', 'data-track', 'data-to']) capCmp.removeAttribute(a);
      if (had) screen.focus({ preventScroll: true });
      return;
    }
    const label = track === 'guided' ? 'See this in Expert' : 'Say it in plain words';
    const n = numberIn(m, t);
    capCmp.innerHTML = `<span class="xp-cmp-t">${label}</span>${svgIcon('go', 'xp-cmp-ico')}`;
    capCmp.setAttribute('aria-label', `${label}: step ${n} of the ${TRACKS[t].label} version, ${strip(m.title || '')}`);
    capCmp.title = `${TRACKS[t].label} version, step ${n}: ${strip(m.title || '')}`;
    capCmp.dataset.track = t;
    capCmp.dataset.to = sidOf(m);
    capCmp.hidden = false;
  }
  // Subtitle and step-panel caption state: timed 2-line chunks at the current width and size.
  let subChunks = [], subStep = -1, subChunk = -1, subW = 0, subKey = '', textKey = '';
  let capChunks = [], capStep = -1, capChunk = -1, capW = 0, capKey = '', capMeasure = null, capWordsT = -1, symsKey = '';
  let measure = null, swapT = 0;
  /** Show a new subtitle line. While playing, the old line fades out (90 ms) and the new one fades in;
   *  when seeking or paused the swap is instant, so the DOM is a pure function of the position. */
  function swapLine(markup, key, animate) {
    clearTimeout(swapT);
    const make = () => {
      const line = html('div', { class: `xp-sub-line${animate ? ' is-entering' : ''}`, 'data-chunk': key });
      line.innerHTML = markup;
      keepFocus(subBox, () => subBox.replaceChildren(line));
      if (layout.length) paintWords();
    };
    const old = subBox.querySelector('.xp-sub-line[data-chunk]');
    if (old && animate && old.textContent) {
      old.classList.add('is-leaving');
      old.removeAttribute('data-chunk');
      swapT = setTimeout(make, 90);
    } else make();
  }
  let wordsT = 0;
  function paintWords(t = wordsT) {
    wordsT = t;
    const line = subBox.querySelector('.xp-sub-line[data-chunk]');
    const cue = cues[subStep]?.cue;
    if (!line || !cue) return;
    for (const w of line.querySelectorAll('.xp-w')) {
      const tok = cue.tokens[+w.dataset.k];
      if (!tok) continue;
      const st = t >= tok.t1 ? 'past' : t >= tok.t0 ? 'now' : '';
      if ((w.dataset.st || '') !== st) { if (st) w.dataset.st = st; else delete w.dataset.st; }
    }
  }
  function paintCapWords(t = capWordsT) {
    capWordsT = t;
    const cue = cues[capStep]?.cue;
    if (!cue) return;
    for (const w of capText.querySelectorAll('.xp-w')) {
      const tok = cue.tokens[+w.dataset.k];
      if (!tok) continue;
      const st = t < 0 ? '' : t >= tok.t1 ? 'past' : t >= tok.t0 ? 'now' : '';
      if ((w.dataset.st || '') !== st) { if (st) w.dataset.st = st; else delete w.dataset.st; }
    }
  }
  // The text width a subtitle line may use: over the stage the box is at most 92 % of it and 44em wide
  // (player.css, .xp-sub-box); docked under the stage the row is full width and a line at most 44em
  // (.xp-sub-line); less the box padding and a safety margin so real font metrics never wrap past 2 lines.
  function subWidth(line) {
    const cs = getComputedStyle(subBox);
    const docked = cs.position !== 'absolute';
    const W = sub.getBoundingClientRect().width || screen.getBoundingClientRect().width;
    const fs = parseFloat(getComputedStyle(line).fontSize) || 16;
    const box = docked ? Math.min(W, 44 * fs) : Math.min(W * 0.92, 44 * fs);
    const pad = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0) + (parseFloat(cs.borderLeftWidth) || 0) * 2;
    return Math.max(120, Math.floor((box - pad) * 0.92) - 8);
  }
  function capWidth() {
    const fs = parseFloat(getComputedStyle(capText).fontSize) || 15.5;
    const rectW = capText.getBoundingClientRect().width;
    const fallbackW = Math.min((capBox.getBoundingClientRect().width || screen.getBoundingClientRect().width) - 36, 78 * fs * 0.55);
    const box = rectW > 0 ? rectW : fallbackW;
    return Math.max(120, Math.floor(box * 0.92) - 8);
  }
  function ensureChunks(i) {
    const key = `${i}|${track}|${size}|${cues[i]?.cue.key}|${cues[i]?.cue.text.length}`;
    if (key === subKey && subW && subChunks.length) return;
    let line = subBox.querySelector('.xp-sub-line');
    if (!line) { line = html('div', { class: 'xp-sub-line' }); subBox.append(line); }
    measure = measurer(line);
    subW = 0;
    subW = subWidth(line);
    subChunks = cues[i] ? chunkCue(cues[i].cue, subW, measure, 2) : [];
    subKey = key; subStep = i; subChunk = -1;
  }
  function ensureCapChunks(i) {
    const key = `${i}|${track}|${cues[i]?.cue.key}|${cues[i]?.cue.text.length}`;
    if (key === capKey && capW && capChunks.length) return;
    capMeasure = measurer(capText);
    capW = capWidth();
    capChunks = cues[i] ? chunkCue(cues[i].cue, capW, capMeasure, 2) : [];
    capKey = key; capStep = i; capChunk = -1;
  }
  function renderText(i, local) {
    const info = cues[i];
    if (!info) return;
    const cue = info.cue;
    const t = clamp(local, 0, Math.max(0, cue.dur));
    const atZero = pos <= EPS && !playing;
    // Subtitles (lower third or docked under stage). Never set sub.hidden so site-level
    // [hidden] { display: none !important } cannot collapse the reserved docked row.
    if (cc && cue.tokens.length && !atZero) {
      sub.dataset.sub = 'on';
      sub.removeAttribute('aria-hidden');
      ensureChunks(i);
      const c = subChunks.length ? chunkAt(subChunks, t) : -1;
      if (c !== subChunk || subStep !== i || !subBox.querySelector('.xp-sub-line[data-chunk]')) {
        const markup = c >= 0 ? chunkHTML(cue, subChunks[c], { tips: tipsMode(), focusable: !playing, breakAfter: balanceBreak(cue, subChunks[c], subW, measure) }) : '';
        subChunk = c; subStep = i;
        swapLine(markup, `${i}:${c}`, playing && !reducedQ.matches);
      }
      paintWords(t);
    } else {
      sub.dataset.sub = 'off';
      sub.setAttribute('aria-hidden', 'true');
      clearTimeout(swapT);
      if (subBox.childElementCount || subBox.textContent) keepFocus(subBox, () => subBox.replaceChildren());
      subStep = -1; subChunk = -1;
    }
    // Expert symbol legend updates whenever step or track changes.
    const sk = `${i}|${track}|${cue.key}|${cue.text.length}`;
    if (sk !== symsKey) {
      symsKey = sk;
      keepFocus(capSyms, () => renderSymbols(cue));
    }
    // Step panel text (visible when CC is off): timed 2-line pagination matching the voice.
    if (!cc && cue.tokens.length) {
      ensureCapChunks(i);
      const c = capChunks.length ? chunkAt(capChunks, t) : -1;
      if (c !== capChunk || capStep !== i || !capText.firstChild) {
        const markup = c >= 0 ? chunkHTML(cue, capChunks[c], { tips: tipsMode(), focusable: !playing, breakAfter: balanceBreak(cue, capChunks[c], capW, capMeasure) }) : '';
        capChunk = c; capStep = i;
        keepFocus(capText, () => { capText.innerHTML = markup; });
      }
      paintCapWords(atZero ? -1 : t);
    } else {
      if (capText.childElementCount || capText.textContent) keepFocus(capText, () => capText.replaceChildren());
      capStep = -1; capChunk = -1;
    }
    // The transcript keeps the complete full text with the active sentence highlighted.
    const s = atZero ? -1 : sentenceAt(cue, t);
    const done = !atZero && t >= cue.dur - 1;
    const key = `${i}|${s}|${done}|${track}|${cue.key}|${cue.text.length}`;
    if (key !== textKey) {
      textKey = key;
      if (transcript) {
        transcript.querySelectorAll('.xp-s.is-now').forEach((n) => n.classList.remove('is-now'));
        if (s >= 0 && !done) transcript.querySelector(`li[data-i="${i}"] .xp-s[data-s="${s}"]`)?.classList.add('is-now');
      }
    }
  }
  /** Expert: a legend of the symbols behind this step's terms (the visuals use the symbols, the voice
   *  says the full names), each with its full name and meaning on hover. */
  function renderSymbols(cue) {
    const seen = new Map();
    if (track === 'expert') for (const t of cue.tokens) { const g = t.entry; if (g?.symbol && !seen.has(g.id)) seen.set(g.id, g); }
    capSyms.hidden = !seen.size;
    capSyms.innerHTML = [...seen.values()].map((g) => `<span class="xp-symkey${g.role ? ` xp-t-${g.role}` : ''}" role="button" tabindex="${playing ? -1 : 0}" data-term-id="${esc(g.id)}">`
      + `<span class="xp-symkey-s">${esc(g.symbol)}</span>${esc(g.name)}</span>`).join('');
  }
  function renderTranscript() {
    if (!transcript || !layout.length) return;
    const hadFocus = transcript.contains(document.activeElement);
    const parts = [`<p class="xp-tx-note">${esc(TRACKS[track].label)} version${fullVideo.sequence && fullVideo.sequence !== 'adamw' ? `, ${esc(fullVideo.sequence === 'sgd' ? 'SGD with momentum' : fullVideo.sequence.charAt(0).toUpperCase() + fullVideo.sequence.slice(1))} in the update chapter` : ''}. The current sentence is highlighted while the video plays; select a step number or a sentence to play from there.</p>`];
    for (const ch of chapters) {
      const idx = steps.map((s, i) => (s.chapter === ch.id ? i : -1)).filter((i) => i >= 0);
      if (!idx.length) continue;
      parts.push(`<h3 class="xp-tr-h" data-toc="no">${esc(ch.title)}</h3><ol start="${idx[0] + 1}">`);
      for (const i of idx) {
        const s = steps[i];
        parts.push(`<li data-sid="${esc(sidOf(s))}" data-i="${i}"><button type="button" class="xp-tr-n" data-play="${i}" aria-label="Play from step ${i + 1}">${i + 1}</button>`
          + `<strong>${s.title || ''}</strong><p>${sentencesHTML(cues[i].cue, { tips: tipsMode(), srNames: true, focusable: true })}</p></li>`);
      }
      parts.push('</ol>');
      // The chapter's bridge, as at the end of the chapter in the video: a link that switches the track and
      // goes to the first step of the same ideas in the other version.
      const b = bridgeAt(ch.id, steps[idx[idx.length - 1]]);
      if (b) {
        const m = stepIn(b.to[0], b.track), sid = esc(sidOf(m));
        parts.push(`<p class="xp-tr-bridge"><a href="#step-${sid}" data-bridge-track="${b.track}" data-bridge-to="${sid}" `
          + `aria-label="${esc(b.text)}: this chapter in the ${TRACKS[b.track].label} version, from its step ${numberIn(m, b.track)}">`
          + `${esc(b.text)}<span class="xp-tr-bridge-v">${TRACKS[b.track].label}</span><span class="xp-tr-bridge-a" aria-hidden="true">→</span></a></p>`);
      }
    }
    if (popFor && transcript.contains(popFor)) hideTerm();
    transcript.innerHTML = parts.join('\n');
    transcript.classList.add('is-live');
    transcript.dataset.track = track;
    textKey = '';
    if (shownStep >= 0) showCaption(shownStep);
    if (hadFocus) focusTranscriptStep();
  }
  /** Keyboard focus that was in the transcript goes to the current step's entry (after a re-render). */
  function focusTranscriptStep() {
    const n = transcript?.querySelector('li.is-current .xp-tr-n') || transcript?.querySelector('.xp-tr-n');
    n?.focus({ preventScroll: false });
  }
  let annT = 0, lastAnn = -1;
  function announceStep(i) {
    if (lastAnn === i) return;
    lastAnn = i;
    clearTimeout(annT);
    // With the voice audible the announcement names the step only (the narration says the rest).
    const words = playing && narrationOn() && cues[i]?.clip ? '' : ` ${cues[i]?.cue.text || strip(captionOf(steps[i]))}`;
    annT = setTimeout(() => { live.textContent = `Step ${i + 1} of ${steps.length}. ${strip(steps[i].title)}.${words}`; }, scrubbing ? 400 : 120);
    if (userHasMoved) writeHash(i);
  }
  let userHasMoved = false;
  function userMoved() { userHasMoved = true; }
  function hashToken(i) {
    const s = steps[i];
    let tok = null;
    // The video's policy for step i of the list shown (the current track's): #step-N, or #step-<step id> for
    // another optimizer sequence.
    try { tok = fullVideo.hashFor ? fullVideo.hashFor(i) : null; } catch { tok = null; }
    // #step-N always numbers the current track's list; a semantic token must name this very step.
    if (!tok || /^step-\d+$/.test(tok)) tok = `step-${i + 1}`;
    else if (tok !== `step-${sidOf(s)}` && tok !== `step-${s.id}`) tok = `step-${sidOf(s)}`;
    return tok.replace(/[^A-Za-z0-9._~-]/g, '-');
  }
  function writeHash(i) {
    const h = `#${hashToken(i)}`;
    if (location.hash !== h) { try { history.replaceState(history.state, '', h); } catch { /* sandboxed */ } }
  }
  function clearHash() {
    if (!/^#step-/.test(location.hash)) return;
    try { history.replaceState(history.state, '', location.pathname + location.search); } catch { /* sandboxed */ }
  }

  // ---------- track, subtitles, audio settings ----------
  function paintTrack() {
    trackBtns.forEach((b) => { const on = b.dataset.track === track; b.setAttribute('aria-checked', String(on)); b.tabIndex = on ? 0 : -1; });
    const on = trackBtns.find((b) => b.dataset.track === track);
    if (on) { trackSw.style.setProperty('--thumb-x', `${on.offsetLeft}px`); trackSw.style.setProperty('--thumb-w', `${on.offsetWidth}px`); }
  }
  /**
   * Switch to track t and keep the place: the same moment in the other version (the step's storyboard
   * compare_with match, the first listed), never back to the start. `to` names the landing step instead (a
   * per-step link or a bridge). Where it lands: the start card stays the start card; a step's start lands at
   * the match's start; while playing, the match plays from its start; otherwise its picture at rest. The
   * address (#step-…), the transcript and the keyboard focus follow.
   */
  function setTrack(t, { focus = false, to = null } = {}) {
    if (!TRACKS[t] || t === track) { paintTrack(); return false; }
    const { i, local } = locate(pos);
    const was = playing && stopAt === null;
    const atZero = pos <= EPS && !to;
    const atStartOfStep = local <= EPS;
    const land = to || (atZero ? null : landingIn(steps[i], t));
    const keep = land ? land.id : atZero ? null : steps[i]?.id;
    const inTranscript = !!transcript?.contains(document.activeElement);
    pause(); voice.reset();
    track = t;
    store.set(KEY.track, t);
    // The new track may build its scene differently (full names, extra steps): start from empty layers.
    dispose();
    for (const g of layerMap.values()) g.textContent = '';
    try { fullVideo.setup?.(ctx); } catch (err) { console.error(`explainer ${fullVideo.id}: setup failed`, err); }
    install(fullVideo, keep, { at: atZero ? 'zero' : was || atStartOfStep ? 'start' : 'rest' });
    paintTrack();
    if (was && !atZero) play();
    paintPlay(true);
    // A step link in the address now names this track's step.
    if (pos > EPS && (userHasMoved || /^#step-/.test(location.hash))) writeHash(locate(pos).i);
    if (focus) trackBtns.find((b) => b.dataset.track === track)?.focus();
    else if (inTranscript) focusTranscriptStep();
    return true;
  }
  /** A per-step link or a bridge: the same moment (or chapter) in track t, at step `sid` of that track. */
  function followTo(t, sid) {
    const m = stepIn(sid, t);
    if (!m) return false;
    userMoved();
    return setTrack(t, { to: m });
  }
  function setCC(on) {
    cc = on; store.set(KEY.cc, on ? '1' : '0');
    root.dataset.cc = on ? 'on' : 'off';
    bCC.setAttribute('aria-pressed', String(on));
    bCC.setAttribute('aria-label', on ? 'Subtitles on (C)' : 'Subtitles off (C)');
    bCC.title = on ? 'Turn subtitles off (C)' : 'Turn subtitles on (C)';
    subKey = ''; capKey = ''; textKey = '';
    if (layout.length) renderText(locate(pos).i, locate(pos).local);
  }
  function setSize(s) {
    size = s; store.set(KEY.size, s);
    root.dataset.ccSize = s;
    bSize.setAttribute('aria-label', `Subtitle size: ${SIZES[s]}. Click to change.`);
    bSize.title = `Subtitle size: ${SIZES[s]}`;
    subKey = '';
    if (layout.length) renderText(locate(pos).i, locate(pos).local);
  }
  function setMuted(m) {
    muted = m; store.set(KEY.muted, m ? '1' : '0');
    bMute.innerHTML = svgIcon(m || volume === 0 ? 'mute' : 'vol');
    bMute.setAttribute('aria-label', m ? 'Unmute narration (M)' : 'Mute narration (M)');
    bMute.title = m ? 'Unmute narration (M)' : 'Mute narration (M)';
    bMute.setAttribute('aria-pressed', String(m));
    root.classList.toggle('is-muted', m);
    syncVoice();
  }
  function setVolume(v) {
    volume = clamp(v, 0, 1); store.set(KEY.volume, String(volume));
    vol.value = String(volume);
    vol.style.setProperty('--v', `${volume * 100}%`);
    vol.setAttribute('aria-valuetext', `${Math.round(volume * 100)} percent`);
    if (muted && volume > 0) setMuted(false); else setMuted(muted);
  }
  function setSpeed(v) {
    speed = v;
    bSpeed.textContent = `${speed}×`;
    bSpeed.setAttribute('aria-label', `Playback speed ${speed}×. Click to change.`);
    syncVoice();
  }
  let fsIcon = 'fsEnter';
  function syncFullscreen() {
    const on = isFullscreen();
    const supported = fsSupported();
    bFull.hidden = !supported;
    bFull.setAttribute('aria-pressed', String(on));
    bFull.setAttribute('aria-label', on ? 'Exit full screen (F)' : 'Full screen (F)');
    bFull.title = on ? 'Exit full screen (F)' : 'Full screen (F)';
    const want = on ? 'fsExit' : 'fsEnter';
    if (want !== fsIcon) { fsIcon = want; bFull.innerHTML = svgIcon(want); }
    root.classList.toggle('is-fullscreen', on);
    svg.setAttribute('preserveAspectRatio', on ? 'xMidYMid meet' : 'xMidYMid slice');
    syncTermPopHost();
    if (popFor) hideTerm();
    subKey = ''; capKey = '';
    if (layout.length) { renderAt(pos, { announce: false }); paintTrack(); }
  }
  function toggleFullscreen() {
    if (!fsSupported()) return;
    try {
      if (isFullscreen()) {
        const exit = document.exitFullscreen || document.webkitExitFullscreen;
        if (typeof exit === 'function') Promise.resolve(exit.call(document)).catch(() => {});
      } else {
        const req = root.requestFullscreen || root.webkitRequestFullscreen;
        if (typeof req === 'function') Promise.resolve(req.call(root)).catch(() => {});
      }
    } catch { /* fullscreen denied */ }
  }

  // ---------- input ----------
  bPlay.addEventListener('click', toggle);
  big.addEventListener('click', (e) => { e.stopPropagation(); play(); userMoved(); screen.focus({ preventScroll: true }); });
  coverAlt.addEventListener('click', (e) => { e.stopPropagation(); setTrack(coverAlt.dataset.track); screen.focus({ preventScroll: true }); });
  bStop.addEventListener('click', stop);
  bNext.addEventListener('click', next);
  bPrev.addEventListener('click', prev);
  bSpeed.addEventListener('click', () => setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]));
  bCC.addEventListener('click', () => setCC(!cc));
  bSize.addEventListener('click', () => { const k = Object.keys(SIZES); setSize(k[(k.indexOf(size) + 1) % k.length]); });
  bMute.addEventListener('click', () => { if (muted || volume === 0) { if (volume === 0) setVolume(0.8); setMuted(false); } else setMuted(true); });
  vol.addEventListener('input', () => setVolume(parseFloat(vol.value)));
  screen.addEventListener('click', (e) => { if (e.target.closest?.('button') || dragEnded) return; toggle(); });
  bWhole.addEventListener('click', () => setWhole(!wholeView));
  bFull.addEventListener('click', toggleFullscreen);
  document.addEventListener('fullscreenchange', syncFullscreen);
  document.addEventListener('webkitfullscreenchange', syncFullscreen);
  capCmp.addEventListener('click', () => { if (capCmp._to) followTo(capCmp.dataset.track, capCmp.dataset.to); });
  // Drag to pan the follow camera (narrow stages): horizontally on touch, so a vertical swipe still scrolls
  // the page; both ways with a mouse. The offset holds until the playhead leaves the step or a seek.
  let drag = null, dragEnded = false;
  screen.addEventListener('pointerdown', (e) => {
    if (camMode !== 'follow' || wholeView || !plan || e.button !== 0 || e.target.closest('button')) return;
    const { i } = locate(pos);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, i, dx: panOff?.i === i ? panOff.dx : 0, dy: panOff?.i === i ? panOff.dy : 0, moved: false, touch: e.pointerType !== 'mouse' };
  });
  screen.addEventListener('pointermove', (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const mx = e.clientX - drag.x, my = drag.touch ? 0 : e.clientY - drag.y;
    if (!drag.moved) {
      if (Math.hypot(mx, e.clientY - drag.y) < 6) return;
      drag.moved = true;
      try { screen.setPointerCapture(e.pointerId); } catch { /* not capturable */ }
      root.classList.add('is-panning');
    }
    const { i, local } = locate(pos);
    if (i !== drag.i) return;
    const vb = svg.viewBox.baseVal;
    const k = screen.getBoundingClientRect().width / vb.width;
    const L = layout[i];
    const settled = reducedQ.matches || local >= L.anim - EPS;
    const base = (() => { const keep = panOff; panOff = null; const c = viewAt(i, settled ? null : (local / L.anim) * (active?.len || L.anim), active); panOff = keep; return c; })();
    const want = Cam.panned(base, drag.dx - mx / k, drag.dy - my / k, plan.bounds[i]);
    panOff = { i, dx: want.x - base.x, dy: want.y - base.y };
    applyCamera(want);
  });
  const endDrag = (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    if (drag.moved) { dragEnded = true; setTimeout(() => { dragEnded = false; }, 0); }
    try { screen.releasePointerCapture(e.pointerId); } catch { /* not captured */ }
    root.classList.remove('is-panning');
    drag = null;
  };
  screen.addEventListener('pointerup', endDrag);
  screen.addEventListener('pointercancel', endDrag);
  trackSw.addEventListener('click', (e) => { const b = e.target.closest('[data-track]'); if (b) setTrack(b.dataset.track); });
  trackSw.addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
    e.preventDefault(); e.stopPropagation();
    setTrack(track === 'guided' ? 'expert' : 'guided', { focus: true });
  });
  if (transcript) {
    transcript.addEventListener('click', (e) => {
      const br = e.target.closest('[data-bridge-to]');
      if (br) { e.preventDefault(); followTo(br.dataset.bridgeTrack, br.dataset.bridgeTo); return; }
      const n = e.target.closest('[data-play]');
      if (n) { e.preventDefault(); playFrom(+n.dataset.play); return; }
      if (e.target.closest(TERM)) return; // a term opens its definition (wireTerms), it does not play
      const sEl = e.target.closest('.xp-s');
      const li = sEl?.closest('li[data-i]');
      if (sEl && li && !getSelection()?.toString()) {
        const i = +li.dataset.i, q = +sEl.dataset.s;
        const sen = cues[i]?.cue.sentences[q];
        if (sen) playFrom(i, sen.t0);
      }
    });
  }
  root.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    const t = e.target;
    if (t.closest('input, select, textarea, .xp-trackset, .xp-extra')) return;
    if (t.closest(TERM) && (e.key === ' ' || e.key === 'Enter' || e.key === 'Escape')) return; // handled by wireTerms
    const onButton = t.tagName === 'BUTTON';
    const k = e.key;
    if ((k === ' ' || k === 'k' || k === 'K') && !onButton) { e.preventDefault(); toggle(); }
    else if (k === 'ArrowRight') { e.preventDefault(); next(); }
    else if (k === 'ArrowLeft') { e.preventDefault(); prev(); }
    else if (k === 'Home') { e.preventDefault(); home(); }
    else if (k === 'End') { e.preventDefault(); seekStep(steps.length - 1); userMoved(); }
    else if (k === 'm' || k === 'M') { if (narr?.hasAudio) { e.preventDefault(); bMute.click(); } }
    else if (k === 'c' || k === 'C') { e.preventDefault(); setCC(!cc); }
    else if (k === 'f' || k === 'F') { if (fsSupported()) { e.preventDefault(); toggleFullscreen(); } }
    else if (k === '>' || k === '<') { e.preventDefault(); setSpeed(SPEEDS[clamp(SPEEDS.indexOf(speed) + (k === '>' ? 1 : -1), 0, SPEEDS.length - 1)]); }
    else if (k === 'PageDown' || k === 'PageUp') {
      e.preventDefault();
      const c = Math.max(0, committedIndex());
      const list = chapters.filter((x) => steps.some((s) => s.chapter === x.id));
      const ci = list.findIndex((x) => x.id === steps[c].chapter);
      const tgt = list[clamp(ci + (k === 'PageDown' ? 1 : -1), 0, list.length - 1)];
      const j = steps.findIndex((s) => s.chapter === tgt.id);
      if (j >= 0) { jumpTo(j); userMoved(); }
    }
  });
  // Scrubbing
  let scrubbing = false, wasPlaying = false;
  const posFromX = (x) => { const r = trackEl.getBoundingClientRect(); return clamp((x - r.left) / r.width, 0, 1) * total; };
  scrub.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    clearPan();
    scrubbing = true; wasPlaying = playing && stopAt === null; pause();
    scrub.setPointerCapture(e.pointerId);
    root.classList.add('is-scrubbing');
    ended = false;
    renderAt(posFromX(e.clientX)); userMoved();
  });
  let tipText = '';
  function positionTip(clientX) {
    const sr = scrub.getBoundingClientRect();
    // Reset layout position to (0, 0) before measuring so layout never computes scrollWidth
    // with new wider text sitting at a previous right-edge offset; commit final left/top
    // (not transform) so the final coordinates always reach layout.
    tip.style.left = '0px';
    tip.style.top = '0px';
    const tr = tip.getBoundingClientRect();
    const tipW = Math.ceil(tr.width || tip.offsetWidth || 0);
    const tipH = Math.ceil(tr.height || tip.offsetHeight || 0);
    const vw = typeof innerWidth === 'number' && innerWidth > 0 ? innerWidth : sr.right;
    const vh = typeof innerHeight === 'number' && innerHeight > 0 ? innerHeight : Math.max(sr.bottom + tipH + 16, 600);
    const minX = Math.max(0, -sr.left);
    const maxX = Math.min(sr.width - tipW, vw - sr.left - tipW);
    const rawX = clientX - sr.left - tipW / 2;
    const iMinX = Math.ceil(minX);
    const iMaxX = Math.floor(maxX);
    let x;
    if (iMinX <= iMaxX) x = clamp(Math.round(rawX), iMinX, iMaxX);
    else if (minX <= maxX) x = Math.round(clamp(rawX, minX, maxX));
    else x = Math.round(clamp(rawX, -sr.left, Math.max(-sr.left, vw - sr.left - tipW)));
    const header = !isFullscreen() ? document.querySelector('.site-header') : null;
    const hr = header ? header.getBoundingClientRect() : null;
    const safeTop = hr && hr.bottom > 0 && hr.top <= 1 && hr.bottom < vh / 2 ? Math.ceil(hr.bottom) + 4 : 4;
    const gap = 4;
    const aboveTop = sr.top - gap - tipH;
    const belowTop = sr.bottom + gap;
    let viewTop;
    if (aboveTop >= safeTop) viewTop = aboveTop;
    else if (belowTop + tipH <= vh - 4) viewTop = belowTop;
    else viewTop = clamp(belowTop, 4, Math.max(4, vh - tipH - 4));
    const y = Math.round(viewTop - sr.top);
    tip.dataset.side = viewTop < sr.top ? 'above' : 'below';
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }
  scrub.addEventListener('pointermove', (e) => {
    const p = posFromX(e.clientX);
    const { i } = locate(p);
    const nextText = `${i + 1}. ${strip(steps[i].title)}`;
    tip.hidden = false;
    if (nextText !== tipText) { tipText = nextText; tip.textContent = nextText; }
    positionTip(e.clientX);
    if (scrubbing) renderAt(p);
  });
  scrub.addEventListener('pointerleave', () => { tip.hidden = true; });
  const endScrub = (e) => {
    if (!scrubbing) return;
    scrubbing = false; root.classList.remove('is-scrubbing');
    try { scrub.releasePointerCapture(e.pointerId); } catch { /* not captured */ }
    lastAnn = -1; renderAt(pos);
    if (wasPlaying) play();
  };
  scrub.addEventListener('pointerup', endScrub);
  scrub.addEventListener('pointercancel', endScrub);
  // Term definitions, as the site's glossary terms behave (WCAG 2.1 SC 1.4.13). A mouse opens a definition
  // on hover; it stays open while the pointer is over the term or the definition (300 ms grace to cross the
  // gap). A touch or pen tap toggles it: a tap fires emulated hover and focus events before its click, so
  // only the click decides. Keyboard focus opens it, Enter or Space toggles it, Escape, blur and scrolling
  // close it. One definition box (the site's .term-pop look) serves the subtitles, the step panel, the
  // symbol legend and the transcript.
  for (const host of [sub, capBox, transcript].filter(Boolean)) wireTerms(host);

  // ---------- site signals ----------
  siteCtx?.onThemeChange?.(() => { stateDirty = true; committed = null; renderAt(pos, { announce: false }); });
  siteCtx?.onLevelChange?.((lvl) => setTrack(lvl === 'expert' ? 'expert' : 'guided'));
  reducedQ.addEventListener('change', () => { root.classList.toggle('is-reduced', reducedQ.matches); stateDirty = true; committed = null; renderAt(pos, { announce: false }); });
  root.classList.toggle('is-reduced', reducedQ.matches);

  // Deep links (letters, digits and . _ ~ - only): #step-N is step N of the current track; #step-<step id>
  // names a step semantically (any optimizer sequence, either track); either may end in -tP, P percent
  // into that step's transition. A video may resolve semantic links itself (opts.resolveHash), for
  // example to switch the optimizer sequence that contains the step.
  const HASH = /^#step-(?:(\d+)|([A-Za-z][A-Za-z0-9._~-]*?))(?:-t(\d{1,3}))?$/;
  function seekIndex(i, pct) {
    i = clamp(i, 0, steps.length - 1);
    pause();
    clearPan();
    if (pct !== undefined && pct !== null && !reducedQ.matches) { ended = false; renderAt(layout[i].t0 + layout[i].anim * clamp(pct, 0, 99) / 100); }
    else seekStep(i);
  }
  function seekSid(sid, pct) {
    let i = steps.findIndex((x) => sidOf(x) === sid || x.id === sid);
    if (i < 0) {
      // A step of the other track: switch tracks, then seek.
      const other = fullVideo.steps.find((x) => (sidOf(x) === sid || x.id === sid) && !inTrack(x, track));
      const t = other && Object.keys(TRACKS).find((k) => inTrack(other, k));
      if (!t) return false;
      setTrack(t);
      i = steps.findIndex((x) => sidOf(x) === sid || x.id === sid);
      if (i < 0) return false;
    }
    seekIndex(i, pct);
    return true;
  }
  function fromHash(scroll) {
    const m = HASH.exec(location.hash);
    if (!m) return false;
    const pct = m[3] !== undefined ? parseInt(m[3], 10) : null;
    let done = false;
    if (m[1]) { seekIndex(parseInt(m[1], 10) - 1, pct); done = true; }
    else {
      if (opts.resolveHash) done = opts.resolveHash({ index: null, sid: m[2], pct }, api) === true;
      if (!done) done = seekSid(m[2], pct);
    }
    if (done && scroll) requestAnimationFrame(() => root.scrollIntoView({ block: 'center', behavior: reducedQ.matches ? 'auto' : 'smooth' }));
    return done;
  }
  addEventListener('hashchange', () => fromHash(true));

  // A video does not run unseen, unless its voice is talking (then it is like a podcast while you read).
  try {
    new IntersectionObserver((es) => {
      for (const e of es) {
        if (e.isIntersecting) { if (narr?.hasAudio && !muted && lastWarmStep < 0) { lastWarmStep = 0; warmAhead(); } continue; }
        if (playing && stopAt === null && !(narrationOn() && voice.el && !voice.el.paused)) pause();
      }
    }, { threshold: 0 }).observe(screen);
  } catch { /* old browser */ }
  // Subtitle chunks depend on the width: re-chunk when the player is resized. The screen is observed (its
  // size follows the width only), not the player, whose height changes with the subtitles themselves.
  try {
    let lastW = 0;
    new ResizeObserver((es) => {
      const w = Math.round(es[0].contentRect.width);
      if (w === lastW) return;
      lastW = w; subKey = ''; capKey = '';
      updateCamMode();
      if (layout.length) { renderAt(pos, { announce: false }); paintTrack(); }
    }).observe(screen);
  } catch { /* old browser */ }

  // ---------- narration data ----------
  async function loadData() {
    try {
      const data = await loadNarration({ ctx: siteCtx, ...(opts.narration || {}) });
      const texts = [];
      for (const [t, vids] of Object.entries(data.narration?.tracks || {})) {
        for (const [v, list] of Object.entries(vids || {})) for (const e of Array.isArray(list) ? list : []) if (e && typeof e.text === 'string') texts.push([t, v, e]);
      }
      if (!trace && texts.some(([, , e]) => e.text.includes('{{')) && siteCtx?.data) {
        try { trace = await siteCtx.data('explainer-trace'); } catch { trace = null; }
      }
      if (data.manifest) {
        await Promise.all(texts.map(async ([t, v, e]) => { textSha.set(`${t}/${v}/${e.step}`, await sha256Hex(resolveText(e.text, trace))); }));
      }
      narr = data;
    } catch (err) {
      console.error('explainer: narration data failed to load', err);
    }
    // Rebuild the cues and step lengths, keeping the viewer where they are.
    if (!steps.length) { root.dataset.ready = '1'; return; }
    const { i, local } = locate(pos);
    const L = layout[i];
    const where = pos <= EPS ? { k: 'zero' } : local >= L.body - EPS ? { k: 'rest', i } : local < L.anim ? { k: 'anim', i, f: local / L.anim } : { k: 'narr', i, at: local };
    cueCache.clear();
    buildCues();
    dispose(); committed = null; stateDirty = true;
    measureAnims();
    relayout();
    renderTranscript();
    shownStep = -1; textKey = ''; subKey = ''; capKey = ''; symsKey = '';
    const was = playing;
    if (where.k === 'zero') renderAt(0, { announce: false });
    else if (where.k === 'rest') renderAt(restPos(where.i), { announce: false });
    else if (where.k === 'anim') renderAt(layout[where.i].t0 + where.f * layout[where.i].anim, { announce: false });
    else renderAt(layout[where.i].t0 + Math.min(where.at, layout[where.i].body), { announce: false });
    const cr = narr?.credit();
    credit.hidden = !cr;
    if (cr) {
      // "Narration voice: Kokoro-82M (af_heart), Apache-2.0"; the full model reference (with its revision) on hover.
      const model = String(cr.model).replace(/\s*\(.*\)\s*$/, '');
      credit.textContent = `Narration voice: ${model}${cr.voice ? ` (${cr.voice})` : ''}${cr.license ? `, ${cr.license}` : ''}`;
      credit.title = `${cr.model}${cr.voice ? `, voice ${cr.voice}` : ''}${cr.license ? `, license ${cr.license}` : ''}`;
    }
    audioGroup.hidden = !narr?.hasAudio;
    root.classList.toggle('has-audio', !!narr?.hasAudio);
    paintPlay(true);
    if (was) syncVoice();
    root.dataset.narration = narr?.hasAudio ? 'audio' : narr?.hasText ? 'text' : 'captions';
    root.dataset.ready = '1';
  }

  // ---------- go ----------
  const api = {
    el: root, ctx, extra, prov, notice,
    set provText(v) { provDefault = v || ''; showCaption(locate(pos).i); },
    get steps() { return steps; },
    get video() { return fullVideo; },
    get index() { return Math.max(0, committedIndex()); },
    get track() { return track; },
    // A new step sequence starts from empty layers, so no scene of the previous sequence lingers.
    setVideo(v, keepId) {
      const was = playing && stopAt === null;
      pause(); voice.reset(); dispose();
      for (const g of layerMap.values()) g.textContent = '';
      v.setup?.(ctx);
      install(v, keepId);
      if (was) play();
    },
    setTrack, followTo, seekStep, seekSid, play, pause, stop, next, prev,
    /** Test hooks: drive time and audio by hand (no effect unless called). */
    debug: {
      useClock(c) { if (raf) { clock.caf(raf); raf = 0; } clock = c; if (playing) { last = clock.now(); raf = clock.raf(frame); } },
      useAudio(create) { pause(); voice.setFactory(create); },
      /** Render position p, paused (subtitles re-measured, as after a resize). */
      seek(p) { pause(); ended = false; subKey = ''; capKey = ''; renderAt(p, { announce: false }); },
      get voice() { return voice; },
      get layout() { return layout.map((L, i) => ({ ...L, id: steps[i].id, clip: cues[i]?.clip?.key || null, cueDur: cues[i]?.cue.dur || 0, source: cues[i]?.source })); },
      get cues() { return cues; },
      get problems() { return problems.slice(); },
      /** The follow camera: mode and, on narrow stages, the planned frame of every step. */
      get follow() { return { mode: camMode, whole: wholeView, plan, pan: panOff }; },
      /** Test controls: remove features by name ('keep-place', 'step-links', 'bridges', 'focus', 'reduced-cut'),
       *  or give them all back with no names; the stage and the transcript are rendered again. */
      without(...names) {
        disabled.clear();
        for (const n of names) disabled.add(n);
        plan = null; shownStep = -1; textKey = ''; subKey = ''; capKey = ''; symsKey = '';
        renderTranscript();
        if (layout.length) renderAt(pos, { announce: false });
        return [...disabled];
      },
      state() {
        const { i, local } = locate(pos);
        return { pos, total, playing, ended, stopAt, i, local, track, speed, muted, volume, cc, size, loading: isLoading,
          clip: voice.clip?.key || null, audible: !!(voice.el && !voice.el.paused), committed: committedIndex() };
      },
    },
  };
  ctx.player = api;
  stage._xp = api; // handle for tests and tools (an expando on the stage element, not a global)
  // Initial controls state
  bCC.setAttribute('aria-pressed', String(cc)); setCC(cc);
  setSize(size);
  vol.value = String(volume); vol.style.setProperty('--v', `${volume * 100}%`); vol.setAttribute('aria-valuetext', `${Math.round(volume * 100)} percent`);
  setMuted(muted);
  syncFullscreen();
  fullVideo.setup?.(ctx);
  updateCamMode();
  install(fullVideo, null, { at: 'zero' });
  paintTrack();
  opts.onReady?.(api);
  if (!fromHash(true)) renderAt(0, { announce: false });
  paintPlay(true);
  const ready = loadData();
  // Fonts change text metrics; rebuild and re-render once they are ready (no layout jump in the stage).
  Promise.all([document.fonts?.ready, ready]).then(() => { dispose(); stateDirty = true; committed = null; subKey = ''; capKey = ''; renderAt(pos, { announce: false }); paintTrack(); });
  return api;
}
