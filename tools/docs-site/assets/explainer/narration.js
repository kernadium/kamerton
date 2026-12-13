// Narration engine of the explainer player: voice-over audio, subtitles and transcript text.
//
// Data (every file is optional; without them the player shows subtitles built from the step captions):
//   data/explainer/narration.json       kamerton.docs-explainer-narration/v1: per track and video id,
//                                       [{ step, text, terms: [{ phrase, token }] }]. Text may hold the storyboard
//                                       placeholder {{/json/pointer|n}}, resolved here against the trace with the
//                                       same functions the voice build uses (core.js), so subtitles and speech agree.
//   data/explainer/glossary.json        symbol → full name, one-line plain meaning, colour token.
//   data/explainer/audio/manifest.json  kamerton.docs-explainer-audio/v1: per track, video and step
//                                       { file, duration_ms, sha256, text_sha256, words: [{ text, start_ms, end_ms }] }.
//   data/explainer/storyboard.json      the steps of each track; here only how the tracks pair up: each step's
//                                       compare_with (the other track's steps that teach the same moment) and each
//                                       chapter's bridge ("The same ideas, written as maths" / "in plain words").
//
// Pieces:
//   loadNarration(base)  fetches the four files once per base URL; a missing file is not an error.
//   buildCue()           one step's text as tokens and sentences with times: word timings from the manifest,
//                        even pacing without them. Key terms carry a colour role; maths symbols are marked.
//   chunkCue()           splits sentences into subtitle chunks of at most two lines at the current width.
//   Voice                one <audio> element slaved to the player's playhead: one clip at a time, seek, rate
//                        with preserved pitch, mute, volume, a loading state and lazy prefetch.
//   *HTML()              markup for the subtitle line, the step text and the transcript.
import { resolvePointer, formatNumber } from './core.js';

export const NARRATION_SCHEMA = 'kamerton.docs-explainer-narration/v1';
export const AUDIO_SCHEMA = 'kamerton.docs-explainer-audio/v1';
export const DEFAULT_AUDIO_PREFIX = 'assets/explainer/audio/';

// ---------- data ----------
async function readBundled(ctx, key) {
  if (ctx?.data) {
    try { return await ctx.data(key); } catch { return null; }
  }
  const bundled = globalThis.KAMERTON?.data;
  return bundled && key in bundled ? bundled[key] : null;
}

/** Narration text, glossary, storyboard and optional audio manifest from bundled page data. */
export async function loadNarration(options = {}) {
  const opts = options && typeof options === 'object' ? options : {};
  const ctx = opts.ctx ?? (typeof opts.data === 'function' ? opts : null);
  const [narration, glossary, manifest, storyboard] = await Promise.all([
    opts.narration !== undefined ? opts.narration : readBundled(ctx, 'explainer-narration'),
    opts.glossary !== undefined ? opts.glossary : readBundled(ctx, 'explainer-glossary'),
    opts.manifest !== undefined ? opts.manifest : readBundled(ctx, 'explainer-audio-manifest'),
    opts.storyboard !== undefined ? opts.storyboard : readBundled(ctx, 'explainer-storyboard'),
  ]);
  return new NarrationData({
    narration,
    glossary,
    manifest,
    storyboard,
    audioPrefix: opts.audioPrefix ?? DEFAULT_AUDIO_PREFIX,
  });
}

/** Colour roles of the player and scenes (CSS classes xk-role-*, xp-t-*): one per semantic token. */
const ROLE_OF = {
  act: 'act', input: 'act', inputs: 'act', activation: 'act', activations: 'act', hidden: 'act', 'hidden-value': 'act', 'hidden-values': 'act',
  stream: 'act', residual: 'act', 'residual-stream': 'act', prediction: 'act', predictions: 'act', output: 'act', outputs: 'act', token: 'act', x: 'act',
  w: 'w', weight: 'w', weights: 'w', parameter: 'w', parameters: 'w', param: 'w', params: 'w', bias: 'w', gain: 'w',
  gate: 'gate', gates: 'gate', 'gate-value': 'gate',
  grad: 'grad', gradient: 'grad', gradients: 'grad', blame: 'grad', backward: 'grad',
  opt: 'opt', optimizer: 'opt', 'optimizer-state': 'opt', state: 'opt', moment: 'opt', moments: 'opt', momentum: 'opt', memory: 'opt',
  'learning-rate': 'opt', lr: 'opt', update: 'opt', step: 'opt',
  loss: 'loss', error: 'loss', errors: 'loss', miss: 'loss', target: 'loss', targets: 'loss',
};
const VIZ_ROLE = ['act', 'w', 'gate', 'grad', 'opt', 'loss'];
/** A colour token (from narration terms or the glossary) as a player role, or null when unknown. */
export function roleOf(token) {
  if (!token) return null;
  const t = String(token).trim().toLowerCase().replace(/^--/, '').replace(/^xp-|^xk-role-|^xc-|^c-/, '').replace(/[\s_]+/g, '-');
  if (ROLE_OF[t]) return ROLE_OF[t];
  const v = /^viz-([1-6])$/.exec(t);
  if (v) return VIZ_ROLE[+v[1] - 1];
  if (t.endsWith('s') && ROLE_OF[t.slice(0, -1)]) return ROLE_OF[t.slice(0, -1)];
  return null;
}

/** glossary.json: { terms: { <id>: { symbol, aliases, name, short, plural, meaning, token, videos } } }.
 *  Terms are keyed by id because one letter can mean different things in different videos. */
function normGlossary(g) {
  if (!g || typeof g !== 'object') return [];
  let list = Array.isArray(g) ? g : ['terms', 'symbols', 'entries', 'items'].map((k) => g[k]).find(Array.isArray);
  if (!list) {
    const map = ['terms', 'symbols', 'entries'].map((k) => g[k]).find((v) => v && typeof v === 'object') || {};
    list = Object.entries(map).filter(([, v]) => v && typeof v === 'object' && !Array.isArray(v)).map(([k, v]) => ({ id: k, ...v }));
  }
  return list.map((e) => ({
    id: e.id ?? e.key ?? e.symbol ?? null,
    symbol: e.symbol ?? e.sym ?? null,
    name: e.name ?? e.full_name ?? e.fullName ?? e.label ?? '',
    meaning: e.meaning ?? e.plain ?? e.description ?? '',
    token: e.token ?? e.colour ?? e.color ?? e.role ?? null,
    aliases: Array.isArray(e.aliases) ? e.aliases.filter((a) => typeof a === 'string') : [],
    videos: Array.isArray(e.videos) ? e.videos : null,
  })).map((e) => ({ ...e, role: roleOf(e.token) })).filter((e) => e.id && (e.symbol || e.name));
}

export class NarrationData {
  constructor({ narration = null, glossary = null, manifest = null, storyboard = null, audioPrefix = DEFAULT_AUDIO_PREFIX } = {}) {
    this.narration = narration && typeof narration.tracks === 'object' ? narration : null;
    this.storyboard = storyboard && typeof storyboard.videos === 'object' ? storyboard : null;
    this.manifest = manifest && typeof manifest.tracks === 'object' ? manifest : null;
    const prefix = String(audioPrefix || DEFAULT_AUDIO_PREFIX);
    this.audioPrefix = prefix.endsWith('/') ? prefix : `${prefix}/`;
    this.glossary = normGlossary(glossary);
    this.terms = new Map(this.glossary.map((e) => [e.id, e]));
    this.symbolMaps = new Map();
    this.problems = [];
  }
  /** A glossary term by id. */
  term(id) { return (id && this.terms.get(id)) || null; }
  /** symbol → term for one step's videos (a term without `videos` counts for all). */
  symbolsFor(videoKeys = []) {
    const key = videoKeys.join('|');
    if (!this.symbolMaps.has(key)) {
      const m = new Map();
      for (const e of this.glossary) {
        if (e.videos && !e.videos.some((v) => videoKeys.includes(v))) continue;
        for (const s of [e.symbol, ...e.aliases]) if (s && !m.has(String(s))) m.set(String(s), e);
      }
      this.symbolMaps.set(key, m);
    }
    return this.symbolMaps.get(key);
  }
  get hasText() { return !!this.narration; }
  /** Groups to search: the step's own first, then the optimizer groups of the same page ('optim.*'),
   *  never another page's main video (step ids are unique within a page, not across pages). */
  groups(T, videoKeys) {
    const own = videoKeys.filter((v) => T[v]);
    const page = Object.keys(T).filter((v) => v.startsWith('optim.') && !own.includes(v));
    return [...own, ...page];
  }
  get hasAudio() { return !!this.manifest && Object.values(this.manifest.tracks).some((v) => v && Object.keys(v).length); }
  /** { text, terms, video, step } for the first video key and step key that has an entry. */
  entry(track, videoKeys, stepKeys) {
    const T = this.narration?.tracks?.[track];
    if (!T) return null;
    for (const v of this.groups(T, videoKeys)) {
      const list = T[v];
      if (!Array.isArray(list)) continue;
      for (const id of stepKeys) {
        const e = list.find((x) => x && x.step === id);
        if (e && typeof e.text === 'string') return { text: e.text, terms: Array.isArray(e.terms) ? e.terms : [], video: v, step: id };
      }
    }
    return null;
  }
  /** The audio clip of a step: { url, durationMs, words, textSha256, key } or null. */
  clip(track, videoKeys, stepKeys) {
    const T = this.manifest?.tracks?.[track];
    if (!T) return null;
    for (const v of this.groups(T, videoKeys)) {
      const m = T[v];
      if (!m || typeof m !== 'object') continue;
      for (const id of stepKeys) {
        const c = m[id];
        if (c && typeof c.file === 'string' && Number.isFinite(c.duration_ms) && c.duration_ms > 0) {
          return { url: `${this.audioPrefix}${c.file}`, durationMs: c.duration_ms, words: Array.isArray(c.words) && c.words.length ? c.words : null,
            textSha256: c.text_sha256 || null, sha256: c.sha256 || null, key: `${track}/${v}/${id}` };
        }
      }
    }
    return null;
  }
  /** The storyboard step `id` in the first of the step's videos that has it: { step, chapter, video } or null. */
  storyStep(videoKeys, id) {
    const V = this.storyboard?.videos;
    if (!V || !id) return null;
    for (const v of this.groups(V, videoKeys)) {
      for (const ch of V[v]?.chapters || []) {
        const step = (ch.steps || []).find((x) => x && x.id === id);
        if (step) return { step, chapter: ch, video: v };
      }
    }
    return null;
  }
  /** The other track's steps that teach the same moment as step `id` (storyboard compare_with), or null. */
  compareOf(videoKeys, id) {
    const c = this.storyStep(videoKeys, id)?.step?.compare_with;
    return Array.isArray(c) && c.length ? c.filter((x) => typeof x === 'string' && x) : null;
  }
  /** A chapter's bridge for `track`: { text, to: [the other track's step ids], track: the other track }, or null. */
  bridgeOf(videoKeys, chapter, track) {
    const V = this.storyboard?.videos;
    if (!V) return null;
    for (const v of this.groups(V, videoKeys)) {
      const b = (V[v]?.chapters || []).find((c) => c.id === chapter)?.bridge?.[track];
      if (b && typeof b.text === 'string' && Array.isArray(b.to) && b.to.length) return { text: b.text, to: b.to.slice(), track: track === 'expert' ? 'guided' : 'expert', video: v };
    }
    return null;
  }
  credit() {
    const m = this.manifest;
    if (!m || !this.hasAudio) return null;
    return { voice: m.voice || '', model: m.model || '', license: m.model_license || '' };
  }
}

// ---------- text ----------
const PLACEHOLDER = /\{\{\s*(\/[^|}]*?)\s*(?:\|\s*(\d+)\s*)?\}\}/g; // the storyboard placeholder (core.js)
/** Resolve {{/json/pointer|n}} against the trace, exactly as core.js renderCaption (FP32 pointers). */
export function resolveText(text, trace, problems) {
  return String(text ?? '').replace(PLACEHOLDER, (m, ptr, dec) => {
    try { return formatNumber(resolvePointer(trace, ptr), dec === undefined ? 3 : Number(dec)); }
    catch (err) { problems?.push(`${ptr}: ${err.message}`); return '…'; }
  });
}

export async function sha256Hex(text) {
  try {
    if (!globalThis.crypto?.subtle) return null;
    const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
    return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
  } catch { return null; }
}

/** A step caption written as HTML (the fallback when narration.json has no entry): plain text plus the
 *  coloured phrases of its role spans. <sub>/<sup> become _x and ^x, so symbols render as maths. */
export function htmlToNarration(markup) {
  const box = document.createElement('div');
  box.innerHTML = String(markup ?? '');
  for (const s of box.querySelectorAll('sub')) s.replaceWith(`_${s.textContent}`);
  for (const s of box.querySelectorAll('sup')) s.replaceWith(`^${s.textContent}`);
  const terms = [];
  for (const s of box.querySelectorAll('[class*="xc-"], [class*="c-"]')) {
    const m = /(?:^|\s)(?:xc|c)-(act|w|gate|grad|opt|loss)(?:\s|$)/.exec(s.className);
    if (m && s.textContent.trim()) terms.push({ phrase: s.textContent.trim(), token: m[1] });
  }
  return { text: box.textContent.replace(/\s+/g, ' ').trim(), terms };
}

export const normWord = (w) => String(w).toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^\p{L}\p{N}]+/gu, '');
const NUM = /^[([]?[\u2212-]?\d[\d,]*(?:\.\d+)?(?:[%\u00d7)\],;:.]*)?$/;
const EDGE = /^([([{"“‘']*)(.*?)([)\]}"”’',;:.!?…]*)$/su;
const CONJ = new Set(['and', 'but', 'so', 'which', 'because', 'then', 'while', 'where', 'when', 'that', 'or', 'with', 'into', 'from', 'to', 'by']);
// Words a subtitle line should not end on ("…over the root of the").
const WEAK_END = new Set(['the', 'a', 'an', 'of', 'to', 'in', 'on', 'at', 'by', 'for', 'with', 'and', 'or', 'but', 'its', 'their', 'our', 'your', 'this',
  'that', 'these', 'those', 'is', 'are', 'was', 'were', 'be', 'as', 'from', 'into', 'than', 'each', 'every', 'one', 'two', 'its', 'his', 'her']);
const ABBR = /^(?:e\.g\.|i\.e\.|vs\.|etc\.|approx\.|cf\.|fig\.|eq\.|no\.)$/i;

function tokenize(text) {
  const out = [];
  const re = /\S+/g;
  let m;
  while ((m = re.exec(text))) {
    const raw = m[0];
    const [, lead, core, trail] = EDGE.exec(raw);
    out.push({ text: raw, lead, core, trail, at: m.index, end: m.index + raw.length, norm: normWord(raw), num: NUM.test(raw) && /\d/.test(raw) });
  }
  return out;
}

/** Split tokens into sentences (index ranges). */
function sentenceRanges(tokens, isSymbol) {
  const out = [];
  let k0 = 0;
  tokens.forEach((t, k) => {
    const next = tokens[k + 1];
    const ends = /[.!?…]["'”’)\]]*$/.test(t.text) && !ABBR.test(t.text) && !/^\d+\.$/.test(t.text);
    const nextStarts = !next || /^["'“‘([]?[\p{Lu}\p{N}]/u.test(next.text) || isSymbol(next.core);
    if (!next || (ends && nextStarts)) { out.push([k0, k]); k0 = k + 1; }
  });
  return out;
}

const WORDCH = /[\p{L}\p{N}]/u;
const NOT_SYMBOLS = new Set(['a', 'A', 'I']); // English words that are also glossary letters
/** Key terms: each phrase is an exact, case-sensitive substring of the text (narration.json); every
 *  occurrence that starts a word (a plural or possessive ending is allowed) colours the words it covers. */
function markTerms(tokens, text, terms, data, symbols) {
  let occ = 0; // one id per occurrence: its words form one focusable term
  for (const term of terms || []) {
    const phrase = String(term?.phrase ?? '').replace(/\s+/g, ' ').trim();
    if (!phrase) continue;
    const entry = data?.term(term.term) || null;
    const role = roleOf(term.token) ?? entry?.role ?? null;
    let from = 0, idx;
    while ((idx = text.indexOf(phrase, from)) >= 0) {
      from = idx + phrase.length;
      const before = text[idx - 1], rest = text.slice(from);
      if (before && WORDCH.test(before)) continue;
      const tail = /^(?:'s|’s|es|s)?/.exec(rest)[0];
      if (rest[tail.length] && WORDCH.test(rest[tail.length])) continue;
      const hit = tokens.filter((t) => t.end > idx && t.at < from + tail.length && !t.term);
      if (hit.length) occ++;
      hit.forEach((t, j) => {
        t.term = phrase; t.termId = term.term || null; t.entry = entry; t.role = role ?? t.role ?? null;
        t.termStart = j === 0; t.termEnd = j === hit.length - 1; t.occ = occ;
      });
    }
  }
  if (symbols?.size) {
    for (const t of tokens) {
      const g = NOT_SYMBOLS.has(t.core) ? null : symbols.get(t.core) ?? null;
      if (!g) continue;
      t.sym = g; t.entry = t.entry ?? g;
      t.role = t.role ?? g.role ?? null;
      if (!t.occ) { t.occ = ++occ; t.termStart = t.termEnd = true; }
    }
  }
}

// Word weights for even pacing and for duration estimates: letters plus pauses at punctuation.
function weightOf(t) {
  let w = Math.max(1, t.norm.length) + 1.6;
  if (t.num) w += 2;
  if (/[,;:—–]$/.test(t.text)) w += 3;
  if (/[.!?…]["'”’)\]]*$/.test(t.text)) w += 5;
  return w;
}
export const MS_PER_WEIGHT = 62; // ≈ 15 characters a second, a calm narration pace
/** Reading time of a text when no audio exists (also the subtitles-only step length). */
export function estimateMs(text) {
  const toks = tokenize(text);
  return Math.round(400 + toks.reduce((a, t) => a + weightOf(t), 0) * MS_PER_WEIGHT);
}

/** Align manifest words to display tokens (both normalised); unmatched tokens are interpolated. */
function alignTimes(tokens, words, dur) {
  const A = tokens.map((t) => t.norm);
  const W = words.map((w) => ({ n: normWord(w.text), s: +w.start_ms, e: +w.end_ms })).filter((w) => w.n && Number.isFinite(w.s) && Number.isFinite(w.e));
  const times = new Array(tokens.length).fill(null);
  if (W.length === A.length) {
    W.forEach((w, k) => { times[k] = { s: w.s, e: Math.max(w.e, w.s) }; });
  } else {
    // Longest common subsequence on normalised words (sequences are short).
    const n = A.length, m = W.length;
    const L = Array.from({ length: n + 1 }, () => new Int16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = A[i] === W[j].n ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    let i = 0, j = 0;
    while (i < n && j < m) {
      if (A[i] === W[j].n) { times[i] = { s: W[j].s, e: Math.max(W[j].e, W[j].s) }; i++; j++; }
      else if (L[i + 1][j] >= L[i][j + 1]) i++; else j++;
    }
  }
  // Interpolate the gaps between matched words by weight.
  let k = 0;
  while (k < tokens.length) {
    if (times[k]) { k++; continue; }
    let e = k;
    while (e < tokens.length && !times[e]) e++;
    const from = k > 0 ? times[k - 1].e : 0;
    const to = e < tokens.length ? times[e].s : dur;
    const ws = tokens.slice(k, e).map(weightOf);
    const tot = ws.reduce((a, b) => a + b, 0) || 1;
    let acc = from;
    for (let q = k; q < e; q++) {
      const d = (Math.max(0, to - from) * ws[q - k]) / tot;
      times[q] = { s: acc, e: acc + d };
      acc += d;
    }
    k = e;
  }
  return times;
}

function evenTimes(tokens, dur) {
  const ws = tokens.map(weightOf);
  const tot = ws.reduce((a, b) => a + b, 0) || 1;
  const lead = Math.min(160, dur * 0.04);
  const span = Math.max(1, dur - lead - Math.min(240, dur * 0.05));
  let acc = lead;
  return ws.map((w) => { const s = acc; acc += (span * w) / tot; return { s, e: acc }; });
}

/**
 * One step's narration as a cue.
 *   text      resolved plain text
 *   terms     [{ phrase, token }] key terms (coloured)
 *   data      NarrationData (glossary symbols) or null
 *   clip      the manifest clip (duration and word timings) or null
 *   timed     false: ignore the clip's word timings (stale audio) and pace evenly
 *   symbols   true: mark glossary symbols in the text (caption fallback only; narration uses names)
 */
export function buildCue({ text, terms = [], data = null, clip = null, timed = true, key = '', videos = [], symbols: findSymbols = false }) {
  const clean = String(text ?? '').replace(/\s+/g, ' ').trim();
  const tokens = tokenize(clean);
  // Narration is written in full names (it is spoken), so only caption text is searched for symbols.
  const symbols = data && findSymbols ? data.symbolsFor(videos) : null;
  markTerms(tokens, clean, terms, data, symbols);
  const dur = clip ? clip.durationMs : (clean ? estimateMs(clean) : 0);
  const times = clip?.words && timed ? alignTimes(tokens, clip.words, dur) : evenTimes(tokens, dur);
  tokens.forEach((t, k) => { t.t0 = Math.round(times[k].s); t.t1 = Math.max(t.t0 + 1, Math.round(times[k].e)); t.k = k; });
  const isSymbol = (c) => !!symbols?.has(c);
  const sentences = sentenceRanges(tokens, isSymbol).map(([k0, k1], s) => {
    for (let k = k0; k <= k1; k++) tokens[k].s = s;
    return { k0, k1, t0: tokens[k0].t0, t1: tokens[k1].t1, text: tokens.slice(k0, k1 + 1).map((t) => t.text).join(' ') };
  });
  return { key, text: clean, tokens, sentences, dur, timedWords: !!(clip?.words && timed), audio: !!clip };
}

/** The sentence index at narration time t (the last one started; -1 before the first). */
export function sentenceAt(cue, t) {
  let s = -1;
  for (let q = 0; q < cue.sentences.length; q++) if (t >= cue.sentences[q].t0 - 1) s = q;
  return s;
}

// ---------- subtitle chunks (two lines at most) ----------
let measureCtx = null;
/** A width function for the computed font of `el` (canvas text metrics, cached per font). */
export function measurer(el) {
  const cs = getComputedStyle(el);
  const font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  measureCtx = measureCtx || document.createElement('canvas').getContext('2d');
  const cache = new Map();
  return (s) => {
    if (cache.has(s)) return cache.get(s);
    measureCtx.font = font;
    const w = measureCtx.measureText(s).width;
    cache.set(s, w);
    return w;
  };
}

/** Width of one token as shown: numbers use tabular figures (every digit as wide as 0), symbols are
 *  MathML in the maths font (a little wider than the text font). */
function tokenWidth(t, measure) {
  if (t.num) return measure(t.text.replace(/\d/g, '0'));
  return measure(t.text) * (t.sym ? 1.15 : 1);
}
/** Lines needed for tokens k0..k1 at width W (greedy wrap, as the browser does for one paragraph). */
function linesFor(tokens, k0, k1, W, measure) {
  const sp = measure(' ');
  let lines = 1, x = 0;
  for (let k = k0; k <= k1; k++) {
    const w = tokenWidth(tokens[k], measure);
    if (x === 0) x = w;
    else if (x + sp + w <= W) x += sp + w;
    else { lines++; x = w; }
  }
  return lines;
}
const runWidth = (tokens, k0, k1, measure) => {
  let x = 0;
  for (let k = k0; k <= k1; k++) x += tokenWidth(tokens[k], measure) + (k > k0 ? measure(' ') : 0);
  return x;
};
/** For a chunk that needs two lines: the token after which to break so both lines are as even as
 *  possible (a break after punctuation is preferred when nearly as even). -1 when one line fits. */
export function balanceBreak(cue, chunk, W, measure) {
  const toks = cue.tokens;
  if (runWidth(toks, chunk.k0, chunk.k1, measure) <= W) return -1;
  let best = -1, bestCost = Infinity;
  for (let b = chunk.k0; b < chunk.k1; b++) {
    const a = runWidth(toks, chunk.k0, b, measure), c = runWidth(toks, b + 1, chunk.k1, measure);
    if (a > W || c > W) continue;
    let cost = Math.max(a, c) - Math.min(a, c) * 0.15;
    if (/[,;:—–]$/.test(toks[b].text)) cost -= W * 0.08;
    else if (WEAK_END.has(toks[b].norm)) cost += W * 0.12;
    if (toks[b].term && toks[b].termEnd === false) cost += W;
    if (cost < bestCost) { bestCost = cost; best = b; }
  }
  return best;
}

/** Split every sentence into chunks that fit `maxLines` lines at width W. Returns [{ k0, k1, t0, t1, s }]. */
export function chunkCue(cue, W, measure, maxLines = 2) {
  const toks = cue.tokens;
  const out = [];
  const breakScore = (k) => {
    // a break after token k: punctuation is best, a conjunction next is good, a weak last word is bad
    const t = toks[k], n = toks[k + 1];
    if (!n) return 0;
    if (t.term && t.termEnd === false) return -5; // never split a key term
    if (/[,;:—–]$/.test(t.text) || /^[—–]$/.test(n.text)) return 3;
    if (WEAK_END.has(t.norm)) return -3;
    if (CONJ.has(n.norm)) return 2;
    return 0;
  };
  for (const [s, sen] of cue.sentences.entries()) {
    let k0 = sen.k0;
    while (k0 <= sen.k1) {
      if (linesFor(toks, k0, sen.k1, W, measure) <= maxLines) { out.push([k0, sen.k1, s]); break; }
      // The longest fitting run, then the best break point in its last 45 %, balanced over what remains.
      let e = k0;
      while (e + 1 <= sen.k1 && linesFor(toks, k0, e + 1, W, measure) <= maxLines) e++;
      const remaining = sen.k1 - k0 + 1;
      const parts = Math.ceil(remaining / Math.max(1, e - k0 + 1));
      const ideal = k0 + Math.ceil(remaining / parts) - 1;
      let best = e, bestScore = -Infinity;
      for (let q = Math.max(k0, Math.floor(k0 + (e - k0) * 0.45)); q <= e; q++) {
        const sc = breakScore(q) * 10 - Math.abs(q - ideal) * 1.5 + (q === e ? 0.5 : 0);
        if (sc > bestScore) { bestScore = sc; best = q; }
      }
      if (best >= sen.k1) best = sen.k1;
      out.push([k0, best, s]);
      k0 = best + 1;
    }
  }
  // A chunk appears a moment before its first word (subtitles lead the voice slightly), but never
  // before the previous chunk's last word has been said.
  const list = out.map(([k0, k1, s]) => ({ k0, k1, s, t0: toks[k0].t0, t1: toks[k1].t1 }));
  list.forEach((c, q) => { c.show = q ? Math.max(c.t0 - SUB_EARLY_MS, list[q - 1].t1) : 0; });
  return list;
}
export const SUB_EARLY_MS = 120;

/** The chunk index shown at narration time t: the last chunk due (the first before speech). */
export function chunkAt(chunks, t) {
  let c = 0;
  for (let q = 0; q < chunks.length; q++) if (t >= (chunks[q].show ?? chunks[q].t0) - 1) c = q;
  return c;
}

// ---------- markup ----------
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const GREEK = /^[\u0370-\u03ff\u1f00-\u1fff]/u;
/** A short maths symbol as MathML (the site styles <math> with Temml's font): W_up, h^2, η, m̂. */
export function mathML(sym) {
  const m = /^([^_^]+)(?:_\{?([^}^]+)\}?)?(?:\^\{?([^}]+)\}?)?$/u.exec(sym);
  if (!m) return `<math><mi>${esc(sym)}</mi></math>`;
  const base = `<mi>${esc(m[1])}</mi>`;
  const sub = m[2] ? (/^\d+$/.test(m[2]) ? `<mn>${esc(m[2])}</mn>` : `<mi>${esc(m[2])}</mi>`) : '';
  const sup = m[3] ? (/^\d+$/.test(m[3]) ? `<mn>${esc(m[3])}</mn>` : `<mo>${esc(m[3])}</mo>`) : '';
  const inner = sub && sup ? `<msubsup>${base}${sub}${sup}</msubsup>` : sub ? `<msub>${base}${sub}</msub>` : sup ? `<msup>${base}${sup}</msup>` : base;
  return `<math>${inner}</math>`;
}
const looksMath = (core) => /^[A-Za-z\u0370-\u03ff][\u0300-\u036f]?(?:_[\p{L}\p{N}]+|_\{[^}]+\}|\^[\p{L}\p{N}\u2032']+)*$/u.test(core) || GREEK.test(core);

/** Tooltip text of a glossary term. Guided: full name and plain meaning. Expert: the symbol the
 *  visuals use, then the full name and meaning. */
export function tipOf(entry, track) {
  if (!entry || !entry.name) return '';
  const sym = track === 'expert' && entry.symbol ? `${entry.symbol} · ` : '';
  return `${sym}${entry.name}${entry.meaning ? `: ${entry.meaning}` : ''}`;
}
/** Inner markup of one token: maths symbols as MathML, numbers with tabular figures; a key term's colour
 *  and underline cover the word only, not its punctuation. */
function tokenInner(t) {
  if (t.sym && looksMath(t.core)) return `${esc(t.lead)}<span class="xp-sym">${mathML(t.core)}</span>${esc(t.trail)}`;
  if (t.num) return `<span class="xp-n">${esc(t.text)}</span>`;
  if ((t.role || t.entry) && t.core && (t.lead || t.trail)) return `${esc(t.lead)}<span class="xp-tc">${esc(t.core)}</span>${esc(t.trail)}`;
  return esc(t.text);
}
/** A token's word without its leading and trailing punctuation (those stay outside a term button). */
function coreInner(t) {
  if (t.sym && looksMath(t.core)) return `<span class="xp-sym">${mathML(t.core)}</span>`;
  if (t.num) return `<span class="xp-n">${esc(t.core)}</span>`;
  return esc(t.core);
}
const roleCls = (t) => (t.role ? ` xp-t xp-t-${t.role}` : t.entry ? ' xp-t' : '');
/** A term with a glossary entry opens its definition: a focusable button (role, tabindex, term id). */
const hasTip = (t, tips) => !!(tips && t.entry && t.occ);
// data-term-tip, not data-tip: the site's generic [data-tip] tooltip must not open a second box on terms.
const termAttrs = (t, tips, focusable) => ` role="button" tabindex="${focusable ? 0 : -1}" data-term-id="${esc(t.entry.id)}" data-term-tip="${esc(tipOf(t.entry, tips))}"`;

/** The subtitle line: one span per word (data-k), for the word-by-word highlight; an explicit break
 *  after token `breakAfter` makes two even lines (the box then fits the longer one).
 *  tips: false, 'guided' or 'expert'. A term with a definition is one button around its words; the
 *  other words are hidden from screen readers (the transcript is their text), so only the terms remain. */
export function chunkHTML(cue, chunk, { tips = false, breakAfter = -1, focusable = true } = {}) {
  const toks = cue.tokens;
  let out = '';
  for (let k = chunk.k0; k <= chunk.k1; k++) {
    const t = toks[k];
    const tip = hasTip(t, tips);
    if (tip && (k === chunk.k0 || toks[k - 1].occ !== t.occ)) out += `<span class="xp-term"${termAttrs(t, tips, focusable)}>`;
    out += `<span class="xp-w${roleCls(t)}" data-k="${k}"${tip ? '' : ' aria-hidden="true"'}>${tokenInner(t)}</span>`;
    if (tip && (k === chunk.k1 || toks[k + 1].occ !== t.occ)) out += '</span>';
    if (k < chunk.k1) out += k === breakAfter ? '<br>' : ' ';
  }
  return out;
}

/** A step's text as sentences (data-s), with terms coloured; used by the step panel and the transcript.
 *  A term with a definition is one focusable button; its punctuation stays outside.
 *  srNames adds a symbol's full name for screen readers; hidePlain hides the other words from them. */
export function sentencesHTML(cue, { tips = false, srNames = false, focusable = true, hidePlain = false } = {}) {
  const toks = cue.tokens;
  return cue.sentences.map((sen, s) => {
    const parts = [];
    let plain = [];
    const flush = () => {
      if (!plain.length) return;
      const text = plain.join(' ');
      parts.push(hidePlain ? `<span aria-hidden="true">${text}</span>` : text);
      plain = [];
    };
    for (let k = sen.k0; k <= sen.k1; k++) {
      const t = toks[k];
      if (!(t.role || t.entry)) { plain.push(tokenInner(t)); continue; }
      // One coloured group: this token and the following ones of the same occurrence.
      let e = k;
      while (t.occ && e + 1 <= sen.k1 && toks[e + 1].occ === t.occ) e++;
      const words = [];
      for (let q = k; q <= e; q++) {
        const u = toks[q];
        words.push(`${q > k ? esc(u.lead) : ''}${coreInner(u)}${q < e ? esc(u.trail) : ''}`);
      }
      const last = toks[e];
      const sr = srNames && t.sym?.name && looksMath(t.core) ? `<span class="xp-sr"> (${esc(t.sym.name)})</span>` : '';
      const attrs = hasTip(t, tips) ? termAttrs(t, tips, focusable) : '';
      const lead = t.lead ? (hidePlain ? `<span aria-hidden="true">${esc(t.lead)}</span>` : esc(t.lead)) : '';
      const trail = last.trail ? (hidePlain ? `<span aria-hidden="true">${esc(last.trail)}</span>` : esc(last.trail)) : '';
      flush();
      parts.push(`${lead}<span class="xp-term${roleCls(t)}"${attrs}>${words.join(' ')}${sr}</span>${trail}`);
      k = e;
    }
    flush();
    return `<span class="xp-s" data-s="${s}">${parts.join(' ')}</span>`;
  }).join(' ');
}

// ---------- the voice ----------
/**
 * One audio element, slaved to the player's playhead. sync() is called on every frame and on every change:
 * it plays the clip of the step under the playhead at the playhead's offset, or pauses. Switching clips
 * always pauses first, so two clips never sound at once.
 */
export class Voice {
  constructor({ create = () => new Audio(), onChange = () => {} } = {}) {
    this.create = create;
    this.onChange = onChange;
    this.el = null;
    this.clip = null;
    this.pending = false;
    this.failed = new Set();
    this.preloaded = new Map();
    this.customFactory = false;
    this.blocked = false;
    this.unlocked = false;
    this.waitingSince = 0;
  }
  setFactory(create) { this.reset(); this.create = create; this.el = null; this.customFactory = true; }
  element() {
    if (!this.el) {
      const a = this.create();
      a.preload = 'auto';
      try { a.preservesPitch = true; a.mozPreservesPitch = true; a.webkitPreservesPitch = true; } catch { /* read-only in some engines */ }
      const changed = () => this.onChange();
      for (const ev of ['waiting', 'playing', 'canplay', 'seeked', 'pause', 'ended', 'stalled']) a.addEventListener?.(ev, changed);
      a.addEventListener?.('error', () => { if (this.clip) this.failed.add(this.clip.url); this.pending = false; this.onChange(); });
      this.el = a;
    }
    return this.el;
  }
  srcFor(clip) { return clip.url; }
  /** Silence and forget the current clip. */
  reset() {
    const a = this.el;
    if (a) { try { a.pause(); } catch { /* gone */ } try { a.currentTime = 0; } catch { /* no media */ } }
    this.clip = null;
    this.pending = false;
  }
  /**
   * want = { clip, offsetMs, playing, rate, muted, volume, now }
   * Returns { audible, blocking, audioMs }: blocking means the clip should sound but is not ready yet,
   * so the player holds its playhead (the visible loading state). A clip that stays unready for
   * STALL_MS is given up for this visit: the step continues with subtitles only.
   */
  sync(want) {
    const r = this.step(want);
    if (r.blocking && want.now !== undefined) {
      if (!this.waitingSince) this.waitingSince = want.now;
      else if (want.now - this.waitingSince > Voice.STALL_MS && this.clip) {
        this.failed.add(this.clip.url);
        this.waitingSince = 0;
        try { this.el?.pause(); } catch { /* gone */ }
        this.pending = false;
        return { audible: false, blocking: false, audioMs: null, stalled: true };
      }
    } else this.waitingSince = 0;
    return r;
  }
  step({ clip, offsetMs, playing, rate = 1, muted = false, volume = 1 }) {
    const end = clip ? clip.durationMs - 25 : 0;
    const audible = !!(playing && !muted && !this.blocked && clip && !this.failed.has(clip.url) && offsetMs >= 0 && offsetMs < end);
    const a = this.el;
    if (!audible) {
      if (a && !a.paused) { try { a.pause(); } catch { /* gone */ } }
      if (!playing || !clip || clip !== this.clip) this.pending = false;
      return { audible: false, blocking: false, audioMs: null };
    }
    const el = this.element();
    if (el.volume !== volume) el.volume = volume;
    if (el.playbackRate !== rate) { el.playbackRate = rate; el.defaultPlaybackRate = rate; }
    if (this.clip !== clip) {
      // A new clip: stop the old one first, then load and start this one at the playhead's offset.
      try { el.pause(); } catch { /* not playing */ }
      this.clip = clip;
      el.src = this.srcFor(clip);
      try { el.currentTime = offsetMs / 1000; } catch { /* before metadata: start position is applied on load */ }
      this.start(el, offsetMs);
      return { audible: true, blocking: true, audioMs: null };
    }
    if (el.paused && !this.pending) {
      if (Math.abs(el.currentTime * 1000 - offsetMs) > 40) { try { el.currentTime = offsetMs / 1000; } catch { /* not seekable yet */ } }
      this.start(el, offsetMs);
      return { audible: true, blocking: true, audioMs: null };
    }
    const audioMs = el.currentTime * 1000;
    if (!this.pending && !el.seeking && Math.abs(audioMs - offsetMs) > 300) {
      // Drift or a jump inside the same step: move the audio to the playhead.
      try { el.currentTime = offsetMs / 1000; } catch { /* not seekable */ }
      return { audible: true, blocking: true, audioMs: null };
    }
    const ready = !this.pending && !el.seeking && (el.readyState === undefined || el.readyState >= 3);
    return { audible: true, blocking: !ready, audioMs: ready ? audioMs : null };
  }
  start(el, offsetMs) {
    this.pending = true;
    let p;
    try { p = el.play(); } catch (err) { p = Promise.reject(err); }
    const clip = this.clip;
    Promise.resolve(p).then(() => {
      if (this.clip !== clip) return;
      this.pending = false; this.unlocked = true;
      this.onChange();
    }, (err) => {
      if (this.clip !== clip) return;
      this.pending = false;
      if (err?.name === 'NotAllowedError') this.blocked = true; // no user gesture: subtitles only until the next Play
      else if (err?.name !== 'AbortError') this.failed.add(clip.url);
      this.onChange();
    });
    void offsetMs;
  }
  /** A user gesture (Play, Next, a transcript click) lifts an autoplay block and retries stalled clips. */
  gesture() { this.blocked = false; this.failed.clear(); this.waitingSince = 0; }
  /** Warm the browser media cache for upcoming clips using local <audio> elements (no network API). */
  warm(clips, keep = 6) {
    if (this.customFactory || typeof globalThis.Audio !== 'function') return;
    for (const c of clips) {
      if (!c || this.preloaded.has(c.url) || this.failed.has(c.url)) continue;
      try {
        const probe = new Audio();
        probe.preload = 'auto';
        probe.src = c.url;
        this.preloaded.set(c.url, probe);
        while (this.preloaded.size > keep) {
          const [oldest] = this.preloaded.keys();
          if (this.clip && this.clip.url === oldest) break;
          this.preloaded.delete(oldest);
        }
      } catch { /* preloading is optional */ }
    }
  }
}
Voice.STALL_MS = 6000;
