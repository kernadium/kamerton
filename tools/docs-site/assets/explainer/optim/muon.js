// Muon: a required optimizer of the project that is not built yet, so this
// scene is an educational comparison. It shows the momentum matrix of one 2 x 2 weight, its action on the unit circle
// drawn as an ellipse, and the Newton-Schulz iterations that morph the ellipse toward a circle while
// the singular-value bars converge into the quintic band ("approximately orthogonal", never
// "orthogonal"). Local frame 960 x 540. Ellipse outlines are drawn from the trace's matrices and its
// per-direction axes (presentation geometry); every printed number comes from the trace.
//
// Tracks: Expert shows the exact variant with its symbols; Guided says the same facts in words
// (tables, stretches, steps), adds a step for Muon's status in the project, skips the shape-scale step
// (1 for a square table) and ends with a recap.
import { Scene, accumulate, narrMs, beatAt, blink } from './scene.js';
import { el, chip, text, roll, fmt, sig, textWidth } from './draw.js';
import { tensorLabel } from './model.js';
import { shortTitle } from './cast.js';

const GUIDED_TENSOR = {
  'input_projection.weight': 'input weights', 'blocks.00000000.normalization_scale': 'block gains',
  'blocks.00000000.up_projection.weight': 'up weights', 'blocks.00000000.gate_projection.weight': 'gate weights',
  'blocks.00000000.down_projection.weight': 'down weights', 'final_normalization.normalization_scale': 'final gains',
  'output_projection.weight': 'output weights', 'output_projection.bias': 'output bias',
};

const P = { cx: 478, cy: 296, R: 128, ext: 1.42 };       // plane: centre, unit length, grid extent
const BARS = { x: [752, 816], w: 32, base: 470, k: 200 };  // singular-value bars
const MAT = { x: 36, cw: 84, ch: 44, gap: 6, up: -276 };
const N = 120;                                             // ellipse outline points

export const MUON_CAMERAS = {
  full: { x: 0, y: 0, w: 960, h: 540 },
  plane: { x: 210, y: 70, w: 750, h: 421.875 },
};
// Guided: a wider frame, so the card's and the plane's last lines stay above the subtitles and the title
// sits below the chapter chip.
export const MUON_CAMERAS_GUIDED = {
  full: { x: -88, y: -14, w: 1150, h: 1150 * 9 / 16 },
  plane: { x: 210, y: 70, w: 750, h: 421.875 },
};

const M2 = (A) => [[A[0][0], A[0][1]], [A[1][0], A[1][1]]];
const scaleM = (A, k) => A.map((row) => row.map((v) => v * k));
function ellipseD(A) {
  let d = '';
  for (let i = 0; i <= N; i++) {
    const t = (i / N) * Math.PI * 2;
    const x = A[0][0] * Math.cos(t) + A[0][1] * Math.sin(t);
    const y = A[1][0] * Math.cos(t) + A[1][1] * Math.sin(t);
    d += `${i ? 'L' : 'M'}${(P.cx + P.R * x).toFixed(2)},${(P.cy - P.R * y).toFixed(2)} `;
  }
  return d.trim() + ' Z';
}
const pt = (A, t) => [P.cx + P.R * (A[0][0] * Math.cos(t) + A[0][1] * Math.sin(t)), P.cy - P.R * (A[1][0] * Math.cos(t) + A[1][1] * Math.sin(t))];
const barY = (s) => BARS.base - s * BARS.k;
const I2 = [[1, 0], [0, 1]];
const SUBS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
const sub = (k) => String(k).split('').map((c) => SUBS[Number(c)]).join('');
const num = (v) => (v < 0 ? '−' : '') + String(Math.abs(v));
const typo = (s) => String(s ?? '').replace(/<-/g, '←').replace(/\^T/g, 'ᵀ').replace(/\|\|/g, '‖').replace(/X0/g, 'X₀').replace(/ \*\* 0\.5/g, '^0.5').replace(/2 x 2/g, '2 × 2').replace(/(\d)e-(\d+)/g, (_, a, e) => `${a} × 10⁻${e.split('').map((c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join('')}`).replace(/'/g, '’');
const firstSentence = (s) => String(s ?? '').split('. ')[0].replace(/\.$/, '') + '.';
const beforeParen = (s) => String(s ?? '').split(' (')[0].trim();

export function buildMuon(root, model, track = 'guided') {
  const m = model.muon;
  const GD = track !== 'expert';
  const S = new Scene(root, { class: 'optim-scene optim-muon', 'data-optim': 'muon', 'data-track': track });
  const g = S.g;
  const title = shortTitle(m.label);

  // Header.
  const hg = el('g', {}, g);
  S.add('hdr', hg);
  el('text', { class: 'o-title', x: 36, y: 72, text: title }, hg);
  const tw = textWidth(title, 30, 680);
  const pt1 = GD ? 'optional optimizer · real reference values' : 'canonical optional variant · OPT-STATE-001';
  const pw = Math.round(textWidth(pt1, 15) + 30);
  const pc = el('g', { class: 'o-prov-ref' }, hg);
  el('rect', { class: 'o-chip-bg', x: 36 + tw + 16, y: 45, width: pw, height: 34, rx: 17 }, pc);
  el('text', { x: 36 + tw + 16 + pw / 2, y: 67.5, 'text-anchor': 'middle', 'font-size': 15, text: pt1 }, pc);
  // Which table and which step (Guided: a chip under the title; Expert: the card's first line).
  if (GD) chip(S, 'who', g, { x: 36, y: 106, text: `the up weights · training step ${m.step}`, anchor: 'start', size: 15, h: 28 });

  // Variant card: the exact parameters recorded in the trace (Guided: the same facts in words).
  const D = m.definition, NSd = D.newton_schulz ?? {};
  const card = el('g', {}, g);
  S.add('card', card);
  // Guided moves the card down a little: the chip naming the table sits under the title there.
  const cy = GD ? 30 : 0;
  el('rect', { class: 'o-card', x: 36, y: 98 + cy, width: 888, height: 434 - cy, rx: 18 }, card);
  el('text', { class: 'o-caps', x: 64, y: 132 + cy, text: GD ? 'how this version of Muon works' : `the exact variant computed here · ${tensorLabel(m.parameter)}, training step ${m.step}` }, card);
  const src = m.source ?? {};
  const sourceNote = GD ? 'full-precision Muon (with AdamW for the rest)' : (src.contract ? `${typo(beforeParen(src.variant))} · ${src.contract}` : typo(beforeParen(src.variant)));
  el('text', { class: 'o-lab', x: 64, y: 162 + cy, text: sourceNote }, card);
  const wrap = (str, max) => {
    if (str.length <= max) return [str];
    const cut = str.lastIndexOf(', ', max) > 0 ? str.lastIndexOf(', ', max) + 1 : str.lastIndexOf(' ', max);
    return [str.slice(0, cut).trim(), str.slice(cut).trim()];
  };
  const kv = (x, y, k, v, max = 46) => {
    el('text', { class: 'o-caps', x, y, 'font-size': 12.5, text: k }, card);
    wrap(v, max).forEach((line, i) => el('text', { class: 'o-small', x, y: y + 23 + i * 21, text: line }, card));
  };
  const left = GD
    ? [
      ['momentum', `keeps ${num(m.beta)} of the old average, and looks one step ahead`],
      ['Newton–Schulz', `${m.iterations} rounds, each a few multiplications of tables`],
      ['fixed numbers', 'three fixed numbers, the same in every round'],
      ['start', 'divide the table by its overall size'],
      ['precision', '32-bit numbers throughout'],
    ]
    : [
      ['momentum', `β = ${num(m.beta)}${m.nesterov ? ', Nesterov EMA (ordered binary32)' : ''}`],
      ['Newton–Schulz', `${m.iterations} iterations`],
      ['coefficients', `(a, b, c) = (${m.coeffs.map(num).join(', ')})`],
      ['each iteration', typo(NSd.iteration).replace(/;\s+/g, ';  ')],
      ['start', typo(String(NSd.normalization ?? '').split('  (')[0])],
      ['precision', firstSentence(NSd.precision)],
    ];
  // Guided rows take the room their wrapped values need (a two-line value must not run into the next key).
  let ly = 230;
  left.forEach(([k, v], i) => {
    kv(64, GD ? ly : 200 + i * 52, k, v);
    ly += 36 + wrap(v, 46).length * 21;
  });
  // An outline around the parameter list, while the Expert narration reads the recipe out.
  S.add('card.hi', el('rect', { class: 'o-cell-hi r-s', x: 50, y: (GD ? 206 : 178), width: 452, height: GD ? ly - 206 + 6 : 338, rx: 14 }, g));
  if (GD) {
    kv(520, 234, 'shape', `shape scaling ${fmt(m.scale, 4)} for a 2 × 2 table`, 42);
    kv(520, 292, 'update', `learning rate ${num(m.lr)} and weight decay ${num(m.wd)}, as in AdamW`, 42);
  } else {
    kv(520, 204, 'shape scale', typo(String(D.scale ?? '').replace(/^shape_factor =\s*/, '').split('  (')[0]) + (m.scale !== undefined ? ` = ${fmt(m.scale, 4)} here` : ''), 42);
    kv(520, 262, 'rectangular', beforeParen(NSd.rectangular), 42);
    kv(520, 340, 'update', `η = ${num(m.lr)}, λ = ${num(m.wd)}, decay ${String(D.weight_decay ?? '').split(',')[0]}`, 42);
  }
  const chips = (y, title2, names, role) => {
    el('text', { class: 'o-caps', x: 520, y, 'font-size': 12.5, text: title2 }, card);
    let x = 520, yy = y + 10;
    for (const n of names) {
      const t = GD ? (GUIDED_TENSOR[n] ?? tensorLabel(n)) : tensorLabel(n);
      const w = textWidth(t, 14.5) + 24;
      if (x + w > 908) { x = 520; yy += 32; }
      const cg = el('g', { class: `r-${role}` }, card);
      el('rect', { class: 'o-chip-bg', x, y: yy, width: w, height: 26, rx: 13 }, cg);
      el('text', { x: x + w / 2, y: yy + 18, 'text-anchor': 'middle', 'font-size': 14.5, text: t }, cg);
      x += w + 8;
    }
  };
  chips(GD ? 374 : 398, 'updated by Muon', m.split.muon ?? [], 's');
  chips(GD ? 440 : 456, GD ? 'updated by AdamW, as usual' : 'updated by our AdamW arithmetic', m.split.adamw ?? [], 'w');

  // Guided: Muon's place in the project; no dates.
  if (GD) {
    const st = el('g', { class: 'r-s' }, g);
    S.add('status', st);
    el('rect', { class: 'o-card o-lens', x: 80, y: 150, width: 860, height: 300, rx: 18 }, st);
    el('rect', { class: 'o-chip-bg', x: 80, y: 150, width: 860, height: 300, rx: 18 }, st);
    el('text', { class: 'o-caps', x: 112, y: 192, style: 'fill: var(--r)', text: 'Muon in this project' }, st);
    const rows = [['status', 'optional, in two versions'], ['versions', 'full precision and 8-bit'], ['built in', 'the reference implementation'],
      ['and', 'the .NET educational engine'], ['every engine', 'includes AdamW']];
    rows.forEach(([k, v], i) => {
      if (k) el('text', { class: 'o-caps', x: 112, y: 240 + i * 42, 'font-size': 12.5, text: k }, st);
      el('text', { class: 'o-lab', x: 234, y: 241 + i * 42, text: v }, st);
    });
  }

  // Matrices on the left: G, M, U (which later shows the iterate X_k), and the weights W.
  const grid = (key, y, role) => {
    roll(S, `${key}.t`, g, { class: 'o-small o-muted', x: MAT.x, y: y - 12 });
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
      const x = MAT.x + b * (MAT.cw + MAT.gap), yy2 = y + a * (MAT.ch + MAT.gap);
      const cg = el('g', { class: `r-${role}` }, g);
      el('rect', { class: 'o-cell-bg', x, y: yy2, width: MAT.cw, height: MAT.ch, rx: 9 }, cg);
      S.add(`${key}.${a}${b}`, cg);
      roll(S, `${key}.${a}${b}.v`, g, { class: 'o-mono', x: x + MAT.cw / 2, y: yy2 + MAT.ch / 2 + 5.5, 'text-anchor': 'middle', 'font-size': 15.5, dy: 10 });
    }
    roll(S, `${key}.eq`, g, { class: 'o-tiny o-muted', x: MAT.x, y: y + 2 * MAT.ch + MAT.gap + 22 });
  };
  grid('G', GD ? 160 : 132, 'g'); grid('M', GD ? 284 : 270, 's'); grid('U', 408, 's'); grid('W', 300, 'w');

  // Plane: grid, axes, unit circle, ellipse, principal axes, tracer dots, exact-orthogonal ghosts.
  const pg = el('g', {}, g);
  S.add('plane', pg);
  const E = P.ext * P.R;
  for (const v of [-1, -0.5, 0.5, 1]) {
    el('line', { class: 'o-grid', x1: P.cx + v * P.R, x2: P.cx + v * P.R, y1: P.cy - E, y2: P.cy + E }, pg);
    el('line', { class: 'o-grid', y1: P.cy + v * P.R, y2: P.cy + v * P.R, x1: P.cx - E, x2: P.cx + E }, pg);
  }
  el('line', { class: 'o-axis', x1: P.cx - E, x2: P.cx + E, y1: P.cy, y2: P.cy }, pg);
  el('line', { class: 'o-axis', y1: P.cy - E, y2: P.cy + E, x1: P.cx, x2: P.cx }, pg);
  S.add('circle', el('circle', { class: 'o-axis o-dash', cx: P.cx, cy: P.cy, r: P.R, style: 'stroke-width: 1.75' }, g));
  const cl = el('g', {}, g);
  S.add('circle.l', cl);
  el('line', { class: 'o-axis o-dash', x1: P.cx + P.ext * P.R - 118, x2: P.cx + P.ext * P.R - 92, y1: P.cy + P.ext * P.R - 14, y2: P.cy + P.ext * P.R - 14, style: 'stroke-width: 1.75' }, cl);
  el('text', { class: 'o-tiny o-muted', x: P.cx + P.ext * P.R - 84, y: P.cy + P.ext * P.R - 9, text: GD ? 'starting circle' : 'unit circle' }, cl);
  for (let i = 0; i < 8; i++) S.add(`pg${i}`, el('circle', { class: 'o-pdot', r: 7.5, cx: P.cx, cy: P.cy }, g));
  const eg = el('g', { class: 'r-s' }, g);
  S.add('ell', el('path', { class: 'o-fill-wash', d: ellipseD(I2), style: 'stroke: var(--r); stroke-width: 3; stroke-linejoin: round' }, eg));
  S.add('ax1', el('line', { class: 'o-stroke', x1: P.cx, y1: P.cy, x2: P.cx, y2: P.cy }, eg));
  S.add('ax2', el('line', { class: 'o-stroke', x1: P.cx, y1: P.cy, x2: P.cx, y2: P.cy, style: 'stroke-dasharray: 2 7' }, eg));
  for (let i = 0; i < 8; i++) S.add(`dot${i}`, el('circle', { class: 'o-dot r-s o-dot-ring', r: 5.5, cx: P.cx, cy: P.cy }, g));
  text(S, 'ax1.l', g, { class: 'o-lab', x: 0, y: 0, 'text-anchor': 'middle', text: GD ? '1' : 'σ₁' });
  text(S, 'ax2.l', g, { class: 'o-lab', x: 0, y: 0, 'text-anchor': 'middle', text: GD ? '2' : 'σ₂' });
  roll(S, 'plane.t', g, { class: 'o-small o-muted', x: P.cx, y: P.cy + E + 30, 'text-anchor': 'middle' });
  roll(S, 'iter', g, { class: 'o-h', x: P.cx + E - 4, y: P.cy - E + 26, 'text-anchor': 'end', style: 'font-size: 28px' });
  chip(S, 'verdict', g, { x: P.cx, y: P.cy - E - 2, text: GD ? 'stretches nearly even' : 'approximately orthogonal', role: 's', anchor: 'middle', size: 18, h: 34 });

  // Singular-value bars, tracked per direction, with the quintic band from the trace.
  const band = m.band;
  const bg = el('g', {}, g);
  S.add('bars', bg);
  el('text', { class: 'o-caps', x: BARS.x[0] - 24, y: 150, text: GD ? 'stretches' : 'stretch per axis' }, bg);
  el('line', { class: 'o-axis', x1: BARS.x[0] - 24, x2: BARS.x[1] + BARS.w + 24, y1: BARS.base, y2: BARS.base }, bg);
  if (band) {
    const bandG = el('g', {}, g);
    S.add('band', bandG);
    el('rect', { class: 'o-band', x: BARS.x[0] - 24, width: BARS.x[1] - BARS.x[0] + BARS.w + 48, y: barY(band[1]), height: (band[1] - band[0]) * BARS.k, rx: 4 }, bandG);
    el('line', { class: 'o-band-edge', x1: BARS.x[0] - 24, x2: BARS.x[1] + BARS.w + 24, y1: barY(band[1]), y2: barY(band[1]) }, bandG);
    el('line', { class: 'o-band-edge', x1: BARS.x[0] - 24, x2: BARS.x[1] + BARS.w + 24, y1: barY(band[0]), y2: barY(band[0]) }, bandG);
    el('text', { class: 'o-mono o-tiny o-muted', x: BARS.x[1] + BARS.w + 30, y: barY(band[1]) + 5, text: fmt(band[1], 3) }, bandG);
    el('text', { class: 'o-tiny o-muted', x: BARS.x[1] + BARS.w + 30, y: barY((band[0] + band[1]) / 2) - 2, text: GD ? 'shaded' : 'quintic' }, bandG);
    el('text', { class: 'o-tiny o-muted', x: BARS.x[1] + BARS.w + 30, y: barY((band[0] + band[1]) / 2) + 16, text: 'band' }, bandG);
    el('text', { class: 'o-mono o-tiny o-muted', x: BARS.x[1] + BARS.w + 30, y: barY(band[0]) + 5, text: fmt(band[0], 3) }, bandG);
  }
  S.add('one', el('line', { class: 'o-axis', x1: BARS.x[0] - 24, x2: BARS.x[1] + BARS.w + 24, y1: barY(1), y2: barY(1), style: 'stroke-dasharray: 2 5' }, g));
  text(S, 'one.l', g, { class: 'o-mono o-tiny o-muted', x: BARS.x[0] - 30, y: barY(1) + 5, 'text-anchor': 'end', text: '1' });
  for (const i of [0, 1]) {
    S.add(`bar${i}`, el('rect', { class: 'o-fill r-s', x: BARS.x[i], width: BARS.w, y: BARS.base, height: 0, rx: 4, style: i ? 'fill: color-mix(in oklab, var(--r) 62%, transparent)' : '' }, g));
    text(S, `bar${i}.n`, g, { class: 'o-lab', x: BARS.x[i] + BARS.w / 2, y: BARS.base + 30, 'text-anchor': 'middle', text: GD ? String(i + 1) : (i ? 'σ₂' : 'σ₁') });
    roll(S, `bar${i}.v`, g, { class: 'o-mono o-tiny', x: BARS.x[i] + BARS.w / 2, y: 0, 'text-anchor': 'middle' });
  }
  return { S, m, model, band, track, extra: muonPacing(S) };
}

/** Subtle highlight beats on long-spoken Muon steps, aligned to narration duration. */
function muonPacing(S) {
  const get = (k) => S.nodes.get(k)?.target ?? null;
  const cells = (prefix) => ['00', '01', '10', '11'].map((ij) => get(`${prefix}.${ij}`));
  return (tl, _from, to, _track, ctx) => {
    const dur = narrMs(ctx);
    if (to === 'variant' && dur > 13000) {
      const b1 = beatAt(dur, 0.48, 3000, 2400);
      if (b1 !== null) blink(tl, [get('hdr'), get('card')], b1, { dur: 900, stagger: 350, to: 0.48 });
    } else if (to === 'recipe' && dur > 13000) {
      const b1 = beatAt(dur, 0.42, 3000, 4200);
      const b2 = beatAt(dur, 0.72, (b1 ?? 3000) + 3200, 1800);
      if (b1 !== null) blink(tl, get('card.hi'), b1, { dur: 960, to: 0.2 });
      if (b2 !== null) blink(tl, get('card.hi'), b2, { dur: 960, to: 0.2 });
    } else if (to === 'ns1' && dur > 14000) {
      const b1 = beatAt(dur, 0.54, 4200, 2400);
      if (b1 !== null) blink(tl, [get('bar1'), get('bar0'), get('ell')], b1, { dur: 900, stagger: 340 });
    } else if (to === 'nsall' && dur > 14000) {
      const b1 = beatAt(dur, 0.56, 4600, 2400);
      if (b1 !== null) blink(tl, [get('band'), get('verdict')], b1, { dur: 900, stagger: 340 });
    } else if (to === 'update' && dur > 13500) {
      const b1 = beatAt(dur, 0.48, 3200, 2400);
      if (b1 !== null) blink(tl, [...cells('U'), ...cells('W')], b1, { dur: 820, stagger: 120 });
    } else if (to === 'recap' && dur > 12500) {
      const b1 = beatAt(dur, 0.48, 2800, 2200);
      if (b1 !== null) blink(tl, [get('ell'), get('bar0'), get('bar1')], b1, { dur: 900, stagger: 260 });
    }
  };
}

function matSpec(key, A, title, eq, dy = 0) {
  const o = { [`${key}.t`]: { text: title, y: dy } };
  for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
    o[`${key}.${a}${b}`] = { y: dy };
    o[`${key}.${a}${b}.v`] = { text: fmt(A[a][b], 4), y: dy };
  }
  o[`${key}.eq`] = eq ? { text: eq, y: dy } : { o: 0, text: '', y: dy };
  return o;
}
function hideMat(key) {
  const o = { [`${key}.t`]: null, [`${key}.eq`]: null };
  for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) { o[`${key}.${a}${b}`] = null; o[`${key}.${a}${b}.v`] = null; }
  return o;
}
// Ellipse of matrix A (scaled by disp), axes along the input's singular directions with the
// trace's per-direction lengths, tracer dots at eight angles of the unit circle.
function ellSpec(m, A, axes, disp = 1) {
  const r = ((m.rotation ?? 0) * Math.PI) / 180;
  const u1 = [Math.cos(r), Math.sin(r)], u2 = [-Math.sin(r), Math.cos(r)];
  const Ad = scaleM(A, disp);
  const e1 = [P.cx + P.R * u1[0] * axes[0] * disp, P.cy - P.R * u1[1] * axes[0] * disp];
  const e2 = [P.cx + P.R * u2[0] * axes[1] * disp, P.cy - P.R * u2[1] * axes[1] * disp];
  const o = {
    ell: { a: { d: ellipseD(Ad) } },
    ax1: { a: { x1: P.cx, y1: P.cy, x2: e1[0], y2: e1[1] } },
    ax2: { a: { x1: P.cx, y1: P.cy, x2: e2[0], y2: e2[1] } },
    'ax1.l': { x: P.cx + (e1[0] - P.cx) * 1.16, y: P.cy + (e1[1] - P.cy) * 1.16 + 7 },
    'ax2.l': { x: P.cx + (e2[0] - P.cx) * 1.22, y: P.cy + (e2[1] - P.cy) * 1.22 + 7 },
  };
  for (let i = 0; i < 8; i++) { const q = pt(Ad, (i / 8) * Math.PI * 2); o[`dot${i}`] = { a: { cx: q[0], cy: q[1] } }; }
  return o;
}
function barSpec(sv, show = true) {
  const o = {};
  for (const i of [0, 1]) {
    o[`bar${i}`] = { a: { y: barY(sv[i]), height: sv[i] * BARS.k } };
    o[`bar${i}.v`] = show ? { text: fmt(sv[i], 4), y: barY(sv[i]) - 10 } : { o: 0, text: '' };
  }
  return o;
}

/** Named cumulative specs (the same snapshot for a name in both tracks; labels follow the track). */
export function muonSpecs(sc, track) {
  const { m } = sc;
  const expert = track === 'expert';
  const its = m.iterates, nIt = its.length - 1;
  const axes = m.axes ?? m.sv;
  const co = m.coeffs;
  const T = (guided, exp) => (expert ? exp : guided);
  const UP = expert ? MAT.up : -248; // where the look-ahead table moves (Guided: below the table-name chip)
  const D = [];

  // variant - the variant card.
  D.push(['variant', { hdr: {}, who: {}, card: {} }]);
  // status (Guided) - Muon's place in the project, over the dimmed card.
  D.push(['status', { card: { o: 0.18 }, status: {} }]);
  // recipe (Expert) - the card again, its parameter list outlined while the recipe is read out.
  D.push(['recipe', { status: null, card: { o: 1 }, 'card.hi': {} }]);

  // momentum - the momentum matrix: G arrives, M accumulates, the Nesterov look-ahead U.
  D.push(['momentum', { card: null, status: null, 'card.hi': null,
    ...matSpec('G', M2(m.G), T('the gradients', 'G, the gradient')),
    ...matSpec('M', M2(m.M), T('the momentum table', 'M, momentum')),
    ...matSpec('U', M2(m.U), m.nesterov ? T('the look-ahead table', 'U, Nesterov look-ahead') : T('the momentum table', 'U = M')) }]);

  // ellipse - its action on the unit circle: the circle morphs into U's ellipse (shape only).
  const disp = 1 / Math.max(m.svIn?.[0] ?? 1, 1e-30);
  D.push(['ellipse', { plane: {}, circle: {}, 'circle.l': {}, ...ellSpec(m, M2(m.U), m.svIn ?? [1, 1], disp),
    'plane.t': { text: T('the look-ahead table turns the circle into an oval', 'U acting on the unit circle (shape only, scaled to fit)') } }]);

  // normalize - X0 = U / max(||U||_F, eps), now to scale; the bars appear.
  D.push(['normalize', { ...ellSpec(m, M2(its[0]), axes[0]), bars: {}, one: {}, 'one.l': {}, bar0: {}, bar1: {}, 'bar0.n': {}, 'bar1.n': {}, ...barSpec(axes[0]),
    ...matSpec('U', M2(its[0]), T('divided by its overall size', 'X₀ = U / max(‖U‖_F, ε)'), T(`overall size ${sig(m.fro, 4)}`, `‖U‖_F = ${sig(m.fro, 6)}`), UP),
    'plane.t': { text: T('to scale now: both stretches are at most 1', 'X₀ to scale: both stretches are now at most 1') }, iter: { text: T('start', 'X₀') },
    ...hideMat('G'), ...hideMat('M') }]);

  // ns1 - one Newton-Schulz round, then nsall - the remaining ones: the oval rounds into the band.
  const iterSpec = (k) => ({
    ...ellSpec(m, M2(its[k]), axes[k]), ...barSpec(axes[k]),
    ...matSpec('U', M2(its[k]), T(`after ${k} Newton–Schulz round${k > 1 ? 's' : ''}`, `X${sub(k)}, after ${k} Newton–Schulz step${k > 1 ? 's' : ''}`), expert ? 'X ← aX + (bA + cA²)X,  A = XXᵀ' : '', UP),
    iter: { text: T(`round ${k}`, `X${sub(k)}`) }, ...(sc.band ? { band: {} } : {}),
  });
  D.push(['ns1', { ...iterSpec(1), 'plane.t': { text: expert ? `p(σ) = ${num(co[0])}σ − ${num(-co[1])}σ³ + ${num(co[2])}σ⁵ on each axis` : 'round 1: the small stretch grows, the large one swings down' } }]);
  const s5 = { ...iterSpec(nIt), verdict: {}, 'plane.t': { text: expert && m.polar ? 'rings: the exact polar factor UVᵀ (orthogonal), for comparison' : `after ${nIt} rounds: close to a circle, not exactly one` } };
  if (m.polar) for (let i = 0; i < 8; i++) { const q = pt(M2(m.polar), (i / 8) * Math.PI * 2); s5[`pg${i}`] = { a: { cx: q[0], cy: q[1] } }; }
  D.push(['nsall', s5]);

  // scale - the Moonlight match-RMS shape scale (Expert only; Guided passes through it to the weights).
  const O = M2(m.update ?? m.O ?? its[nIt]);
  const s6 = { ...matSpec('U', O, T(`update = ${m.scale !== undefined ? fmt(m.scale, 4) : 'scale'} × the evened-out direction`, `O = ${m.scale !== undefined ? fmt(m.scale, 4) : 'scale'} · X${sub(nIt)}`),
    T('', typo(String(m.definition.scale ?? '').replace(/^shape_factor =\s*/, '').split('  (')[0])), UP),
  verdict: null, 'plane.t': { text: T(`shape scale ${fmt(m.scale, 4)} for a 2 × 2 table`, `match-RMS shape scale ${fmt(m.scale, 4)}: 0.2 · √max(rows, cols)`) } };
  for (let i = 0; i < 8; i++) s6[`pg${i}`] = null;
  D.push(['scale', s6]);

  // weights - the weights, then update - W <- W(1 - lr wd) - lr O.
  D.push(['weights', { ...hideMat('M'), ...matSpec('W', M2(m.W), T('the up weights now', 'W, the up projection now'), '') }]);
  D.push(['update', { ...matSpec('W', M2(m.Wn), T('the up weights after the step', 'W′, after the step'), expert ? `W ← W·${num(m.decayMultiplier)} − ${num(m.lr)}·O` : ''),
    'plane.t': { text: `${T('update stretches', 'update stretch per axis')}: ${fmt(axes[nIt][0], 4)} and ${fmt(axes[nIt][1], 4)}, nearly equal` } }]);
  // recap (Guided): a hold on the result; the guided HUD carries the "so far" words.
  if (!expert) D.push(['recap', {}]);
  const acc = accumulate(D.map(([, d]) => d));
  return Object.fromEntries(D.map(([n], i) => [n, acc[i]]));
}

export const MUON_PLANS = {
  variant: [[['hdr', 'who'], { at: 0, dur: 600, enter: 'rise' }], [['card'], { at: 300, dur: 700, enter: 'rise' }]],
  status: [[['card'], { at: 0, dur: 500 }], [['status'], { at: 300, dur: 700, enter: 'pop' }]],
  recipe: [[['card', 'status'], { at: 0, dur: 400 }], [['card.hi'], { at: 300, dur: 600 }]],
  momentum: [[['card', 'status', 'card.hi'], { at: 0, dur: 400 }], [['G.*'], { at: 300, dur: 600, stagger: 50, enter: 'pop' }],
    [['M.*'], { at: 1100, dur: 600, stagger: 50, enter: 'pop' }], [['U.*'], { at: 1900, dur: 600, stagger: 50, enter: 'pop' }]],
  ellipse: [[['plane', 'circle', 'circle.l'], { at: 0, dur: 700 }], [['dot*'], { at: 400, dur: 400, stagger: 50, enter: 'pop' }],
    [['ell'], { at: 900, dur: 1900, ease: 'inOutCubic', morph: true }], [['ax1', 'ax2', 'ax1.l', 'ax2.l'], { at: 2500, dur: 600 }],
    [['dot*'], { at: 900, dur: 1900, ease: 'inOutCubic' }], [['plane.t'], { at: 600, dur: 500 }]],
  normalize: [[['G.*'], { at: 0, dur: 500 }], [['U.*'], { at: 300, dur: 600, stagger: 40 }],
    [['ell'], { at: 500, dur: 1700, ease: 'inOutCubic', morph: true }],
    [['ax1', 'ax2', 'ax1.l', 'ax2.l', 'dot*'], { at: 500, dur: 1700, ease: 'inOutCubic' }],
    [['bars', 'one', 'one.l', 'bar0.n', 'bar1.n'], { at: 1500, dur: 600 }], [['bar0', 'bar1'], { at: 1800, dur: 900, ease: 'outCubic' }],
    [['bar0.v', 'bar1.v'], { at: 2300, dur: 500 }], [['plane.t', 'iter'], { at: 300, dur: 500 }]],
  ns1: [[['band'], { at: 0, dur: 700 }], [['ell'], { at: 600, dur: 2000, ease: 'inOutCubic', morph: true }],
    [['ax1', 'ax2', 'ax1.l', 'ax2.l', 'dot*', 'bar0', 'bar1', 'bar0.v', 'bar1.v'], { at: 600, dur: 2000, ease: 'inOutCubic', rollDelay: 900 }],
    [['U.*', 'iter', 'plane.t'], { at: 1400, dur: 600, stagger: 30 }]],
  nsall: [[['ell'], { at: 0, dur: 2600, ease: 'inOutSine', morph: true }],
    [['ax1', 'ax2', 'ax1.l', 'ax2.l', 'dot*', 'bar0', 'bar1', 'bar0.v', 'bar1.v'], { at: 0, dur: 2600, ease: 'inOutSine', rollDelay: 1600 }],
    [['U.*', 'iter', 'plane.t'], { at: 1500, dur: 600, stagger: 30 }], [['pg*'], { at: 2500, dur: 500, stagger: 40, enter: 'pop' }],
    [['verdict'], { at: 2700, dur: 600, enter: 'pop' }]],
  scale: [[['verdict', 'pg*'], { at: 0, dur: 400 }], [['plane.t'], { at: 200, dur: 500 }], [['U.*'], { at: 400, dur: 600, stagger: 40 }]],
  // Guided reaches the weights straight from the last Newton-Schulz step (it skips the shape scale).
  weights: {
    expert: [[['M.*'], { at: 0, dur: 500 }], [['W.*'], { at: 400, dur: 600, stagger: 50, enter: 'pop' }]],
    guided: [[['verdict', 'pg*'], { at: 0, dur: 400 }], [['M.*'], { at: 0, dur: 500 }], [['U.*', 'plane.t'], { at: 200, dur: 600, stagger: 30 }],
      [['W.*'], { at: 600, dur: 600, stagger: 50, enter: 'pop' }]],
  },
  update: [[['W.*'], { at: 200, dur: 700, stagger: 80 }], [['plane.t'], { at: 0, dur: 500 }]],
  recap: [],
};
export const MUON_CAMS = { variant: 'full', status: 'full', recipe: 'full', momentum: 'full', ellipse: 'full', normalize: 'full', ns1: 'full', nsall: 'full', scale: 'full', weights: 'full', update: 'full', recap: 'full' };

const EXONLY = ['expert'], GONLY = ['guided'];
export function muonDefs(model) {
  const m = model.muon;
  const D = m.definition, NSd = D.newton_schulz ?? {};
  const its = m.iterates, nIt = its.length - 1;
  const axes = m.axes ?? m.sv;
  const f4 = (v) => fmt(v, 4);
  const tag = 'Canonical optional optimizer (OPT-STATE-001 muon_hybrid32), built in the reference and .NET educational engine. ';
  const muonList = (m.split.muon ?? []).map(tensorLabel).join(', ');
  const adamList = (m.split.adamw ?? []).map(tensorLabel).join(', ');
  const mat = (A) => `[${M2(A).flat().map(f4).join(', ')}]`;
  return [
    { id: 'muon-variant', title: { guided: 'Muon: another optimizer', expert: 'Muon: the exact variant' }, spec: 'variant', caption: {
      simple: `${tag}Muon treats each hidden table of weights as a whole: momentum ${num(m.beta)} with a look-ahead, ${m.iterations} Newton–Schulz rounds, and AdamW’s learning rate and weight decay.`,
      expert: `${tag}${beforeParen(m.source?.variant)}: β = ${num(m.beta)} (Nesterov EMA); ${m.iterations} quintic iterations with (a, b, c) = (${m.coeffs.map(num).join(', ')}) after floored Frobenius normalization (floor ${sig(m.nsEps, 2)}). ${firstSentence(NSd.precision)} Muon: ${muonList}. AdamW: ${adamList}.` } },
    { id: 'g-muon-where', title: 'Where Muon is built', spec: 'status', tracks: GONLY, caption: {
      simple: 'It is built in the reference implementation and the .NET educational engine, while every engine includes AdamW.',
      expert: 'Implemented in the canonical reference and the .NET educational engine; every engine includes AdamW.' } },
    { id: 'muon-recipe', title: 'The exact recipe', spec: 'recipe', tracks: EXONLY, caption: {
      simple: `Canonical Muon hybrid: momentum ${num(m.beta)} with a look-ahead, ${m.iterations} Newton–Schulz steps, match-RMS shape scale, AdamW’s learning rate and weight decay.`,
      expert: `${beforeParen(m.source?.variant)}: β = ${num(m.beta)} (Nesterov EMA), ${m.iterations} quintic iterations, (a, b, c) = (${m.coeffs.map(num).join(', ')}); ${firstSentence(NSd.precision)}` } },
    { id: 'muon-momentum', title: { guided: 'The momentum table', expert: 'The momentum matrix' }, spec: 'momentum', caption: {
      simple: `The gradients of the ${tensorLabel(m.parameter)} form a 2 × 2 table. Muon keeps a momentum table and looks one step ahead along it.`,
      expert: `${D.momentum?.form ?? ''}. From M = 0 at step ${m.step}: M = ${mat(m.M)}, U = ${mat(m.U)}.` } },
    { id: 'muon-ellipse', title: { guided: 'A table turns a circle into an oval', expert: 'A matrix turns a circle into an ellipse' }, spec: 'ellipse', caption: {
      simple: `Any 2 × 2 table turns the circle into an oval; its two half-axes are the stretches: ${(m.svIn ?? []).map((v) => sig(v, 4)).join(' and ')}.`,
      expert: `U = UΣVᵀ maps the unit circle to an ellipse with semi-axes σᵢuᵢ: ${(m.svIn ?? []).map((v) => sig(v, 4)).join(' and ')}.` } },
    { id: 'muon-normalize', title: { guided: 'Divide by overall size', expert: 'Normalize' }, spec: 'normalize', caption: {
      simple: `Muon divides the table by its overall size, ${sig(m.fro, 4)}: both stretches are now at most 1, ${f4(axes[0][0])} and ${f4(axes[0][1])}.`,
      expert: `X₀ = U / max(‖U‖_F, ${sig(m.nsEps, 2)}) with ‖U‖_F = ${sig(m.fro, 6)}: σ(X₀) = (${axes[0].map(f4).join(', ')}).` } },
    { id: 'muon-newton-schulz-1', title: { guided: 'First Newton–Schulz round', expert: 'One Newton–Schulz step' }, spec: 'ns1', caption: {
      simple: `First Newton–Schulz round: the small stretch grows from ${f4(axes[0][1])} to ${f4(axes[1][1])}, while the large one swings down from ${f4(axes[0][0])} to ${f4(axes[1][0])}, further from 1.`,
      expert: `${typo(NSd.iteration)}. On each singular direction: p(σ) = aσ + bσ³ + cσ⁵.` } },
    { id: 'muon-newton-schulz-all', title: { guided: 'After five rounds: stretches nearly even', expert: 'Approximately orthogonal' }, spec: 'nsall', caption: {
      simple: `After ${nIt} rounds both stretches sit inside the shaded band: every direction is stretched by roughly the same amount, though not exactly (${f4(axes[nIt][0])} and ${f4(axes[nIt][1])}).`,
      expert: `p maps the band [${fmt(m.band?.[0], 4)}, ${fmt(m.band?.[1], 4)}] into itself; X${sub(nIt)} = ${mat(its[nIt])} is close to UVᵀ = ${m.polar ? mat(m.polar) : ''}, not equal.` } },
    { id: 'muon-scale', title: 'The shape scale', spec: 'scale', tracks: EXONLY, caption: {
      simple: `A match-RMS scale that depends only on the table’s shape: ${fmt(m.scale, 4)} for a 2 × 2 table.`,
      expert: `O = ${typo(String(D.scale ?? '').replace(/^shape_factor =\s*/, '').split('  (')[0])} · X${sub(nIt)} = ${fmt(m.scale, 4)} · X${sub(nIt)}. Rectangular convention: ${NSd.rectangular ?? ''}.` } },
    { id: 'muon-weights', title: 'The weights', spec: 'weights', caption: {
      simple: `The ${tensorLabel(m.parameter)} before this step.`,
      expert: `W before step ${m.step}: ${mat(m.W)}.` } },
    { id: 'muon-update', title: 'The Muon update', spec: 'update', caption: {
      simple: `Muon shrinks the weights a little and moves them by the shape-scaled learning rate times the evened-out table: ${mat(m.Wn)}.`,
      expert: `${D.parameter_update ?? ''} with decay ${num(m.decayMultiplier)} and η = ${num(m.lr)}: W′ = ${mat(m.Wn)}. AdamW updates ${adamList}.` } },
    { id: 'g-muon-recap', title: 'So far: Muon', spec: 'recap', tracks: GONLY, caption: {
      simple: 'Muon evens out how a whole table stretches, then takes a scaled step with the learning rate.', expert: 'Muon: approximately orthogonal update times the shape-scaled learning rate.' } },
  ];
}
