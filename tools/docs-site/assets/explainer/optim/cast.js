// The "cast" scene shared by AdamW, Adam and SGD with momentum: three real weights of the tiny
// network, one row each, flowing left to right: weight, gradient, the optimizer's memory, the step
// on a number line. Local frame 960 x 540 (the first camera); the number lines extend the world to
// x = 1460 and the board of all parameters sits below (y 570-770), seen by the final wide shot.
//
// Tracks: Guided labels use full names from the glossary (no single-letter symbols; formulas in words),
// split the step-size step into "the ratio" and "the step", and add a recap; Expert keeps the symbols.
// Specs are addressed by name; the cumulative snapshot of a name is the same in both tracks.
import { Scene, accumulate, narrMs, beatAt, blink } from './scene.js';
import { el, cell, chip, text, roll, harrow, harrowSpec, fmt, sig, num, textWidth } from './draw.js';
import { tensorLabel } from './model.js';

const ROW_Y = [172, 290, 408];
const X = { label: 36, w: 172, g: 330, m: 604, v: 716, ratio: 886, nl0: 990, nl1: 1360, nlc: 1175 };
const CELL = { w: 136, h: 62 };
const L = 80;            // meter full scale (units) for one gradient magnitude
const K = 16000;         // adaptive number lines: units per unit of weight (0.01 -> 160)
const K_SGD = 5000;      // SGD number lines (0.01 -> 50), so the largest plain step fits
const BOARD = { y: 590, x0: 36, dx: 167, cw: 74, ch: 40, gap: 6 };
const LENS = { x: 514, y: 124, w: 448, h: 360, ay: 262, k: 160000 };
const SHORT = {
  'input_projection.weight': 'input proj.', 'blocks.00000000.normalization_scale': 'block norm gain',
  'blocks.00000000.up_projection.weight': 'up proj.', 'blocks.00000000.gate_projection.weight': 'gate proj.',
  'blocks.00000000.down_projection.weight': 'down proj.', 'final_normalization.normalization_scale': 'final norm gain',
  'output_projection.weight': 'head', 'output_projection.bias': 'output bias',
};
const SHORT_G = {
  'input_projection.weight': 'input weights', 'blocks.00000000.normalization_scale': 'block gains',
  'blocks.00000000.up_projection.weight': 'up weights', 'blocks.00000000.gate_projection.weight': 'gate weights',
  'blocks.00000000.down_projection.weight': 'down weights', 'final_normalization.normalization_scale': 'final gains',
  'output_projection.weight': 'output weights', 'output_projection.bias': 'output bias',
};
// Guided names of the three followed weights (no subscripts): what it is, and where it sits.
const GNAME = { r1: ['input weight', 'from tiredness'], r2: ['up weight', 'neuron 1'], r3: ['output bias', 'enjoyment'] };
export const shortTitle = (label) => String(label).split(' (')[0];
const put = (spec, key, props) => {
  const cur = spec[key] || {};
  spec[key] = { ...cur, ...props, ...(props.a || cur.a ? { a: { ...(cur.a || {}), ...(props.a || {}) } } : {}) };
};

// Guided frames are a little wider, so every label ends above the bottom fifth (where two-line subtitles reach);
// the panned frame starts just right of the gradient column, so no cell is cut by its left edge.
export function castCameras(track = 'expert') {
  if (track !== 'expert') {
    return {
      full: { x: -73, y: -20, w: 1106, h: 1106 * 9 / 16 },
      right: { x: 470, y: -20, w: 1106, h: 1106 * 9 / 16 },
      // Room above for the chapter chip and the panel, below for the subtitles.
      wide: { x: -60, y: -40, w: 1600, h: 900 },
    };
  }
  return {
    full: { x: 0, y: 0, w: 960, h: 540 },
    right: { x: 500, y: 0, w: 960, h: 540 },
    wide: { x: 0, y: 0, w: 1400, h: 787.5 },
  };
}

export function buildCast(root, model, kind, track = 'guided') {
  const data = model[kind];
  const GD = track !== 'expert';
  const S = new Scene(root, { class: 'optim-scene optim-cast', 'data-optim': kind, 'data-track': track });
  const g = S.g;
  const isSgd = kind === 'sgd';
  const derived = data.provenance === 'derived-comparison' || kind !== 'adamw';
  const title = shortTitle(data.label);

  // Header, twice: for the left camera and for the panned camera. (Guided leaves the top right to the map.)
  for (const [hk, hx, right] of [['hdr', 36, 924], ['hdr2', 540, 1424]]) {
    const hg = el('g', {}, g);
    S.add(hk, hg);
    const ptxt = derived
      ? (GD ? 'educational comparison · not one of our engines’ optimizers' : 'derived comparison · not one of our engines’ optimizers')
      : 'the project’s optimizer · real reference values';
    const pw = Math.round(textWidth(ptxt, 16) + 30);
    const st = `training step ${data.step ?? 1}`;
    const sw = GD ? 0 : Math.round(textWidth(st, 16) + 30);
    // Fit the title so title, provenance chip and step chip share one line.
    const room = right - hx - pw - sw - 16 - 20 - (GD ? 150 : 0);
    const tsize = Math.max(20, Math.min(30, 30 * room / textWidth(title, 30, 680)));
    el('text', { class: 'o-title', x: hx, y: 72, style: `font-size: ${tsize.toFixed(1)}px`, text: title }, hg);
    const tw = textWidth(title, tsize, 680);
    const c = el('g', { class: derived ? 'o-prov-derived' : 'o-prov-ref' }, hg);
    el('rect', { class: 'o-chip-bg', x: hx + tw + 16, y: 45, width: pw, height: 34, rx: 17 }, c);
    el('text', { x: hx + tw + 16 + pw / 2, y: 68, 'text-anchor': 'middle', 'font-size': 16, text: ptxt }, c);
    if (!GD) {
      const sc = el('g', { class: 'r-n' }, hg);
      el('rect', { class: 'o-chip-bg', x: right - sw, y: 45, width: sw, height: 34, rx: 17 }, sc);
      el('text', { x: right - sw / 2, y: 68, 'text-anchor': 'middle', 'font-size': 16, text: st }, sc);
    }
  }

  // Column headers.
  const heads = GD
    ? [['h.w', X.w, 'weight'], ['h.g', X.g, 'gradient'], ['h.m', X.m - L, 'momentum'], ['h.v', X.v, 'squared average'],
      ['h.r', X.ratio - 36, 'direction'], ['h.n', X.nl0, 'the step, to scale']]
    : [['h.w', X.w, 'weight'], ['h.g', X.g, 'gradient'], ['h.m', X.m - L, isSgd ? 'momentum buffer' : 'memory m'], ['h.v', X.v, 'memory v'],
      ['h.r', X.ratio - 52, 'ratio'], ['h.n', X.nl0, 'the step, to scale']];
  for (const [k, x, t] of heads) {
    if (GD && k === 'h.v') {
      // Two lines: the full name does not fit beside the ratio column on one.
      const t2 = el('text', { class: 'o-caps', x, y: 102 }, g);
      t2.innerHTML = `<tspan x="${x}">squared</tspan><tspan x="${x}" dy="18">average</tspan>`;
      S.add(k, t2);
    } else text(S, k, g, { class: 'o-caps', x, y: 120, text: t });
  }

  const rows = data.rows.map((r, i) => {
    const cy = ROW_Y[i];
    const R = { r, cy, k: r.key };
    if (GD) {
      const [nm, pos] = GNAME[r.key] ?? [r.name, ''];
      text(S, `${r.key}.name`, g, { class: 'o-small o-muted', x: X.label, y: cy - 8, text: pos });
      text(S, `${r.key}.sym`, g, { class: 'o-h', x: X.label, y: cy + 20, style: 'font-size: 19px', text: nm });
    } else {
      text(S, `${r.key}.name`, g, { class: 'o-small o-muted', x: X.label, y: cy - 6, text: r.name });
      text(S, `${r.key}.sym`, g, { class: 'o-h', x: X.label, y: cy + 26, style: 'font-size: 26px', text: r.sym });
    }
    cell(S, `${r.key}.w`, g, { x: X.w, y: cy - CELL.h / 2, ...CELL, role: 'w' });
    cell(S, `${r.key}.g`, g, { x: X.g, y: cy - CELL.h / 2, ...CELL, role: 'g' });
    // m (or momentum buffer) meter: track, zero tick, bar, value.
    const mg = el('g', { class: 'r-s' }, g);
    S.add(`${r.key}.mt`, el('rect', { class: 'o-track', x: X.m - L, y: cy - 16, width: 2 * L, height: 14, rx: 7 }, mg));
    S.add(`${r.key}.m0`, el('line', { class: 'o-zero', x1: X.m, x2: X.m, y1: cy - 22, y2: cy + 4 }, mg));
    S.add(`${r.key}.mb`, el('rect', { class: 'o-fill', x: X.m, y: cy - 16, width: 0, height: 14, rx: 4 }, mg));
    roll(S, `${r.key}.mv`, g, { class: 'o-mono o-num-s', x: X.m, y: cy - 28, 'text-anchor': 'middle' });
    if (!isSgd) {
      S.add(`${r.key}.rb`, el('rect', { class: 'o-bar-out', x: X.m, y: cy + 6, width: 0, height: 14, rx: 4 }, mg));
      roll(S, `${r.key}.rv`, g, { class: 'o-mono o-num-xs o-muted', x: X.m, y: cy + 42, 'text-anchor': 'middle' });
      const vg = el('g', { class: 'r-s' }, g);
      S.add(`${r.key}.vf`, el('rect', { class: 'o-track o-dash', x: X.v, y: cy - 40, width: L, height: L, rx: 3 }, vg));
      S.add(`${r.key}.vs`, el('rect', { class: 'o-fill-soft', x: X.v, y: cy + 40, width: 0, height: 0, rx: 2, style: 'stroke: var(--r); stroke-width: 2' }, vg));
      S.add(`${r.key}.vside`, el('line', { class: 'o-stroke', x1: X.v, x2: X.v, y1: cy + 40, y2: cy + 40 }, vg));
      roll(S, `${r.key}.vv`, g, { class: 'o-mono o-num-s', x: X.v + L / 2, y: cy + 64, 'text-anchor': 'middle' });
      roll(S, `${r.key}.ratio`, g, { class: 'o-mono o-num', x: X.ratio, y: cy + 10, 'text-anchor': 'middle' });
      text(S, `${r.key}.ratioL`, g, { class: 'o-tiny o-muted', x: X.ratio, y: cy - 24, 'text-anchor': 'middle', text: GD ? 'momentum ÷ size' : 'm̂ ÷ (√v̂ + ε)' });
    }
    // number line
    const ng = el('g', {}, g);
    S.add(`${r.key}.nl`, el('line', { class: 'o-axis', x1: X.nl0, x2: X.nl1, y1: cy, y2: cy }, ng));
    S.add(`${r.key}.nlt`, el('path', { class: 'o-axis', d: `M${X.nl0},${cy} L${X.nl0},${cy}` }, ng));
    text(S, `${r.key}.zero`, g, { class: 'o-tiny o-subtle', x: X.nl0, y: cy + 5, text: '' });
    if (isSgd) harrow(S, `${r.key}.ghost`, g, { role: 'n', thick: 4, head: 11 });
    harrow(S, `${r.key}.step`, g, { role: 's', thick: 6, head: 14 });
    roll(S, `${r.key}.stepv`, g, { class: 'o-mono o-tiny', x: 0, y: 0, 'text-anchor': 'middle' });
    if (isSgd) text(S, `${r.key}.ghostl`, g, { class: 'o-tiny o-muted', x: 0, y: 0, 'text-anchor': 'middle', text: 'AdamW’s step' });
    S.add(`${r.key}.mn`, el('circle', { class: 'r-w', r: 7, cx: 0, cy: 0, style: 'fill: var(--o-surface); stroke: var(--r); stroke-width: 2.5' }, g));
    S.add(`${r.key}.mw`, el('circle', { class: 'o-dot r-w o-dot-ring', r: 8, cx: 0, cy: 0 }, g));
    roll(S, `${r.key}.mwv`, g, { class: 'o-mono o-tiny', x: 0, y: 0, 'text-anchor': 'middle' });
    roll(S, `${r.key}.mnv`, g, { class: 'o-mono o-tiny o-muted', x: 0, y: 0, 'text-anchor': 'middle' });
    if (r.exempt && kind === 'adamw') chip(S, `${r.key}.exempt`, g, { x: 0, y: 0, text: GD ? 'never shrunk' : 'never decayed', role: 'l', anchor: 'middle', size: 15, h: 26 });
    return R;
  });

  // Bias-correction chips, the formula strip and the rule card.
  if (!isSgd) {
    chip(S, 'bc1', g, { x: X.m, y: 508, text: `÷ ${sig(data.c1, 3)}`, role: 's', anchor: 'middle', size: 17, mono: true });
    chip(S, 'bc2', g, { x: X.v + L / 2, y: 508, text: `÷ ${sig(data.c2, 3)}`, role: 's', anchor: 'middle', size: 17, mono: true });
  }
  roll(S, 'fx', g, { class: 'o-small o-muted', x: 36, y: 514 });
  const card = el('g', {}, g);
  S.add('rule', card);
  el('rect', { class: 'o-card', x: 540, y: 112, width: 870, height: 92, rx: 14 }, card);
  roll(S, 'rule.t1', card, { class: 'o-lab', x: 566, y: 150 });
  roll(S, 'rule.t2', card, { class: 'o-small o-muted', x: 566, y: 184 });

  // Magnifier lens (AdamW and Adam): a x10 view of the up-projection weight around its decay.
  if (!isSgd) {
    const ref = model.adamw.rows[1];
    const lg = el('g', {}, g);
    S.add('lens.l1', el('line', { class: 'o-axis', x1: 0, y1: 0, x2: 0, y2: 0 }, lg));
    S.add('lens.l2', el('line', { class: 'o-axis', x1: 0, y1: 0, x2: 0, y2: 0 }, lg));
    S.add('lens.c', el('circle', { class: 'o-axis', cx: 0, cy: 0, r: 26, style: 'stroke-width: 2' }, lg));
    const pg = el('g', {}, g);
    S.add('lens.p', pg);
    el('rect', { class: 'o-card o-lens', x: LENS.x, y: LENS.y, width: LENS.w, height: LENS.h, rx: 16 }, pg);
    el('text', { class: 'o-caps', x: LENS.x + 24, y: LENS.y + 36, text: GD ? 'zoom ×10 on the up weight' : `zoom ×10 on ${ref.sym}` }, pg);
    el('line', { class: 'o-axis', x1: LENS.x + 20, x2: LENS.x + LENS.w - 20, y1: LENS.ay, y2: LENS.ay }, pg);
    S.add('lens.t', el('path', { class: 'o-axis', d: '' }, pg));
    harrow(S, 'lens.step', g, { role: 's', thick: 6, head: 14 });
    harrow(S, 'lens.dec', g, { role: 'n', thick: 6, head: 16, cls: kind === 'adam' ? 'o-ghost' : '' });
    S.add('lens.d', el('circle', { class: `r-w ${kind === 'adam' ? 'o-ghost' : ''}`, r: 8, cx: 0, cy: LENS.ay, style: 'fill: var(--o-node); stroke: var(--r); stroke-width: 3' }, g));
    S.add('lens.w', el('circle', { class: 'o-dot r-w o-dot-ring', r: 9, cx: 0, cy: LENS.ay }, g));
    text(S, 'lens.wv', g, { class: 'o-mono o-num-s', x: 0, y: LENS.ay - 26, 'text-anchor': 'middle', text: fmt(ref.w, 5) });
    text(S, 'lens.dv', g, { class: 'o-mono o-num-s', x: 0, y: LENS.ay - 26, 'text-anchor': 'middle', text: fmt(ref.dec, 5) });
    text(S, 'lens.dl', g, { class: 'o-small o-muted', x: 0, y: LENS.ay + 46, 'text-anchor': 'middle',
      text: kind === 'adam' ? `AdamW would pull ×${num(model.adamw.decayMultiplier)} to here` : (GD ? `× ${num(data.decayMultiplier)}: pull toward 0` : `× ${num(data.decayMultiplier)}: decay, toward 0`) });
    text(S, 'lens.sl', g, { class: 'o-small o-muted', x: LENS.x + 28, y: LENS.ay + 112,
      text: kind === 'adam' ? (GD ? 'Adam: no decay, the step starts at the weight itself' : 'Adam: no decay, the step starts at w itself') : 'then the step starts here and runs on' });
  }

  // Board: every parameter of the network, for the final wide shot.
  const board = [];
  if (data.before && data.after) {
    text(S, 'bd.title', g, { class: 'o-caps', x: BOARD.x0, y: BOARD.y - 22, text: GD ? 'all 26 numbers in the network, the same step' : 'every parameter of the network, the same step' });
    const names = Object.keys(data.before);
    names.forEach((name, i) => {
      const x0 = BOARD.x0 + i * BOARD.dx;
      text(S, `bd.${i}.l`, g, { class: 'o-tiny o-muted', x: x0, y: BOARD.y + 4, text: (GD ? SHORT_G[name] : SHORT[name]) ?? tensorLabel(name) });
      const vals = data.before[name];
      const grid = Array.isArray(vals[0]) ? vals : [vals];
      grid.forEach((row, a) => row.forEach((_, b) => {
        const idx = Array.isArray(vals[0]) ? [a, b] : [b];
        const key = `bd.${i}.${a}.${b}`;
        const x = x0 + b * (BOARD.cw + BOARD.gap), y = BOARD.y + 18 + a * (BOARD.ch + BOARD.gap);
        const cg = el('g', { class: 'r-w' }, g);
        el('rect', { class: 'o-cell-bg', x, y, width: BOARD.cw, height: BOARD.ch, rx: 8 }, cg);
        S.add(key, cg);
        roll(S, `${key}.v`, g, { class: 'o-mono', x: x + BOARD.cw / 2, y: y + BOARD.ch / 2 + 5.5, 'text-anchor': 'middle', dy: 10, 'font-size': 15.5 });
        const cast = data.rows.find((r) => r.tensor === name && r.index.join() === idx.join());
        if (cast) S.add(`${key}.hi`, el('rect', { class: 'o-cell-hi r-w', x: x - 3, y: y - 3, width: BOARD.cw + 6, height: BOARD.ch + 6, rx: 10 }, g));
        board.push({ key, name, idx, cast: Boolean(cast) });
      }));
    });
    // Guided, AdamW: the honesty line, a quiet card over the board (one toy step on two made-up evenings).
    if (GD && kind === 'adamw') {
      const tg = el('g', { class: 'r-l' }, g);
      el('rect', { class: 'o-card o-toy', x: 300, y: 596, width: 800, height: 108, rx: 18 }, tg);
      el('text', { class: 'o-caps', x: 700, y: 630, 'text-anchor': 'middle', text: 'one step, two made-up evenings' }, tg);
      el('text', { class: 'o-lab', x: 700, y: 664, 'text-anchor': 'middle', text: 'the mechanics of learning, not a taste predictor:' }, tg);
      el('text', { class: 'o-lab', x: 700, y: 690, 'text-anchor': 'middle', text: 'one update does not have to make every score better' }, tg);
      S.add('toy', tg);
    }
    if (data.loss !== undefined && data.lossNext !== undefined) {
      const lc = el('g', { class: 'r-l' }, g);
      const lt = `loss ${fmt(data.loss, 4)} → ${fmt(data.lossNext, 4)} after this step`;
      const lw = Math.round(textWidth(lt, 17) + 32);
      // Guided: beside the board title (the top right belongs to the map); Expert: top right.
      const [lx, ly] = GD ? [1364 - lw, BOARD.y - 39] : [1364 - lw, 45];
      el('rect', { class: 'o-chip-bg', x: lx, y: ly, width: lw, height: 34, rx: 17 }, lc);
      el('text', { x: lx + lw / 2, y: ly + 23, 'text-anchor': 'middle', 'font-size': 17, text: lt }, lc);
      S.add('loss', lc);
    }
  }
  return { S, rows, data, kind, model, board, track, extra: castPacing(S, rows, kind, board) };
}

/** Staged highlight beats on long-spoken AdamW steps, aligned to narration duration. */
function castPacing(S, rows, kind, board) {
  const get = (k) => S.nodes.get(k)?.target ?? null;
  const ks = rows.map((R) => R.k);
  return (tl, _from, to, track, ctx) => {
    const dur = narrMs(ctx);
    if (to === 'decay' && kind === 'adamw' && dur > 13000) {
      const b1 = beatAt(dur, 0.34, 5400, 6200);
      const b2 = beatAt(dur, 0.58, (b1 ?? 5400) + 3400, 3200);
      const b3 = dur > 24000 ? beatAt(dur, 0.80, (b2 ?? 9400) + 3400, 1800) : null;
      if (b1 !== null) {
        blink(tl, [get('lens.dec'), get('lens.d'), get('lens.dl')], b1, { dur: 960, stagger: 160 });
        blink(tl, [get('r1.mw'), get('r2.mw')], b1 + 350, { dur: 840, stagger: 260 });
      }
      if (b2 !== null) {
        blink(tl, [get('lens.step'), get('r1.step'), get('r2.step')], b2, { dur: 900, stagger: 180 });
        blink(tl, [get('lens.dec'), get('lens.dl')], b2 + 700, { dur: 920, to: 0.22 });
      }
      if (b3 !== null) {
        blink(tl, [get('lens.dec'), get('lens.sl'), get('lens.step')], b3, { dur: 920, stagger: 200 });
      }
    } else if (to === 'step' && track === 'expert' && dur > 15000) {
      const b1 = beatAt(dur, 0.30, 5200, 9000);
      const b2 = beatAt(dur, 0.55, (b1 ?? 5200) + 3800, 5000);
      const b3 = beatAt(dur, 0.78, (b2 ?? 9400) + 3600, 2000);
      if (b1 !== null) {
        blink(tl, ks.map((k) => get(`${k}.mb`)), b1, { dur: 820, stagger: 180 });
        blink(tl, ks.map((k) => get(`${k}.rb`)), b1 + 700, { dur: 820, stagger: 180 });
      }
      if (b2 !== null) blink(tl, ks.map((k) => get(`${k}.ratio`)), b2, { dur: 920, stagger: 260 });
      if (b3 !== null) {
        blink(tl, ks.map((k) => get(`${k}.step`)), b3, { dur: 860, stagger: 200 });
        blink(tl, [get('fx'), ...ks.map((k) => get(`${k}.stepv`))], b3 + 500, { dur: 860, stagger: 140 });
      }
    } else if (to === 'new' && track === 'expert' && dur > 14000) {
      const b1 = beatAt(dur, 0.46, 4800, 4400);
      const b2 = beatAt(dur, 0.74, (b1 ?? 4800) + 3200, 2000);
      const hi = board.filter((b) => b.cast).map((b) => get(`${b.key}.hi`));
      if (b1 !== null) blink(tl, [...hi, get('loss')], b1, { dur: 920, stagger: 220 });
      if (b2 !== null) blink(tl, [get('bd.title'), ...ks.map((k) => get(`${k}.mw`))], b2, { dur: 880, stagger: 180 });
    } else if (to === 'toy' && dur > 12000) {
      const b1 = beatAt(dur, 0.50, 3200, 2400);
      if (b1 !== null) blink(tl, [get('toy'), get('loss')], b1, { dur: 900, stagger: 320, to: 0.45 });
    }
  };
}

// Per-row geometry, all derived from trace values (presentation only).
function geometry(R, kind, k) {
  const { r, cy } = R;
  const gs = Math.max(Math.abs(r.g), 1e-30);
  const mLen = (val) => Math.abs(val) / gs * L;
  R.mBar = (val) => ({ x: val >= 0 ? X.m : X.m - mLen(val), width: mLen(val), y: cy - 16 });
  R.side = (val) => Math.sqrt(Math.max(val, 0)) / gs * L;
  R.sq = (val) => { const s = R.side(val); return { y: cy + 40 - s, width: s, height: s }; };
  const vals = [r.w, r.wn, r.dec ?? r.w];
  const c = (Math.min(...vals) + Math.max(...vals)) / 2;
  R.px = (v) => X.nlc + (v - c) * k;
  let d = '';
  const step = k > 10000 ? 0.005 : 0.01;
  for (let t = Math.ceil((c - 0.05) / step) * step; t <= c + 0.05; t += step) {
    const x = R.px(t);
    if (x < X.nl0 + 6 || x > X.nl1 - 6) continue;
    d += `M${x.toFixed(1)},${cy - 6} L${x.toFixed(1)},${cy + 6} `;
  }
  R.ticks = d.trim() || `M${X.nl0},${cy} L${X.nl0},${cy}`;
  const zx = R.px(0);
  R.zeroInside = zx >= X.nl0 && zx <= X.nl1;
  R.zero = zx < X.nl0 ? { text: '← 0', a: { x: X.nl0 - 2, y: cy - 12, 'text-anchor': 'start' } }
    : zx > X.nl1 ? { text: '0 →', a: { x: X.nl1 + 2, y: cy - 12, 'text-anchor': 'end' } }
      : { text: '0', a: { x: zx, y: cy + 52, 'text-anchor': 'middle' } };
}

const FX = {
  grad: 'g = ∂L/∂w, from the backward pass',
  moments: 'm ← β₁m + (1 − β₁)g        v ← β₂v + (1 − β₂)g²',
  bias: 'm̂ = m / (1 − β₁ᵗ)        v̂ = v / (1 − β₂ᵗ)',
  ratio: 'adaptive Δw = −η · m̂ / (√v̂ + ε);  at step 1: −η · g / (|g| + ε) ≈ −η · sign(g) for |g| ≫ ε',
  decay: 'w ← w(1 − ηλ) − η · m̂ / (√v̂ + ε)',
  adam: 'w ← w − η · m̂ / (√v̂ + ε)        (λ = 0: no decay term at all)',
  sgdVel: 'b ← μb + g   (b = g at the first step)',
  sgdStep: 'w ← w − ηb',
};
// The same formulas in words, for the Guided track (numbers are the recorded settings).
function gfx(model) {
  const H = model.hyper, b1 = num(H.beta1), b2 = num(H.beta2), lr = num(H.lr);
  const mu = num(model.sgd?.momentum ?? 0.9), dm = num(model.adamw.decayMultiplier);
  return {
    grad: 'gradient: how much the loss would rise if the weight grew a little',
    moments: `momentum ← ${b1} × momentum + ${num(Number((1 - H.beta1).toFixed(6)))} × gradient      squared average ← ${b2} × squared average + ${num(Number((1 - H.beta2).toFixed(6)))} × gradient²`,
    bias: 'both memories ÷ (1 − memory factor), to undo the start at zero',
    ratio: 'step direction = momentum ÷ typical gradient size: the gradient’s sign, size about 1 here',
    step: `step size = learning rate × size of the step direction  ≈ ${lr}`,
    decay: `new weight = old weight × ${dm} − learning rate × step direction`,
    adam: 'new weight = old weight − learning rate × step direction   (no decay at all)',
    sgdVel: `momentum ← ${mu} × momentum + gradient   (just the gradient at the first step)`,
    sgdStep: 'new weight = old weight − learning rate × momentum',
  };
}

function boardSpecs(cast, which) {
  const out = {};
  const { data, board } = cast;
  if (!board.length) return out;
  out['bd.title'] = {};
  Object.keys(data.before).forEach((name, i) => { out[`bd.${i}.l`] = {}; });
  for (const b of board) {
    const src = which === 'after' ? data.after : data.before;
    const v = b.idx.reduce((a, k) => a[k], src[b.name]);
    out[b.key] = {};
    out[`${b.key}.v`] = { text: fmt(v, 4) };
    if (b.cast) out[`${b.key}.hi`] = {};
  }
  if (cast.S.has('loss')) out.loss = {};
  return out;
}
// Named cumulative snapshots. The board shows the values before the step (invisible) in the snapshot
// `pre`, so that the step into `new` fades it in and rolls every value to its new one.
function snapshots(cast, D, pre) {
  const acc = accumulate(D.map(([, d]) => d));
  const out = Object.fromEntries(D.map(([n], i) => [n, acc[i]]));
  const p = { ...out[pre] };
  for (const [k, v] of Object.entries(boardSpecs(cast, 'before'))) p[k] = { ...v, o: 0 };
  out[pre] = p;
  return out;
}

// Named specs for AdamW and Adam (one storyboard; Adam has weight decay 0).
export function adaptiveSpecs(cast, track) {
  const { rows, data, kind, model } = cast;
  const expert = track === 'expert';
  const W = expert ? FX : gfx(model);
  // Guided writes the formula in words only on the wide shots, where it sits clear of the subtitles.
  const fx = (key, x = 36, wide = false) => (expert || wide ? { fx: { text: W[key], x } } : { fx: null });
  for (const R of rows) geometry(R, kind, K);
  const D = [];

  // gradient - the gradient arrives.
  const s0 = { hdr: {}, 'h.w': {}, 'h.g': {}, ...(expert ? fx('grad') : { fx: null }) };
  for (const R of rows) {
    const { r, k } = R;
    Object.assign(s0, {
      [`${k}.name`]: {}, [`${k}.sym`]: {}, [`${k}.w`]: {}, [`${k}.w.v`]: { text: fmt(r.w, 4) },
      [`${k}.g`]: {}, [`${k}.g.v`]: { text: fmt(r.g, 4) },
      [`${k}.mt`]: { o: 0.9 }, [`${k}.m0`]: {}, [`${k}.vf`]: { o: 0.75 },
      [`${k}.mb`]: { o: 0, a: R.mBar(0) }, [`${k}.vs`]: { o: 0, a: R.sq(0) },
    });
  }
  D.push(['gradient', s0]);

  // moments - the two memories update, from zero at step 1.
  const s1 = { 'h.m': {}, 'h.v': {}, ...fx('moments') };
  for (const R of rows) {
    const { r, k } = R;
    s1[`${k}.mb`] = { o: 1, a: R.mBar(r.m) };
    s1[`${k}.mv`] = { text: expert ? `m = ${sig(r.m, 5)}` : sig(r.m, 5) };
    s1[`${k}.vs`] = { o: 1, a: R.sq(r.v) };
    s1[`${k}.vv`] = { text: expert ? `v = ${sig(r.v, 5)}` : sig(r.v, 5) };
  }
  D.push(['moments', s1]);

  // bias - bias correction stretches both memories back to full size.
  const s2 = { ...(expert ? { bc1: {}, bc2: {} } : {}), ...fx('bias') };
  for (const R of rows) {
    const { r, k, cy } = R;
    s2[`${k}.mb`] = { a: R.mBar(r.mh) };
    s2[`${k}.mv`] = { text: expert ? `m̂ = ${sig(r.mh, 5)}` : sig(r.mh, 5) };
    s2[`${k}.vs`] = { a: R.sq(r.vh) };
    s2[`${k}.vv`] = { text: expert ? `v̂ = ${sig(r.vh, 5)}` : sig(r.vh, 5) };
    const side = R.side(r.vh);
    s2[`${k}.rb`] = { o: 0, a: { x: X.v, y: cy + 40 - side - 7, width: side } };
    const xw = R.px(r.w);
    Object.assign(s2, harrowSpec(`${k}.step`, xw, xw, cy, { o: 0 }));
  }
  D.push(['bias', s2]);

  // ratio - the side of the squared-average square laid against the momentum bar: the gradient's sign, size about 1
  // (only because every gradient here is much larger than epsilon).
  const s3a = { 'h.r': {}, bc1: null, bc2: null, ...fx('ratio') };
  for (const R of rows) {
    const { r, k, cy } = R;
    const side = R.side(r.vh);
    s3a[`${k}.vside`] = { a: { x1: X.v, x2: X.v + side, y1: cy + 40 - side, y2: cy + 40 - side } };
    s3a[`${k}.rb`] = { o: 1, a: { x: r.mh >= 0 ? X.m : X.m - side, y: cy + 6, width: side } };
    s3a[`${k}.rv`] = { text: expert ? `√v̂ = ${sig(r.root, 5)}` : `size ${sig(r.root, 5)}` };
    s3a[`${k}.ratio`] = { text: fmt(r.dir, 4) }; s3a[`${k}.ratioL`] = {};
  }
  D.push(['ratio', s3a]);

  // step - so the step is about lr: the steps on number lines (the camera pans right).
  const s3b = { hdr: { o: 0 }, hdr2: { o: 1 }, 'h.n': {}, ...(expert ? fx('ratio', 540) : fx('step', 540)) };
  for (const R of rows) {
    const { r, k, cy } = R;
    s3b[`${k}.nl`] = {}; s3b[`${k}.nlt`] = { a: { d: R.ticks } }; s3b[`${k}.zero`] = R.zero;
    const xw = R.px(r.w), x1 = xw - r.delta * K;
    s3b[`${k}.mw`] = { a: { cx: xw, cy } };
    s3b[`${k}.mwv`] = { text: fmt(r.w, 4), x: xw, y: cy - 18 };
    Object.assign(s3b, harrowSpec(`${k}.step`, xw, x1, cy));
    s3b[`${k}.stepv`] = { text: sig(Math.abs(r.delta), 3), x: (xw + x1) / 2, y: cy + 34 };
  }
  const ref = model.adamw.rows[1];
  const lx = (v) => LENS.x + LENS.w / 2 + (v - (ref.w + ref.dec) / 2) * LENS.k;
  Object.assign(s3b, harrowSpec('lens.dec', lx(ref.w), lx(ref.w), LENS.ay, { o: 0, head: 16, thick: 6 }));
  const stepStart = kind === 'adam' ? lx(rows[1].r.w) : lx(ref.dec);
  Object.assign(s3b, harrowSpec('lens.step', stepStart, stepStart, LENS.ay + 66, { o: 0, head: 14, thick: 6 }));
  D.push(['step', s3b]);

  // decay - (AdamW: decoupled pull toward zero before the step; Adam: none), seen through a lens.
  const s4 = { ...fx(kind === 'adam' ? 'adam' : 'decay', 540) };
  for (const R of rows) {
    const { r, k } = R;
    const xd = R.px(r.dec), xn = R.px(r.wn);
    Object.assign(s4, harrowSpec(`${k}.step`, xd, xn, R.cy));
    s4[`${k}.stepv`] = { x: (xd + xn) / 2 };
  }
  {
    const R = rows[1];
    const cx = (R.px(ref.w) + R.px(ref.dec)) / 2, cy = R.cy;
    const xw = lx(ref.w), xd = lx(ref.dec);
    let t = '';
    for (let v = Math.ceil((ref.w - 0.003) / 0.0005) * 0.0005; v < ref.w + 0.003; v += 0.0005) {
      const x = lx(v);
      if (x > LENS.x + 24 && x < LENS.x + LENS.w - 24) t += `M${x.toFixed(1)},${LENS.ay - 7} L${x.toFixed(1)},${LENS.ay + 7} `;
    }
    for (const R2 of [rows[0], rows[1]]) for (const key of [`${R2.k}.mv`, `${R2.k}.vv`, `${R2.k}.rv`, `${R2.k}.ratio`, `${R2.k}.ratioL`]) s4[key] = { o: 0 };
    s4[`${R.k}.mwv`] = { o: 0 };
    const dir = xd > xw ? 1 : -1;
    Object.assign(s4, {
      'lens.c': { a: { cx, cy } },
      'lens.l1': { a: { x1: cx - 22, y1: cy - 12, x2: LENS.x + LENS.w, y2: LENS.ay - 70 } },
      'lens.l2': { a: { x1: cx - 22, y1: cy + 12, x2: LENS.x + LENS.w, y2: LENS.ay + 70 } },
      'lens.p': {}, 'lens.t': { a: { d: t.trim() } },
      'lens.w': { a: { cx: xw, cy: LENS.ay } }, 'lens.wv': { x: xw - dir * 34, y: 0 },
      'lens.d': { a: { cx: xd, cy: LENS.ay }, o: kind === 'adam' ? 0.55 : 1 }, 'lens.dv': { x: xd + dir * 36, y: 0, o: kind === 'adam' ? 0.6 : 1 },
      'lens.dl': { x: (xw + xd) / 2, y: 0 }, 'lens.sl': {},
      ...harrowSpec('lens.dec', xw, xd - dir * 10, LENS.ay, { head: 16, thick: 6, o: kind === 'adam' ? 0.45 : 1 }),
      ...harrowSpec('lens.step', kind === 'adam' ? xw : xd, LENS.x + 30, LENS.ay + 66, { head: 14, thick: 6 }),
    });
  }
  D.push(['decay', s4]);

  // exempt - AdamW: the exemptions. (Adam goes straight from the lens to its new weights.)
  const dimmed = new Map();
  const s5 = {};
  for (const key of cast.S.nodes.keys()) if (key.startsWith('lens.')) s5[key] = null;
  const prev = accumulate(D.map(([, d]) => d)).pop();
  const lensHidden = new Set();
  for (const R of [rows[0], rows[1]]) for (const key of [`${R.k}.mv`, `${R.k}.vv`, `${R.k}.rv`, `${R.k}.ratio`, `${R.k}.ratioL`, `${R.k}.mwv`]) if (s4[key]) lensHidden.add(key);
  for (const key of lensHidden) s5[key] = { o: 1 };
  if (kind === 'adamw') {
    Object.assign(s5, { rule: {}, ...(expert ? {} : { fx: null }),
      'rule.t1': { text: expert ? `decay factor 1 − ηλ = ${num(data.decayMultiplier)} on every weight and norm gain` : 'Every weight and gain is shrunk a little each step' },
      'rule.t2': { text: expert ? 'output bias: factor exactly 1 · frozen neurons skip the whole update' : 'except the output bias, which is never shrunk' } });
    for (const key of ['h.w', 'h.g', 'h.m', 'h.v', 'h.r', 'h.n']) if (prev[key]) { s5[key] = { o: 0 }; dimmed.set(key, prev[key].o ?? 1); }
    for (const R of rows) {
      if (R.r.exempt) { s5[`${R.k}.exempt`] = { x: R.px(R.r.w) + 92, y: R.cy - 40 }; continue; }
      for (const [key, v] of Object.entries(prev)) {
        if (!key.startsWith(`${R.k}.`)) continue;
        const o = lensHidden.has(key) ? 1 : (v.o ?? 1);
        if (o > 0.3) { s5[key] = { o: 0.2 }; dimmed.set(key, o); }
      }
    }
  }
  D.push(['exempt', s5]);

  // new - the weights morph to their new values; zoom out to every parameter.
  const s6 = { rule: null, 'rule.t1': null, 'rule.t2': null, hdr: { o: 1 }, hdr2: { o: 0 }, ...fx(kind === 'adam' ? 'adam' : 'decay', 36, true), ...boardSpecs(cast, 'after') };
  for (const R of rows) {
    const { r, k, cy } = R;
    put(s6, `${k}.w.v`, { text: fmt(r.wn, 4) });
    put(s6, `${k}.mw`, { a: { cx: R.px(r.wn), cy } });
    put(s6, `${k}.mwv`, { text: fmt(r.wn, 4), x: R.px(r.wn), y: cy - 18, o: 1 });
    if (kind === 'adamw') {
      put(s6, `${k}.mn`, { a: { cx: R.px(r.w), cy }, o: 0.6 });
      put(s6, `${k}.mnv`, { text: fmt(r.w, 4), x: R.px(r.w), y: cy + 52, o: 0.85 });
      if (R.zeroInside && Math.abs(R.px(0) - R.px(r.w)) < 40) put(s6, `${k}.zero`, { o: 0 });
      if (r.exempt) s6[`${k}.exempt`] = null;
    } else {
      // Adam: the rings are AdamW's new weights, for comparison.
      const aw = model.adamw.rows.find((x) => x.key === k);
      put(s6, `${k}.mn`, { a: { cx: R.px(aw.wn), cy }, o: 0.9 });
      put(s6, `${k}.mnv`, { text: `AdamW ${fmt(aw.wn, 4)}`, x: R.px(aw.wn), y: cy + 52, o: 1 });
      if (R.zeroInside && Math.abs(R.px(0) - R.px(aw.wn)) < 50) put(s6, `${k}.zero`, { o: 0 });
    }
  }
  for (const [key, o] of dimmed) put(s6, key, { o });
  D.push(['new', s6]);
  // recap (Guided): a hold on the result; the guided HUD carries the "so far" words (and, at a chapter's end,
  // its bridge, under which the step column's header would sit: it steps back).
  if (!expert) D.push(['recap', { 'h.n': { o: 0 } }]);
  // toy (Guided, AdamW): the honesty line over the board, which steps back behind it.
  if (!expert && cast.S.has('toy')) {
    const dim = { toy: {} };
    for (const b of cast.board) { dim[b.key] = { o: 0.22 }; dim[`${b.key}.v`] = { o: 0.22 }; if (b.cast) dim[`${b.key}.hi`] = { o: 0.22 }; }
    D.push(['toy', dim]);
  }
  return snapshots(cast, D, 'exempt');
}

// Choreography per step (timeline plans), shared by AdamW and Adam; keyed by the spec a step ends on.
const shift = (plan, dt) => plan.map(([p, o]) => [p, { ...o, at: (o.at ?? 0) + dt }]);
const P_GRADIENT = [[['hdr'], { at: 0, dur: 600, enter: 'rise' }], [['h.*', 'fx'], { at: 200, dur: 500 }],
  [['*.name', '*.sym'], { at: 250, dur: 500, stagger: 60, enter: 'rise' }],
  [['*.w', '*.w.v'], { at: 400, dur: 600, stagger: 70, enter: 'pop' }],
  [['*.g', '*.g.v'], { at: 1100, dur: 700, stagger: 110, enter: 'rise', rise: -46 }],
  [['*.mt', '*.m0', '*.vf'], { at: 1500, dur: 600 }]];
const P_MOMENTS = [[['h.m', 'h.v', 'fx'], { at: 0, dur: 400 }], [['*.mb'], { at: 250, dur: 900, stagger: 160, ease: 'outCubic' }],
  [['*.mv'], { at: 350, dur: 500, stagger: 160, enter: 'rise' }],
  [['*.vs'], { at: 900, dur: 900, stagger: 160, ease: 'outCubic' }], [['*.vv'], { at: 1000, dur: 500, stagger: 160, enter: 'rise' }]];
const P_BIAS = [[['bc1', 'bc2', 'fx'], { at: 0, dur: 500, enter: 'pop' }], [['*.mb'], { at: 500, dur: 1100, stagger: 140, ease: 'inOutCubic' }],
  [['*.mv'], { at: 650, dur: 600, stagger: 140, rollDur: 480 }],
  [['*.vs'], { at: 1100, dur: 1200, stagger: 140, ease: 'inOutCubic' }], [['*.vv'], { at: 1300, dur: 600, stagger: 140 }]];
const P_STEP = [[['hdr', 'hdr2', 'bc1', 'bc2', 'fx'], { at: 0, dur: 500 }], [['h.r', 'h.n'], { at: 600, dur: 500 }],
  [['*.vside'], { at: 200, dur: 500 }], [['*.rb'], { at: 400, dur: 1100, stagger: 130, ease: 'inOutCubic' }],
  [['*.rv'], { at: 1300, dur: 500, stagger: 100, enter: 'rise' }],
  [['*.ratioL', '*.ratio'], { at: 1600, dur: 600, stagger: 90, enter: 'pop' }],
  [['*.nl', '*.nlt', '*.zero'], { at: 900, dur: 600 }], [['*.mw', '*.mwv'], { at: 1300, dur: 600, stagger: 80, enter: 'pop' }],
  [['*.step', '*.step.body', '*.step.tip'], { at: 2100, dur: 900, stagger: 150, ease: 'inOutCubic' }],
  [['*.stepv'], { at: 2600, dur: 500, stagger: 150, enter: 'rise' }]];
// Guided splits that step in two: the ratio (left camera), then the steps (the camera pans right).
const P_RATIO_G = [[['bc1', 'bc2', 'fx'], { at: 0, dur: 500 }], [['h.r'], { at: 400, dur: 500 }],
  [['*.vside'], { at: 300, dur: 600 }], [['*.rb'], { at: 600, dur: 1200, stagger: 180, ease: 'inOutCubic' }],
  [['*.rv'], { at: 1600, dur: 500, stagger: 140, enter: 'rise' }],
  [['*.ratioL', '*.ratio'], { at: 2100, dur: 600, stagger: 160, enter: 'pop' }]];
const P_STEP_G = [[['hdr', 'hdr2', 'fx'], { at: 0, dur: 500 }], [['h.n'], { at: 300, dur: 500 }],
  [['*.nl', '*.nlt', '*.zero'], { at: 400, dur: 600 }], [['*.mw', '*.mwv'], { at: 800, dur: 600, stagger: 80, enter: 'pop' }],
  [['*.step', '*.step.body', '*.step.tip'], { at: 1500, dur: 900, stagger: 160, ease: 'inOutCubic' }],
  [['*.stepv'], { at: 2000, dur: 500, stagger: 160, enter: 'rise' }]];
const P_DECAY = [[['fx', '*.mv', '*.vv', '*.rv', '*.ratio', '*.ratioL', '*.mwv'], { at: 0, dur: 400 }], [['lens.c'], { at: 200, dur: 500, enter: 'pop' }],
  [['lens.l1', 'lens.l2'], { at: 500, dur: 500 }], [['lens.p', 'lens.t'], { at: 600, dur: 600, enter: 'pop' }],
  [['lens.w', 'lens.wv'], { at: 1000, dur: 500, enter: 'pop' }],
  [['lens.dec', 'lens.dec.body', 'lens.dec.tip'], { at: 1500, dur: 1000, ease: 'inOutCubic' }],
  [['lens.d', 'lens.dv', 'lens.dl'], { at: 2300, dur: 500, enter: 'pop' }],
  [['lens.step', 'lens.step.body', 'lens.step.tip', 'lens.sl'], { at: 2900, dur: 900, ease: 'inOutCubic' }],
  [['*.step', '*.step.body', '*.step.tip', '*.stepv'], { at: 3200, dur: 800, stagger: 120, ease: 'inOutCubic' }]];
const P_EXEMPT = [[['lens.*'], { at: 0, dur: 400 }], [['h.*'], { at: 0, dur: 400 }], [['rule', 'rule.*'], { at: 300, dur: 600, enter: 'rise' }],
  [['*.exempt'], { at: 900, dur: 500, enter: 'pop' }]];
const P_NEW = [[['rule', 'rule.*', 'fx', 'lens.*'], { at: 0, dur: 400 }], [['*.w.v'], { at: 500, dur: 600, stagger: 120 }],
  [['*.mw', '*.mwv'], { at: 300, dur: 1100, stagger: 120, ease: 'inOutCubic' }], [['*.mn', '*.mnv'], { at: 600, dur: 600, enter: 'pop' }],
  [['bd.title', '*.l', 'loss'], { at: 900, dur: 600 }], [['bd.*'], { at: 1000, dur: 520, stagger: 22, rollDelay: 650 }]];
const P_RECAP = [];
const P_TOY = [[['bd.*'], { at: 0, dur: 600 }], [['toy'], { at: 300, dur: 700, enter: 'rise' }]];
export const ADAPTIVE_PLANS = { gradient: P_GRADIENT, moments: P_MOMENTS, bias: P_BIAS, ratio: P_RATIO_G, step: { expert: P_STEP, guided: P_STEP_G },
  decay: P_DECAY, exempt: P_EXEMPT, new: P_NEW, recap: P_RECAP, toy: P_TOY };
// Adam compresses AdamW's memory steps into one: same gradient, same memories, same step size.
export const ADAM_SAME_PLAN = [...shift(P_MOMENTS, 0), ...shift(P_BIAS, 1600), ...shift(P_STEP, 3600)];
export const ADAPTIVE_CAMS = { gradient: 'full', moments: 'full', bias: 'full', ratio: 'full', step: 'right', decay: 'right', exempt: 'right', new: 'wide', recap: 'wide', toy: 'wide' };

// SGD with momentum: gradient, momentum buffer (one shared scale), a step proportional to it.
export function sgdSpecs(cast, track) {
  const { rows, model } = cast;
  const expert = track === 'expert';
  const W = expert ? FX : gfx(model);
  const fx = (key, x = 36, wide = false) => (expert || wide ? { fx: { text: W[key], x } } : { fx: null });
  const bmax = Math.max(...rows.map((R) => Math.abs(R.r.b)), 1e-30);
  for (const R of rows) {
    geometry(R, 'sgd', K_SGD);
    R.vBar = (b) => { const len = Math.abs(b) / bmax * L; return { x: b >= 0 ? X.m : X.m - len, width: len, y: R.cy - 16 }; };
  }
  const D = [];
  const s0 = { hdr: {}, 'h.w': {}, 'h.g': {}, ...(expert ? fx('grad') : { fx: null }) };
  for (const R of rows) {
    const { r, k } = R;
    Object.assign(s0, {
      [`${k}.name`]: {}, [`${k}.sym`]: {}, [`${k}.w`]: {}, [`${k}.w.v`]: { text: fmt(r.w, 4) },
      [`${k}.g`]: {}, [`${k}.g.v`]: { text: fmt(r.g, 4) }, [`${k}.mt`]: { o: 0.9 }, [`${k}.m0`]: {},
      [`${k}.mb`]: { o: 0, a: R.vBar(0) },
    });
  }
  D.push(['gradient', s0]);
  const s1 = { 'h.m': {}, ...fx('sgdVel') };
  for (const R of rows) {
    const { r, k } = R;
    s1[`${k}.mb`] = { o: 1, a: R.vBar(r.b) };
    s1[`${k}.mv`] = { text: expert ? `b = ${sig(r.b, 5)}` : sig(r.b, 5) };
    const xw = R.px(r.w);
    Object.assign(s1, harrowSpec(`${k}.step`, xw, xw, R.cy, { o: 0 }));
    Object.assign(s1, harrowSpec(`${k}.ghost`, xw, xw, R.cy - 22, { o: 0, head: 11, thick: 4 }));
  }
  D.push(['momentum', s1]);
  const s2 = { hdr: { o: 0 }, hdr2: { o: 1 }, 'h.n': {}, ...fx('sgdStep', 540) };
  const aw = model.adamw;
  for (const R of rows) {
    const { r, k, cy } = R;
    const xw = R.px(r.w), xn = R.px(r.wn);
    s2[`${k}.nl`] = {}; s2[`${k}.nlt`] = { a: { d: R.ticks } }; s2[`${k}.zero`] = R.zero;
    s2[`${k}.mw`] = { a: { cx: xw, cy } };
    s2[`${k}.mwv`] = { text: fmt(r.w, 4), x: xw, y: cy - 40 };
    Object.assign(s2, harrowSpec(`${k}.step`, xw, xn, cy));
    if (r.delta !== undefined) s2[`${k}.stepv`] = { text: sig(Math.abs(r.delta), 3), x: (xw + xn) / 2, y: cy + 34 };
    const ref = aw.rows.find((x) => x.key === k);
    const xg = xw - ref.delta * K_SGD;
    Object.assign(s2, harrowSpec(`${k}.ghost`, xw, xg, cy - 22, { o: 0.8, head: 11, thick: 4 }));
    s2[`${k}.ghostl`] = { x: xg + (xg < xw ? -52 : 52), y: cy - 17 };
  }
  D.push(['step', s2]);
  const s3 = { hdr: { o: 1 }, hdr2: { o: 0 }, ...fx('sgdStep', 36, true), ...boardSpecs(cast, 'after') };
  for (const R of rows) {
    const { r, k, cy } = R;
    put(s3, `${k}.w.v`, { text: fmt(r.wn, 4) });
    put(s3, `${k}.mw`, { a: { cx: R.px(r.wn), cy } });
    put(s3, `${k}.mwv`, { text: fmt(r.wn, 4), x: R.px(r.wn), y: cy - 40 });
    put(s3, `${k}.mn`, { a: { cx: R.px(r.w), cy }, o: 0.6 });
    put(s3, `${k}.mnv`, { text: fmt(r.w, 4), x: R.px(r.w), y: cy + 52, o: 0.85 });
    if (R.zeroInside && Math.abs(R.px(0) - R.px(r.w)) < 40) put(s3, `${k}.zero`, { o: 0 });
  }
  D.push(['new', s3]);
  if (!expert) D.push(['recap', { 'h.n': { o: 0 } }]);
  return snapshots(cast, D, 'step');
}
export const SGD_PLANS = {
  gradient: P_GRADIENT,
  momentum: [[['h.m', 'fx'], { at: 0, dur: 400 }], [['*.mb'], { at: 250, dur: 1000, stagger: 180, ease: 'outCubic' }], [['*.mv'], { at: 400, dur: 500, stagger: 180, enter: 'rise' }]],
  step: [[['hdr', 'hdr2', 'h.n', 'fx'], { at: 0, dur: 500 }], [['*.nl', '*.nlt', '*.zero'], { at: 600, dur: 600 }],
    [['*.mw', '*.mwv'], { at: 900, dur: 600, stagger: 80, enter: 'pop' }],
    [['*.step', '*.step.body', '*.step.tip'], { at: 1400, dur: 1000, stagger: 160, ease: 'inOutCubic' }],
    [['*.stepv'], { at: 2000, dur: 500, stagger: 160, enter: 'rise' }],
    [['*.ghost', '*.ghost.body', '*.ghost.tip', '*.ghostl'], { at: 2700, dur: 800, stagger: 120, ease: 'inOutCubic' }]],
  new: P_NEW,
  recap: P_RECAP,
};
export const SGD_CAMS = { gradient: 'full', momentum: 'full', step: 'right', new: 'wide', recap: 'wide' };
