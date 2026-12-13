// The learning chapter of the training video: "It learns the rule by itself". The same 26-number network,
// trained by the reference implementation on 400 fictional evenings made from a stated rule
// (data/explainer/learning.json, carried whole by the trace at /learning and read through
// assets/explainer/model.js learningModel). Before and after maps of predicted sleepiness over rating (across)
// and tiredness (up) share one 0-to-1 colour scale, grey below 0; probes are evenings the network never saw;
// the loss curve is the recorded loss after every pass. Every number is a recorded value; a counting step
// counter and a drawing curve are presentation only.
//
// Local frame: the data frame (x 0-960) holds the cards and the evenings; the maps frame (x 1100-2060) the
// maps, the loss curve and the readouts. The groups carry data-region learning.data and learning.maps, and
// the maps the storyboard's focus classes (.xs-map-before, .xs-map-after).
import { Scene, accumulate, narrMs, beatAt, blink } from './scene.js';
import { el, chip, text, roll, fmt, textWidth } from './draw.js';
import { learningModel } from '../model.js';

// Data frame
const DP = { x0: 590, x1: 880, y0: 430, y1: 140 };     // the evenings' square (rating across, tiredness up)
// Maps frame
const MAPS = { before: 1120, after: 1612, top: 140, cell: 12 };
const CB = { x: 1862, w: 12 };                            // the colour bar
const LC = { x0: 1384, x1: 1580, y0: 330, y1: 196 };    // the loss curve, between the maps
const GAP = { x: 1378, w: 214 };                          // readouts between the maps

export const LEARN_CAMERAS = { data: { x: 0, y: 0, w: 960, h: 540 }, maps: { x: 1080, y: 0, w: 960, h: 540 } };
// Guided: wider frames, so every label ends above the subtitles and the top right stays free for the panel.
export const LEARN_CAMERAS_GUIDED = { data: { x: -40, y: -20, w: 1040, h: 585 }, maps: { x: 1080, y: -10, w: 1040, h: 585 } };
export const LEARN_CAMS = { question: 'data', data: 'data', before: 'maps', train: 'maps', after: 'maps', new: 'maps', limit: 'maps', lesson: 'data',
  setup: 'data', maps: 'maps', probes: 'maps', limitX: 'maps', lessonX: 'data' };

const MINUS = '−';
const words = (s) => String(s).replace(/\*/g, '·').replace(/ - /g, ` ${MINUS} `);
const thousands = (v) => Math.round(v).toLocaleString('en-US');
const clamp01 = (v) => Math.max(0, Math.min(1, v));

/** Map geometry: column c (rating) and row r (tiredness, 0 at the bottom). */
function mapGeo(G, x0) {
  const w = G.cols * MAPS.cell, h = G.rows * MAPS.cell;
  return { x0, y0: MAPS.top, w, h, x1: x0 + w, y1: MAPS.top + h,
    cx: (c) => x0 + (c + 0.5) * MAPS.cell, cy: (r) => MAPS.top + (G.rows - 1 - r + 0.5) * MAPS.cell };
}
/** One map: a cell per grid point, coloured by its sleepiness on the shared 0-to-1 scale (grey below 0). */
function drawMap(parent, L, values, x0, uid) {
  const G = L.grid, geo = mapGeo(G, x0);
  const g = el('g', { class: 'l-map' }, parent);
  for (let r = 0; r < G.rows; r++) {
    for (let c = 0; c < G.cols; c++) {
      const v = values[G.at(c, r)][1];
      const x = x0 + c * MAPS.cell, y = MAPS.top + (G.rows - 1 - r) * MAPS.cell;
      const sz = MAPS.cell + 0.6;
      if (v < 0) el('rect', { class: 'l-cell l-below', x, y, width: sz, height: sz, fill: `url(#l-hatch-${uid})` }, g);
      else el('rect', { class: 'l-cell', x, y, width: sz, height: sz, style: `--v: ${clamp01(v).toFixed(4)}` }, g);
    }
  }
  el('rect', { class: 'l-map-frame', x: x0, y: MAPS.top, width: geo.w, height: geo.h, rx: 3 }, g);
  return { g, geo };
}
/** The axis words and the grid's end values under and beside a map (both read from the grid). */
function mapAxes(parent, G, geo, track) {
  const g = el('g', {}, parent);
  const yb = geo.y1 + 20;
  el('text', { class: 'o-tiny o-muted o-mono', x: geo.x0, y: yb, text: fmt(G.rating[0], 1) }, g);
  el('text', { class: 'o-tiny o-muted o-mono', x: geo.x1, y: yb, 'text-anchor': 'end', text: fmt(G.rating[G.cols - 1], 1) }, g);
  el('text', { class: 'o-tiny o-muted', x: (geo.x0 + geo.x1) / 2, y: yb, 'text-anchor': 'middle', text: track === 'expert' ? 'rating ÷ 10 →' : 'film rating →' }, g);
  el('text', { class: 'o-tiny o-muted o-mono', x: geo.x0 - 6, y: geo.y1, 'text-anchor': 'end', text: fmt(G.tiredness[0], 0) }, g);
  el('text', { class: 'o-tiny o-muted o-mono', x: geo.x0 - 6, y: geo.y0 + 11, 'text-anchor': 'end', text: fmt(G.tiredness[G.rows - 1], 0) }, g);
  const ty = (geo.y0 + geo.y1) / 2;
  el('text', { class: 'o-tiny o-muted', x: geo.x0 - 10, y: ty, 'text-anchor': 'middle', transform: `rotate(-90 ${geo.x0 - 10} ${ty})`, text: 'tiredness →' }, g);
  return g;
}
/** A marker on a map: a ring at the grid point and a numbered badge. */
function marker(parent, geo, cell, n) {
  const g = el('g', { class: 'l-mark' }, parent);
  const x = geo.cx(cell.c), y = geo.cy(cell.r);
  el('circle', { class: 'l-ring', cx: x, cy: y, r: 9 }, g);
  el('circle', { class: 'l-badge', cx: x + 13, cy: y - 13, r: 8.5 }, g);
  el('text', { class: 'l-badge-t', x: x + 13, y: y - 9, 'text-anchor': 'middle', text: String(n) }, g);
  return g;
}
/** Lines of text in one group (a card's body or a readout). */
function lines(parent, x, y, rows, { dy = 24, cls = 'o-small', group } = {}) {
  const g = el('g', group ? { class: group } : {}, parent);
  rows.forEach((r, i) => {
    const [t, c] = Array.isArray(r) ? r : [r, cls];
    const e = el('text', { class: c, x, y: y + i * dy }, g);
    e.innerHTML = t;
  });
  return g;
}
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');

export function buildLearning(root, trace, track = 'guided', uid = 0) {
  const L = learningModel(trace);
  const G = L.grid;
  const GD = track !== 'expert';
  const S = new Scene(root, { class: 'optim-scene optim-learning', 'data-optim': 'learning', 'data-track': track });
  const g = S.g;
  const defs = el('defs', {}, g);
  const pat = el('pattern', { id: `l-hatch-${uid}`, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, defs);
  el('rect', { class: 'l-hatch-bg', width: 6, height: 6 }, pat);
  el('line', { class: 'l-hatch-line', x1: 0, y1: 0, x2: 0, y2: 6 }, pat);
  const probe = (i) => L.probes[i];
  const dd = GD ? 2 : 3; // decimals of a predicted score, as the narration says them

  // ===== learning.data: the cards and the evenings =====
  const data = el('g', { class: 'l-region', 'data-region': 'learning.data' }, g);
  {
    const q = el('g', {}, data);
    S.add('q', q);
    el('rect', { class: 'o-card l-card', x: 36, y: 96, width: 520, height: 240, rx: 18 }, q);
    el('text', { class: 'o-caps l-illus', x: 64, y: 136, text: 'a made-up rule' }, q);
    el('text', { class: 'o-title', x: 64, y: 184, style: 'font-size: 28px', text: 'Can it find a rule by itself?' }, q);
    lines(q, 64, 232, ['The better the film, the less tiredness matters.', ['We invent evenings from it; the network never sees it.', 'o-small o-muted']], { dy: 34, cls: 'o-lab' });
  }
  let setupLines = null, lesBody = null, ssLines = null;
  if (!GD) {
    const x = el('g', {}, data);
    S.add('x', x);
    el('rect', { class: 'o-card l-card', x: 30, y: 58, width: 526, height: 446, rx: 18 }, x);
    el('text', { class: 'o-caps l-illus', x: 56, y: 92, text: 'the setup · fictional data from a stated rule' }, x);
    const R = L.rule;
    // The rule's own text (learning.json /about/rule), broken into lines that fit the card.
    const [inA, inB] = String(R.inputs).split(';').map((s) => s.trim());
    const [inA1, inA2] = inA.split(' (');
    setupLines = lines(x, 56, 132, [
      [`sleepiness = ${esc(words(R.sleepiness))} + noise`, 'o-lab l-formula'],
      [`enjoyment = ${esc(words(R.enjoyment))} + noise`, 'o-lab l-formula'],
      [`noise: ${esc(R.noise)}`, 'o-small o-muted'],
      [`inputs: ${esc(inA1)}`, 'o-small o-muted'],
      [inA2 ? `(${esc(inA2)}` : '', 'o-small o-muted'],
      [esc(inB ?? ''), 'o-small o-muted'],
      [`${L.count} evenings · data seed ${L.dataSeed} · order seed ${L.orderSeed}`, 'o-small'],
      [`AdamW with the profile’s settings · batch ${L.batch}`, 'o-small'],
      [`${L.passes} passes · ${thousands(L.steps)} steps · reference, CPU`, 'o-small'],
      ['the network never sees the rule, only the evenings', 'o-small o-muted'],
    ], { dy: 35 });
  }
  {
    // The evenings: one dot each, at its rating and tiredness, coloured by its made-up sleepiness.
    const sx = (v) => DP.x0 + (v - G.rating[0]) / (G.rating[G.cols - 1] - G.rating[0]) * (DP.x1 - DP.x0);
    const sy = (v) => DP.y0 - (v - G.tiredness[0]) / (G.tiredness[G.rows - 1] - G.tiredness[0]) * (DP.y0 - DP.y1);
    const fr = el('g', {}, data);
    S.add('d.plot', fr);
    el('rect', { class: 'l-plot', x: DP.x0, y: DP.y1, width: DP.x1 - DP.x0, height: DP.y0 - DP.y1, rx: 4 }, fr);
    el('text', { class: 'o-tiny o-muted o-mono', x: DP.x0, y: DP.y0 + 20, text: fmt(G.rating[0], 1) }, fr);
    el('text', { class: 'o-tiny o-muted o-mono', x: DP.x1, y: DP.y0 + 20, 'text-anchor': 'end', text: fmt(G.rating[G.cols - 1], 1) }, fr);
    el('text', { class: 'o-tiny o-muted', x: (DP.x0 + DP.x1) / 2, y: DP.y0 + 20, 'text-anchor': 'middle', text: GD ? 'film rating →' : 'rating ÷ 10 →' }, fr);
    el('text', { class: 'o-tiny o-muted o-mono', x: DP.x0 - 6, y: DP.y0, 'text-anchor': 'end', text: fmt(G.tiredness[0], 0) }, fr);
    el('text', { class: 'o-tiny o-muted o-mono', x: DP.x0 - 6, y: DP.y1 + 11, 'text-anchor': 'end', text: fmt(G.tiredness[G.rows - 1], 0) }, fr);
    const ty = (DP.y0 + DP.y1) / 2;
    el('text', { class: 'o-tiny o-muted', x: DP.x0 - 10, y: ty, 'text-anchor': 'middle', transform: `rotate(-90 ${DP.x0 - 10} ${ty})`, text: 'tiredness →' }, fr);
    const dots = el('g', { class: 'l-dots' }, data);
    S.add('d.dots', dots);
    L.evenings.x.forEach((x, i) => el('circle', { class: 'l-dot', cx: sx(x[0]).toFixed(1), cy: sy(x[1]).toFixed(1), r: 4.2, style: `--v: ${clamp01(L.evenings.t[i][1]).toFixed(4)}` }, dots));
    chip(S, 'd.tag', data, { x: DP.x0, y: DP.y1 - 26, text: `${L.count} made-up evenings`, role: 'l', size: 15, h: 28 });
  }
  {
    const les = el('g', {}, data);
    S.add('les', les);
    el('rect', { class: 'o-card l-card', x: 36, y: 96, width: 520, height: 240, rx: 18 }, les);
    el('text', { class: 'o-caps l-illus', x: 64, y: 136, text: 'the lesson' }, les);
    if (GD) {
      el('text', { class: 'o-title', x: 64, y: 184, style: 'font-size: 28px', text: 'Made-up evenings, a tiny network' }, les);
      lesBody = lines(les, 64, 232, ['A real system needs real data,', 'many more examples and careful checks.'], { dy: 32, cls: 'o-lab' });
    } else {
      el('text', { class: 'o-title', x: 64, y: 184, style: 'font-size: 26px', text: 'Fictional data, one tiny network' }, les);
      lesBody = lines(les, 64, 226, ['Real use needs real data, held-out validation', 'and many more examples. The shortfall shown comes', 'from this run of this network, not from the method.'], { dy: 30, cls: 'o-small' });
    }
  }

  // ===== learning.maps: the maps, the loss curve, the readouts =====
  const maps = el('g', { class: 'l-region', 'data-region': 'learning.maps' }, g);
  {
    const hd = el('g', {}, maps);
    S.add('m.title', hd);
    el('text', { class: 'o-title', x: MAPS.before, y: 66, style: 'font-size: 27px', text: GD ? 'Predicted sleepiness for every evening' : 'Predicted sleepiness over the input grid' }, hd);
    el('text', { class: 'o-small o-muted', x: MAPS.before, y: 96, text: GD ? 'film rating across, tiredness up; the same colours on every map' : `${G.cols} × ${G.rows} grid of inputs; one colour scale, grey below 0` }, hd);
  }
  const mapGroup = (key, values, x0, cap, cls) => {
    const mg = el('g', { class: cls }, maps);
    S.add(key, mg);
    const { geo } = drawMap(mg, L, values, x0, uid);
    text(S, `${key}.cap`, maps, { class: 'o-caps', x: x0, y: MAPS.top - 10, text: cap });
    const ax = mapAxes(maps, G, geo, track);
    S.add(`${key}.ax`, ax);
    return geo;
  };
  const geoB = mapGroup('mb', G.before, MAPS.before, 'before training', 'xs-map-before');
  const geoA = mapGroup('ma', G.after, MAPS.after, 'after training', 'xs-map-after');
  {
    const mg = el('g', { class: 'xs-map-rule' }, maps);
    S.add('mr', mg);
    drawMap(mg, L, G.rule, MAPS.before, uid);
    text(S, 'mr.cap', maps, { class: 'o-caps', x: MAPS.before, y: MAPS.top - 10, text: GD ? 'the made-up rule' : 'the rule (noiseless)' });
  }
  {
    // The shared colour scale: 0 to 1, and grey with a hatch below 0.
    const cb = el('g', {}, maps);
    S.add('cb', cb);
    const n = 24, h = geoA.h / n;
    for (let i = 0; i < n; i++) el('rect', { class: 'l-cell', x: CB.x, y: MAPS.top + geoA.h - (i + 1) * h, width: CB.w, height: h + 0.3, style: `--v: ${((i + 0.5) / n).toFixed(4)}` }, cb);
    el('rect', { class: 'l-map-frame', x: CB.x, y: MAPS.top, width: CB.w, height: geoA.h, rx: 2 }, cb);
    el('text', { class: 'o-tiny o-mono', x: CB.x + CB.w + 6, y: MAPS.top + 10, text: '1' }, cb);
    el('text', { class: 'o-tiny o-mono', x: CB.x + CB.w + 6, y: MAPS.top + geoA.h, text: '0' }, cb);
    el('rect', { class: 'l-cell l-below', x: CB.x, y: MAPS.top + geoA.h + 12, width: CB.w, height: CB.w, fill: `url(#l-hatch-${uid})` }, cb);
    el('text', { class: 'o-tiny o-muted', x: CB.x + CB.w + 6, y: MAPS.top + geoA.h + 23, text: 'below 0' }, cb);
  }
  {
    // The loss over all evenings after every pass (value[k], k passes; k = 0 before training).
    const lv = L.loss, n = lv.length - 1, top = Math.max(...lv); // geometry only: one point per recorded pass
    const lx = (k) => LC.x0 + k / n * (LC.x1 - LC.x0), ly = (v) => LC.y0 - v / top * (LC.y0 - LC.y1);
    const ax = el('g', {}, maps);
    S.add('lc', ax);
    el('path', { class: 'o-axis', d: `M${LC.x0} ${LC.y1 - 6}V${LC.y0}H${LC.x1}` }, ax);
    el('text', { class: 'o-caps', x: LC.x0, y: LC.y1 - 22, text: 'loss, all evenings' }, ax);
    el('text', { class: 'o-tiny o-muted', x: LC.x1, y: LC.y0 + 20, 'text-anchor': 'end', text: GD ? `${thousands(L.steps)} steps →` : `${L.passes} passes →` }, ax);
    const line = el('path', { class: 'o-stroke r-l l-loss', d: lv.map((v, k) => `${k ? 'L' : 'M'}${lx(k).toFixed(2)} ${ly(v).toFixed(2)}`).join('') }, maps);
    S.add('lc.line', line);
    text(S, 'lc.v0', maps, { class: 'o-small o-mono l-strong', x: lx(0) + 10, y: ly(lv[0]) + 6, text: fmt(lv[0], GD ? 2 : 4) });
    text(S, 'lc.v1', maps, { class: 'o-small o-mono l-strong', x: LC.x1, y: ly(lv[n]) - 12, 'text-anchor': 'end', text: fmt(lv[n], 4) });
    roll(S, 'lc.n', maps, { class: 'o-lab o-mono l-strong', x: (LC.x0 + LC.x1) / 2, y: LC.y0 + 56, 'text-anchor': 'middle' });
    text(S, 'lc.sub', maps, { class: 'o-tiny o-muted', x: (LC.x0 + LC.x1) / 2, y: LC.y0 + 78, 'text-anchor': 'middle', text: `${L.batch} evenings at a time` });
  }
  // Probes: evenings the network never saw, marked where they sit on the grid.
  const cellOf = (i) => G.cell(probe(i).input) ?? { c: 0, r: 0 };
  S.add('pa0', marker(maps, geoA, cellOf(0), 1));
  S.add('pa1', marker(maps, geoA, cellOf(1), 2));
  S.add('pa1b', marker(maps, geoA, cellOf(1), 1));
  S.add('pa3', marker(maps, geoA, cellOf(3), 2));
  S.add('pr1', marker(maps, geoB, cellOf(1), 1));
  S.add('pr3', marker(maps, geoB, cellOf(3), 2));
  const name = (i) => `${probe(i).name} (${probe(i).rating_out_of_10}/10)`;
  const after = (i) => fmt(probe(i).after[1], dd), rule = (i) => fmt(probe(i).rule[1], dd);
  S.add('rd.new', lines(maps, GAP.x, 210, [
    ['evenings it never saw', 'o-caps'],
    [`<tspan class="l-num">1</tspan> ${esc(name(0))}`, 'o-tiny'], [`predicted sleepiness ${after(0)}`, 'o-small l-strong'],
    [`<tspan class="l-num">2</tspan> ${esc(name(1))}`, 'o-tiny'], [`predicted sleepiness ${after(1)}`, 'o-small l-strong'],
  ], { dy: 30 }));
  S.add('rd.lim', lines(maps, GAP.x + 6, 206, [
    [`dull film (${probe(1).rating_out_of_10}/10)`, 'o-caps'],
    [`<tspan class="l-num">1</tspan> tired: rule ${rule(1)}`, 'o-small'], [`network ${after(1)}`, 'o-small l-strong l-indent'],
    [`<tspan class="l-num">2</tspan> fresh: rule ${rule(3)}`, 'o-small'], [`network ${after(3)}`, 'o-small l-strong l-indent'],
  ], { dy: 28, group: 'l-lim' }));
  // The weak-film column, outlined on both maps: the column where the trained network and the rule differ most.
  {
    let best = 0, bestD = -1;
    for (let c = 0; c < G.cols; c++) {
      let d = 0;
      for (let r = 0; r < G.rows; r++) d += Math.abs(G.after[G.at(c, r)][1] - G.rule[G.at(c, r)][1]);
      if (d > bestD) { bestD = d; best = c; }
    }
    for (const [key, geo] of [['col.a', geoA], ['col.r', geoB]]) {
      const cg = el('g', {}, maps);
      el('rect', { class: 'l-col', x: geo.x0 + best * MAPS.cell - 2, y: geo.y0 - 3, width: MAPS.cell + 4, height: geo.h + 6, rx: 4 }, cg);
      S.add(key, cg);
    }
  }
  if (!GD) {
    // Expert: probes with the rule's values, and the outputs in score space (near one ellipse, not exactly on it:
    // the final RMSNorm's epsilon leaves the recovered radius just under the square root of two).
    S.add('rd.probes', lines(maps, MAPS.before, 470, [
      [`<tspan class="l-num">1</tspan> ${esc(name(0))}: predicted ${after(0)}, rule ${rule(0)}`, 'o-small'],
      [`<tspan class="l-num">2</tspan> ${esc(name(1))}: predicted ${after(1)}, rule ${rule(1)}`, 'o-small'],
    ], { dy: 28 }));
    const ss = el('g', { class: 'xs-score-space' }, maps);
    S.add('ss', ss);
    const P = { x0: MAPS.before, y0: MAPS.top + geoB.h, w: geoB.h, h: geoB.h };
    const px = (v) => P.x0 + v * P.w, py = (v) => P.y0 - v * P.h;
    el('rect', { class: 'l-plot', x: P.x0, y: P.y0 - P.h, width: P.w, height: P.h, rx: 4 }, ss);
    G.rule.forEach((p) => el('circle', { class: 'l-ss-rule', cx: px(p[0]).toFixed(1), cy: py(p[1]).toFixed(1), r: 2.6 }, ss));
    G.after.forEach((p) => el('circle', { class: 'l-ss-after', cx: px(clamp01(p[0])).toFixed(1), cy: py(clamp01(p[1])).toFixed(1), r: 2.6 }, ss));
    el('text', { class: 'o-tiny o-muted', x: P.x0 + P.w / 2, y: P.y0 + 20, 'text-anchor': 'middle', text: 'enjoyment →' }, ss);
    el('text', { class: 'o-tiny o-muted', x: P.x0 - 10, y: P.y0 - P.h / 2, 'text-anchor': 'middle', transform: `rotate(-90 ${P.x0 - 10} ${P.y0 - P.h / 2})`, text: 'sleepiness →' }, ss);
    text(S, 'ss.cap', maps, { class: 'o-caps', x: MAPS.before, y: MAPS.top - 10, text: 'every grid output in score space' });
    const M = L.measured;
    ssLines = lines(maps, MAPS.before, 456, [
      ['Filled dots: the trained outputs, close to one ellipse. Hollow: the rule.', 'o-small'],
      [`Radius ${fmt(M.direction_radius.min, 4)} to ${fmt(M.direction_radius.max, 4)}, below √2 = ${fmt(M.direction_radius.expected, 4)} because ε > 0; mean absolute error on the grid:`, 'o-small o-muted'],
      [`sleepiness ${fmt(M.grid_mean_absolute_error.sleepiness, 3)}, enjoyment ${fmt(M.grid_mean_absolute_error.enjoyment, 3)}. Rating 3: tired, rule ${rule(1)}, network ${after(1)}; fresh, rule ${rule(3)}, network ${after(3)}.`, 'o-small o-muted'],
    ], { dy: 26 });
    S.add('ss.txt', ssLines);
  }
  // The data frame's own colour key (the same scale as the maps).
  {
    const k = el('g', {}, data);
    S.add('d.cb', k);
    const n = 20, h = (DP.y0 - DP.y1) / n;
    const kx = DP.x1 + 16;
    for (let i = 0; i < n; i++) el('rect', { class: 'l-cell', x: kx, y: DP.y0 - (i + 1) * h, width: 10, height: h + 0.3, style: `--v: ${((i + 0.5) / n).toFixed(4)}` }, k);
    el('rect', { class: 'l-map-frame', x: kx, y: DP.y1, width: 10, height: DP.y0 - DP.y1, rx: 2 }, k);
    el('text', { class: 'o-tiny o-mono', x: kx + 14, y: DP.y1 + 10, 'text-anchor': 'start', text: '1' }, k);
    el('text', { class: 'o-tiny o-mono', x: kx + 14, y: DP.y0, 'text-anchor': 'start', text: '0' }, k);
    const ky = (DP.y0 + DP.y1) / 2;
    el('text', { class: 'o-tiny o-muted', x: kx + 30, y: ky, 'text-anchor': 'middle', transform: `rotate(90 ${kx + 30} ${ky})`, text: 'made-up sleepiness' }, k);
  }
  return { S, L, track, extra: learningExtra(S, L, { setupLines, lesBody, ssLines }) };
}

/** Counting step counter plus staged highlight beats on long-spoken learning steps. */
function learningExtra(S, L, { setupLines, lesBody, ssLines }) {
  const get = (k) => S.nodes.get(k)?.target ?? null;
  const kids = (g) => (g ? [...g.children] : []);
  return (tl, from, to, _track, ctx) => {
    if (to === 'train' && from !== 'train') {
      const node = S.nodes.get('lc.n')?.node;
      if (node) {
        const end = `${thousands(L.steps)} steps`;
        node.set(`${thousands(0)} steps`);
        tl.add({ u: 0 }, { u: [0, 1], duration: 2600, ease: 'outCubic', modifier: (u) => {
          node.a.textContent = u >= 1 ? end : `${thousands(L.steps * u)} steps`;
          return u;
        } }, 500);
      }
      return;
    }
    const dur = narrMs(ctx);
    if (to === 'setup' && dur > 15000) {
      const sl = kids(setupLines);
      const b1 = beatAt(dur, 0.34, 4200, 7000);
      const b2 = beatAt(dur, 0.66, (b1 ?? 4200) + 4200, 2200);
      if (b1 !== null) {
        blink(tl, [sl[0], sl[1]], b1, { dur: 900, stagger: 260 });
        blink(tl, get('d.dots'), b1 + 500, { dur: 960, to: 0.4 });
      }
      if (b2 !== null) {
        blink(tl, [sl[6], sl[7], sl[8]], b2, { dur: 860, stagger: 240 });
        blink(tl, get('d.tag'), b2 + 500, { dur: 860 });
      }
    } else if (to === 'after' && dur > 13000) {
      const b1 = beatAt(dur, 0.50, 3200, 2200);
      if (b1 !== null) blink(tl, [get('ma.cap'), get('cb')], b1, { dur: 920, stagger: 320 });
    } else if (to === 'probes' && dur > 13000) {
      const b1 = beatAt(dur, 0.50, 3200, 2200);
      if (b1 !== null) blink(tl, [get('pa0'), get('pa1')], b1, { dur: 900, stagger: 420 });
    } else if (to === 'limitX' && dur > 18000) {
      const sl = kids(ssLines);
      const b1 = beatAt(dur, 0.24, 4400, 14000);
      const b2 = beatAt(dur, 0.46, (b1 ?? 4400) + 4800, 9500);
      const b3 = beatAt(dur, 0.68, (b2 ?? 9600) + 4800, 5000);
      const b4 = beatAt(dur, 0.84, (b3 ?? 14800) + 3400, 1800);
      if (b1 !== null) blink(tl, [get('ss.cap'), get('ss')], b1, { dur: 960, stagger: 280, to: 0.36 });
      if (b2 !== null) blink(tl, [sl[0], get('col.a')], b2, { dur: 960, stagger: 360 });
      if (b3 !== null) blink(tl, [sl[1], get('ss')], b3, { dur: 960, stagger: 320, to: 0.36 });
      if (b4 !== null) blink(tl, [sl[2], get('pa1b'), get('pa3')], b4, { dur: 920, stagger: 260 });
    } else if ((to === 'lesson' || to === 'lessonX') && dur > 13000) {
      const b1 = beatAt(dur, 0.42, 3200, 4200);
      const b2 = dur > 18000 ? beatAt(dur, 0.72, (b1 ?? 3200) + 3600, 1800) : null;
      if (b1 !== null) {
        blink(tl, get('d.dots'), b1, { base: 0.35, to: 0.72, dur: 960 });
        blink(tl, get('les'), b1 + 350, { dur: 880, to: 0.48 });
      }
      if (b2 !== null) blink(tl, kids(lesBody), b2, { dur: 880, stagger: 260 });
    }
  };
}

/** Named cumulative snapshots per track. */
export function learningSpecs(sc, track) {
  const { S, L } = sc;
  const GD = track !== 'expert';
  const train = { lc: {}, 'lc.line': { draw: 1 }, 'lc.v0': {}, 'lc.v1': {}, 'lc.n': { text: `${thousands(L.steps)} steps` }, 'lc.sub': {} };
  const lcOff = { lc: null, 'lc.line': null, 'lc.v0': null, 'lc.v1': null, 'lc.n': null, 'lc.sub': null };
  const D = [];
  if (GD) {
    D.push(['question', { q: {} }]);
    D.push(['data', { 'd.plot': {}, 'd.dots': {}, 'd.tag': {}, 'd.cb': {} }]);
    D.push(['before', { 'm.title': {}, mb: {}, 'mb.cap': {}, 'mb.ax': {}, cb: {} }]);
    D.push(['train', train]);
    D.push(['after', { ma: {}, 'ma.cap': {}, 'ma.ax': {} }]);
    D.push(['new', { ...lcOff, pa0: {}, pa1: {}, 'rd.new': {} }]);
    D.push(['limit', { mb: null, 'mb.cap': null, mr: {}, 'mr.cap': {}, pa0: null, pa1: null, 'rd.new': null, 'col.a': {}, 'col.r': {}, pa1b: {}, pa3: {}, pr1: {}, pr3: {}, 'rd.lim': {} }]);
    D.push(['lesson', { q: null, les: {}, 'd.dots': { o: 0.35 } }]);
  } else {
    D.push(['setup', { x: {}, 'd.plot': {}, 'd.dots': {}, 'd.tag': {}, 'd.cb': {} }]);
    D.push(['maps', { 'm.title': {}, mb: {}, 'mb.cap': {}, 'mb.ax': {}, cb: {}, ma: {}, 'ma.cap': {}, 'ma.ax': {}, ...train }]);
    D.push(['probes', { pa0: {}, pa1: {}, 'rd.probes': {} }]);
    D.push(['limitX', { mb: null, 'mb.cap': null, 'mb.ax': null, ss: {}, 'ss.cap': {}, 'ss.txt': {}, pa0: null, pa1: null, 'rd.probes': null, pa1b: {}, pa3: {}, 'col.a': {} }]);
    D.push(['lessonX', { x: null, les: {}, 'd.dots': { o: 0.35 } }]);
  }
  const acc = accumulate(D.map(([, d]) => d));
  return Object.fromEntries(D.map(([n], i) => [n, acc[i]]));
}

// Choreography per step (keyed by the spec a step ends on).
export const LEARN_PLANS = {
  question: [[['q'], { at: 300, dur: 700, enter: 'rise' }]],
  data: [[['d.plot', 'd.cb'], { at: 200, dur: 600 }], [['d.dots'], { at: 700, dur: 1600 }], [['d.tag'], { at: 1900, dur: 500, enter: 'pop' }]],
  before: [[['m.title'], { at: 300, dur: 600, enter: 'rise' }], [['mb', 'mb.cap', 'mb.ax'], { at: 800, dur: 900 }], [['cb'], { at: 1500, dur: 600 }]],
  train: [[['lc', 'lc.v0'], { at: 200, dur: 500 }], [['lc.line'], { at: 500, dur: 2600, enter: 'draw', ease: 'outCubic' }], [['lc.n', 'lc.sub'], { at: 500, dur: 300 }], [['lc.v1'], { at: 3000, dur: 500, enter: 'pop' }]],
  after: [[['ma', 'ma.cap', 'ma.ax'], { at: 300, dur: 1200 }]],
  new: [[['lc', 'lc.*'], { at: 0, dur: 400 }], [['pa0', 'pa1'], { at: 500, dur: 500, stagger: 600, enter: 'pop' }], [['rd.new'], { at: 900, dur: 600, enter: 'rise' }]],
  limit: [[['pa0', 'pa1', 'rd.new', 'mb', 'mb.cap'], { at: 0, dur: 500 }], [['mr', 'mr.cap'], { at: 400, dur: 1000 }], [['col.a', 'col.r'], { at: 1500, dur: 600 }],
    [['pa1b', 'pa3', 'pr1', 'pr3'], { at: 2000, dur: 500, enter: 'pop' }], [['rd.lim'], { at: 2400, dur: 600, enter: 'rise' }]],
  lesson: [[['q'], { at: 0, dur: 400 }], [['d.dots'], { at: 200, dur: 600 }], [['les'], { at: 500, dur: 700, enter: 'rise' }]],
  setup: [[['x'], { at: 200, dur: 700, enter: 'rise' }], [['d.plot', 'd.cb'], { at: 600, dur: 600 }], [['d.dots'], { at: 900, dur: 1400 }], [['d.tag'], { at: 2000, dur: 500, enter: 'pop' }]],
  maps: [[['m.title'], { at: 200, dur: 600, enter: 'rise' }], [['mb', 'mb.cap', 'mb.ax', 'cb'], { at: 600, dur: 800 }], [['ma', 'ma.cap', 'ma.ax'], { at: 1300, dur: 800 }],
    [['lc', 'lc.v0', 'lc.n', 'lc.sub'], { at: 1800, dur: 500 }], [['lc.line'], { at: 2000, dur: 2000, enter: 'draw' }], [['lc.v1'], { at: 3800, dur: 400, enter: 'pop' }]],
  probes: [[['pa0', 'pa1'], { at: 300, dur: 500, stagger: 500, enter: 'pop' }], [['rd.probes'], { at: 900, dur: 600, enter: 'rise' }]],
  limitX: [[['mb', 'mb.cap', 'mb.ax', 'pa0', 'pa1', 'rd.probes'], { at: 0, dur: 500 }], [['ss', 'ss.cap'], { at: 500, dur: 1000 }], [['col.a'], { at: 1400, dur: 500 }],
    [['pa1b', 'pa3'], { at: 1700, dur: 500, enter: 'pop' }], [['ss.txt'], { at: 2000, dur: 600, enter: 'rise' }]],
  lessonX: [[['x'], { at: 0, dur: 400 }], [['d.dots'], { at: 200, dur: 600 }], [['les'], { at: 500, dur: 700, enter: 'rise' }]],
};

/** Step definitions (ids, titles, the spec each ends on, fallback captions with numbers from the data). */
export function learningDefs(trace) {
  const L = learningModel(trace);
  const p = L.probes;
  const GU = ['guided'], EX = ['expert'];
  return [
    { id: 'g-learn-question', title: 'Can it find a rule by itself?', spec: 'question', tracks: GU, caption: {
      simple: 'Can a network find a rule by itself, if we only show it examples? A made-up rule: the better the film, the less tiredness matters.',
      expert: 'A generalization demonstration on fictional data from a stated rule.' } },
    { id: 'g-learn-data', title: 'Many made-up evenings', spec: 'data', tracks: GU, caption: {
      simple: `${L.count} made-up evenings from that rule, with a little randomness.`, expert: `${L.count} fictional evenings.` } },
    { id: 'g-learn-before', title: 'Before training: a map of guesses', spec: 'before', tracks: GU, focus: '.xs-map-before', caption: {
      simple: 'Before training, almost every guess is below 0.', expert: 'Predicted sleepiness before training over the grid.' } },
    { id: 'g-learn-train', title: 'Training: many small steps', spec: 'train', tracks: GU, caption: {
      simple: `${thousands(L.steps)} steps; the loss falls from ${fmt(L.loss[0], 2)} to ${fmt(L.loss[L.loss.length - 1], 4)}.`, expert: `Loss ${fmt(L.loss[0], 4)} → ${fmt(L.loss[L.loss.length - 1], 4)}.` } },
    { id: 'g-learn-after', title: 'After training: it found the pattern', spec: 'after', tracks: GU, focus: '.xs-map-after', caption: {
      simple: 'After training, the map looks like the rule.', expert: 'Predicted sleepiness after training.' } },
    { id: 'g-learn-new', title: 'Evenings it never saw', spec: 'new', tracks: GU, caption: {
      simple: `Tired with a brilliant film: ${fmt(p[0].after[1], 2)}; tired with a dull film: ${fmt(p[1].after[1], 2)}.`, expert: `Probes: ${fmt(p[0].after[1], 3)} and ${fmt(p[1].after[1], 3)}.` } },
    { id: 'g-learn-limit', title: 'What this run did not learn', spec: 'limit', tracks: GU, focus: '.l-lim', caption: {
      simple: 'In this run it still underplays how much tiredness matters for weak films.', expert: 'In this run: outputs near one ellipse, not exactly on it; not an impossibility result.' } },
    { id: 'g-learn-lesson', title: 'Made-up data, a tiny network', spec: 'lesson', tracks: GU, caption: {
      simple: 'A real system needs real data, many more examples and careful checks.', expert: 'Fictional data; real use needs real data.' } },
    { id: 'learn-setup', title: 'The setup: a stated rule, fictional data', spec: 'setup', tracks: EX, caption: {
      simple: `${L.count} fictional evenings, ${thousands(L.steps)} steps.`, expert: `${L.count} fictional evenings from a stated rule; ${thousands(L.steps)} AdamW steps on mini-batches of ${L.batch}.` } },
    { id: 'learn-maps', title: 'Predicted sleepiness, before and after', spec: 'maps', tracks: EX, caption: {
      simple: `Loss ${fmt(L.loss[0], 4)} → ${fmt(L.loss[L.loss.length - 1], 4)}.`, expert: `Mean squared error ${fmt(L.loss[0], 4)} → ${fmt(L.loss[L.loss.length - 1], 4)}.` } },
    { id: 'learn-probes', title: 'Held-out probes', spec: 'probes', tracks: EX, caption: {
      simple: `${fmt(p[0].after[1], 3)} and ${fmt(p[1].after[1], 3)}.`, expert: `Probes: ${fmt(p[0].after[1], 3)} (rule ${fmt(p[0].rule[1], 3)}), ${fmt(p[1].after[1], 3)} (rule ${fmt(p[1].rule[1], 3)}).` } },
    { id: 'learn-limit', title: 'Near one ellipse, not on it', spec: 'limitX', tracks: EX, caption: {
      simple: 'In this run the scores stay close to one curve.', expert: `Radius ${fmt(L.measured.direction_radius.min, 4)} to ${fmt(L.measured.direction_radius.max, 4)}, below √2 because ε > 0: near one ellipse, not on it.` } },
    { id: 'learn-lesson', title: 'Fictional data; real use needs real data', spec: 'lessonX', tracks: EX, caption: {
      simple: 'Real use needs real data.', expert: 'Fictional data; real use needs real data, held-out validation and many more examples.' } },
  ];
}
