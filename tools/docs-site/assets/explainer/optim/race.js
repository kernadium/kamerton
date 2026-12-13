// The race: loss over training steps for AdamW (the project's optimizer, real reference values) and
// three derived comparisons computed from the same start (Adam, SGD with momentum, Muon). Lines are
// revealed left to right by a clip (its edge is the moving tip); a final rescale zooms into the
// tail. Every printed number is a recorded loss; the reveal between two recorded steps is presentation.
//
// Tracks: Guided adds a step that points at SGD's overshoot (its recorded highest loss after the start)
// and a closing recap; the same-start note sits under the plot instead of the top right (the map's place).
import { Scene, accumulate, narrMs, beatAt, blink } from './scene.js';
import { el, chip, text, roll, fmt, textWidth } from './draw.js';
import { shortTitle } from './cast.js';

const PL = { x0: 92, x1: 656, y0: 450, y1: 160 };
const ROLE = { adamw: 'adamw', adam: 'adam', muon: 'muon', sgd: 'sgd' };
const ORDER = ['sgd', 'adam', 'muon', 'adamw']; // draw order: ours on top
// End labels use the short name; the legend row carries the full one.
const endName = (id, label) => (id === 'sgd' ? 'SGD' : shortTitle(label));

export const RACE_CAMERAS = { full: { x: 0, y: 0, w: 960, h: 540 } };
// Guided: a wider frame (the axis labels stay above the subtitles, the title below the chapter chip); the
// spoken caveat replaces the note.
export const RACE_CAMERAS_GUIDED = { full: { x: -80, y: -12, w: 1140, h: 1140 * 9 / 16 } };
export const RACE_CAMS = { adamw: 'full', all: 'full', sgd: 'full', tail: 'full', recap: 'full' };

const niceTicks = (lo, hi, n = 6) => {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * p).find((k) => k >= raw);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) out.push(Math.round(t / step) * step);
  return { ticks: out, step };
};
const decimalsFor = (step) => Math.max(0, -Math.floor(Math.log10(step) + 1e-9));

function domains(model) {
  const series = model.race;
  const n = Math.max(...series.map((s) => s.losses.length)) - 1;
  const hi = Math.max(...series.map((s) => Math.max(...s.losses)));
  const full = { x: [0, n], y: [0, Math.ceil(hi * 10 + 0.5) / 10] };
  // Tail: the last two thirds of the run, framed around the three adaptive optimizers' tails.
  const k0 = Math.round(n / 3);
  const tails = series.filter((s) => s.id !== 'sgd').flatMap((s) => s.losses.slice(k0 + 6));
  const lo = Math.min(...tails), top = Math.max(...series.filter((s) => s.id !== 'sgd').map((s) => s.losses[k0 + 6]));
  const pad = (top - lo) * 0.12;
  const tail = { x: [k0, n], y: [Math.floor((lo - pad) * 100) / 100, Math.ceil((top + pad) * 100) / 100] };
  return { n, full, tail };
}
const sx = (D, k) => PL.x0 + ((k - D.x[0]) / (D.x[1] - D.x[0])) * (PL.x1 - PL.x0);
const sy = (D, v) => PL.y0 - ((v - D.y[0]) / (D.y[1] - D.y[0])) * (PL.y0 - PL.y1);
const lineD = (D, losses) => losses.map((v, k) => `${k ? 'L' : 'M'}${sx(D, k).toFixed(2)},${sy(D, v).toFixed(2)}`).join(' ');
// SGD's highest recorded loss after the start (its overshoot), from the trace.
function sgdPeak(byId) {
  const L = byId.sgd?.losses;
  if (!L) return null;
  let k = 1;
  for (let i = 1; i < L.length; i++) if (L[i] > L[k]) k = i;
  return { k, v: L[k] };
}

export function buildRace(root, model, track = 'guided', uid = 0) {
  const GD = track !== 'expert';
  const S = new Scene(root, { class: 'optim-scene optim-race', 'data-optim': 'race', 'data-track': track });
  const g = S.g;
  const dom = domains(model);
  const byId = Object.fromEntries(model.race.map((s) => [s.id, s]));

  const hg = el('g', {}, g);
  S.add('hdr', hg);
  el('text', { class: 'o-title', x: 36, y: 72, text: `Loss over ${dom.n} training steps` }, hg);
  if (!GD) chip(S, 'start', g, { x: 924, y: 62, text: 'same start · same batch every step', anchor: 'end', size: 16 });

  // Legend row (identity never by colour alone: every series is also labelled at its end).
  const lg = el('g', {}, g);
  S.add('legend', lg);
  let lx = PL.x0;
  for (const id of ['adamw', 'adam', 'muon', 'sgd']) {
    const s = byId[id];
    if (!s) continue;
    const name = id === 'adamw' ? `${shortTitle(s.label)} · ours` : id === 'muon' ? `${shortTitle(s.label)} · optional` : shortTitle(s.label);
    const it = el('g', { class: `r-${ROLE[id]}` }, lg);
    el('line', { class: 'o-stroke', x1: lx, x2: lx + 22, y1: 112, y2: 112, style: id === 'adamw' ? 'stroke-width: 4' : '' }, it);
    el('text', { class: 'o-tiny', x: lx + 30, y: 117, text: name }, it);
    lx += 30 + textWidth(name, 15) + 26;
  }

  // Axes, grid and ticks for both domains (the tail set fades in on the zoom).
  const ax = el('g', {}, g);
  S.add('axes', ax);
  el('line', { class: 'o-axis', x1: PL.x0, x2: PL.x1, y1: PL.y0, y2: PL.y0 }, ax);
  el('text', { class: 'o-tiny o-muted', x: PL.x1, y: PL.y0 + 48, 'text-anchor': 'end', text: 'training step' }, ax);
  el('text', { class: 'o-tiny o-muted', x: PL.x0 - 52, y: PL.y1 - 22, text: GD ? 'loss (average squared miss)' : 'loss (mean squared error)' }, ax);
  for (const [name, D] of [['full', dom.full], ['tail', dom.tail]]) {
    const tg = el('g', {}, g);
    S.add(`ticks.${name}`, tg);
    const { ticks, step } = niceTicks(D.y[0], D.y[1], 5);
    const dec = decimalsFor(step);
    for (const t of ticks) {
      const y = sy(D, t);
      if (y < PL.y1 - 1 || y > PL.y0 + 1) continue;
      el('line', { class: 'o-grid', x1: PL.x0, x2: PL.x1, y1: y, y2: y }, tg);
      el('text', { class: 'o-mono o-tiny o-muted', x: PL.x0 - 10, y: y + 5, 'text-anchor': 'end', text: fmt(t, dec) }, tg);
    }
    const xs = niceTicks(D.x[0], D.x[1], 6).ticks;
    for (const k of xs) {
      const x = sx(D, k);
      el('line', { class: 'o-axis', x1: x, x2: x, y1: PL.y0, y2: PL.y0 + 6 }, tg);
      el('text', { class: 'o-mono o-tiny o-muted', x, y: PL.y0 + 26, 'text-anchor': 'middle', text: String(k) }, tg);
    }
  }

  // Clip paths: one reveal for AdamW, one for the comparisons; plus the plot clip for the zoom.
  const defs = el('defs', {}, g);
  const mkClip = (id) => { const c = el('clipPath', { id: `${id}-${uid}` }, defs); return el('rect', { x: PL.x0 - 8, y: PL.y1 - 40, width: 0, height: PL.y0 - PL.y1 + 48 }, c); };
  S.add('clipA', mkClip('optim-race-a'));
  S.add('clipB', mkClip('optim-race-b'));
  const plotClip = el('clipPath', { id: `optim-race-plot-${uid}` }, defs);
  el('rect', { x: PL.x0 - 8, y: PL.y1 - 6, width: PL.x1 - PL.x0 + 16, height: PL.y0 - PL.y1 + 12 }, plotClip);

  const lines = el('g', { 'clip-path': `url(#optim-race-plot-${uid})` }, g);
  for (const id of ORDER) {
    const s = byId[id];
    if (!s) continue;
    const wrap = el('g', { 'clip-path': `url(#optim-race-${id === 'adamw' ? 'a' : 'b'}-${uid})`, class: `r-${ROLE[id]}` }, lines);
    S.add(`line.${id}`, el('path', { class: 'o-stroke', d: lineD(dom.full, s.losses), style: id === 'adamw' ? 'stroke-width: 4' : 'stroke-width: 2.6' }, wrap));
  }

  // End dots, leader lines and direct labels.
  for (const id of ORDER) {
    const s = byId[id];
    if (!s) continue;
    S.add(`dot.${id}`, el('circle', { class: `o-dot o-dot-ring r-${ROLE[id]}`, r: id === 'adamw' ? 7 : 6, cx: 0, cy: 0 }, g));
    S.add(`lead.${id}`, el('path', { class: 'o-axis', d: 'M0,0 L0,0', style: 'stroke-width: 1' }, g));
    const lab = el('g', { class: `r-${ROLE[id]}` }, g);
    S.add(`lab.${id}`, lab);
    el('rect', { class: 'o-fill', x: 0, y: -12, width: 4, height: 18, rx: 2 }, lab);
    el('text', { class: id === 'adamw' ? 'o-small o-strong' : 'o-small', x: 12, y: 3, text: endName(id, s.label) }, lab);
    roll(S, `val.${id}`, g, { class: 'o-mono o-tiny o-muted', x: 0, y: 0 });
  }
  // Guided: a marker on SGD's highest loss after the start.
  const pk = sgdPeak(byId);
  if (GD && pk) {
    const x = sx(dom.full, pk.k), y = sy(dom.full, pk.v);
    S.add('peak', el('circle', { class: 'o-dot o-dot-ring r-sgd', r: 9, cx: x, cy: y }, g));
    const pl = el('g', { class: 'r-sgd' }, g);
    S.add('peak.l', pl);
    const label = `back up to ${fmt(pk.v, 4)} after ${pk.k} steps`;
    el('rect', { class: 'o-chip-bg', x: x + 18, y: y - 16, width: Math.round(textWidth(label, 17) + 30), height: 32, rx: 16 }, pl);
    el('text', { class: 'o-small', x: x + 33, y: y + 6, text: label }, pl);
  }
  roll(S, 'note', g, { class: 'o-small o-muted', x: 36, y: 526 });
  roll(S, 'zoomtag', g, { class: 'o-caps', x: PL.x1, y: PL.y1 - 18, 'text-anchor': 'end' });
  // Guided recap card: shows the chosen settings one by one over the softly dimmed curves.
  const recapChips = ['optimizer', 'learning rate', 'batch size', 'number of steps', 'weight decay'];
  if (GD) {
    const rc = el('g', { class: 'r-adamw' }, g);
    S.add('recap.card', rc);
    el('rect', { class: 'o-card o-lens', x: 92, y: 148, width: 760, height: 292, rx: 18 }, rc);
    el('text', { class: 'o-caps', x: 124, y: 186, style: 'fill: var(--r)', text: 'so far · training' }, rc);
    const aw = byId.adamw;
    const summary = aw ? `Repeat the loop, and the loss goes down (${fmt(aw.losses[0], 3)} → ${fmt(aw.losses[dom.n], 3)})` : 'Repeat the loop, and the loss goes down';
    el('text', { class: 'o-h', x: 124, y: 222, text: summary }, rc);
    el('text', { class: 'o-caps', x: 124, y: 262, text: 'settings we chose' }, rc);
    let cx = 124, cy = 278;
    recapChips.forEach((label, idx) => {
      const w = Math.round(textWidth(label, 16) + 28);
      if (cx + w > 820) { cx = 124; cy += 40; }
      const cg = el('g', { class: 'r-adamw' }, g);
      el('rect', { class: 'o-chip-bg', x: cx, y: cy, width: w, height: 32, rx: 16 }, cg);
      el('text', { class: 'o-small', x: cx + w / 2, y: cy + 21.5, 'text-anchor': 'middle', 'font-size': 16, text: label }, cg);
      S.add(`recap.c${idx}`, cg);
      cx += w + 10;
    });
    const rf = el('g', {}, g);
    S.add('recap.foot', rf);
    el('text', { class: 'o-small o-muted', x: 124, y: 368, text: 'The best values differ from problem to problem and depend on each other.' }, rf);
    el('text', { class: 'o-small o-muted', x: 124, y: 400, text: 'One tiny problem cannot tell which choice is best in general.' }, rf);
  }
  return { S, model, dom, byId, track, peak: pk, extra: racePacing(S, byId, recapChips.length) };
}

/** Staged highlight beats on long-spoken race steps, aligned to narration duration. */
function racePacing(S, byId, chipCount) {
  const get = (k) => S.nodes.get(k)?.target ?? null;
  const ids = ['adamw', 'muon', 'adam', 'sgd'].filter((id) => byId[id]);
  return (tl, _from, to, _track, ctx) => {
    const dur = narrMs(ctx);
    if (to === 'all' && dur > 14500) {
      const b1 = beatAt(dur, 0.56, 5600, 2400);
      if (b1 !== null) blink(tl, ids.map((id) => get(`lab.${id}`)), b1, { dur: 820, stagger: 280 });
    } else if (to === 'recap' && dur > 15000) {
      const chips = Array.from({ length: chipCount }, (_, idx) => get(`recap.c${idx}`));
      const b1 = beatAt(dur, 0.22, 3400, 12000);
      const b2 = beatAt(dur, 0.50, (b1 ?? 3400) + 5200, 6200);
      const b3 = beatAt(dur, 0.74, (b2 ?? 9400) + 4200, 2200);
      if (b1 !== null) blink(tl, chips, b1, { dur: 900, stagger: 900, to: 0.28 });
      if (b2 !== null) blink(tl, ids.map((id) => get(`line.${id}`)), b2, { base: 0.22, to: 0.76, dur: 960, stagger: 420 });
      if (b3 !== null) {
        blink(tl, get('recap.foot'), b3, { dur: 960, to: 0.3 });
        blink(tl, chips, b3 + 700, { dur: 760, stagger: 160, to: 0.42 });
      }
    }
  };
}

function endLabels(sc, D, ids, k) {
  // Direct labels at the right of the plot, sorted by value, at least 30 units apart, with leaders.
  const out = {};
  const items = ids.map((id) => ({ id, v: sc.byId[id].losses[k], y: sy(D, Math.min(Math.max(sc.byId[id].losses[k], D.y[0]), D.y[1])) }))
    .sort((a, b) => a.y - b.y);
  const gap = 30;
  for (let i = 1; i < items.length; i++) if (items[i].y - items[i - 1].y < gap) items[i].y = items[i - 1].y + gap;
  const over = items.length ? Math.max(0, items[items.length - 1].y - (PL.y0 + 10)) : 0;
  for (const it of items) it.y -= over;
  const lx = PL.x1 + 34;
  for (const it of items) {
    const x = sx(D, k), yv = sy(D, sc.byId[it.id].losses[k]);
    const inside = sc.byId[it.id].losses[k] <= D.y[1] && sc.byId[it.id].losses[k] >= D.y[0];
    out[`dot.${it.id}`] = { a: { cx: x, cy: Math.min(Math.max(yv, PL.y1), PL.y0) }, o: inside ? 1 : 0.0001 };
    out[`lead.${it.id}`] = { a: { d: `M${x + 9},${Math.min(Math.max(yv, PL.y1), PL.y0)} L${lx - 8},${it.y}` }, o: 1 };
    out[`lab.${it.id}`] = { x: lx, y: it.y, o: 1 };
    out[`val.${it.id}`] = { text: `${fmt(it.v, 4)}${inside ? '' : ' ↑'}`, x: lx + 12 + textWidth(endName(it.id, sc.byId[it.id].label), 17, it.id === 'adamw' ? 640 : 400) + 10, y: it.y + 3, o: 1 };
  }
  return out;
}

/** Named cumulative specs. */
export function raceSpecs(sc, track) {
  const { dom, byId } = sc;
  const expert = track === 'expert';
  const n = dom.n;
  const comps = ['adam', 'muon', 'sgd'].filter((id) => byId[id]);
  const D = [];
  const reveal = (k, D0) => ({ a: { width: sx(D0, k) - PL.x0 + 8 } });
  const lineAt = (D0) => Object.fromEntries(Object.keys(byId).map((id) => [`line.${id}`, { a: { d: lineD(D0, byId[id].losses) }, o: 1 }]));

  // adamw - axes, then AdamW's loss is revealed step by step.
  D.push(['adamw', { hdr: {}, start: {}, legend: {}, axes: {}, 'ticks.full': {}, ...lineAt(dom.full),
    clipA: reveal(n, dom.full), clipB: reveal(0, dom.full),
    ...endLabels(sc, dom.full, ['adamw'], n),
    ...(expert ? { note: { text: 'AdamW: the reference optimizer’s recorded losses (FP32, the same two rows every step).' } } : {}) }]);

  // all - Muon (canonical optional) plus the two derived comparisons race from the same start.
  D.push(['all', { clipB: reveal(n, dom.full), ...endLabels(sc, dom.full, ['adamw', ...comps], n),
    ...(expert ? { note: { text: 'Muon: canonical optional variant. Adam and SGD: derived comparisons. Untuned: not a ranking.' } } : {}) }]);

  // sgd (Guided) - SGD's overshoot: the others dim, a marker on its highest loss after the start.
  if (!expert && sc.peak) {
    const dim = {};
    for (const id of ['adamw', 'adam', 'muon']) if (byId[id]) Object.assign(dim, { [`line.${id}`]: { o: 0.2 }, [`lab.${id}`]: { o: 0.3 }, [`val.${id}`]: { o: 0.3 }, [`lead.${id}`]: { o: 0.3 }, [`dot.${id}`]: { o: 0.3 } });
    D.push(['sgd', { ...dim, peak: {}, 'peak.l': {} }]);
  }

  // tail - zoom into the tail: the axes rescale and the lines morph to the new scale.
  D.push(['tail', { 'ticks.full': null, 'ticks.tail': {}, ...lineAt(dom.tail), clipA: reveal(n, dom.tail), clipB: reveal(n, dom.tail),
    ...endLabels(sc, dom.tail, ['adamw', ...comps], n), zoomtag: { text: `zoom: steps ${dom.tail.x[0]}–${n}` }, peak: null, 'peak.l': null }]);
  // recap (Guided): curves step back while the chosen settings card summarizes what decides training.
  if (!expert) {
    const dim = { 'recap.card': {}, 'recap.foot': {} };
    for (let idx = 0; idx < 5; idx++) dim[`recap.c${idx}`] = {};
    for (const id of Object.keys(byId)) {
      Object.assign(dim, { [`line.${id}`]: { o: 0.22 }, [`lab.${id}`]: { o: 0.22 }, [`val.${id}`]: { o: 0.22 }, [`lead.${id}`]: { o: 0.22 }, [`dot.${id}`]: { o: 0.22 } });
    }
    D.push(['recap', dim]);
  }
  const acc = accumulate(D.map(([, d]) => d));
  return Object.fromEntries(D.map(([name], i) => [name, acc[i]]));
}

export const RACE_PLANS = {
  adamw: [[['hdr', 'start', 'legend'], { at: 0, dur: 600, enter: 'rise' }], [['axes', 'ticks.full'], { at: 300, dur: 600 }],
    [['line.*'], { at: 0, dur: 1 }],
    [['clipA'], { at: 900, dur: 3000, ease: 'linear', from: { a: { width: 8 } } }],
    [['dot.adamw', 'lab.adamw', 'val.adamw', 'lead.adamw'], { at: 3800, dur: 500, enter: 'pop' }], [['note'], { at: 600, dur: 500 }]],
  all: [[['clipB'], { at: 300, dur: 3600, ease: 'linear' }],
    [['dot.*', 'lab.*', 'val.*', 'lead.*'], { at: 3800, dur: 600, ease: 'inOutCubic', stagger: 60 }], [['note'], { at: 0, dur: 500 }]],
  sgd: [[['line.*', 'lab.*', 'val.*', 'lead.*', 'dot.*'], { at: 0, dur: 700 }], [['peak'], { at: 700, dur: 500, enter: 'pop' }],
    [['peak.l'], { at: 1000, dur: 500, enter: 'rise' }]],
  tail: [[['ticks.full', 'peak', 'peak.l'], { at: 0, dur: 400 }], [['line.*'], { at: 200, dur: 1400, ease: 'inOutCubic', morph: true }],
    [['clipA', 'clipB'], { at: 200, dur: 1400, ease: 'inOutCubic' }], [['ticks.tail', 'zoomtag'], { at: 900, dur: 600 }],
    [['dot.*', 'lab.*', 'val.*', 'lead.*'], { at: 200, dur: 1400, ease: 'inOutCubic' }]],
  recap: [[['line.*', 'lab.*', 'val.*', 'lead.*', 'dot.*'], { at: 0, dur: 600 }], [['recap.card'], { at: 200, dur: 650, enter: 'rise' }],
    [['recap.c*'], { at: 700, dur: 500, stagger: 200, enter: 'pop' }], [['recap.foot'], { at: 1800, dur: 600, enter: 'rise' }]],
};

const GONLY = ['guided'];
export function raceDefs(model) {
  const by = Object.fromEntries(model.race.map((s) => [s.id, s]));
  const n = Math.max(...model.race.map((s) => s.losses.length)) - 1;
  const end = (id) => fmt(by[id].losses[n], 4);
  const pk = sgdPeak(by);
  return [
    { id: 'race-adamw', title: 'The race: AdamW', spec: 'adamw', caption: {
      simple: `Now the whole run: the loss after each of ${n} training steps. AdamW, the project’s optimizer, real values from the reference: ${fmt(by.adamw.losses[0], 4)} down to ${end('adamw')}.`,
      expert: `Recorded reference losses value[k], the MSE after k steps, FP32 mode, the same two training rows every step: ${fmt(by.adamw.losses[0], 4)} → ${end('adamw')} at k = ${n}.` } },
    { id: 'race-all', title: 'Same start, four rules', spec: 'all', caption: {
      simple: `Muon from the reference implementation plus two educational comparisons start from the same weights and data: Adam ends at ${end('adam')}, Muon at ${end('muon')}, SGD with momentum at ${end('sgd')}. Untuned, not a ranking.`,
      expert: 'Canonical optional Muon hybrid plus derived comparisons (Adam, SGD with momentum) from /network/parameters with reference gradients at their own weights. One seed, one batch, untuned hyperparameters: not a model-quality or speed claim.' } },
    { id: 'g-race-sgd', title: 'SGD overshoots', spec: 'sgd', tracks: GONLY, caption: {
      simple: pk ? `SGD with momentum overshoots: its loss climbs back up to ${fmt(pk.v, 4)} after ${pk.k} steps.` : 'SGD with momentum overshoots.',
      expert: pk ? `SGD’s highest loss after the start: ${fmt(pk.v, 6)} at k = ${pk.k}.` : '' } },
    // Phone framing (the player's follow camera): the end of each curve and its direct label.
    { id: 'race-tail', title: { guided: 'Zoom in on the end', expert: 'Zoom into the tail' }, spec: 'tail', focus: '.optim-race rect.o-fill, .optim-race .o-dot-ring', caption: {
      simple: `Zooming into the last steps: Muon ${end('muon')}, AdamW ${end('adamw')}, Adam ${end('adam')}; SGD with momentum ${end('sgd')}.`,
      expert: `Final recorded losses at k = ${n}: Muon ${fmt(by.muon.losses[n], 6)}, AdamW ${fmt(by.adamw.losses[n], 6)}, Adam ${fmt(by.adam.losses[n], 6)}, SGD with momentum ${fmt(by.sgd.losses[n], 6)}.` } },
    { id: 'g-race-recap', title: 'Recap: training', spec: 'recap', tracks: GONLY, caption: {
      simple: 'That is training: repeat the loop, and the loss goes down.', expert: 'Training: repeat the step.' } },
  ];
}
