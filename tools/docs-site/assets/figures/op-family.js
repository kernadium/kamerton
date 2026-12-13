// Both family members learn together, from a chosen start where Dad says yes to every evening. Four methods run;
// the chart shows the family's error, the two maps show each member's error over his own two weights with
// everything else where the chosen method has it at this step (a current slice, so it changes as the others move),
// and for Muon the measured length of each member's step direction and the angle between them.
import * as core from './op-core.js';
import * as ui from './op-ui.js';
import { el, esc, lv, prov, readFacts, segmented } from './kit.js';

const MAX = 20000;
const N = 121;
const BOXES = [[-4, 8, -8, 4], [-3, 9, -3, 9]];
const KEYS = ['gd', 'momentum', 'adamw', 'muon'];

export default function mount(stage, ctx = {}) {
  const facts = readFacts('optimizer-toy');
  const target = facts.settings.target;
  const start = core.sceneStart(facts.toy, 'family');
  const state = { method: 'muon', t: 100 };
  stage.classList.add('op', 'op-family');
  const names = core.METHOD_SHORT;
  const runs = KEYS.map((m) => ({ key: m, ...core.run(start, m, facts.settings.rates[m], MAX, { target, rows: true }) }));
  const byKey = Object.fromEntries(runs.map((r) => [r.key, r]));

  const picker = segmented({ label: 'Show the maps for', options: KEYS.map((k) => ({ value: k, label: names[k] })),
    get: () => state.method, set: (v) => { state.method = v; frame(); } });
  const legendBox = el('div', { class: 'op-legend-row' });
  const maps = el('div', { class: 'op-maps' });
  const cards = [0, 1].map((member) => {
    const fig = el('figure', { class: 'op-view op-map' });
    const canvas = el('canvas', { class: 'op-canvas', role: 'img' });
    const cap = el('figcaption');
    fig.append(el('p', { class: 'op-map-title' }, `${core.MEMBERS[member]}`), canvas, cap);
    maps.append(fig);
    return { canvas, cap, member };
  });
  const muonBox = el('div', { class: 'op-muon' });
  const evenings = el('div', { class: 'op-evenings' });
  const steps = ui.stepControl({ max: MAX, onChange: (t) => { state.t = t; frame(); } });
  const chart = el('div', { class: 'op-chart' });
  const readout = el('ul', { class: 'op-readout' });
  const note = el('p', { class: 'op-note' });
  stage.append(picker.wrap, legendBox, chart, steps.wrap, maps, muonBox, evenings, readout, note);
  picker.paint();

  let pal = null;
  let chartApi = null;
  function paintStatic() {
    pal = ui.palette(stage);
    legendBox.innerHTML = ui.legend(KEYS, names) + ui.bandLegend(pal);
    chartApi = ui.errorChart(chart, { series: runs, max: MAX, ymax: 3, names, title: 'The family’s error over the steps for each method' });
    note.innerHTML = `${prov('derived')} ${lv('In your browser, with the FP32 formulas listed on this page; the build runs the same steps and checks them.',
      'Computed in the browser by op-core.js (twin of gen/optimizer_toy.py). Maps: total error over one member’s weights, all other values at the selected method’s step t.')}`;
    frame();
  }

  function frame() {
    if (!pal) return;
    const r = byKey[state.method];
    const t = Math.min(state.t, r.losses.length - 1);
    const values = Array.from(r.path.subarray(t * 6, t * 6 + 6));
    const size = Math.max(200, Math.min(340, maps.clientWidth ? (maps.clientWidth - 16) / (maps.clientWidth > 560 ? 2 : 1) : 300));
    for (const c of cards) {
      const box = BOXES[c.member];
      const z = core.slice(values, c.member, box, N);
      const v = ui.topView(c.canvas, z, N, box, pal, size);
      const [ox, oy] = v.px(0, 0);
      v.g.strokeStyle = pal.muted; v.g.lineWidth = 0.8; v.g.setLineDash([3, 3]);
      v.g.beginPath(); v.g.moveTo(ox, 0); v.g.lineTo(ox, size); v.g.moveTo(0, oy); v.g.lineTo(size, oy); v.g.stroke(); v.g.setLineDash([]);
      const idx = ui.pathSteps(t);
      ui.polyline(v.g, idx.map((k) => v.px(r.path[k * 6 + c.member * 2], r.path[k * 6 + c.member * 2 + 1])), pal.method[r.key], { width: 1.5, alpha: 0.45, dash: [2, 3] });
      const [x, y] = v.px(values[c.member * 2], values[c.member * 2 + 1]);
      ui.ball(v.g, x, y, pal.method[r.key], pal.surface, 6);
      v.g.fillStyle = pal.muted; v.g.font = '11px Inter, ui-sans-serif, system-ui, sans-serif';
      v.g.fillText('film →', size - 44, size - 6); v.g.fillText('rain ↑', 4, 12);
      c.canvas.setAttribute('aria-label', `${core.MEMBERS[c.member]}'s error over his two weights at step ${t} of ${core.METHOD_NAMES[r.key]}`);
      c.cap.innerHTML = lv(`${core.MEMBERS[c.member]}’s weights now: film ${ui.coord(values[c.member * 2])}, rain ${ui.coord(values[c.member * 2 + 1])}, mood ${ui.coord(values[4 + c.member])}. The dotted trail shows where they were; the ground under it has changed since, because the other values moved.`,
        `w = (${ui.coord(values[c.member * 2], 3)}, ${ui.coord(values[c.member * 2 + 1], 3)}), mood ${ui.coord(values[4 + c.member], 3)}; slice at step ${t}; the trail is history, not on this slice’s terrain.`);
    }
    chartApi?.at(t);
    // Muon's measured step directions
    const mu = byKey.muon.muon;
    const tm = Math.min(state.t, byKey.muon.losses.length - 2);
    if (mu && Number.isFinite(mu[tm * 3])) {
      const [a, b, ang] = [mu[tm * 3], mu[tm * 3 + 1], mu[tm * 3 + 2]];
      muonBox.innerHTML = `<p class="op-muon-head">${lv('Muon at this step: how far it pushes each member, before the learning rate', 'Muon, Newton-Schulz output at this step (measured)')}</p>
        <div class="op-muon-bars">${[[core.MEMBERS[0], a], [core.MEMBERS[1], b]].map(([who, len]) => `<div class="op-muon-row"><span>${who}</span><span class="op-muon-bar"><i style="width:${Math.min(100, len / 1.2 * 100).toFixed(1)}%"></i></span><span class="op-num">${len.toFixed(3)}</span></div>`).join('')}</div>
        <p class="op-muon-angle">${lv(`Angle between the two pushes: <strong>${ang.toFixed(1)}°</strong> (a right angle is 90°).`, `Row lengths ${a.toFixed(4)} and ${b.toFixed(4)}; angle between rows ${ang.toFixed(2)}°.`)}</p>`;
    } else muonBox.innerHTML = '';
    // what the family would choose now
    const W = [[values[0], values[1]], [values[2], values[3]]];
    const bb = [values[4], values[5]];
    const terms = core.eveningTerms(W, bb);
    evenings.innerHTML = `<div class="table-wrap"><table class="op-tbl"><caption>${lv(`The four kinds of evening at step ${ui.steps(t)} of ${esc(names[r.key])}`, `Opinions and probability of the right habit, ${esc(core.METHOD_NAMES[r.key])}, step ${t}`)}</caption>
      <thead><tr><th scope="col">${lv('Evening', 'Evening')}</th><th scope="col">${lv('The family does', 'Habit')}</th><th scope="col">${lv('Dad', 'o<sub>Dad</sub>')}</th><th scope="col">${lv('Son', 'o<sub>Son</sub>')}</th><th scope="col">${lv('Chance the family picks it', 'p(habit)')}</th></tr></thead>
      <tbody>${core.EVENINGS.map(([, , h], i) => `<tr><th scope="row">${core.EVENING_NAMES[i]}</th><td class="op-habit">${core.HABITS[h]}</td><td class="op-num">${opinion(terms[i].o[0])}</td><td class="op-num">${opinion(terms[i].o[1])}</td><td class="op-num">${(terms[i].p[h] * 100).toFixed(1)} %</td></tr>`).join('')}</tbody></table></div>`;
    readout.innerHTML = runs.map((q) => `<li><i data-m="${q.key}"></i><strong>${esc(names[q.key])}</strong> ${lv('learning rate', 'η')} ${q.key === 'gd' || q.key === 'momentum' ? facts.settings.rates[q.key].toPrecision(3) : facts.settings.rates[q.key].toPrecision(2)} · ${q.below === null ? lv(`not below ${target} within ${ui.steps(MAX)} steps`, `no step < ${target}`) : lv(`error below ${target} from step ${ui.steps(q.below)}`, `first step < ${target}: ${ui.steps(q.below)}`)}</li>`).join('');
  }
  const opinion = (o) => `${o >= 0 ? '+' : '−'}${Math.abs(o).toFixed(2)}`;
  paintStatic();
  steps.set(state.t);
  ctx.onThemeChange?.(() => requestAnimationFrame(paintStatic));
  let lastWidth = 0;
  new ResizeObserver(() => { const w = chart.clientWidth; if (Math.abs(w - lastWidth) > 24) { lastWidth = w; paintStatic(); } else frame(); }).observe(stage);
}
