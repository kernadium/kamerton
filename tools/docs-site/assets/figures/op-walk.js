// One family member learns: Dad's error over his two weights (everything else held), as a 3D surface and a top view,
// with each method's path, the error over the steps, and the controls of the story step (data-preset):
// descent (gradient descent from the slope), flat (all four methods from the flat ground, with a rate scale),
// decay (AdamW with a weight-decay slider) and dip (a made-up dip with depth and width sliders).
// Every run is computed here, on load, with the project's FP32 formulas (op-core.js); the build checks the same runs.
import * as core from './op-core.js';
import * as ui from './op-ui.js';
import { el, esc, lv, prov, readFacts, segmented } from './kit.js';

const PRESETS = {
  descent: { scene: 'slope', methods: ['gd'], max: 2000 },
  flat: { scene: 'plateau', methods: ['gd', 'momentum', 'adamw', 'muon'], max: 20000 },
  decay: { scene: 'slope', methods: ['adamw'], max: 4000 },
  dip: { scene: 'slope', methods: ['gd', 'momentum', 'adamw', 'muon'], max: 3000 },
};
const RATE_SCALES = [0.25, 0.5, 1, 2, 4, 10];
const DECAYS = [0, 0.01, 0.03, 0.1, 0.3, 1];
const DEPTHS = [0, 0.2, 0.4, 0.6, 0.8, 1, 1.5, 2];
const WIDTHS = [0.25, 0.5, 0.75, 1, 1.5, 2, 3];
const N = 61;     // 3D mesh
const NT = 121;   // top view

export default function mount(stage, ctx = {}) {
  const facts = readFacts('optimizer-toy');
  const preset = PRESETS[stage.dataset.preset] ? stage.dataset.preset : 'descent';
  const cfg = PRESETS[preset];
  const box = facts.toy.box;
  const target = facts.settings.target;
  const start = core.sceneStart(facts.toy, cfg.scene);
  const state = { scale: 1, decay: preset === 'decay' ? 0.3 : 0, depth: facts.dip_default.depth, width: facts.dip_default.width, t: 0 };
  stage.classList.add('op', 'op-walk');
  stage.dataset.preset = preset;

  const controls = el('div', { class: 'op-controls' });
  const views = el('div', { class: 'op-views' });
  const v3 = el('figure', { class: 'op-view op-view-3d' });
  const vt = el('figure', { class: 'op-view op-view-top' });
  const c3 = el('canvas', { class: 'op-canvas', role: 'img' });
  const ct = el('canvas', { class: 'op-canvas', role: 'img' });
  v3.append(c3, el('figcaption', {}, lv('The error as a landscape', 'Error surface over Dad’s two weights')));
  vt.append(ct, el('figcaption', { class: 'op-top-cap' }));
  views.append(v3, vt);
  const legendBox = el('div', { class: 'op-legend-row' });
  const chart = el('div', { class: 'op-chart' });
  const readout = el('ul', { class: 'op-readout' });
  const table = el('details', { class: 'op-table' });
  const note = el('p', { class: 'op-note' });
  const steps = ui.stepControl({ max: cfg.max, onChange: (t) => { state.t = t; frame(); } });
  stage.append(controls, legendBox, views, steps.wrap, chart, readout, table, note);

  // ---- controls of this story step ----
  const fields = [];
  const seg = (label, stops, key, fmt, surfaceToo = false) => fields.push(segmented({ label, options: stops.map((v) => ({ value: v, label: fmt(v) })),
    get: () => state[key], set: (v) => { state[key] = v; recompute(surfaceToo); } }));
  if (preset === 'flat') seg('Learning rates, multiplied by', RATE_SCALES, 'scale', (v) => (v === 0.25 ? '×¼' : v === 0.5 ? '×½' : `×${v}`));
  if (preset === 'decay') seg('Weight decay', DECAYS, 'decay', String);
  if (preset === 'dip') {
    seg('Dip depth', DEPTHS, 'depth', String, true);
    seg('Dip width', WIDTHS, 'width', String, true);
  }
  fields.forEach((f) => { controls.append(f.wrap); f.paint(); });
  controls.hidden = !fields.length;

  const rate = (m) => facts.settings.rates[m] * state.scale;
  const dip = () => (preset === 'dip' && state.depth > 0 ? { cx: facts.dip_default.cx, cy: facts.dip_default.cy, depth: state.depth, width: state.width } : null);
  let runs = [];
  let surf = null;
  let surfTop = null;
  let pal = null;
  let chartApi = null;
  const names = { ...core.METHOD_SHORT, ref: 'AdamW without decay' };

  function recompute(surfaceToo = false) {
    const d = dip();
    runs = cfg.methods.map((m) => ({ key: m, ...core.run(start, m, rate(m), cfg.max, { wd: state.decay, dip: d, target }) }));
    if (preset === 'decay' && state.decay > 0) runs.push({ key: 'ref', dash: true, ...core.run(start, 'adamw', rate('adamw'), cfg.max, { target }) });
    if (surfaceToo || !surf) { surf = core.surface(start, box, N, { dip: d }); surfTop = core.surface(start, box, NT, { dip: d }); }
    paintStatic();
  }

  function paintStatic() {
    pal = ui.palette(stage);
    const keys = runs.map((r) => r.key);
    legendBox.innerHTML = ui.legend(keys, names) + ui.bandLegend(pal);
    const ymax = Math.max(...runs.map((r) => r.losses[0])) > 3 ? 4.5 : 3;
    chartApi = ui.errorChart(chart, { series: runs, max: cfg.max, ymax, names, title: 'Error over the steps for each method' });
    vt.querySelector('figcaption').innerHTML = lv(
      `Seen from above. Left to right: Dad’s weight for a new film (${box[0]} to ${box[1]}); bottom to top: his weight for rain (${box[2]} to ${box[3]}).`,
      `Top view: w<sub>film</sub> from ${box[0]} to ${box[1]} (x), w<sub>rain</sub> from ${box[2]} to ${box[3]} (y); bands at error ${ui.LEVELS.join(', ')}.`);
    table.innerHTML = `<summary>${lv('Show the numbers as a table', 'Table of the runs')}</summary>${tableHtml()}`;
    note.innerHTML = `${prov('derived')} ${lv('In your browser, with the FP32 formulas listed on this page; the build runs the same steps and checks them.',
      'Computed in the browser by op-core.js, the twin of gen/optimizer_toy.py (binary64 forward and backward, binary32 updates in a fixed order, AdamW’s as in the reference implementation).')}`;
    frame();
  }

  function tableHtml() {
    const marks = ui.stepTicks(cfg.max);
    return `<div class="table-wrap"><table class="op-tbl"><thead><tr><th scope="col">${lv('Method', 'Method')}</th>${marks.map((t) => `<th scope="col">step ${ui.steps(t)}</th>`).join('')}<th scope="col">${lv('below 0.1 at step', 'first step < 0.1')}</th></tr></thead><tbody>${
      runs.map((r) => `<tr><th scope="row">${esc(names[r.key])}</th>${marks.map((t) => `<td>${ui.err(r.losses[Math.min(t, r.losses.length - 1)])}</td>`).join('')}<td>${r.below === null ? `not within ${ui.steps(cfg.max)}` : ui.steps(r.below)}</td></tr>`).join('')}</tbody></table></div>`;
  }

  // the height on the drawn surface: the toy's error plus the made-up dip, if there is one
  const height = (r, k) => { const d = dip(); return r.losses[k] + (d ? core.dipTerms([[r.path[k * 6], r.path[k * 6 + 1]], [0, 0]], d)[0] : 0); };

  function frame() {
    if (!pal) return;
    const t = state.t;
    const w3 = Math.max(260, Math.min(620, v3.clientWidth || 560));
    const h3 = Math.round(w3 * 0.62);
    const wt = Math.max(220, Math.min(420, vt.clientWidth || 360));
    const s3 = ui.surface3d(c3, surf, N, box, pal, { width: w3, height: h3 });
    const st = ui.topView(ct, surfTop, NT, box, pal, wt);
    // origin cross on the top view
    const [ox, oy] = st.px(0, 0);
    st.g.strokeStyle = pal.muted;
    st.g.lineWidth = 0.8;
    st.g.setLineDash([3, 3]);
    st.g.beginPath(); st.g.moveTo(ox, 0); st.g.lineTo(ox, wt); st.g.moveTo(0, oy); st.g.lineTo(wt, oy); st.g.stroke();
    st.g.setLineDash([]);
    st.g.fillStyle = pal.muted;
    st.g.font = '11px Inter, ui-sans-serif, system-ui, sans-serif';
    st.g.fillText('0', ox + 4, oy - 4);
    const d = dip();
    if (d) {
      const [dx, dy] = st.px(d.cx, d.cy);
      st.g.strokeStyle = pal.dip;
      st.g.lineWidth = 1.5;
      st.g.setLineDash([4, 3]);
      st.g.beginPath(); st.g.arc(dx, dy, d.width / (box[1] - box[0]) * wt, 0, Math.PI * 2); st.g.stroke();
      st.g.setLineDash([]);
    }
    for (const r of runs) {
      const color = r.key === 'ref' ? pal.muted : pal.method[r.key];
      const idx = ui.pathSteps(Math.min(t, r.losses.length - 1));
      const top = idx.map((k) => st.px(r.path[k * 6], r.path[k * 6 + 1]));
      const sp = idx.map((k) => s3.proj(r.path[k * 6], r.path[k * 6 + 1], height(r, k)));
      ui.polyline(st.g, top, color, { width: 2, dash: r.dash || r.key === 'momentum' ? [5, 4] : null, alpha: 0.95 });
      ui.polyline(s3.g, sp, color, { width: 2, dash: r.dash || r.key === 'momentum' ? [5, 4] : null });
    }
    for (const r of runs) {
      if (r.key === 'ref') continue;
      const k = Math.min(t, r.losses.length - 1);
      const [x, y] = st.px(r.path[k * 6], r.path[k * 6 + 1]);
      ui.ball(st.g, x, y, pal.method[r.key], pal.surface, 5);
      const p = s3.proj(r.path[k * 6], r.path[k * 6 + 1], height(r, k));
      ui.ball(s3.g, p[0], p[1], pal.method[r.key], pal.surface, 5);
    }
    s3.g.fillStyle = pal.muted;
    s3.g.font = '11px Inter, ui-sans-serif, system-ui, sans-serif';
    const lab = (w1, w2, e, text) => { const p = s3.proj(w1, w2, e); s3.g.fillText(text, p[0], p[1]); };
    lab(box[1], box[2], 0, 'film →');
    lab(box[0] - 0.4, box[3], 0, 'rain →');
    c3.setAttribute('aria-label', `Error landscape over Dad's two weights at step ${t}`);
    ct.setAttribute('aria-label', `Top view of the error with each method's path up to step ${t}`);
    chartApi?.at(t);
    readout.innerHTML = runs.map((r) => {
      const k = Math.min(t, r.losses.length - 1);
      const last = r.losses[r.losses.length - 1];
      const below = preset === 'dip'
        ? (last < target ? lv(`gets through: error ${ui.err(last)} after ${ui.steps(cfg.max)} steps`, `final error ${ui.err(last)} < ${target}`) : lv(`held by the dip: error ${ui.err(last)} after ${ui.steps(cfg.max)} steps`, `final error ${ui.err(last)} ≥ ${target}`))
        : r.below === null ? lv(`not below ${target} within ${ui.steps(cfg.max)} steps`, `no step < ${target} in ${ui.steps(cfg.max)}`) : lv(`error below ${target} from step ${ui.steps(r.below)}`, `first step < ${target}: ${ui.steps(r.below)}`);
      const where = `${lv('weights', 'w')} (${ui.coord(r.path[k * 6])}, ${ui.coord(r.path[k * 6 + 1])})`;
      return `<li><i data-m="${r.key}"></i><strong>${esc(names[r.key])}</strong> ${lv('learning rate', 'η')} ${fmtRate(rate(r.key === 'ref' ? 'adamw' : r.key))} · ${below} · ${lv('at this step', 'at step t')}: ${lv('error', 'error')} ${ui.err(r.losses[k])}, ${where}</li>`;
    }).join('');
  }

  const fmtRate = (v) => (v >= 0.1 ? v.toPrecision(3) : v.toPrecision(2));
  recompute(true);
  steps.set(preset === 'descent' ? 20 : preset === 'flat' ? 100 : cfg.max);
  ctx.onThemeChange?.(() => requestAnimationFrame(paintStatic));
  ctx.onLevelChange?.(() => {});
  let lastWidth = 0;
  new ResizeObserver(() => { const w = chart.clientWidth; if (Math.abs(w - lastWidth) > 24) { lastWidth = w; paintStatic(); } else frame(); }).observe(stage);
}
