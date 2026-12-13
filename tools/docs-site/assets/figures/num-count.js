// How many different numbers each type can store: one bar per type on a scale where every gridline is ten
// times the one before. Counts come from num-core.js (the twin of gen/number_formats.py).
import * as core from './num-core.js';
import { el, grouped, tooltip } from './num-ui.js';

const SCALE_WORDS = ['1', '10', '100', '1,000', '10,000', '100,000', '1 million', '10 million', '100 million', '1 billion', '10 billion', '100 billion'];
const EXPERT_POW = ['10⁰', '10¹', '10²', '10³', '10⁴', '10⁵', '10⁶', '10⁷', '10⁸', '10⁹', '10¹⁰', '10¹¹'];

export function about(n) { // two significant digits in words: about 4.3 billion, about 65 thousand
  const r = Number(n.toPrecision(2)); // round first, so 999,500 becomes about 1 million
  for (const [scale, name] of [[1e9, 'billion'], [1e6, 'million'], [1e3, 'thousand']]) {
    if (r >= scale) return `about ${Number((r / scale).toPrecision(2)).toLocaleString('en-US')} ${name}`;
  }
  return '';
}

export default function mount(stage, ctx = {}) {
  const d3 = window.d3;
  let level = ctx.level || 'simple';
  stage.classList.add('nf', 'nf-count');
  const rows = core.MAIN.map((k) => {
    const f = core.FORMATS[k];
    return { k, f, n: core.distinctFinite(f), bits: core.bitsOf(f) };
  });
  const top = Math.ceil(Math.log10(Math.max(...rows.map((r) => r.n))));
  const x = d3.scaleLog().domain([1, 10 ** top]).range([0, 100]);
  const head = el('div');
  const box = el('div', { class: 'nf-rows', role: 'list' });
  const axis = el('div', { class: 'nf-axis', 'aria-hidden': 'true' });
  const note = el('p', { class: 'nf-note' });
  stage.append(head, box, axis, note);
  const tip = tooltip(stage);

  const name = (r) => (level === 'expert' ? r.f.name : (r.f.short || r.f.name));
  const explain = (r) => {
    const patterns = 2 ** r.bits;
    if (r.f.int) {
      return level === 'expert'
        ? `Two's complement: ${grouped(patterns)} patterns, ${grouped(-(patterns / 2))} to ${grouped(patterns / 2 - 1)}; ${grouped(patterns - 1)} if −${grouped(patterns / 2)} is left out for a symmetric range.`
        : `${r.bits} switches can be set in ${grouped(patterns)} ways, and each way is one whole number from ${grouped(-(patterns / 2))} to ${grouped(patterns / 2 - 1)}.`;
    }
    const s = core.specials(r.f);
    if (level === 'expert') {
      return `2^${r.bits} = ${grouped(patterns)} patterns − ${grouped(s.nan)} NaN − ${s.inf} infinity − ${s.zeros - 1} (the two zeros are one value) = ${grouped(r.n)}.`;
    }
    const special = s.nan + s.inf;
    const zeros = s.zeros === 2 ? ', and plus zero and minus zero are the same number' : '';
    return `${r.bits} switches can be set in ${grouped(patterns)} ways. ${grouped(special)} of them mean infinity or “not a number”${zeros}.`;
  };

  function render() {
    head.innerHTML = '';
    box.innerHTML = '';
    rows.forEach((r) => {
      const row = el('div', { class: 'nf-row', role: 'listitem', tabindex: 0, 'aria-label': `${name(r)}: ${grouped(r.n)} different values` });
      const nm = el('div', { class: 'nf-name' });
      nm.innerHTML = `<b></b><span>${r.bits} bits</span>`;
      nm.querySelector('b').textContent = name(r);
      const plot = el('div', { class: 'nf-plot' });
      const grid = el('div', { class: 'nf-grid' });
      for (let e = 0; e <= top; e += 1) { const i = el('i'); i.style.left = `${x(10 ** e)}%`; grid.append(i); }
      const bar = el('div', { class: 'nf-bar' });
      bar.style.setProperty('--w', `${Math.max(0.6, x(r.n))}%`);
      plot.append(grid, bar);
      const val = el('div', { class: 'nf-value' });
      const words = about(r.n);
      val.innerHTML = `<strong>${grouped(r.n)}</strong>${words ? `<small>${words}</small>` : ''}${r.k === 'int8' ? `<small>${grouped(r.n - 1)} if used symmetrically</small>` : ''}`;
      row.append(nm, plot, val);
      tip.bind(row, () => [`${name(r)}: ${grouped(r.n)} different numbers`, explain(r)]);
      box.append(row);
    });
    axis.innerHTML = '';
    const narrow = stage.clientWidth < 620;
    for (let e = 0; e <= top; e += narrow ? 3 : 1) {
      const sp = el('span', { class: e === top ? 'is-end' : '' });
      sp.textContent = level === 'expert' ? EXPERT_POW[e] : SCALE_WORDS[e];
      sp.style.left = `${x(10 ** e)}%`;
      axis.append(sp);
    }
    note.innerHTML = level === 'expert'
      ? 'Logarithmic axis: each gridline is ten times the previous one. Counts are distinct finite values; NaN and infinity patterns are excluded and ±0 counts once.'
      : 'Each gridline is <strong>ten times</strong> the one before it, so a bar one gridline longer means ten times as many numbers. The exact count is written at the end of every row.';
    // the axis sits under the plot column only
    const firstPlot = box.querySelector('.nf-plot');
    if (firstPlot) {
      const sr = stage.getBoundingClientRect();
      const pr = firstPlot.getBoundingClientRect();
      axis.style.marginLeft = `${pr.left - sr.left}px`;
      axis.style.width = `${pr.width}px`;
    }
  }
  render();
  ctx.onLevelChange?.((v) => { level = v; render(); });
  let w = stage.clientWidth;
  new ResizeObserver(() => { if (Math.abs(stage.clientWidth - w) > 1) { w = stage.clientWidth; render(); } }).observe(stage);
}
