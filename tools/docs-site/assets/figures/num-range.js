// How big and how small, without notation: each type's reach on one ruler of powers of ten. Left of 1 the
// ruler counts the zeros after the decimal point; right of 1 it counts digits. Values from num-core.js.
import * as core from './num-core.js';
import { el, grouped, tooltip } from './num-ui.js';

const LO = -46;
const HI = 39;
const SIMPLE_TICKS = [[-41, '40 zeros'], [-31, '30 zeros'], [-21, '20 zeros'], [-11, '10 zeros'], [0, '1'], [9, '10 digits'], [19, '20 digits'], [29, '30 digits'], [38, '39 digits']];
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const pow10 = (k) => `10${String(k).split('').map((c) => SUP[c]).join('')}`;
const EXPERT_TICKS = [-40, -30, -20, -10, 0, 10, 20, 30].map((k) => [k, pow10(k)]);

export default function mount(stage, ctx = {}) {
  const d3 = window.d3;
  let level = ctx.level || 'simple';
  stage.classList.add('nf', 'nf-range');
  const x = d3.scaleLinear().domain([LO, HI]).range([0, 100]);
  const rowsBox = el('div', { class: 'nf-rows' });
  const axis = el('div', { class: 'nf-axis', 'aria-hidden': 'true' });
  const note = el('p', { class: 'nf-note' });
  stage.append(rowsBox, axis, note);
  const tip = tooltip(stage);

  const smallText = (v) => {
    const p = core.plain(v, 4);
    return level === 'expert' ? `2<sup>${Math.log2(v)}</sup> ≈ ${sci(v)}` : `${p.zeros} zero${p.zeros === 1 ? '' : 's'} after the point`;
  };
  const bigText = (v) => {
    const digits = core.exactDecimal(v).split('.')[0].length;
    if (level === 'expert') return v >= 1e6 ? `≈ ${sci(v)}` : grouped(v);
    return digits > 7 ? `a ${digits}\u2011digit number` : grouped(v); // non-breaking hyphen
  };
  function sci(v) { // Expert only: two significant digits times a power of ten, written with superscripts
    const k = Math.floor(Math.log10(v));
    const m = v / 10 ** k;
    return `${m.toFixed(1)} × ${pow10(k)}`;
  }

  function render() {
    rowsBox.innerHTML = '';
    core.MAIN.forEach((key) => {
      const f = core.FORMATS[key];
      const name = level === 'expert' ? f.name : (f.short || f.name);
      const row = el('div', { class: 'nf-row', tabindex: 0 });
      const nm = el('div', { class: 'nf-name' }, `<b></b><span>${core.bitsOf(f)} bits</span>`);
      nm.querySelector('b').textContent = name;
      const plot = el('div', { class: 'nf-plot' });
      const track = el('div', { class: 'nf-track' });
      const one = el('i', { class: 'nf-one' });
      one.style.left = `${x(0)}%`;
      track.append(one);
      const ends = el('div', { class: 'nf-ends' });
      let leftText; let rightText; let sentence;
      if (f.int) {
        const max = core.largest(f);
        const span = el('i', { class: 'nf-span' });
        span.style.left = `${x(0)}%`;
        span.style.width = `${Math.max(0.8, x(Math.log10(max)) - x(0))}%`;
        track.append(span);
        leftText = 'Smallest step: <b>1</b> (whole numbers only)';
        rightText = `Largest: <b>${grouped(max)}</b>`;
        sentence = `${name} stores whole numbers from ${grouped(-max - 1)} to ${grouped(max)}; without a scale it cannot hold anything between them.`;
      } else {
        const sub = core.smallestSubnormal(f);
        const nor = core.smallestNormal(f);
        const max = core.largest(f);
        const a = el('i', { class: 'nf-span sub' });
        a.style.left = `${x(Math.log10(sub))}%`;
        a.style.width = `${x(Math.log10(nor)) - x(Math.log10(sub))}%`;
        const b = el('i', { class: 'nf-span' });
        b.style.left = `${x(Math.log10(nor))}%`;
        b.style.width = `${x(Math.log10(max)) - x(Math.log10(nor))}%`;
        track.append(a, b);
        leftText = `Smallest above zero: <b>${smallText(sub)}</b>`;
        rightText = `Largest: <b>${bigText(max)}</b>`;
        sentence = level === 'expert'
          ? `Subnormals from 2^${Math.log2(sub)} to 2^${Math.log2(nor)}, normal numbers up to ${core.exactDecimal(max)}.`
          : `The solid part holds full-precision numbers. The striped part is the thin end: tiny numbers kept with fewer digits, down to the smallest step above zero.`;
      }
      ends.innerHTML = `<span>${leftText}</span><span>${rightText}</span>`;
      plot.append(track, ends);
      row.append(nm, plot);
      row.setAttribute('aria-label', `${name}. ${ends.textContent}`);
      tip.bind(row, () => [name, sentence]);
      rowsBox.append(row);
    });
    axis.innerHTML = '';
    const narrow = stage.clientWidth < 620;
    const ticks = (level === 'expert' ? EXPERT_TICKS : SIMPLE_TICKS).filter(([k], i, all) => !narrow || k === 0 || i === 0 || i === all.length - 1);
    ticks.forEach(([k, t], i, all) => {
      const sp = el('span', { class: i === all.length - 1 ? 'is-end' : '' });
      sp.textContent = t;
      sp.style.left = `${x(k)}%`;
      axis.append(sp);
    });
    note.innerHTML = level === 'expert'
      ? 'Logarithmic in base ten. Hatched: subnormals (gradual underflow); solid: normal numbers. INT types are drawn from 1 to their largest value.'
      : 'Each step along this ruler is ten times bigger. Left of 1 it counts the zeros after the decimal point, right of 1 it counts the digits. Striped: the thin end, where numbers keep fewer digits.';
    const firstTrack = rowsBox.querySelector('.nf-track');
    if (firstTrack) {
      const sr = stage.getBoundingClientRect();
      const tr = firstTrack.getBoundingClientRect();
      axis.style.marginLeft = `${tr.left - sr.left}px`;
      axis.style.width = `${tr.width}px`;
    }
  }
  render();
  ctx.onLevelChange?.((v) => { level = v; render(); });
  let w = stage.clientWidth;
  new ResizeObserver(() => { if (Math.abs(stage.clientWidth - w) > 1) { w = stage.clientWidth; render(); } }).observe(stage);
}
