// How fine the steps are: every value each type can store from 1 up to 2, one tick each, with a zoom that
// stretches the start of the line ten times per stop. Values come from num-core.js.
import * as core from './num-core.js';
import { el, grouped, tooltip } from './num-ui.js';

const KEYS = ['e5m2', 'e4m3fn', 'bf16', 'fp16', 'fp32'];
const ZOOMS = [0, 1, 2, 3, 4, 5, 6]; // the window is 1 to 1 + 10^-k
const NS = 'http://www.w3.org/2000/svg';

export default function mount(stage, ctx = {}) {
  const d3 = window.d3;
  let level = ctx.level || 'simple';
  let zoom = 0;
  stage.classList.add('nf', 'nf-steps');
  const uid = `ns${Math.random().toString(36).slice(2, 7)}`;
  const windowText = (k) => (k === 0 ? '1 to 2' : `1 to 1.${'0'.repeat(k - 1)}1`);
  const factor = (k) => grouped(10 ** k);

  // zoom control: a stop slider with a live value bubble
  const zwrap = el('div', { class: 'nf-zoom' });
  const zlab = el('label', { for: `${uid}-zoom`, class: 'nf-title' }, 'Zoom in');
  const zbox = el('div', { class: 'ms-slider' });
  const zin = el('input', { type: 'range', id: `${uid}-zoom`, min: 0, max: ZOOMS.length - 1, step: 1, value: 0 });
  const zbubble = el('span', { class: 'ms-bubble', 'aria-hidden': 'true' });
  const stops = el('div', { class: 'ms-stops', 'aria-hidden': 'true' });
  ZOOMS.forEach((_, i) => { const t = el('i', { class: 'is-major' }); t.style.left = `${(i / (ZOOMS.length - 1)) * 100}%`; stops.append(t); });
  zbox.append(el('div', { class: 'ms-track' }), stops, zin, zbubble);
  const zhint = el('p', { class: 'nf-note' });
  zwrap.append(zlab, zbox, zhint);
  const rowsBox = el('div', { class: 'nf-rows' });
  stage.append(zwrap, rowsBox);
  const tip = tooltip(stage);

  const rows = KEYS.map((k) => {
    const f = core.FORMATS[k];
    const row = el('div', { class: 'nf-row', tabindex: 0 });
    const nm = el('div', { class: 'nf-name' });
    const plot = el('div', { class: 'nf-plot' });
    const svg = document.createElementNS(NS, 'svg');
    plot.append(svg);
    const meta = el('div', { class: 'nf-meta' });
    row.append(nm, plot, meta);
    rowsBox.append(row);
    const r = { k, f, row, nm, svg, meta };
    tip.bind(row, () => {
      const n = core.valuesOneToTwo(f);
      return [`${level === 'expert' ? f.name : (f.short || f.name)}: ${grouped(n)} values from 1 up to 2`,
        level === 'expert' ? `Binade [1, 2): 2^${f.m} values, step 2^−${f.m} = ${core.exactDecimal(2 ** -f.m)}.`
          : `It has ${f.m} fraction bits, so it splits the stretch from 1 to 2 into ${grouped(n)} equal steps. Anything in between is rounded to the nearest tick.`];
    });
    return r;
  });

  function nextText(f) {
    const v = core.nextAfterOne(f);
    const exact = core.exactDecimal(v);
    if (level === 'expert') return `${exact} = 1 + 2<sup>−${f.m}</sup>`;
    const shown = core.plain(v, 8).text;
    return shown === exact ? exact : `about ${shown}`;
  }

  function draw() {
    const w = 10 ** -zoom;
    const p = zoom / (ZOOMS.length - 1);
    zbox.style.setProperty('--p', p.toFixed(4));
    const label = `${zoom === 0 ? 'Whole stretch' : `×${factor(zoom)}`}: ${windowText(zoom)}`;
    zbubble.textContent = label;
    zin.setAttribute('aria-valuetext', label);
    zhint.textContent = zoom === 0
      ? 'Slide to zoom into the start of the line, ten times closer per step.'
      : `Now showing only the stretch from ${windowText(zoom)}, ${factor(zoom)} times closer.`;
    rows.forEach((r) => {
      const { f, svg, nm, meta, row } = r;
      const W = Math.max(120, r.svg.parentElement.clientWidth);
      const H = 46;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      svg.setAttribute('height', H);
      const x = d3.scaleLinear().domain([0, w]).range([6, W - 6]);
      const step = 2 ** -f.m;
      const count = Math.floor(w / step) + 1; // ticks at 1 + n*step for n = 0 .. inside the window
      const inside = Math.min(count, core.valuesOneToTwo(f));
      const band = inside > W / 2.2;
      const s = d3.select(svg);
      s.selectAll('*').remove();
      s.append('line').attr('class', 'nf-baseline').attr('x1', x(0)).attr('x2', x(w)).attr('y1', 30).attr('y2', 30);
      if (band) {
        s.append('rect').attr('class', 'nf-band').attr('x', x(0)).attr('width', x(Math.min(w, (inside - 1) * step)) - x(0) + 1).attr('y', 20).attr('height', 20).attr('rx', 2);
      } else {
        const ticks = d3.range(inside).map((n) => n * step).filter((t) => t <= w + 1e-18);
        s.selectAll('line.nf-tick').data(ticks).join('line').attr('class', (d, i) => (i === 1 ? 'nf-tick nf-first' : 'nf-tick'))
          .attr('x1', (d) => x(d)).attr('x2', (d) => x(d)).attr('y1', (d, i) => (i === 0 ? 16 : 20)).attr('y2', 40);
      }
      s.append('text').attr('class', 'nf-tick-label is-strong').attr('x', x(0)).attr('y', 11).attr('text-anchor', 'start').text('1');
      s.append('text').attr('class', 'nf-tick-label').attr('x', x(w)).attr('y', 11).attr('text-anchor', 'end').text(zoom === 0 ? '2' : windowText(zoom).slice(5));
      const next = step;
      if (!band && next <= w) {
        const nx = x(next);
        const anchor = nx > W - 90 ? 'end' : 'middle';
        if (nx - x(0) > 26) s.append('text').attr('class', 'nf-tick-label is-strong').attr('x', nx).attr('y', 11).attr('text-anchor', anchor).text(core.plain(1 + next, 8).text);
      }
      if (next > w) {
        s.append('text').attr('class', 'nf-tick-label').attr('x', x(w)).attr('y', 26).attr('dy', -2).attr('text-anchor', 'end').text('next value is further right →');
      }
      const n = core.valuesOneToTwo(f);
      const name = level === 'expert' ? f.name : (f.short || f.name);
      nm.innerHTML = `<b></b><span>${core.bitsOf(f)} bits</span>`;
      nm.querySelector('b').textContent = name;
      row.setAttribute('aria-label', `${name}: ${grouped(n)} values from 1 up to 2. Next value after 1: ${core.plain(1 + step, 8).text}.`);
      const inWindow = zoom === 0 ? '' : ` · <b>${grouped(Math.max(0, inside))}</b> in this stretch`;
      meta.innerHTML = `<span><b>${grouped(n)}</b> values from 1 up to 2${band && zoom === 0 ? ', drawn as a solid band: too close to draw apart' : ''}${inWindow}</span><span>next number after 1: <b>${nextText(f)}</b></span>`;
    });
  }
  zin.addEventListener('input', () => { zoom = Number(zin.value); draw(); });
  ctx.onLevelChange?.((v) => { level = v; draw(); });
  let lastW = stage.clientWidth;
  new ResizeObserver(() => { if (Math.abs(stage.clientWidth - lastW) > 1) { lastW = stage.clientWidth; draw(); } }).observe(stage);
  draw();
}
