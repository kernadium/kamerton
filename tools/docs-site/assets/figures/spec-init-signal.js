// Illustration: how big the signal stays, layer after layer, in a deep stack of plain linear layers
// whose weights are standard normal draws from the project's generator (seed 0x123), multiplied by
// half, exactly, or twice the fan-in scale 1/sqrt(inputs). Deterministic: same picture every time.
import { normalAt } from './spec-rng-core.js';

const SEED = 0x123n;
const SERIES = [
  { k: 0.5, id: 'small', color: 'var(--sf-2)', simple: 'Too small: half the rule', expert: 'σ = 0.5 / √n' },
  { k: 1, id: 'rule', color: 'var(--sf-4)', simple: 'Our rule: 1 ÷ √(number of inputs)', expert: 'σ = 1 / √n (fan-in)' },
  { k: 2, id: 'large', color: 'var(--sf-6)', simple: 'Too large: twice the rule', expert: 'σ = 2 / √n' },
];
const sup = (n) => String(n).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
function fmt(v) {
  if (v >= 0.01 && v < 1000) return String(Number(v.toPrecision(3)));
  const [m, e] = v.toExponential(1).split('e');
  return `${m} × 10${sup(Number(e))}`;
}

const cache = new Map();
function weights(n, layer) {          // standard normal draws for one n x n layer, row-major element index
  const key = `${n}:${layer}`;
  if (!cache.has(key)) {
    const w = new Float32Array(n * n);
    for (let e = 0; e < n * n; e++) w[e] = normalAt(SEED, layer, e);
    cache.set(key, w);
  }
  return cache.get(key);
}
function run(n, depth, k) {
  let x = new Float64Array(n).fill(1);
  const out = [1];
  const s = k / Math.sqrt(n);
  for (let l = 1; l <= depth; l++) {
    const w = weights(n, l), y = new Float64Array(n);
    for (let i = 0; i < n; i++) { let acc = 0; for (let j = 0; j < n; j++) acc += w[i * n + j] * x[j]; y[i] = s * acc; }
    x = y;
    out.push(Math.sqrt(x.reduce((a, v) => a + v * v, 0) / n));
  }
  return out;
}

export default function mount(stage, ctx = {}) {
  const reduced = Boolean(ctx.reducedMotion) || matchMedia('(prefers-reduced-motion: reduce)').matches;
  const uid = 'is' + Math.random().toString(36).slice(2, 7);
  let n = 64, depth = 24, level = ctx.level || 'simple', hover = null;
  stage.classList.add('sf', 'isg');
  stage.innerHTML = `
    <div class="sf-head"><p class="sf-title">Signal size, layer after layer</p><span class="sf-tag"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3h18v18H3z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-dasharray="3 3"/></svg>Illustration</span></div>
    <div class="sf-toolbar">
      <div class="sf-group"><span class="sf-label" id="${uid}-wl">Inputs per layer</span><div class="sf-seg" role="group" aria-labelledby="${uid}-wl">
        <button type="button" data-n="16">16</button><button type="button" data-n="64">64</button><button type="button" data-n="128">128</button></div></div>
      <div class="sf-group isg-depth"><label class="sf-label" for="${uid}-d">Layers</label><input id="${uid}-d" type="range" min="2" max="48" value="24"><output class="sf-mono" for="${uid}-d">24</output></div>
    </div>
    <div class="isg-plot" style="position:relative"></div>
    <ul class="sf-legend isg-legend" aria-hidden="true"></ul>
    <dl class="sf-stats isg-stats"></dl>
    <p class="sf-sr" aria-live="polite"></p>`;
  const $ = (q) => stage.querySelector(q);
  const plot = $('.isg-plot'), stats = $('.isg-stats'), legend = $('.isg-legend'), range = $(`#${uid}-d`), outEl = $('output'), live = $('.sf-sr');
  const tip = document.createElement('div');
  tip.className = 'sf-tip'; tip.hidden = true; plot.append(tip);

  function draw(animate = false) {
    const curves = SERIES.map((s) => ({ ...s, v: run(n, depth, s.k) }));
    const W = Math.max(300, Math.round(plot.clientWidth || 720)), H = W < 520 ? 260 : 300, ML = W < 520 ? 46 : 64, MR = W < 520 ? 100 : 132, MT = 14, MB = 34;
    const all = curves.flatMap((c) => c.v);
    let lo = Math.floor(Math.log10(Math.min(...all))), hi = Math.ceil(Math.log10(Math.max(...all)));
    lo = Math.min(lo, -1); hi = Math.max(hi, 1);
    const span = hi - lo, stepD = span <= 8 ? 1 : span <= 16 ? 2 : span <= 32 ? 4 : 6;
    const x = (l) => ML + l / depth * (W - ML - MR), y = (v) => MT + (hi - Math.log10(v)) / span * (H - MT - MB);
    let grid = '', ylab = '';
    for (let d = Math.ceil(lo / stepD) * stepD; d <= hi; d += stepD) {
      grid += `<line x1="${ML}" x2="${W - MR}" y1="${y(10 ** d).toFixed(1)}" y2="${y(10 ** d).toFixed(1)}"${d === 0 ? ' class="is-one"' : ''}/>`;
      ylab += `<text x="${ML - 8}" y="${(y(10 ** d) + 4).toFixed(1)}" text-anchor="end">${d === 0 ? '1' : '10' + sup(d)}</text>`;
    }
    const xt = []; const xs = (depth <= 12 ? 2 : depth <= 24 ? 4 : 8) * (W < 520 ? 2 : 1);
    for (let l = 0; l <= depth; l += xs) xt.push(l);
    const xlab = xt.map((l) => `<text x="${x(l).toFixed(1)}" y="${H - 12}" text-anchor="middle">${l}</text>`).join('');
    const paths = curves.map((c) => {
      const d = c.v.map((v, l) => `${l ? 'L' : 'M'}${x(l).toFixed(1)},${y(v).toFixed(1)}`).join('');
      const end = c.v[depth];
      return `<path class="sf-curve${animate ? ' is-draw' : ''}" d="${d}" pathLength="1" style="stroke:${c.color}"/>
        <circle class="sf-mark" cx="${x(depth).toFixed(1)}" cy="${y(end).toFixed(1)}" r="4.5" style="fill:${c.color}"/>`;
    }).join('');
    // direct end labels, spread so they never overlap
    const ends = curves.map((c) => ({ c, yy: y(c.v[depth]) })).sort((a, b) => a.yy - b.yy);
    for (let i = 1; i < ends.length; i++) ends[i].yy = Math.max(ends[i].yy, ends[i - 1].yy + 30);
    const labels = ends.map(({ c, yy }) => `<text class="sf-text-strong" x="${x(depth) + 12}" y="${(yy - 2).toFixed(1)}">${fmt(c.v[depth])}</text><text class="sf-text-muted" x="${x(depth) + 12}" y="${(yy + 13).toFixed(1)}">${c.id === 'rule' ? 'stays near 1' : c.id === 'small' ? 'fades away' : 'blows up'}</text>`).join('');
    plot.querySelector('svg')?.remove();
    plot.insertAdjacentHTML('afterbegin', `<svg class="sf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="After ${depth} layers of ${n} inputs, the signal size is ${fmt(curves[0].v[depth])} with half the fan-in scale, ${fmt(curves[1].v[depth])} with the fan-in scale and ${fmt(curves[2].v[depth])} with twice the scale.">
      <g class="sf-grid">${grid}</g><g class="sf-axis">${ylab}${xlab}</g>
      <text class="sf-text-muted" x="4" y="${H - 12}">layer</text>
      ${paths}${labels}<g class="isg-hover"></g>
      <rect class="isg-hit" x="${ML}" y="${MT}" width="${W - ML - MR}" height="${H - MT - MB}" tabindex="0" aria-label="Signal size per layer: move the pointer, or focus and use the arrow keys"/></svg>`);
    const svg = plot.querySelector('svg'), hit = svg.querySelector('.isg-hit'), hg = svg.querySelector('.isg-hover');
    const pick = (clientX) => {
      const r = svg.getBoundingClientRect(), vx = (clientX - r.left) / r.width * W;
      return Math.max(0, Math.min(depth, Math.round((vx - ML) / (W - ML - MR) * depth)));
    };
    const setHover = (l) => {
      hover = l;
      if (l === null) { hg.innerHTML = ''; tip.hidden = true; return; }
      hg.innerHTML = `<line class="isg-cross" x1="${x(l).toFixed(1)}" x2="${x(l).toFixed(1)}" y1="${MT}" y2="${H - MB}"/>` +
        curves.map((c) => `<circle class="sf-mark" cx="${x(l).toFixed(1)}" cy="${y(c.v[l]).toFixed(1)}" r="4" style="fill:${c.color}"/>`).join('');
      const r = svg.getBoundingClientRect(), p = plot.getBoundingClientRect();
      tip.textContent = `layer ${l}\n` + curves.map((c) => `${c.id === 'rule' ? 'rule      ' : c.id === 'small' ? 'too small ' : 'too large '} ${fmt(c.v[l])}`).join('\n');
      tip.hidden = false;
      const px = (x(l) / W) * r.width;
      tip.style.left = `${Math.max(0, Math.min(p.width - 200, px + 14))}px`;
      tip.style.top = '8px';
    };
    hit.addEventListener('pointermove', (e) => { const l = pick(e.clientX); if (l !== hover) setHover(l); });
    hit.addEventListener('pointerleave', () => setHover(null));
    hit.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      setHover(Math.max(0, Math.min(depth, (hover ?? -1) + (e.key === 'ArrowRight' ? 1 : -1))));
    });
    hit.addEventListener('blur', () => setHover(null));
    legend.innerHTML = curves.map((c) => `<li><i class="line" style="--k:${c.color}"></i>${level === 'expert' ? c.expert : c.simple}</li>`).join('');
    stats.innerHTML = curves.map((c) => `<div class="sf-stat"><dt>${level === 'expert' ? c.expert : c.simple}</dt><dd>${fmt(c.v[depth])}</dd><span class="n">signal size after ${depth} layers</span></div>`).join('');
    live.textContent = `${depth} layers of ${n} inputs: ${curves.map((c) => `${c.simple} ${fmt(c.v[depth])}`).join('; ')}.`;
  }

  stage.querySelectorAll('[data-n]').forEach((b) => b.addEventListener('click', () => {
    n = Number(b.dataset.n);
    stage.querySelectorAll('[data-n]').forEach((q) => q.setAttribute('aria-pressed', String(q === b)));
    draw(!reduced);
  }));
  stage.querySelector(`[data-n="${n}"]`).setAttribute('aria-pressed', 'true');
  let raf = 0;
  range.addEventListener('input', () => { depth = Number(range.value); outEl.textContent = String(depth); hover = null; cancelAnimationFrame(raf); raf = requestAnimationFrame(() => draw()); });
  ctx.onLevelChange?.((l) => { level = l; draw(); });
  let lastW = 0;
  new ResizeObserver(([e]) => { const w = Math.round(e.contentRect.width); if (lastW && Math.abs(w - lastW) > 8) requestAnimationFrame(() => draw()); lastW = w; }).observe(plot);
  draw(!reduced);
}
