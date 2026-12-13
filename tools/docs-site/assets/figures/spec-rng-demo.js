// Live demo of the project's random-number generator: pick a seed and see the tiny network's
// starting weights, the full trace of any weight, and the bell curve that 1,000 draws make.
// Every value is computed in the browser by spec-rng-core.js, which reproduces the specification's
// known-answer vectors bit for bit (checked again below, live, on every page load).
import { philox4x32_10, uniform24, bits32, normalAt, parameterRegistry, startingValue, TINY, parseSeed, hex64, hex32, normalStream } from './spec-rng-core.js';

// Known answers from the specification: the three official Philox4x32-10 vectors and the five
// full24 conversion vectors; the four sampler vectors from the strict-math file it pins by SHA-256.
const PHILOX_KAT = [
  [['00000000', '00000000', '00000000', '00000000'], ['00000000', '00000000'], ['6627e8d5', 'e169c58d', 'bc57ac4c', '9b00dbd8']],
  [['ffffffff', 'ffffffff', 'ffffffff', 'ffffffff'], ['ffffffff', 'ffffffff'], ['408f276d', '41c83b0e', 'a20bc7c6', '6d5451fd']],
  [['243f6a88', '85a308d3', '13198a2e', '03707344'], ['a4093822', '299f31d0'], ['d16cfe09', '94fdcceb', '5001e420', '24126ea1']],
];
const UNIFORM_KAT = [['00000000', '00000000'], ['000000ff', '00000000'], ['00000100', '33800000'], ['80000000', '3f000000'], ['ffffffff', '3f7fffff']];
const SAMPLER_KAT = [['0', 0, '0', 'be9e2d6b'], ['1', 1, '1', '3f879096'], ['5', 0, '0', '400c54f2'], ['ffffffffffffffff', 300000001, 'ffffffffffffffff', 'bf038fe7']];

const NAMES = { input_projection: 'Input projection', up_projection: 'Up projection', gate_projection: 'Gate projection', down_projection: 'Down projection', output_projection: 'Output projection' };
const PRESETS = [['0x123', '0x123', 'the seed these pages use'], ['0', '0', ''], ['1', '1', ''], ['2⁶⁴ − 1', '0xffffffffffffffff', 'the largest seed']];
const h8 = (n) => (n >>> 0).toString(16).padStart(8, '0');
const num = (x, d = 8) => (x < 0 ? '−' : '') + Math.abs(x).toPrecision(d);

function runKats() {
  let ok = 0, n = 0;
  for (const [c, k, out] of PHILOX_KAT) {
    const r = philox4x32_10(...c.map((w) => parseInt(w, 16)), ...k.map((w) => parseInt(w, 16)));
    n++; if (out.every((w, i) => h8(r[i]) === w)) ok++;
  }
  const philox = [ok, n]; ok = 0; n = 0;
  for (const [w, b] of UNIFORM_KAT) { n++; if (h8(bits32(uniform24(parseInt(w, 16)))) === b) ok++; }
  const uniform = [ok, n]; ok = 0; n = 0;
  for (const [s, o, e, z] of SAMPLER_KAT) { n++; if (hex32(normalAt(BigInt('0x' + s), o, BigInt('0x' + e))) === z) ok++; }
  return { philox, uniform, sampler: [ok, n] };
}

const CHECK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 6 9 17l-5-5" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const CROSS = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>';

export default function mount(stage, ctx = {}) {
  const reduced = Boolean(ctx.reducedMotion) || matchMedia('(prefers-reduced-motion: reduce)').matches;
  const uid = 'rd' + Math.random().toString(36).slice(2, 7);
  const params = parameterRegistry(TINY).filter((p) => p.kind === 'matrix');
  let seed = 0x123n, sel = { role: 'up_projection', element: 0 };
  stage.classList.add('sf', 'rd');
  stage.innerHTML = `
    <div class="sf-head"><p class="sf-title">The generator, running in your browser</p><div class="rd-kats" role="status" aria-label="Known-answer checks"></div></div>
    <div class="sf-toolbar">
      <label class="sf-label" for="${uid}-seed">Seed</label>
      <input id="${uid}-seed" type="text" inputmode="text" autocomplete="off" spellcheck="false" value="0x123" aria-describedby="${uid}-hint" size="20">
      <div class="sf-chips" role="group" aria-label="Example seeds">${PRESETS.map(([l, v, t]) => `<button type="button" class="sf-chip" data-seed="${v}"${t ? ` title="${t}"` : ''}>${l}</button>`).join('')}</div>
    </div>
    <p class="sf-note" id="${uid}-hint">Hexadecimal (0x…) or decimal, any whole number from 0 to 2⁶⁴ − 1. Select a weight to trace it.</p>
    <div class="rd-grid" role="group" aria-label="Starting weights of the tiny network"></div>
    <div class="rd-lower">
      <div class="rd-trace sf-panel" aria-live="polite"></div>
      <figure class="rd-hist"><figcaption class="sf-note"></figcaption><div class="rd-hist-svg"></div>
        <ul class="sf-legend" aria-hidden="true"><li><i style="--k:var(--sf-2)"></i>draws per bin</li><li><i class="line" style="--k:var(--sf-5)"></i>ideal bell curve</li></ul></figure>
    </div>
    <p class="sf-sr" aria-live="polite"></p>`;
  const $ = (q) => stage.querySelector(q);
  const input = $('input'), grid = $('.rd-grid'), trace = $('.rd-trace'), hist = $('.rd-hist-svg'), histCap = $('.rd-hist figcaption'), live = $('.sf-sr');

  const k = runKats();
  const badge = (label, [a, b]) => `<span class="rd-kat ${a === b ? 'is-ok' : 'is-bad'}">${a === b ? CHECK : CROSS}${label} ${a}/${b}</span>`;
  $('.rd-kats').innerHTML = `<span class="sf-label">Known answers</span>${badge('Philox', k.philox)}${badge('full24', k.uniform)}${badge('sampler', k.sampler)}`;

  function renderGrid() {
    grid.textContent = '';
    for (const p of params) {
      const card = document.createElement('div');
      card.className = 'rd-card';
      card.style.setProperty('--hue', `var(--viz-${['input_projection', 'up_projection', 'gate_projection', 'down_projection', 'output_projection'].indexOf(p.role) + 1})`);
      card.innerHTML = `<p class="rd-card-title"><i aria-hidden="true"></i>${NAMES[p.role]}</p><p class="rd-card-sub">matrix ${p.ordinal} · ${p.shape.join(' × ')} · scale ${num(p.scale, 6)}</p>`;
      const cells = document.createElement('div');
      cells.className = 'rd-cells';
      for (let i = 0; i < p.shape[0] * p.shape[1]; i++) {
        const v = startingValue(seed, p, i);
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'rd-cell';
        b.dataset.role = p.role; b.dataset.element = i;
        b.setAttribute('aria-pressed', String(sel.role === p.role && sel.element === i));
        b.setAttribute('aria-label', `${NAMES[p.role]} weight [${i >> 1}, ${i & 1}] = ${num(v)}`);
        b.innerHTML = `<span class="rd-v">${num(v, 7)}</span><span class="rd-h">0x${hex32(v)}</span>`;
        b.addEventListener('click', () => select(p.role, i));
        cells.append(b);
      }
      card.append(cells);
      grid.append(card);
    }
  }

  function renderTrace() {
    const p = params.find((q) => q.role === sel.role);
    const r = normalAt(seed, p.ordinal, sel.element, true);
    const w = Math.fround(r.z * p.scale);
    const rows = r.attempts.map((a) => `<tr><td>${a.attempt}</td><td>${hex64(a.stream).slice(2)}</td><td title="lanes ${a.lane} and ${a.lane + 1}">${h8(a.w1)} ${h8(a.w2)}</td><td>${num(a.first, 6)}, ${num(a.second, 6)}</td><td>${num(a.s, 6)}</td><td>${a.ok ? '<span class="rd-yes">' + CHECK + 'in</span>' : '<span class="rd-no">' + CROSS + 'out</span>'}</td></tr>`).join('');
    trace.innerHTML = `
      <p class="rd-trace-head"><strong>${NAMES[p.role]} weight [${sel.element >> 1}, ${sel.element & 1}]</strong> <span class="sf-note">random matrix ${p.ordinal}, element ${sel.element}</span></p>
      <div class="sf-scroll"><table class="sf-table"><thead><tr><th scope="col">Attempt</th><th scope="col">Stream</th><th scope="col">Words</th><th scope="col">Uniform pair</th><th scope="col" title="squared distance from the centre">Squared distance</th><th scope="col" title="inside the unit circle?">Circle</th></tr></thead><tbody>${rows}</tbody></table></div>
      <dl class="sf-stats rd-out">
        <div class="sf-stat"><dt>Bell-curve value</dt><dd>${num(r.z)}</dd><span class="n">0x${hex32(r.z)}</span></div>
        <div class="sf-stat"><dt>× scale (1/√${p.fanIn}${p.depth ? `, × 1/√${p.depth}` : ''})</dt><dd>${num(p.scale)}</dd><span class="n">0x${hex32(p.scale)}</span></div>
        <div class="sf-stat"><dt>= starting weight</dt><dd>${num(w)}</dd><span class="n">0x${hex32(w)}</span></div>
      </dl>`;
    live.textContent = `${NAMES[p.role]} weight ${sel.element}: bell-curve value ${num(r.z)}, starting weight ${num(w)}, after ${r.attempts.length} attempt${r.attempts.length > 1 ? 's' : ''}.`;
    renderHist(p);
  }

  let histKey = '';
  function renderHist(p) {
    const key = `${seed}:${p.ordinal}:${Math.round(hist.clientWidth / 40)}`;
    if (key === histKey) return;
    histKey = key;
    const N = 1000, LO = -4, HI = 4, B = 32, bw = (HI - LO) / B;
    const counts = new Array(B).fill(0);
    let attempts = 0, out = 0;
    for (let e = 0; e < N; e++) {
      const r = normalAt(seed, p.ordinal, e, true);
      attempts += r.attempts.length;
      const z = r.z;
      if (z < LO || z >= HI) { out++; continue; }
      counts[Math.floor((z - LO) / bw)]++;
    }
    const W = Math.max(280, Math.round(hist.clientWidth || 360)), H = 170, L = 8, R = 8, T = 10, Bm = 24;
    const ymax = Math.max(...counts, N * bw / Math.sqrt(2 * Math.PI)) * 1.08;
    const x = (v) => L + (v - LO) / (HI - LO) * (W - L - R), y = (c) => H - Bm - c / ymax * (H - T - Bm);
    const bars = counts.map((c, i) => {
      const x0 = x(LO + i * bw) + 1, x1 = x(LO + (i + 1) * bw) - 1, y0 = y(c);
      const r = Math.min(3, (x1 - x0) / 2, H - Bm - y0);
      return c ? `<path class="rd-bar" d="M${x0},${H - Bm} V${y0 + r} Q${x0},${y0} ${x0 + r},${y0} H${x1 - r} Q${x1},${y0} ${x1},${y0 + r} V${H - Bm} Z"><title>${(LO + i * bw).toFixed(2)} to ${(LO + (i + 1) * bw).toFixed(2)}: ${c}</title></path>` : '';
    }).join('');
    let curve = '';
    for (let i = 0; i <= 120; i++) { const v = LO + (HI - LO) * i / 120; curve += `${i ? 'L' : 'M'}${x(v).toFixed(1)},${y(N * bw * Math.exp(-v * v / 2) / Math.sqrt(2 * Math.PI)).toFixed(1)}`; }
    const ticks = [-4, -2, 0, 2, 4].map((t) => `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t < 0 ? '−' : ''}${Math.abs(t)}</text>`).join('');
    hist.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Histogram of the first ${N} bell-curve values of random matrix ${p.ordinal} for this seed, with the standard bell curve for comparison">
      <line class="sf-zero" x1="${L}" x2="${W - R}" y1="${H - Bm}" y2="${H - Bm}"/>${bars}<path class="rd-curve" d="${curve}"/><g class="sf-axis">${ticks}</g></svg>`;
    histCap.textContent = `The first ${N.toLocaleString('en')} bell-curve values of random matrix ${p.ordinal} for this seed (${(attempts / N).toFixed(3)} attempts per value on average${out ? `; ${out} outside ±4 not drawn` : ''}), against the ideal bell curve.`;
  }

  function select(role, element) {
    sel = { role, element };
    grid.querySelectorAll('.rd-cell').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.role === role && Number(b.dataset.element) === element)));
    renderTrace();
    document.dispatchEvent(new CustomEvent('spec-rng:select', { detail: { seed, role, element } }));
  }

  function setSeed(text, announce = true) {
    const v = parseSeed(text);
    if (v === null) { input.setAttribute('aria-invalid', 'true'); live.textContent = 'Not a valid seed: use 0x followed by up to 16 hexadecimal digits, or a decimal whole number below 2⁶⁴.'; return; }
    input.removeAttribute('aria-invalid');
    seed = v;
    stage.querySelectorAll('[data-seed]').forEach((b) => b.setAttribute('aria-pressed', String(parseSeed(b.dataset.seed) === v)));
    renderGrid();
    renderTrace();
    if (announce) document.dispatchEvent(new CustomEvent('spec-rng:select', { detail: { seed, role: sel.role, element: sel.element } }));
  }

  let histW = 0;
  new ResizeObserver(([e]) => { const w = Math.round(e.contentRect.width); if (Math.abs(w - histW) < 20) return; histW = w; requestAnimationFrame(() => { const p = params.find((q) => q.role === sel.role); if (p) renderHist(p); }); }).observe(hist);
  input.addEventListener('input', () => setSeed(input.value));
  stage.querySelectorAll('[data-seed]').forEach((b) => b.addEventListener('click', () => { input.value = b.dataset.seed; setSeed(b.dataset.seed); }));
  setSeed('0x123', false);
}
