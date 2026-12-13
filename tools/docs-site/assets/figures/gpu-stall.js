// "Add 1 three hundred times": a running total stored as FP32 versus stored as
// BF16 (round to nearest even after every addition). Exact bit arithmetic.
const NS = 'http://www.w3.org/2000/svg';
const STEPS = 300;
const buf = new ArrayBuffer(4);
const f32 = new Float32Array(buf);
const u32 = new Uint32Array(buf);
function bf16(x) {
  f32[0] = x;
  const b = u32[0];
  const lsb = (b >>> 16) & 1;
  u32[0] = (((b + 0x7fff + lsb) >>> 16) << 16) >>> 0;
  return f32[0];
}
const fp = [0];
const bf = [0];
for (let i = 1; i <= STEPS; i += 1) {
  fp.push(Math.fround(fp[i - 1] + 1));
  bf.push(bf16(bf[i - 1] + 1));
}
const STALL = bf.findIndex((v, i) => i > 0 && v === bf[i - 1]); // 257

function el(tag, attrs, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

export default function mount(stage, ctx = {}) {
  const reduced = Boolean(ctx.reducedMotion) ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const uid = 'gs' + Math.random().toString(36).slice(2, 8);
  stage.classList.add('gs');
  stage.innerHTML = `
    <div class="gs-head">
      <p class="gs-title">Add 1, three hundred times</p>
      <p class="gs-sub">The same additions; only the format of the stored running total differs.</p>
    </div>
    <div class="gs-controls">
      <button type="button" class="gs-play" aria-pressed="false" aria-label="Play"><svg viewBox="0 0 24 24" aria-hidden="true"><path class="gs-pi" d="M8 5v14l11-7z"/></svg></button>
      <label for="${uid}-n">Additions</label>
      <input id="${uid}-n" type="range" min="0" max="${STEPS}" value="${STEPS}">
      <output for="${uid}-n">${STEPS}</output>
    </div>
    <dl class="gs-stats">
      <div class="gs-fp"><dt><span class="gs-sw"></span>Total stored as FP32</dt><dd data-k="fp"></dd></div>
      <div class="gs-bf"><dt><span class="gs-sw"></span>Total stored as BF16</dt><dd data-k="bf"></dd></div>
    </dl>
    <div class="gs-chart"><div class="gs-tip" hidden></div></div>
    <p class="gs-why" aria-live="polite"></p>`;
  const W = 640, H = 250, M = { l: 46, r: 96, t: 14, b: 34 };
  const PW = W - M.l - M.r, PH = H - M.t - M.b;
  const sx = (i) => M.l + (i / STEPS) * PW;
  const sy = (v) => M.t + (1 - v / STEPS) * PH;
  const wrap = stage.querySelector('.gs-chart');
  const tip = stage.querySelector('.gs-tip');
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, class: 'gs-svg', role: 'img',
    'aria-label': `Running totals: the FP32 total climbs to 300; the BF16 total stops at 256 from addition ${STALL} on.` });
  wrap.insertBefore(svg, tip);
  for (const v of [0, 100, 200, 256, 300]) {
    el('line', { x1: M.l, x2: M.l + PW, y1: sy(v), y2: sy(v), class: v === 0 ? 'gs-axis' : v === 256 ? 'gs-ref' : 'gs-grid' }, svg);
    const t = el('text', { x: M.l - 8, y: sy(v) + 4, 'text-anchor': 'end', class: 'gs-t gs-muted' }, svg);
    t.textContent = String(v);
  }
  for (const i of [0, 100, 200, STALL, 300]) {
    const t = el('text', { x: sx(i), y: H - 14, 'text-anchor': 'middle', class: `gs-t ${i === STALL ? 'gs-strong' : 'gs-muted'}` }, svg);
    t.textContent = String(i);
  }
  const xl = el('text', { x: M.l + PW, y: H - 1, 'text-anchor': 'end', class: 'gs-t gs-muted' }, svg);
  xl.textContent = 'additions';
  const fpPath = el('path', { class: 'gs-line gs-line-fp' }, svg);
  const bfPath = el('path', { class: 'gs-line gs-line-bf' }, svg);
  const fpDot = el('circle', { r: 5.5, class: 'gs-dot gs-dot-fp' }, svg);
  const bfDot = el('circle', { r: 5.5, class: 'gs-dot gs-dot-bf' }, svg);
  const fpLab = el('text', { class: 'gs-t gs-strong' }, svg);
  const bfLab = el('text', { class: 'gs-t gs-strong' }, svg);
  const cross = el('line', { y1: M.t, y2: M.t + PH, class: 'gs-cross', visibility: 'hidden' }, svg);
  const hit = el('rect', { x: M.l, y: M.t, width: PW, height: PH, class: 'gs-hit' }, svg);
  const range = stage.querySelector('input');
  const out = stage.querySelector('output');
  const dd = Object.fromEntries([...stage.querySelectorAll('dd')].map((d) => [d.dataset.k, d]));
  const why = stage.querySelector('.gs-why');
  const playBtn = stage.querySelector('.gs-play');
  const pi = stage.querySelector('.gs-pi');
  let n = reduced ? STEPS : 0;
  let timer = 0;

  const pathOf = (arr, k) => arr.slice(0, k + 1).map((v, i) => `${i ? 'L' : 'M'}${sx(i).toFixed(1)} ${sy(v).toFixed(1)}`).join('');
  function render() {
    range.value = n; out.textContent = n;
    fpPath.setAttribute('d', pathOf(fp, n));
    bfPath.setAttribute('d', pathOf(bf, n));
    fpDot.setAttribute('cx', sx(n)); fpDot.setAttribute('cy', sy(fp[n]));
    bfDot.setAttribute('cx', sx(n)); bfDot.setAttribute('cy', sy(bf[n]));
    const gap = fp[n] - bf[n];
    fpLab.setAttribute('x', sx(n) + 10); fpLab.setAttribute('y', sy(fp[n]) - (gap < 14 ? 8 : -4));
    bfLab.setAttribute('x', sx(n) + 10); bfLab.setAttribute('y', sy(bf[n]) + (gap < 14 ? 16 : 4));
    fpLab.textContent = `FP32 ${fp[n]}`;
    bfLab.textContent = gap < 1 ? '' : `BF16 ${bf[n]}`;
    dd.fp.textContent = fp[n];
    dd.bf.textContent = bf[n];
    why.textContent = n < STALL
      ? (bf[n] === fp[n] ? `So far identical: every whole number up to 256 is exact in BF16.` : '')
      : `Stuck at 256: near 256 BF16 numbers are 2 apart, so 256 + 1 = 257 is exactly half way and rounds back to the even neighbour, 256. Lost so far: ${gap}.`;
  }
  function stop() {
    clearInterval(timer); timer = 0;
    playBtn.setAttribute('aria-pressed', 'false'); playBtn.setAttribute('aria-label', 'Play');
    pi.setAttribute('d', 'M8 5v14l11-7z');
  }
  playBtn.addEventListener('click', () => {
    if (timer) { stop(); return; }
    if (reduced) { n = STEPS; render(); return; }
    if (n >= STEPS) n = 0;
    playBtn.setAttribute('aria-pressed', 'true'); playBtn.setAttribute('aria-label', 'Pause');
    pi.setAttribute('d', 'M7 5h4v14H7zM13 5h4v14h-4z');
    timer = setInterval(() => { if (n >= STEPS) { stop(); return; } n += 2; n = Math.min(n, STEPS); render(); }, 24);
  });
  range.addEventListener('input', () => { stop(); n = Number(range.value); render(); });
  hit.addEventListener('pointermove', (ev) => {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const i = Math.max(0, Math.min(STEPS, Math.round(((p.x - M.l) / PW) * STEPS)));
    cross.setAttribute('x1', sx(i)); cross.setAttribute('x2', sx(i)); cross.setAttribute('visibility', 'visible');
    tip.hidden = false;
    tip.innerHTML = `after <b>${i}</b> additions<br>FP32 ${fp[i]} · BF16 ${bf[i]}`;
    const box = svg.getBoundingClientRect();
    tip.style.left = `${Math.min(Math.max((sx(i) / W) * box.width, 70), box.width - 70)}px`;
  });
  hit.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); tip.hidden = true; });
  render();
  if (!reduced) {
    // draw in once when the figure first scrolls into view
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); if (n === 0) playBtn.click(); }
    }, { threshold: 0.4 });
    io.observe(stage);
  }
  return stop;
}
