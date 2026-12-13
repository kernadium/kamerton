// Tail effect explorer: an element launch hands one value to each thread, in workgroups of an
// example size; the last workgroup is only partly busy. The engine's real workgroup size comes
// from the driver at run time; the page passes the conformance case's value count (data-case).
const WG = 256;
const MAXW = 1024;
const NS = 'http://www.w3.org/2000/svg';

const passesOf = (w) => Math.ceil(w / WG);
const lastPassBusy = (w) => w - (passesOf(w) - 1) * WG;
const utilization = (w) => w / (passesOf(w) * WG);

function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

export default function mount(stage, ctx = {}) {
  const reduced = Boolean(ctx.reducedMotion) ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const uid = 'gt' + Math.random().toString(36).slice(2, 8);
  const CASE1 = Number(stage.dataset.case);
  if (!Number.isInteger(CASE1) || CASE1 < 1 || CASE1 > MAXW) throw new Error('the tail figure needs its data-case value count');
  let width = CASE1;
  let wave = 32;
  let playing = false;
  let raf = 0;

  stage.classList.add('gt');
  stage.innerHTML = `
    <div class="gt-head">
      <p class="gt-title">One launch, workgroups of 256 threads</p>
      <p class="gt-sub">Thread <i>t</i> of workgroup <i>g</i> computes value 256<i>g</i> + <i>t</i>, until the values run out.</p>
    </div>
    <div class="gt-controls">
      <label class="gt-range" for="${uid}-w">
        <span>Values to compute</span>
        <output id="${uid}-out" for="${uid}-w">${CASE1}</output>
      </label>
      <input id="${uid}-w" type="range" min="1" max="${MAXW}" step="1" value="${CASE1}"
        aria-describedby="${uid}-sum">
      <div class="gt-row">
        <div class="gt-presets" role="group" aria-label="Preset value counts">
          <button type="button" data-w="${CASE1}" aria-pressed="true">${CASE1} <small>SwiGLU, case 1</small></button>
          <button type="button" data-w="256">256</button>
          <button type="button" data-w="257">257</button>
          <button type="button" data-w="600">600</button>
        </div>
        <div class="gt-seg" role="radiogroup" aria-label="Wave width (hardware-dependent, illustrative)">
          <span class="gt-seg-label">Wave</span>
          <button type="button" role="radio" aria-checked="true" data-wave="32">32</button>
          <button type="button" role="radio" aria-checked="false" data-wave="64">64</button>
        </div>
        <button type="button" class="gt-play" aria-pressed="false">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path class="gt-play-icon" d="M8 5v14l11-7z"/></svg>
          <span>Sweep</span>
        </button>
      </div>
    </div>
    <dl class="gt-stats">
      <div><dt>Workgroups launched</dt><dd data-k="passes"></dd></div>
      <div><dt>Threads busy in the last workgroup</dt><dd data-k="busy"></dd></div>
      <div><dt>Idle thread-slots (the tail)</dt><dd data-k="idle"></dd></div>
      <div><dt>Thread-slots doing work</dt><dd data-k="util"></dd></div>
    </dl>
    <div class="gt-grid-wrap"></div>
    <div class="gt-chart-wrap">
      <p class="gt-chart-title">Share of thread-slots doing work, by number of values</p>
      <div class="gt-tip" hidden></div>
    </div>
    <ul class="gt-legend" aria-hidden="true">
      <li><span class="sw sw-busy"></span>thread has a value in the last workgroup</li>
      <li><span class="sw sw-idle"></span>thread idle in the last workgroup (the tail)</li>
    </ul>
    <p class="gt-sr" id="${uid}-sum" aria-live="polite"></p>`;

  const range = stage.querySelector('input[type=range]');
  const out = stage.querySelector('output');
  const summary = stage.querySelector(`#${CSS.escape(uid)}-sum`);
  const presets = [...stage.querySelectorAll('[data-w]')];
  const waves = [...stage.querySelectorAll('[data-wave]')];
  const play = stage.querySelector('.gt-play');
  const playIcon = stage.querySelector('.gt-play-icon');
  const dd = Object.fromEntries([...stage.querySelectorAll('dd')].map((d) => [d.dataset.k, d]));

  // ---- workgroup grid: 8 lines of 32 thread cells -------------------------
  const CELL = 14, GAP = 3, STEP = CELL + GAP, LEFT = 52, TOP = 30;
  const GRID_W = 32 * STEP - GAP;
  const VB_W = LEFT + GRID_W + 118;
  const VB_H = TOP + 8 * STEP + 14;
  const grid = el('svg', {
    viewBox: `0 0 ${VB_W} ${VB_H}`, class: 'gt-grid', role: 'img',
    'aria-label': 'The 256 threads of one workgroup, 32 per line, coloured by whether they have a value in the last workgroup.',
  }, stage.querySelector('.gt-grid-wrap'));
  const defs = el('defs', {}, grid);
  const pat = el('pattern', { id: `${uid}-hatch`, width: 5, height: 5, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, defs);
  el('line', { x1: 0, y1: 0, x2: 0, y2: 5, class: 'gt-hatch' }, pat);
  const grad = el('linearGradient', { id: `${uid}-busy`, x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
  el('stop', { offset: '0%', class: 'gt-stop-a' }, grad);
  el('stop', { offset: '100%', class: 'gt-stop-b' }, grad);

  const head = el('text', { x: LEFT, y: 16, class: 'gt-label gt-strong' }, grid);
  head.textContent = 'Last workgroup · 256 threads';
  const cells = [];
  for (let line = 0; line < 8; line += 1) {
    const y = TOP + line * STEP;
    const lab = el('text', { x: LEFT - 10, y: y + CELL - 3, class: 'gt-label gt-num', 'text-anchor': 'end' }, grid);
    lab.textContent = `t ${line * 32}`;
    for (let c = 0; c < 32; c += 1) {
      const t = line * 32 + c;
      const r = el('rect', { x: LEFT + c * STEP, y, width: CELL, height: CELL, rx: 3.5, class: 'gt-cell' }, grid);
      r.style.transitionDelay = reduced ? '0ms' : `${Math.min(t * 1.4, 360)}ms`;
      r.dataset.t = t;
      cells.push(r);
    }
  }
  const waveLayer = el('g', {}, grid);

  function drawWaveLabels(busy) {
    waveLayer.replaceChildren();
    const per = wave / 32; // lines per wave
    for (let w = 0; w < 256 / wave; w += 1) {
      const y0 = TOP + w * per * STEP;
      const y1 = y0 + per * STEP - GAP;
      const x = LEFT + GRID_W + 10;
      const n = Math.max(0, Math.min(wave, busy - w * wave));
      el('path', { d: `M${x} ${y0 + 1} q6 0 6 6 V${y1 - 7} q0 6 -6 6`, class: 'gt-bracket' }, waveLayer);
      const txt = el('text', { x: x + 14, y: (y0 + y1) / 2 + 4, class: `gt-label gt-num ${n === 0 ? 'gt-idle-txt' : ''}` }, waveLayer);
      txt.textContent = n === 0 ? `wave ${w}: no work` : `wave ${w}: ${n}/${wave}`;
    }
  }

  // ---- utilization chart ---------------------------------------------------
  const CW = VB_W, CH = 210, M = { l: 48, r: 18, t: 14, b: 34 };
  const PW = CW - M.l - M.r, PH = CH - M.t - M.b;
  const sx = (w) => M.l + ((w - 1) / (MAXW - 1)) * PW;
  const sy = (u) => M.t + (1 - u) * PH;
  const chartWrap = stage.querySelector('.gt-chart-wrap');
  const tip = stage.querySelector('.gt-tip');
  const chart = el('svg', {
    viewBox: `0 0 ${CW} ${CH}`, class: 'gt-chart', role: 'img',
    'aria-label': 'Sawtooth line: the share of busy thread-slots is 100% at multiples of 256 and drops just past each one.',
  });
  chartWrap.insertBefore(chart, tip);
  for (const u of [0, 0.25, 0.5, 0.75, 1]) {
    el('line', { x1: M.l, x2: M.l + PW, y1: sy(u), y2: sy(u), class: u === 0 ? 'gt-axis' : 'gt-gridline' }, chart);
    const t = el('text', { x: M.l - 8, y: sy(u) + 4, 'text-anchor': 'end', class: 'gt-label gt-num gt-muted' }, chart);
    t.textContent = `${u * 100}%`;
  }
  for (const w of [1, 256, 512, 768, 1024]) {
    const t = el('text', { x: sx(w), y: CH - 12, 'text-anchor': 'middle', class: 'gt-label gt-num gt-muted' }, chart);
    t.textContent = String(w);
  }
  const xl = el('text', { x: M.l + PW, y: CH - 0.5, 'text-anchor': 'end', class: 'gt-label gt-muted' }, chart);
  xl.textContent = 'values to compute';
  let d = '';
  for (let w = 1; w <= MAXW; w += 1) d += `${w === 1 ? 'M' : 'L'}${sx(w).toFixed(1)} ${sy(utilization(w)).toFixed(1)}`;
  const line = el('path', { d, class: 'gt-line' }, chart);
  if (!reduced) {
    const len = line.getTotalLength ? 4000 : 0;
    line.style.strokeDasharray = `${len}`;
    line.style.strokeDashoffset = `${len}`;
    requestAnimationFrame(() => { line.style.transition = 'stroke-dashoffset 1.4s ease-out'; line.style.strokeDashoffset = '0'; });
  }
  // case-1 annotation
  const ax = sx(CASE1), ay = sy(utilization(CASE1));
  el('path', { d: `M${ax + 4} ${ay + 8} C ${ax + 8} ${ay + 30}, ${ax + 10} ${ay + 38}, ${ax + 18} ${ay + 42}`, class: 'gt-anno' }, chart);
  const at = el('text', { x: ax + 22, y: ay + 46, class: 'gt-label gt-num' }, chart);
  at.textContent = `SwiGLU, case 1: ${CASE1} values, ${(utilization(CASE1) * 100).toFixed(1)}% busy`;
  const cross = el('line', { y1: M.t, y2: M.t + PH, class: 'gt-cross', visibility: 'hidden' }, chart);
  const dot = el('circle', { r: 6, class: 'gt-dot' }, chart);
  const hit = el('rect', { x: M.l, y: M.t, width: PW, height: PH, class: 'gt-hit' }, chart);

  function widthAtEvent(ev) {
    const pt = chart.createSVGPoint();
    pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(chart.getScreenCTM().inverse());
    return Math.max(1, Math.min(MAXW, Math.round(1 + ((p.x - M.l) / PW) * (MAXW - 1))));
  }
  hit.addEventListener('pointermove', (ev) => {
    const w = widthAtEvent(ev);
    cross.setAttribute('x1', sx(w)); cross.setAttribute('x2', sx(w));
    cross.setAttribute('visibility', 'visible');
    tip.hidden = false;
    tip.innerHTML = `<b>${w}</b> values · ${passesOf(w)} workgroup${passesOf(w) > 1 ? 's' : ''}<br>${(utilization(w) * 100).toFixed(1)}% of thread-slots busy`;
    const box = chart.getBoundingClientRect();
    const left = ((sx(w) / CW) * box.width);
    tip.style.left = `${Math.min(Math.max(left, 70), box.width - 70)}px`;
  });
  hit.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); tip.hidden = true; });
  hit.addEventListener('click', (ev) => setWidth(widthAtEvent(ev)));

  // ---- tweened numbers -----------------------------------------------------
  const shown = { passes: passesOf(CASE1), busy: lastPassBusy(CASE1), idle: passesOf(CASE1) * WG - CASE1, util: utilization(CASE1) };
  function tweenTo(target) {
    const from = { ...shown };
    const start = performance.now();
    const dur = reduced ? 0 : 220;
    cancelAnimationFrame(raf);
    const frame = (now) => {
      const k = dur ? Math.min(1, (now - start) / dur) : 1;
      const e = 1 - (1 - k) ** 3;
      for (const key of Object.keys(target)) shown[key] = from[key] + (target[key] - from[key]) * e;
      dd.passes.textContent = Math.round(shown.passes);
      dd.busy.textContent = `${Math.round(shown.busy)} / 256`;
      dd.idle.textContent = Math.round(shown.idle);
      dd.util.textContent = `${(shown.util * 100).toFixed(1)}%`;
      if (k < 1) raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
  }

  function render() {
    const P = passesOf(width);
    const busy = lastPassBusy(width);
    out.textContent = width;
    range.value = width;
    cells.forEach((c, t) => c.setAttribute('class', `gt-cell ${t < busy ? 'is-busy' : 'is-idle'}`));
    cells.forEach((c, t) => c.setAttribute('fill', t < busy ? `url(#${uid}-busy)` : `url(#${uid}-hatch)`));
    drawWaveLabels(busy);
    dot.setAttribute('cx', sx(width));
    dot.setAttribute('cy', sy(utilization(width)));
    presets.forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.w) === width)));
    tweenTo({ passes: P, busy, idle: P * WG - width, util: utilization(width) });
    const idleWaves = 256 / wave - Math.ceil(busy / wave);
    summary.textContent = `${width} values: ${P} workgroup${P > 1 ? 's' : ''}, ${busy} of 256 threads busy in the last one, ` +
      `${P * WG - width} idle thread-slots, ${(utilization(width) * 100).toFixed(1)}% busy; ${idleWaves} of ${256 / wave} waves have no work in the last workgroup.`;
  }

  function setWidth(w) { width = Math.max(1, Math.min(MAXW, Math.round(w))); render(); }

  range.addEventListener('input', () => setWidth(Number(range.value)));
  presets.forEach((b) => b.addEventListener('click', () => { stopSweep(); setWidth(Number(b.dataset.w)); }));
  waves.forEach((b) => {
    b.addEventListener('click', () => {
      wave = Number(b.dataset.wave);
      waves.forEach((o) => o.setAttribute('aria-checked', String(o === b)));
      render();
    });
    b.addEventListener('keydown', (ev) => {
      if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
        const other = waves.find((o) => o !== b);
        other.focus(); other.click(); ev.preventDefault();
      }
    });
  });

  let sweepTimer = 0;
  function stopSweep() {
    playing = false; clearInterval(sweepTimer);
    play.setAttribute('aria-pressed', 'false');
    playIcon.setAttribute('d', 'M8 5v14l11-7z');
  }
  play.addEventListener('click', () => {
    if (playing) { stopSweep(); return; }
    if (reduced) { setWidth(width >= MAXW ? 1 : MAXW); return; }
    playing = true;
    play.setAttribute('aria-pressed', 'true');
    playIcon.setAttribute('d', 'M7 5h4v14H7zM13 5h4v14h-4z');
    if (width >= MAXW) width = 1;
    sweepTimer = setInterval(() => {
      if (width >= MAXW) { stopSweep(); return; }
      setWidth(width + 4);
    }, 40);
  });

  render();
  return () => { stopSweep(); cancelAnimationFrame(raf); };
}
