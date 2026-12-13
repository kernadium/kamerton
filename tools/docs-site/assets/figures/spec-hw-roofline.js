// Schematic roofline: the shapes of a machine's limits, with no values. A sloped memory roof,
// one flat arithmetic ceiling per number format, an optional advertised ceiling, and a movable
// workload that shows when memory or arithmetic sets its speed. Nothing here is measured.
const LABEL = {
  simple: { x: 'Calculations per byte of memory', y: 'Speed (calculations per second)', mem: 'memory limit', fp32: 'FP32 limit', bf16: 'BF16 limit (matrix units)', adv: 'advertised peak (the vendor\'s claim)', memBound: 'Waits for memory', compBound: 'Waits for arithmetic', room: 'room to the roof', ridge: 'ridge', lo: 'fewer, e.g. small batches', hi: 'more, e.g. large batches', work: 'A piece of work' },
  expert: { x: 'Arithmetic intensity (operations per byte)', y: 'Attainable performance (operations per second)', mem: 'memory bandwidth slope', fp32: 'FP32 peak', bf16: 'BF16 matrix peak', adv: 'advertised peak (vendor claim)', memBound: 'Memory-bound', compBound: 'Compute-bound', room: 'distance below the roof', ridge: 'ridge point', lo: 'low intensity, e.g. small batch', hi: 'high intensity, e.g. large batch', work: 'Workload' },
};
const SCHEMATIC = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3h18v18H3z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-dasharray="3 3"/></svg>';

export default function mount(stage, ctx = {}) {
  const uid = 'hr' + Math.random().toString(36).slice(2, 7);
  let level = ctx.level || 'simple', fmt = 'bf16', adv = false, pos = 0.32;
  stage.classList.add('sf', 'hrf');
  stage.innerHTML = `
    <div class="sf-head"><p class="sf-title">A machine's roof, schematic</p><span class="sf-tag">${SCHEMATIC}Schematic: shapes only, no values</span></div>
    <div class="sf-toolbar">
      <div class="sf-group"><span class="sf-label" id="${uid}-f">Number format</span><div class="sf-seg" role="group" aria-labelledby="${uid}-f">
        <button type="button" data-f="fp32">FP32</button><button type="button" data-f="bf16">BF16</button></div></div>
      <div class="sf-group"><span class="sf-label" id="${uid}-a">Advertised peak</span><div class="sf-seg" role="group" aria-labelledby="${uid}-a">
        <button type="button" data-a="0">Hide</button><button type="button" data-a="1">Show</button></div></div>
    </div>
    <div class="hrf-slider"><label class="sf-label" for="${uid}-w"></label><span class="sf-note hrf-lo"></span>
      <input id="${uid}-w" type="range" min="0" max="1000" value="320"><span class="sf-note hrf-hi"></span></div>
    <div class="hrf-plot"></div>
    <ul class="sf-legend hrf-legend" aria-hidden="true"></ul>
    <p class="hrf-read sf-panel" aria-live="polite"></p>`;
  const $ = (q) => stage.querySelector(q);
  const plot = $('.hrf-plot'), read = $('.hrf-read'), range = $(`#${uid}-w`);

  function draw() {
    const L = LABEL[level] || LABEL.simple;
    $('.hrf-slider label').textContent = level === 'expert' ? 'Workload intensity' : 'Calculations per byte';
    $('.hrf-lo').textContent = L.lo; $('.hrf-hi').textContent = L.hi;
    stage.querySelectorAll('[data-f]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.f === fmt)));
    stage.querySelectorAll('[data-a]').forEach((b) => b.setAttribute('aria-pressed', String((b.dataset.a === '1') === adv)));
    const W = Math.max(300, Math.round(plot.clientWidth || 720)), narrow = W < 520;
    const H = narrow ? 280 : 330, ML = 30, MR = narrow ? 12 : 16, MT = 18, MB = 40;
    const x0 = ML, x1 = W - MR, y0 = H - MB, y1 = MT;
    // Schematic log-log space in [0, 1] x [0, 1]: memory slope of 45 degrees, two ceilings.
    const ceil = { fp32: 0.56, bf16: 0.80 }, advC = 0.93, c = ceil[fmt];
    const ridgeU = (cv) => cv - 0.10;                    // slope line v = u + 0.10 meets the ceiling at u = c - 0.10
    const X = (u) => x0 + u * (x1 - x0), Y = (v) => y0 - v * (y0 - y1);
    const roof = (u, cv) => Math.min(u + 0.10, cv);
    const path = (cv) => `M${X(0)},${Y(roof(0, cv))} L${X(ridgeU(cv))},${Y(cv)} L${X(1)},${Y(cv)}`;
    // BF16 numbers take half the bytes of FP32, so the same work sits further right (up to twice the calculations per byte).
    const u = Math.min(0.97, 0.05 + pos * 0.9 + (fmt === 'bf16' ? 0.07 : 0)), rv = roof(u, c), wv = Math.max(0.07, rv * 0.7);
    const memBound = u < ridgeU(c);
    const other = fmt === 'bf16' ? 'fp32' : 'bf16';
    const regions = `<rect class="hrf-region is-mem" x="${X(0)}" y="${Y(1)}" width="${X(ridgeU(c)) - X(0)}" height="${Y(0) - Y(1)}"/>
      <rect class="hrf-region is-comp" x="${X(ridgeU(c))}" y="${Y(1)}" width="${X(1) - X(ridgeU(c))}" height="${Y(0) - Y(1)}"/>`;
    const axes = `<line class="hrf-axis" x1="${x0}" x2="${x1}" y1="${y0}" y2="${y0}"/><line class="hrf-axis" x1="${x0}" x2="${x0}" y1="${y0}" y2="${y1}"/>
      <path class="hrf-arrow" d="M${x1 - 6},${y0 - 4} L${x1},${y0} L${x1 - 6},${y0 + 4}"/><path class="hrf-arrow" d="M${x0 - 4},${y1 + 6} L${x0},${y1} L${x0 + 4},${y1 + 6}"/>
      <text class="sf-text-muted" x="${(x0 + x1) / 2}" y="${H - 10}" text-anchor="middle">${L.x} →</text>
      <text class="sf-text-muted" transform="translate(${x0 - 12},${(y0 + y1) / 2}) rotate(-90)" text-anchor="middle">${L.y} →</text>`;
    const otherRoof = `<path class="hrf-roof is-other" d="${path(ceil[other])}"/>`;
    const advRoof = adv ? `<path class="hrf-roof is-adv" d="${path(advC)}"/><text class="sf-text-muted" x="${X(1) - 4}" y="${Y(advC) - 8}" text-anchor="end">${L.adv}</text>` : '';
    const mainRoof = `<path class="hrf-roof is-main" d="${path(c)}"/>`;
    const labels = `<text class="sf-text-strong" x="${X(1) - 4}" y="${Y(c) - 8}" text-anchor="end">${fmt === 'bf16' ? L.bf16 : L.fp32}</text>
      <text class="sf-text-muted" x="${X(1) - 4}" y="${Y(ceil[other]) + 16}" text-anchor="end">${other === 'bf16' ? L.bf16 : L.fp32}</text>
      <text class="sf-text-muted hrf-slope" transform="translate(${X(0.14)},${Y(0.24 + 0.02)}) rotate(${-Math.atan2(Y(0) - Y(1), X(1) - X(0)) * 180 / Math.PI})">${L.mem}</text>
      <line class="hrf-ridge" x1="${X(ridgeU(c))}" x2="${X(ridgeU(c))}" y1="${Y(c)}" y2="${y0}"/>
      <text class="sf-text-muted" x="${X(ridgeU(c))}" y="${y0 + 15}" text-anchor="middle">${L.ridge}</text>
      ${narrow ? '' : `<text class="sf-text-muted hrf-zone" x="${(X(0) + X(ridgeU(c))) / 2}" y="${y0 - 10}" text-anchor="middle">${L.memBound}</text>
      <text class="sf-text-muted hrf-zone" x="${(X(ridgeU(c)) + X(1)) / 2}" y="${y0 - 10}" text-anchor="middle">${L.compBound}</text>`}`;
    const work = `<line class="hrf-room" x1="${X(u)}" x2="${X(u)}" y1="${Y(wv) - 8}" y2="${Y(rv) + 3}"/>
      <circle class="hrf-work sf-mark" cx="${X(u)}" cy="${Y(wv)}" r="7"/>
      <text class="sf-text-strong" x="${X(u) + (u > 0.72 ? -13 : 13)}" y="${Y(wv) + 4}" text-anchor="${u > 0.72 ? 'end' : 'start'}">${L.work}</text>`;
    plot.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Schematic roofline with no values: a sloped memory limit rising to a flat ${fmt.toUpperCase()} arithmetic limit; the workload sits ${memBound ? 'under the slope, so memory sets its speed' : 'under the flat part, so arithmetic sets its speed'}.">${regions}${axes}${otherRoof}${advRoof}${mainRoof}${labels}${work}</svg>`;
    $('.hrf-legend').innerHTML = `<li><i class="line" style="--k:var(--sf-2)"></i>${level === 'expert' ? 'roof for the selected format' : 'the roof for the chosen format'}</li>
      <li><i class="line" style="--k:var(--sf-line)"></i>${level === 'expert' ? 'the other format\'s ceiling' : 'the other format\'s limit'}</li>
      ${adv ? `<li><i class="line hrf-dash" style="--k:var(--sf-5)"></i>${L.adv}</li>` : ''}
      <li><i class="dot" style="--k:var(--sf-6)"></i>${L.work}</li><li><i class="line hrf-dot" style="--k:var(--sf-muted)"></i>${L.room}</li>
      <li>${level === 'expert' ? 'log–log axes' : 'both axes on a log scale: each equal step multiplies'}</li>`;
    const S = level === 'expert';
    const fmtNote = fmt === 'bf16'
      ? (S ? ' BF16 operands halve the operand bytes, so the same workload sits at up to twice its FP32 intensity; the marker is shifted accordingly.'
           : ' In BF16 each number takes half the bytes of FP32, so the same work does up to twice as many calculations per byte and sits further right.')
      : '';
    read.innerHTML = (memBound
      ? (S ? `<strong>Memory-bound.</strong> Left of the ridge point the attainable performance is the bandwidth slope, so faster arithmetic would not help; only more reuse per byte (higher intensity, for example a larger batch or a narrower number format) or more bandwidth would. Advertised and measured roofs can differ.`
           : `<strong>Waits for memory.</strong> This work does few calculations for each byte it reads or writes, so memory decides its speed. Faster arithmetic would not help; doing more work with each byte would, for example a larger batch or smaller numbers.`)
      : (S ? `<strong>Compute-bound.</strong> Right of the ridge point the attainable performance is the ${fmt.toUpperCase()} ceiling; a format or unit with a higher ceiling helps, more bandwidth does not. Where the ridge lies is measured per machine and format, never assumed.`
           : `<strong>Waits for arithmetic.</strong> This work does many calculations for each byte, so the arithmetic units decide its speed. A faster format or the matrix units help; faster memory would not. Where the bend lies is measured for each machine and format.`)) + fmtNote;
  }

  stage.querySelectorAll('[data-f]').forEach((b) => b.addEventListener('click', () => { fmt = b.dataset.f; draw(); }));
  stage.querySelectorAll('[data-a]').forEach((b) => b.addEventListener('click', () => { adv = b.dataset.a === '1'; draw(); }));
  let raf = 0;
  range.addEventListener('input', () => { pos = Number(range.value) / 1000; cancelAnimationFrame(raf); raf = requestAnimationFrame(draw); });
  ctx.onLevelChange?.((l) => { level = l; draw(); });
  let lastW = 0;
  new ResizeObserver(([e]) => { const w = Math.round(e.contentRect.width); if (lastW && Math.abs(w - lastW) > 8) requestAnimationFrame(draw); lastW = w; }).observe(plot);
  draw();
}
