// Interactive explainer: comparing softmax cross-entropy against MSE on class probabilities.
// Shows loss L(p) and logit gradient magnitude |dL/dz| as true-class probability p varies.
const PRESETS = [
  { id: 'wrong', label: 'Confidently wrong (1%)', p: 0.01 },
  { id: 'low', label: 'Leaning wrong (10%)', p: 0.10 },
  { id: 'unsure', label: 'Unsure (50%)', p: 0.50 },
  { id: 'right', label: 'Confidently right (95%)', p: 0.95 },
];

export default function mount(stage, ctx = {}) {
  const uid = 'ct' + Math.random().toString(36).slice(2, 7);
  let prob = 0.01;
  let level = ctx.level || 'simple';
  stage.classList.add('sf', 'cf');
  stage.innerHTML = `
    <div class="sf-head">
      <p class="sf-title">Cross-entropy versus squared error on probabilities</p>
      <span class="sf-tag">Interactive comparison</span>
    </div>
    <div class="sf-chips" role="group" aria-label="Preset probabilities for the true class">
      ${PRESETS.map((preset) => `<button type="button" class="sf-chip" data-preset="${preset.id}"><i></i>${preset.label}</button>`).join('')}
    </div>
    <div class="cf-sliders">
      <div class="cf-slider">
        <label for="${uid}-p">Predicted probability for the right class</label>
        <output id="${uid}-po" for="${uid}-p">1.0%</output>
        <input id="${uid}-p" type="range" min="0.005" max="0.995" step="0.005" value="0.01">
      </div>
    </div>
    <div class="cf-plot"></div>
    <ul class="sf-legend" aria-hidden="true">
      <li><i class="line" style="--k:var(--sf-2)"></i>Softmax cross-entropy</li>
      <li><i class="line" style="--k:var(--sf-6)"></i>MSE on probabilities</li>
    </ul>
    <dl class="sf-stats cf-stats"></dl>
    <div class="sf-verdict cf-verdict" aria-live="polite"></div>`;

  const query = (selector) => stage.querySelector(selector);
  const range = query(`#${uid}-p`);
  const out = query(`#${uid}-po`);
  const plot = query('.cf-plot');
  const stats = query('.cf-stats');
  const verdict = query('.cf-verdict');

  const ceLoss = (val) => -Math.log(val);
  const mseLoss = (val) => (1 - val) * (1 - val);
  const ceGrad = (val) => 1 - val;
  // Exact 2-class MSE on probabilities [p, 1-p] vs [1, 0]: L = (1-p)^2, |dL/dz| = 2*p*(1-p)^2.
  const mseGrad = (val) => 2 * val * (1 - val) * (1 - val);

  function draw() {
    out.textContent = `${(prob * 100).toFixed(1)}% (p = ${prob.toFixed(3)})`;
    stage.querySelectorAll('[data-preset]').forEach((button) => {
      const preset = PRESETS.find((item) => item.id === button.dataset.preset);
      button.setAttribute('aria-pressed', String(Boolean(preset && Math.abs(preset.p - prob) < 1e-4)));
    });

    const width = Math.max(300, Math.round(plot.clientWidth || 700));
    const stacked = width < 540;
    const height = stacked ? 430 : 230;
    const panelW = stacked ? width : Math.round((width - 20) / 2);
    const panelTwoX = stacked ? 0 : panelW + 20;
    const panelTwoY = stacked ? 215 : 0;

    const buildPanel = (originX, originY, title, yMax, yTicks, curveA, curveB, valA, valB) => {
      const left = originX + 42;
      const right = originX + panelW - 14;
      const top = originY + 30;
      const bottom = originY + 178;
      const xOf = (val) => left + val * (right - left);
      const yOf = (val) => bottom - (Math.min(yMax, val) / yMax) * (bottom - top);
      const trace = (fn) => {
        const pts = [];
        for (let step = 1; step <= 199; step += 1) {
          const val = step / 200;
          pts.push(`${step === 1 ? 'M' : 'L'}${xOf(val).toFixed(1)},${yOf(fn(val)).toFixed(1)}`);
        }
        return pts.join('');
      };
      const grid = yTicks.map((tick) => `
        <line x1="${left}" x2="${right}" y1="${yOf(tick).toFixed(1)}" y2="${yOf(tick).toFixed(1)}"/>
        <text class="sf-axis" x="${left - 7}" y="${(yOf(tick) + 4).toFixed(1)}" text-anchor="end">${tick}</text>`).join('');
      return `
        <text class="sf-text-strong" x="${originX + 4}" y="${originY + 16}">${title}</text>
        <g class="sf-grid">${grid}</g>
        <g class="sf-axis">
          <line x1="${left}" x2="${right}" y1="${bottom}" y2="${bottom}"/>
          <line x1="${left}" x2="${left}" y1="${top}" y2="${bottom}"/>
          <text x="${xOf(0).toFixed(1)}" y="${bottom + 15}" text-anchor="start">0%</text>
          <text x="${xOf(0.5).toFixed(1)}" y="${bottom + 15}" text-anchor="middle">50%</text>
          <text x="${xOf(1).toFixed(1)}" y="${bottom + 15}" text-anchor="end">100%</text>
        </g>
        <line x1="${xOf(prob).toFixed(1)}" x2="${xOf(prob).toFixed(1)}" y1="${top}" y2="${bottom}"
              stroke="var(--sf-line)" stroke-dasharray="3 3"/>
        <path class="sf-curve" d="${trace(curveA)}" stroke="var(--sf-2)"/>
        <path class="sf-curve" d="${trace(curveB)}" stroke="var(--sf-6)"/>
        <circle class="sf-mark" cx="${xOf(prob).toFixed(1)}" cy="${yOf(valA).toFixed(1)}" r="5" fill="var(--sf-2)"/>
        <circle class="sf-mark" cx="${xOf(prob).toFixed(1)}" cy="${yOf(valB).toFixed(1)}" r="5" fill="var(--sf-6)"/>`;
    };

    const curCeLoss = ceLoss(prob);
    const curMseLoss = mseLoss(prob);
    const curCeGrad = ceGrad(prob);
    const curMseGrad = mseGrad(prob);
    const ratio = curMseGrad > 1e-9 ? curCeGrad / curMseGrad : 0;

    plot.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="At probability ${(prob * 100).toFixed(1)} percent, cross-entropy loss is ${curCeLoss.toFixed(2)} with gradient ${curCeGrad.toFixed(3)}, while MSE on probabilities has loss ${curMseLoss.toFixed(2)} and gradient ${curMseGrad.toFixed(4)}.">
      ${buildPanel(0, 0, level === 'expert' ? 'Loss L(p) (clipped at 5)' : 'Loss score (higher = worse)', 5, [0, 1, 2, 3, 4, 5], ceLoss, mseLoss, curCeLoss, curMseLoss)}
      ${buildPanel(panelTwoX, panelTwoY, level === 'expert' ? 'Logit gradient size |∂L / ∂z|' : 'Learning push strength', 1, [0, 0.25, 0.5, 0.75, 1], ceGrad, mseGrad, curCeGrad, curMseGrad)}
    </svg>`;

    stats.innerHTML = `
      <div class="sf-stat"><dt>Cross-entropy loss</dt><dd>${curCeLoss.toFixed(3)}</dd><span class="n">${level === 'expert' ? '−ln(p)' : 'Grows steeply near 0%'}</span></div>
      <div class="sf-stat"><dt>Cross-entropy push</dt><dd>${curCeGrad.toFixed(3)}</dd><span class="n">${level === 'expert' ? '|p − 1| (strongest near p = 0)' : 'Near 1.0 when badly wrong'}</span></div>
      <div class="sf-stat"><dt>MSE-on-prob push</dt><dd>${curMseGrad.toFixed(4)}</dd><span class="n">${level === 'expert' ? '2p(1 − p)² (vanishes as p → 0)' : 'Shrinks toward zero near 0%'}</span></div>
      <div class="sf-stat"><dt>Push ratio (CE ÷ MSE)</dt><dd>${ratio.toFixed(1)}×</dd><span class="n">Stronger push from cross-entropy</span></div>`;

    const stalled = prob <= 0.15;
    verdict.className = `sf-verdict cf-verdict ${stalled ? 'is-fail' : 'is-pass'}`;
    verdict.innerHTML = stalled
      ? `<div><strong>Confidently wrong (${(prob * 100).toFixed(1)}% on the right class).</strong> Cross-entropy pushes <strong>${ratio.toFixed(1)}× harder</strong> (${curCeGrad.toFixed(3)} versus ${curMseGrad.toFixed(4)}). MSE on probabilities almost stops moving right when the mistake is biggest.</div>`
      : prob >= 0.85
        ? `<div><strong>Confidently right (${(prob * 100).toFixed(1)}% on the right class).</strong> Both losses give a small push (${curCeGrad.toFixed(3)} for cross-entropy, ${curMseGrad.toFixed(4)} for MSE), leaving good weights mostly alone.</div>`
        : `<div><strong>Mid-range confidence (${(prob * 100).toFixed(1)}%).</strong> Both losses push meaningfully here, though cross-entropy (${curCeGrad.toFixed(3)}) still scales directly with the missing probability while MSE (${curMseGrad.toFixed(4)}) bends down at both ends.</div>`;
  }

  stage.querySelectorAll('[data-preset]').forEach((button) => {
    button.addEventListener('click', () => {
      const preset = PRESETS.find((item) => item.id === button.dataset.preset);
      if (!preset) return;
      prob = preset.p;
      range.value = String(prob);
      draw();
    });
  });
  range.addEventListener('input', () => { prob = Number(range.value); draw(); });
  ctx.onLevelChange?.((next) => { level = next; draw(); });
  let lastW = 0;
  new ResizeObserver(([entry]) => {
    const nextW = Math.round(entry.contentRect.width);
    if (lastW && Math.abs(nextW - lastW) > 8) requestAnimationFrame(draw);
    lastW = nextW;
  }).observe(plot);
  draw();
}
