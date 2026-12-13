// Interactive explainer: why raw signed errors cancel when added, why squared loss stays
// positive until every output matches its target, and how its slope recovers the signed error for backward.
const PRESETS = [
  { id: 'cancel', label: 'Cancel (+1, −1)', e1: 1.0, e2: -1.0 },
  { id: 'both', label: 'Both high (+1.5, +1.5)', e1: 1.5, e2: 1.5 },
  { id: 'one', label: 'One big miss (+2, 0)', e1: 2.0, e2: 0.0 },
  { id: 'exact', label: 'Exact (0, 0)', e1: 0.0, e2: 0.0 },
];

const signed = (value, digits = 2) => {
  const fixed = Math.abs(value) < 5e-4 ? (0).toFixed(digits) : value.toFixed(digits);
  if (fixed === (0).toFixed(digits)) return fixed;
  return value > 0 ? `+${fixed}` : `−${fixed.slice(1)}`;
};

export default function mount(stage, ctx = {}) {
  const uid = 'cl' + Math.random().toString(36).slice(2, 7);
  let errOne = 1.0;
  let errTwo = -1.0;
  let level = ctx.level || 'simple';
  stage.classList.add('sf', 'cf');
  stage.innerHTML = `
    <div class="sf-head">
      <p class="sf-title">Signed errors cancel; squared loss does not</p>
      <span class="sf-tag">Interactive illustration</span>
    </div>
    <div class="sf-chips" role="group" aria-label="Preset error pairs">
      ${PRESETS.map((preset) => `<button type="button" class="sf-chip" data-preset="${preset.id}"><i></i>${preset.label}</button>`).join('')}
    </div>
    <div class="cf-sliders">
      <div class="cf-slider">
        <label for="${uid}-e1">Error on output 1 (guess − target)</label>
        <output id="${uid}-o1" for="${uid}-e1">+1.00</output>
        <input id="${uid}-e1" type="range" min="-2" max="2" step="0.1" value="1">
      </div>
      <div class="cf-slider">
        <label for="${uid}-e2">Error on output 2 (guess − target)</label>
        <output id="${uid}-o2" for="${uid}-e2">−1.00</output>
        <input id="${uid}-e2" type="range" min="-2" max="2" step="0.1" value="-1">
      </div>
    </div>
    <div class="cf-plot"></div>
    <dl class="sf-stats cf-stats"></dl>
    <div class="sf-verdict cf-verdict" aria-live="polite"></div>`;

  const query = (selector) => stage.querySelector(selector);
  const inputOne = query(`#${uid}-e1`);
  const inputTwo = query(`#${uid}-e2`);
  const outOne = query(`#${uid}-o1`);
  const outTwo = query(`#${uid}-o2`);
  const plot = query('.cf-plot');
  const stats = query('.cf-stats');
  const verdict = query('.cf-verdict');

  function syncPresets() {
    stage.querySelectorAll('[data-preset]').forEach((button) => {
      const preset = PRESETS.find((item) => item.id === button.dataset.preset);
      const match = preset && Math.abs(preset.e1 - errOne) < 1e-6 && Math.abs(preset.e2 - errTwo) < 1e-6;
      button.setAttribute('aria-pressed', String(Boolean(match)));
    });
  }

  function draw() {
    outOne.textContent = signed(errOne);
    outTwo.textContent = signed(errTwo);
    syncPresets();

    const rawSum = errOne + errTwo;
    const sqOne = errOne * errOne;
    const sqTwo = errTwo * errTwo;
    const mse = 0.5 * (sqOne + sqTwo);
    // For B=1, O=2: dL/dp_o = 2 * (p_o - t_o) / (1 * 2) = e_o.
    const gradOne = errOne;
    const gradTwo = errTwo;
    const cancelled = Math.abs(rawSum) < 0.05 && mse > 0.05;

    const width = Math.max(300, Math.round(plot.clientWidth || 700));
    const stacked = width < 520;
    const height = stacked ? 410 : 230;
    const leftW = stacked ? width : Math.round(width * 0.48);
    const rightX = stacked ? 0 : leftW + 14;
    const rightW = stacked ? width : width - rightX;
    const rightY = stacked ? 195 : 0;

    // Left panel: signed error bars + raw sum bar
    const barLeft = 92;
    const barRight = leftW - 22;
    const barMid = (barLeft + barRight) / 2;
    const barSpan = (barRight - barLeft) / 2;
    const barX = (value) => barMid + (Math.max(-2.4, Math.min(2.4, value)) / 2.4) * barSpan;
    const rows = [
      { label: 'Output 1', value: errOne, color: 'var(--sf-2)', y: 50 },
      { label: 'Output 2', value: errTwo, color: 'var(--sf-1)', y: 94 },
      { label: 'Raw sum', value: rawSum, color: cancelled ? 'var(--sf-6)' : 'var(--sf-5)', y: 144 },
    ];
    const barsSvg = rows.map((row) => {
      const xStart = Math.min(barMid, barX(row.value));
      const barW = Math.max(2, Math.abs(barX(row.value) - barMid));
      return `
        <text class="sf-text-muted" x="${barLeft - 8}" y="${row.y + 15}" text-anchor="end">${row.label}</text>
        <rect class="cf-bar-track" x="${barLeft}" y="${row.y}" width="${barRight - barLeft}" height="22" rx="5"/>
        <rect x="${xStart.toFixed(1)}" y="${row.y}" width="${barW.toFixed(1)}" height="22" rx="5" fill="${row.color}"/>
        <text class="sf-mono sf-text" x="${row.value >= 0 ? Math.min(barRight - 2, xStart + barW + 6) : Math.max(barLeft + 2, xStart - 6)}"
              y="${row.y + 15}" text-anchor="${row.value >= 0 ? 'start' : 'end'}">${signed(row.value)}</text>`;
    }).join('');

    // Right panel: squared-loss bowl e^2 with two points and tangent slopes
    const pLeft = rightX + 44;
    const pRight = rightX + rightW - 20;
    const pTop = rightY + 34;
    const pBottom = rightY + 186;
    const px = (err) => pLeft + ((err + 2.2) / 4.4) * (pRight - pLeft);
    const py = (val) => pBottom - (val / 4.4) * (pBottom - pTop);
    const curvePts = [];
    for (let step = -22; step <= 22; step += 1) {
      const err = step / 10;
      curvePts.push(`${step === -22 ? 'M' : 'L'}${px(err).toFixed(1)},${py(err * err).toFixed(1)}`);
    }
    const tangent = (err, color, tag) => {
      const cx = px(err);
      const cy = py(err * err);
      const delta = 0.42;
      const x1 = px(err - delta);
      const y1 = py(Math.max(0, Math.min(4.4, err * err - 2 * err * delta)));
      const x2 = px(err + delta);
      const y2 = py(Math.max(0, Math.min(4.4, err * err + 2 * err * delta)));
      return `
        <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"
              stroke="${color}" stroke-width="2" stroke-dasharray="4 3" opacity="0.85"/>
        <circle class="sf-mark" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${color}"/>
        <text class="sf-mono sf-text-strong" x="${(cx + (err >= 0 ? -8 : 8)).toFixed(1)}" y="${(cy - 10).toFixed(1)}"
              text-anchor="${err >= 0 ? 'end' : 'start'}">${tag}</text>`;
    };

    plot.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="Output errors ${signed(errOne)} and ${signed(errTwo)} have raw sum ${signed(rawSum)} and mean squared loss ${mse.toFixed(2)}.">
      <text class="sf-text-strong" x="6" y="20">Raw signed errors</text>
      <line class="sf-zero" x1="${barMid.toFixed(1)}" x2="${barMid.toFixed(1)}" y1="40" y2="174" stroke-dasharray="3 3"/>
      <line x1="${barLeft}" x2="${barRight}" y1="130" y2="130" stroke="var(--sf-hair)"/>
      ${barsSvg}
      <text class="sf-text-strong" x="${rightX + 6}" y="${rightY + 20}">${level === 'expert' ? 'Squared term e² and tangent slope 2e' : 'Squared miss and downhill slope'}</text>
      <g class="sf-axis">
        <line x1="${pLeft}" x2="${pRight}" y1="${pBottom}" y2="${pBottom}"/>
        <line x1="${px(0).toFixed(1)}" x2="${px(0).toFixed(1)}" y1="${pTop}" y2="${pBottom}"/>
        <text x="${px(-2).toFixed(1)}" y="${pBottom + 16}" text-anchor="middle">−2</text>
        <text x="${px(0).toFixed(1)}" y="${pBottom + 16}" text-anchor="middle">0</text>
        <text x="${px(2).toFixed(1)}" y="${pBottom + 16}" text-anchor="middle">+2</text>
        <text x="${pLeft - 8}" y="${py(4).toFixed(1)}" text-anchor="end">4</text>
        <text x="${pLeft - 8}" y="${py(2).toFixed(1)}" text-anchor="end">2</text>
        <text x="${pLeft - 8}" y="${py(0).toFixed(1)}" text-anchor="end">0</text>
      </g>
      <path class="sf-curve" d="${curvePts.join('')}" stroke="var(--sf-4)"/>
      ${tangent(errOne, 'var(--sf-2)', '1')}
      ${tangent(errTwo, 'var(--sf-1)', '2')}
    </svg>`;

    const gradLabel = level === 'expert' ? '∂L / ∂p₁, ∂L / ∂p₂' : 'Slope back to outputs';
    stats.innerHTML = `
      <div class="sf-stat"><dt>Raw error sum</dt><dd>${signed(rawSum)}</dd><span class="n">${cancelled ? 'Cancels to zero even with misses' : 'Adds signed errors directly'}</span></div>
      <div class="sf-stat"><dt>${level === 'expert' ? 'Mean squared error L' : 'Squared loss'}</dt><dd>${mse.toFixed(2)}</dd><span class="n">Zero only when both errors are zero</span></div>
      <div class="sf-stat"><dt>${gradLabel}</dt><dd>[${signed(gradOne)}, ${signed(gradTwo)}]</dd><span class="n">${level === 'expert' ? '2(p − t) / (B·O) for B=1, O=2' : 'Recovers each output’s sign and size'}</span></div>`;

    verdict.className = `sf-verdict cf-verdict ${cancelled ? 'is-fail' : 'is-pass'}`;
    verdict.innerHTML = cancelled
      ? `<div><strong>Errors cancelled!</strong> Output 1 is too high (${signed(errOne)}) and output 2 is too low (${signed(errTwo)}), so their sum is ${signed(rawSum)}. The squared loss is still <strong>${mse.toFixed(2)}</strong>, and its slope sends <strong>${signed(gradOne)}</strong> back to output 1 and <strong>${signed(gradTwo)}</strong> back to output 2.</div>`
      : mse < 1e-4
        ? `<div><strong>Zero miss, zero slope.</strong> Both outputs match their targets, so the loss is 0.00 and neither output asks the weights to move.</div>`
        : `<div><strong>One score, two signed pushes.</strong> The loss is <strong>${mse.toFixed(2)}</strong>. Its slope sends <strong>${signed(gradOne)}</strong> to output 1 (nudge ${gradOne > 0 ? 'down' : gradOne < 0 ? 'up' : 'nowhere'}) and <strong>${signed(gradTwo)}</strong> to output 2 (nudge ${gradTwo > 0 ? 'down' : gradTwo < 0 ? 'up' : 'nowhere'}).</div>`;
  }

  stage.querySelectorAll('[data-preset]').forEach((button) => {
    button.addEventListener('click', () => {
      const preset = PRESETS.find((item) => item.id === button.dataset.preset);
      if (!preset) return;
      errOne = preset.e1;
      errTwo = preset.e2;
      inputOne.value = String(errOne);
      inputTwo.value = String(errTwo);
      draw();
    });
  });
  inputOne.addEventListener('input', () => { errOne = Number(inputOne.value); draw(); });
  inputTwo.addEventListener('input', () => { errTwo = Number(inputTwo.value); draw(); });
  ctx.onLevelChange?.((next) => { level = next; draw(); });
  let lastW = 0;
  new ResizeObserver(([entry]) => {
    const nextW = Math.round(entry.contentRect.width);
    if (lastW && Math.abs(nextW - lastW) > 8) requestAnimationFrame(draw);
    lastW = nextW;
  }).observe(plot);
  draw();
}
