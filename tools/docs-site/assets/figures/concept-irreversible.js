// Interactive explainer: four reasons forward activations cannot be rebuilt backwards
// (RMSNorm scale loss, non-injective SiLU fold, 170 -> 64 rank drop, BF16 16-bit truncation).
const TABS = [
  { id: 'rmsnorm', label: '1. RMSNorm scale' },
  { id: 'silu', label: '2. SiLU fold' },
  { id: 'down', label: '3. 170 → 64 shrink' },
  { id: 'bf16', label: '4. BF16 bit drop' },
];

const silu = (val) => val / (1 + Math.exp(-val));

function solveSiluRoots(targetY) {
  if (targetY < -0.27846) return [];
  if (targetY >= 0) {
    let low = 0;
    let high = 6;
    for (let step = 0; step < 50; step += 1) {
      const mid = 0.5 * (low + high);
      if (silu(mid) < targetY) low = mid; else high = mid;
    }
    return [0.5 * (low + high)];
  }
  // Two negative roots straddling the minimum at x ≈ -1.27846
  const bisect = (low, high, rising) => {
    let lo = low;
    let hi = high;
    for (let step = 0; step < 50; step += 1) {
      const mid = 0.5 * (lo + hi);
      const val = silu(mid);
      if ((rising && val < targetY) || (!rising && val > targetY)) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
  };
  return [bisect(-10, -1.2784645, false), bisect(-1.2784645, 0, true)];
}

export default function mount(stage, ctx = {}) {
  const uid = 'ci' + Math.random().toString(36).slice(2, 7);
  let active = 'rmsnorm';
  let scale = 3.0;
  let siluTarget = -0.19;
  let nullShift = 1.2;
  let lowBits = 0b0101101001100011;
  let level = ctx.level || 'simple';

  stage.classList.add('sf', 'cf');
  stage.innerHTML = `
    <div class="sf-head">
      <p class="sf-title">Four steps that discard information</p>
      <span class="sf-tag">Interactive proof</span>
    </div>
    <div class="sf-seg" role="tablist" aria-label="Information-losing steps">
      ${TABS.map((tab) => `<button type="button" role="tab" id="${uid}-t-${tab.id}" data-tab="${tab.id}">${tab.label}</button>`).join('')}
    </div>
    <div class="cf-controls-slot"></div>
    <div class="cf-plot"></div>
    <dl class="sf-stats cf-stats"></dl>
    <div class="sf-panel cf-note" aria-live="polite"></div>`;

  const query = (selector) => stage.querySelector(selector);
  const controls = query('.cf-controls-slot');
  const plot = query('.cf-plot');
  const stats = query('.cf-stats');
  const note = query('.cf-note');

  function renderRmsNorm(width) {
    const height = 210;
    controls.innerHTML = `<div class="cf-sliders"><div class="cf-slider">
      <label for="${uid}-sc">Multiply input vector by scale k</label>
      <output for="${uid}-sc">${scale.toFixed(2)}×</output>
      <input id="${uid}-sc" type="range" min="0.25" max="6" step="0.25" value="${scale}">
    </div></div>`;
    controls.querySelector('input').addEventListener('input', (event) => {
      scale = Number(event.target.value);
      draw();
    });
    const baseA = 0.8;
    const baseB = 0.6;
    const inA = baseA * scale;
    const inB = baseB * scale;
    const rms = Math.sqrt((inA * inA + inB * inB) / 2);
    const outA = inA / rms;
    const outB = inB / rms;

    const ox = 56;
    const oy = 172;
    const unit = Math.min(26, (width - 140) / 8);
    const vx = ox + inA * unit;
    const vy = oy - inB * unit;
    const nx = ox + outA * unit * 1.4;
    const ny = oy - outB * unit * 1.4;
    const radius = Math.sqrt(2) * unit * 1.4;

    plot.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="Input vector scaled by ${scale.toFixed(2)} maps to the exact same RMSNorm output (${outA.toFixed(3)}, ${outB.toFixed(3)}).">
      <circle cx="${ox}" cy="${oy}" r="${radius.toFixed(1)}" fill="none" stroke="var(--sf-4)" stroke-dasharray="4 4" opacity="0.6"/>
      <line x1="${ox}" y1="${oy}" x2="${width - 20}" y2="${oy}" stroke="var(--sf-hair)"/>
      <line x1="${ox}" y1="${oy}" x2="${ox}" y2="18" stroke="var(--sf-hair)"/>
      <line x1="${ox}" y1="${oy}" x2="${Math.min(width - 24, vx).toFixed(1)}" y2="${Math.max(22, vy).toFixed(1)}" stroke="var(--sf-2)" stroke-width="3"/>
      <circle cx="${Math.min(width - 24, vx).toFixed(1)}" cy="${Math.max(22, vy).toFixed(1)}" r="5" fill="var(--sf-2)"/>
      <text class="sf-mono sf-text" x="${Math.min(width - 140, vx + 8).toFixed(1)}" y="${Math.max(30, vy - 6).toFixed(1)}">input (${inA.toFixed(2)}, ${inB.toFixed(2)})</text>
      <line x1="${ox}" y1="${oy}" x2="${nx.toFixed(1)}" y2="${ny.toFixed(1)}" stroke="var(--sf-4)" stroke-width="3.2"/>
      <circle class="sf-mark" cx="${nx.toFixed(1)}" cy="${ny.toFixed(1)}" r="5.5" fill="var(--sf-4)"/>
      <text class="sf-mono sf-text-strong" x="${(nx + 10).toFixed(1)}" y="${(ny + 14).toFixed(1)}">RMSNorm (${outA.toFixed(3)}, ${outB.toFixed(3)})</text>
    </svg>`;
    stats.innerHTML = `
      <div class="sf-stat"><dt>Input vector</dt><dd>(${inA.toFixed(2)}, ${inB.toFixed(2)})</dd><span class="n">Changes with scale k = ${scale.toFixed(2)}×</span></div>
      <div class="sf-stat"><dt>Row RMS</dt><dd>${rms.toFixed(3)}</dd><span class="n">Divided out by RMSNorm</span></div>
      <div class="sf-stat"><dt>Normalized output</dt><dd>(${outA.toFixed(3)}, ${outB.toFixed(3)})</dd><span class="n">Unchanged for every positive k</span></div>`;
    note.innerHTML = level === 'expert'
      ? 'For any positive scale k, RMSNorm(k·x) = RMSNorm(x) (up to rms_epsilon). Without retaining inverse_root_mean_square, the output cannot recover k.'
      : 'Slide the scale up and down: the input arrow stretches and shrinks, while the normalized dot stays frozen in one spot. Knowing only the output cannot tell you how big the input was.';
  }

  function renderSilu(width) {
    const height = 220;
    controls.innerHTML = `<div class="cf-sliders"><div class="cf-slider">
      <label for="${uid}-sy">Target SiLU output value y</label>
      <output for="${uid}-sy">${siluTarget.toFixed(2)}</output>
      <input id="${uid}-sy" type="range" min="-0.27" max="0.80" step="0.01" value="${siluTarget}">
    </div></div>`;
    controls.querySelector('input').addEventListener('input', (event) => {
      siluTarget = Number(event.target.value);
      draw();
    });
    const roots = solveSiluRoots(siluTarget);
    const left = 46;
    const right = width - 18;
    const top = 22;
    const bottom = 186;
    const xOf = (val) => left + ((val + 6) / 8) * (right - left);
    const yOf = (val) => bottom - ((val + 0.4) / 1.4) * (bottom - top);
    const pts = [];
    for (let step = -60; step <= 20; step += 1) {
      const val = step / 10;
      pts.push(`${step === -60 ? 'M' : 'L'}${xOf(val).toFixed(1)},${yOf(silu(val)).toFixed(1)}`);
    }
    const rootMarks = roots.map((root, idx) => `
      <line x1="${xOf(root).toFixed(1)}" x2="${xOf(root).toFixed(1)}" y1="${yOf(siluTarget).toFixed(1)}" y2="${bottom}" stroke="var(--sf-6)" stroke-dasharray="3 3"/>
      <circle class="sf-mark" cx="${xOf(root).toFixed(1)}" cy="${yOf(siluTarget).toFixed(1)}" r="5.5" fill="var(--sf-6)"/>
      <text class="sf-mono sf-text-strong" x="${xOf(root).toFixed(1)}" y="${Math.max(top + 12, yOf(siluTarget) - 10).toFixed(1)}" text-anchor="middle">g${idx + 1}=${root.toFixed(2)}</text>`).join('');

    plot.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="SiLU output ${siluTarget.toFixed(2)} matches ${roots.length} input values: ${roots.map((r) => r.toFixed(2)).join(' and ')}.">
      <g class="sf-axis">
        <line x1="${left}" x2="${right}" y1="${yOf(0).toFixed(1)}" y2="${yOf(0).toFixed(1)}"/>
        <line x1="${xOf(0).toFixed(1)}" x2="${xOf(0).toFixed(1)}" y1="${top}" y2="${bottom}"/>
        <text x="${xOf(-5).toFixed(1)}" y="${bottom + 15}" text-anchor="middle">−5</text>
        <text x="${xOf(-2).toFixed(1)}" y="${bottom + 15}" text-anchor="middle">−2</text>
        <text x="${xOf(0).toFixed(1)}" y="${bottom + 15}" text-anchor="middle">0</text>
        <text x="${xOf(2).toFixed(1)}" y="${bottom + 15}" text-anchor="middle">+2</text>
        <text x="${left - 8}" y="${yOf(0).toFixed(1)}" text-anchor="end">0</text>
        <text x="${left - 8}" y="${yOf(-0.28).toFixed(1)}" text-anchor="end">−0.28</text>
        <text x="${left - 8}" y="${yOf(0.8).toFixed(1)}" text-anchor="end">+0.8</text>
      </g>
      <line x1="${left}" x2="${right}" y1="${yOf(siluTarget).toFixed(1)}" y2="${yOf(siluTarget).toFixed(1)}" stroke="var(--sf-5)" stroke-width="1.5" stroke-dasharray="5 3"/>
      <path class="sf-curve" d="${pts.join('')}" stroke="var(--sf-2)"/>
      ${rootMarks}
    </svg>`;
    stats.innerHTML = `
      <div class="sf-stat"><dt>Observed SiLU output</dt><dd>${siluTarget.toFixed(2)}</dd><span class="n">Horizontal line across curve</span></div>
      <div class="sf-stat"><dt>Matching inputs</dt><dd>${roots.length === 2 ? `${roots[0].toFixed(2)} and ${roots[1].toFixed(2)}` : roots[0].toFixed(2)}</dd><span class="n">${roots.length === 2 ? 'Two distinct inputs give one output' : 'Unique only for y ≥ 0'}</span></div>`;
    note.innerHTML = roots.length === 2
      ? '<strong>Ambiguous inverse:</strong> two different negative inputs land on the exact same SiLU output. You cannot tell which gate score produced it.'
      : 'Above zero, SiLU climbs steadily. Drag the slider below zero (between −0.27 and −0.01) to see two distinct inputs collide on the same output.';
  }

  function renderDown(width) {
    const height = 178;
    controls.innerHTML = `<div class="cf-sliders"><div class="cf-slider">
      <label for="${uid}-ns">Add invisible nullspace component (dropped by 170 → 64)</label>
      <output for="${uid}-ns">${nullShift >= 0 ? '+' : '−'}${Math.abs(nullShift).toFixed(2)}</output>
      <input id="${uid}-ns" type="range" min="-3" max="3" step="0.1" value="${nullShift}">
    </div></div>`;
    controls.querySelector('input').addEventListener('input', (event) => {
      nullShift = Number(event.target.value);
      draw();
    });
    const inBar = width - 48;
    const outBar = Math.round((64 / 170) * inBar);
    const lostBar = inBar - outBar;
    const inSample = [1.0 + nullShift, 0.5 - 0.5 * nullShift, -0.5 * nullShift];
    // Matrix row [1, 2, 0] + [0, 0, 0] -> dot([1, 2, 0], inSample) = 1.0 + 1.0 = 2.00 invariant!
    const invariantOut = inSample[0] + 2 * inSample[1];
    plot.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="Down projection shrinks 170 hidden values into 64 outputs, discarding 106 dimensions.">
      <text class="sf-text-strong" x="14" y="24">Input gated_activation: 170 numbers per row (SCEN-001)</text>
      <rect x="14" y="34" width="${outBar}" height="28" rx="6" fill="color-mix(in oklch, var(--sf-2) 30%, transparent)" stroke="var(--sf-2)"/>
      <rect x="${14 + outBar + 4}" y="34" width="${Math.max(10, lostBar - 4)}" height="28" rx="6" fill="color-mix(in oklch, var(--sf-6) 22%, transparent)" stroke="var(--sf-6)" stroke-dasharray="4 3"/>
      <text class="sf-mono sf-text" x="${14 + outBar / 2}" y="52" text-anchor="middle">64 kept dims</text>
      <text class="sf-mono sf-text" x="${14 + outBar + 4 + lostBar / 2}" y="52" text-anchor="middle">106 collapsed (nullspace)</text>
      <text class="sf-text-strong" x="14" y="96">Output block_delta: 64 numbers per row</text>
      <rect x="14" y="106" width="${outBar}" height="28" rx="6" fill="color-mix(in oklch, var(--sf-4) 26%, transparent)" stroke="var(--sf-4)"/>
      <text class="sf-mono sf-text" x="${14 + outBar / 2}" y="124" text-anchor="middle">64 output values</text>
      <text class="sf-mono sf-text-muted" x="14" y="160">Toy 3→1 slice: a=[${inSample.map((v) => v.toFixed(1)).join(', ')}]  →  W·a = ${invariantOut.toFixed(2)} (unchanged!)</text>
    </svg>`;
    stats.innerHTML = `
      <div class="sf-stat"><dt>SCEN-001 shrink</dt><dd>170 → 64</dd><span class="n">106 dimensions discarded</span></div>
      <div class="sf-stat"><dt>Network 1 shrink</dt><dd>1,376 → 512</dd><span class="n">864 dimensions discarded</span></div>
      <div class="sf-stat"><dt>Network 2 shrink</dt><dd>2,048 → 768</dd><span class="n">1,280 dimensions discarded</span></div>`;
    note.innerHTML = level === 'expert'
      ? 'A D × F matrix with D < F has rank at most D, so its nullspace has dimension at least F − D. Adding any nullspace vector to a_l leaves block_delta identical.'
      : 'Move the slider: the input list changes wildly while the output stays locked at 2.00. Squeezing 170 numbers into 64 throws away 106 directions that can never be guessed back.';
  }

  function renderBf16() {
    controls.innerHTML = '<p class="sf-note">Click any of the 15 dashed bits below (bit 15 stays 0 so round-to-nearest-even keeps BF16 1.0) — about 65,536 FP32 bit patterns collapse onto each normal BF16 value (65,537 for even normal values like 1.0, 65,535 for odd values, and fewer at zero and special values).</p>';
    const upperBits = 0x3f80; // 1.0 in BF16 (sign=0, exp=127, frac=0000000)
    const fp32Bits = ((upperBits << 16) | (lowBits & 0x7fff)) >>> 0; // keep bit 15 = 0 so RNE stays 0x3f80!
    const view = new DataView(new ArrayBuffer(4));
    view.setUint32(0, fp32Bits, false);
    const fp32Val = view.getFloat32(0, false);

    const bitsHtml = [];
    for (let bit = 31; bit >= 0; bit -= 1) {
      const bitVal = (fp32Bits >>> bit) & 1;
      const cls = bit === 31 ? 'is-sign' : bit >= 23 ? 'is-exp' : bit >= 16 ? 'is-keep' : 'is-drop';
      if (bit < 15) {
        bitsHtml.push(`<button type="button" class="cf-bit ${cls}" data-bit="${bit}" aria-pressed="${bitVal === 1}" aria-label="Toggle dropped FP32 bit ${bit}">${bitVal}</button>`);
      } else {
        bitsHtml.push(`<span class="cf-bit ${cls}" title="${bit === 31 ? 'Sign' : bit >= 23 ? 'Exponent (kept)' : bit >= 16 ? 'BF16 fraction (kept)' : 'Tie bit (kept 0 so RNE stays 1.0)'}">${bitVal}</span>`);
      }
    }
    plot.innerHTML = `<div class="cf-box"><div class="cf-box-title">FP32 bits (1 sign + 8 exponent + 7 kept fraction + 16 dropped fraction)</div><div class="cf-bits">${bitsHtml.join('')}</div></div>`;
    plot.querySelectorAll('[data-bit]').forEach((button) => {
      button.addEventListener('click', () => {
        const bit = Number(button.dataset.bit);
        lowBits ^= (1 << bit);
        draw();
      });
    });
    stats.innerHTML = `
      <div class="sf-stat"><dt>Exact FP32 value</dt><dd>${fp32Val.toFixed(7)}</dd><span class="n">0x${fp32Bits.toString(16).padStart(8, '0')}</span></div>
      <div class="sf-stat"><dt>Stored BF16 value</dt><dd>1.0000000</dd><span class="n">0x3f80 (identical for all flips)</span></div>
      <div class="sf-stat"><dt>Collapsed patterns</dt><dd>~65,536 (~2¹⁶)</dd><span class="n">16 fraction bits dropped (ties &amp; special values vary)</span></div>`;
    note.innerHTML = level === 'expert'
      ? 'NUMERICS-001 stores BF16 outputs with 7 fraction bits instead of FP32’s 23. Dropping 16 bits collapses about 2¹⁶ FP32 bit patterns onto each normal BF16 value (exact counts vary at round-to-nearest-even ties and special values).'
      : 'Flip any dashed bit on the right: the exact FP32 number changes, yet the stored BF16 number stays 1.0 every time. Once those 16 bits are dropped, they cannot be rebuilt.';
  }

  function draw() {
    stage.querySelectorAll('[data-tab]').forEach((button) => {
      const on = button.dataset.tab === active;
      button.setAttribute('aria-selected', String(on));
      button.setAttribute('aria-pressed', String(on));
    });
    const width = Math.max(300, Math.round(plot.clientWidth || 700));
    if (active === 'rmsnorm') renderRmsNorm(width);
    else if (active === 'silu') renderSilu(width);
    else if (active === 'down') renderDown(width);
    else renderBf16();
  }

  stage.querySelectorAll('[data-tab]').forEach((button) => {
    button.addEventListener('click', () => { active = button.dataset.tab; draw(); });
  });
  ctx.onLevelChange?.((next) => { level = next; draw(); });
  let lastW = 0;
  new ResizeObserver(([entry]) => {
    const nextW = Math.round(entry.contentRect.width);
    if (lastW && Math.abs(nextW - lastW) > 8) requestAnimationFrame(draw);
    lastW = nextW;
  }).observe(plot);
  draw();
}
