// nn-adamw: an explorable AdamW step. Presets load real starting weights of the tiny network and their
// gradients from the film story's two evenings (reference backward); sliders recompute the step live.
// Constant-gradient history for steps t > 1. Simple shows names, Expert the standard symbols.
import data from './nn-data.js';
import { ensureStyle, svgEl, htmlEl, fmt } from './nn-common.js';

export default function mount(stage, ctx) {
  ensureStyle();
  stage.classList.add('nnf');
  stage.innerHTML = '';
  const T = data.train;
  const pick = (name, idx) => idx.reduce((a, k) => a[k], T.init[name]);
  const gpick = (name, idx) => idx.reduce((a, k) => a[k], T.grad[name]);
  const npick = (name, idx) => idx.reduce((a, k) => a[k], T.adamw_step1[name]);
  // The page text compares the last two: a large and a small gradient, both moved by about the learning rate.
  const presets = [
    { id: 'bias', simple: 'Enjoyment bias', expert: 'b_out[1], enjoyment bias', name: 'output_projection.bias', idx: [0], decay: false },
    { id: 'scale', simple: 'Final scale 1', expert: 'Final norm scale [1]', name: 'final_normalization.normalization_scale', idx: [0], decay: true },
    { id: 'out', simple: 'Sleepiness weight', expert: 'W_out[2, 2]', name: 'output_projection.weight', idx: [1, 1], decay: true },
    { id: 'down', simple: 'Neuron 2 down weight', expert: 'W_down[2, 2]', name: 'blocks.00000000.down_projection.weight', idx: [1, 1], decay: true },
  ].map((p) => ({ ...p, w: pick(p.name, p.idx), g: gpick(p.name, p.idx), ref: npick(p.name, p.idx) }));
  const expert = () => ctx.level === 'expert';
  const opt = T.optimizer;
  const s = { w: presets[0].w, g: presets[0].g, lr: opt.learning_rate, wd: 0, t: 1, b1: opt.beta_one, b2: opt.beta_two, eps: opt.optimizer_epsilon, preset: presets[0] };

  // Presets
  const presetBar = htmlEl('div', { class: 'nnf-presets', role: 'group', 'aria-label': 'Real starting weights and their gradients from the two evenings' });
  const chips = presets.map((p) => {
    const b = htmlEl('button', { type: 'button', class: 'nnf-chip', 'aria-pressed': p === s.preset ? 'true' : 'false', text: p.simple });
    b.addEventListener('click', () => { s.preset = p; s.w = p.w; s.g = p.g; s.wd = p.decay ? opt.weight_decay : 0; s.t = 1; s.lr = opt.learning_rate; s.b1 = opt.beta_one; s.b2 = opt.beta_two; syncSliders(); update(); });
    presetBar.append(b);
    return b;
  });
  stage.append(presetBar);

  // Sliders
  const sliders = htmlEl('div', { class: 'nnf-sliders' });
  const defs = [
    { k: 'g', simple: 'Gradient', expert: 'Gradient g', min: -2, max: 2, step: 0.0001, role: 'grad', f: (v) => fmt(v, 4) },
    { k: 'w', simple: 'Weight', expert: 'Weight w', min: -2, max: 2, step: 0.0001, role: 'w', f: (v) => fmt(v, 4) },
    { k: 'lr', simple: 'Learning rate', expert: 'Learning rate η', min: -3, max: -1, step: 0.01, log: true, role: 'opt', f: (v) => v.toPrecision(2) },
    { k: 'wd', simple: 'Weight decay', expert: 'Weight decay λ', min: 0, max: 0.5, step: 0.01, role: 'opt', f: (v) => v.toFixed(2) },
    { k: 't', simple: 'Step number (same gradient every step)', expert: 'Step t (same g every step)', min: 1, max: 50, step: 1, role: 'opt', f: (v) => String(v) },
    { k: 'b1', simple: 'Share of momentum kept', expert: 'β₁ (momentum memory)', min: 0.5, max: 0.99, step: 0.01, role: 'opt', f: (v) => v.toFixed(2) },
    { k: 'b2', simple: 'Share of squared average kept', expert: 'β₂ (size memory)', min: 0.9, max: 0.999, step: 0.001, role: 'opt', f: (v) => v.toFixed(3) },
  ];
  const inputs = {};
  for (const d of defs) {
    const id = `nnf-adamw-${d.k}-${Math.random().toString(36).slice(2, 7)}`;
    const out = htmlEl('output', { for: id });
    const inp = htmlEl('input', { id, type: 'range', min: d.min, max: d.max, step: d.step });
    const name = htmlEl('span', { text: d.simple });
    const lab = htmlEl('label', { class: `nnf-slider nnf-role-${d.role}`, for: id }, name, out, inp);
    inp.addEventListener('input', () => { s[d.k] = d.log ? Math.pow(10, Number(inp.value)) : Number(inp.value); s.preset = null; update(); });
    inputs[d.k] = { inp, out, d, name };
    sliders.append(lab);
  }
  stage.append(sliders);
  function syncSliders() {
    for (const { inp, d } of Object.values(inputs)) inp.value = d.log ? Math.log10(s[d.k]) : s[d.k];
  }

  // SVG: number line (top) and step size versus gradient size (bottom)
  const W = 640, H = 430;
  const svg = svgEl('svg', { class: 'nnf-svg', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'AdamW step: weight before, after decay and after the gradient step; and the step size as a function of gradient size compared with plain gradient descent.' });
  stage.append(svg);
  const t1 = svgEl('text', { class: 'nnf-title', x: 0, y: 18 }, svg); t1.textContent = 'One update on the number line';
  const axisY = 110, X0 = 40, X1 = W - 40;
  const axis = svgEl('g', { class: 'nnf-axis' }, svg);
  svgEl('line', { x1: X0, x2: X1, y1: axisY, y2: axisY }, axis);
  const ticks = svgEl('g', { class: 'nnf-axis' }, svg);
  const decayArrow = svgEl('path', { class: 'nnf-curve nnf-role-opt', 'stroke-dasharray': '4 3', style: 'stroke-width: 4' }, svg);
  const gradArrow = svgEl('path', { class: 'nnf-curve nnf-role-grad', style: 'stroke-width: 4; stroke-linecap: round' }, svg);
  const gradHead = svgEl('polygon', { class: 'nnf-role-grad', style: 'fill: var(--role)' }, svg);
  const mk = (role, label, dy) => {
    const g = svgEl('g', { class: `nnf-role-${role}`, style: 'transition: transform 220ms ease-out' }, svg);
    svgEl('circle', { class: 'nnf-marker', r: 6, cy: axisY }, g);
    const t = svgEl('text', { class: 'nnf-sub', y: axisY + dy, 'text-anchor': 'middle' }, g); t.textContent = label;
    const v = svgEl('text', { class: 'nnf-value', y: axisY + dy + (dy < 0 ? -16 : 16), 'text-anchor': 'middle' }, g);
    return { g, v };
  };
  const mW = mk('w', 'before', -22), mD = mk('opt', 'after decay', 32), mN = mk('grad', 'after step', -22);

  const t2 = svgEl('text', { class: 'nnf-title', x: 0, y: 206 }, svg); t2.textContent = 'Step size versus gradient size (first step)';
  const CX0 = 70, CX1 = W - 16, CY0 = 392, CY1 = 236;
  const lx = (gAbs) => CX0 + (Math.log10(Math.max(gAbs, 1e-10)) + 10) / 11 * (CX1 - CX0);
  const chart = svgEl('g', { class: 'nnf-axis' }, svg);
  svgEl('line', { x1: CX0, x2: CX1, y1: CY0, y2: CY0 }, chart);
  for (let e = -10; e <= 1; e++) {
    const x = lx(Math.pow(10, e));
    svgEl('line', { x1: x, x2: x, y1: CY0, y2: CY0 + 4 }, chart);
    if (e % 2 === 0 || e === 1) { const t = svgEl('text', { x, y: CY0 + 18, 'text-anchor': 'middle' }, chart); t.textContent = e === 0 ? '1' : e === 1 ? '10' : `1e${e}`; }
  }
  const xl = svgEl('text', { x: CX1, y: CY0 + 34, 'text-anchor': 'end' }, chart);
  const yTop = svgEl('text', { x: CX0 - 8, y: CY1 + 4, 'text-anchor': 'end' }, chart);
  const yMid = svgEl('text', { x: CX0 - 8, y: (CY0 + CY1) / 2 + 4, 'text-anchor': 'end' }, chart);
  svgEl('line', { x1: CX0, x2: CX1, y1: (CY0 + CY1) / 2, y2: (CY0 + CY1) / 2, 'stroke-dasharray': '2 4' }, chart);
  const sgd = svgEl('path', { class: 'nnf-curve nnf-role-w', 'stroke-dasharray': '6 4' }, svg);
  const adam = svgEl('path', { class: 'nnf-curve nnf-role-opt' }, svg);
  const dot = svgEl('circle', { class: 'nnf-marker nnf-role-grad', r: 6 }, svg);
  const lA = svgEl('text', { class: 'nnf-sub', 'text-anchor': 'end' }, svg);
  const lS = svgEl('text', { class: 'nnf-sub' }, svg);

  const readout = htmlEl('div', { class: 'nnf-readout', 'aria-live': 'polite' });
  stage.append(readout);
  const note = htmlEl('div', { class: 'nnf-detail' });
  stage.append(note);

  function update() {
    const ex = expert();
    chips.forEach((c, i) => { c.setAttribute('aria-pressed', presets[i] === s.preset ? 'true' : 'false'); c.textContent = ex ? presets[i].expert : presets[i].simple; });
    for (const { out, d, name } of Object.values(inputs)) { out.textContent = d.f(s[d.k]); name.textContent = ex ? d.expert : d.simple; }
    xl.textContent = ex ? '|g| (log scale)' : 'size of the gradient (log scale)';
    lA.textContent = ex ? 'AdamW: about η for any clear gradient' : 'AdamW: about the learning rate for any clear gradient';
    lS.textContent = ex ? 'plain gradient descent: η·|g|' : 'plain gradient descent: learning rate × gradient size';
    const { w, g, lr, wd, t, b1, b2, eps } = s;
    const m = (1 - Math.pow(b1, t)) * g, v = (1 - Math.pow(b2, t)) * g * g;
    const mh = m / (1 - Math.pow(b1, t)), vh = v / (1 - Math.pow(b2, t));
    const step = lr * mh / (Math.sqrt(vh) + eps);
    const raw = lr * m / (Math.sqrt(v) + eps);
    const wDecay = w * (1 - lr * wd);
    const wNew = wDecay - step;
    // number line, zoomed around w so a 0.01 step is visible
    const span = Math.max(Math.abs(w - wNew), Math.abs(w - wDecay), lr) * 1.8;
    const x = (val) => (X0 + X1) / 2 + (val - (w + wNew) / 2) / span * ((X1 - X0) / 2);
    ticks.replaceChildren();
    const rawT = (2 * span) / 6, powT = Math.pow(10, Math.floor(Math.log10(rawT)));
    const stepT = [1, 2, 5, 10].map((k) => k * powT).find((k) => k >= rawT);
    const startT = Math.ceil(((w + wNew) / 2 - span) / stepT) * stepT;
    for (let k = 0; k < 40; k++) {
      const val = startT + k * stepT; const px = x(val);
      if (px > X1) break; if (px < X0) continue;
      svgEl('line', { x1: px, x2: px, y1: axisY - 4, y2: axisY + 4 }, ticks);
      const tt = svgEl('text', { x: px, y: axisY + 74, 'text-anchor': 'middle' }, ticks); tt.textContent = fmt(val, Math.max(0, -Math.floor(Math.log10(stepT))));
    }
    for (const [m2, val] of [[mW, w], [mD, wDecay], [mN, wNew]]) { m2.g.style.transform = `translate(${x(val)}px, 0px)`; m2.v.textContent = fmt(val, 5); }
    // Movements drawn on the axis itself: decay (dashed) then the gradient step (solid, with a head).
    decayArrow.setAttribute('d', `M${x(w)},${axisY} L${x(wDecay)},${axisY}`);
    const a0 = x(wDecay), a1 = x(wNew), dir = Math.sign(a1 - a0) || 1;
    gradArrow.setAttribute('d', `M${a0},${axisY} L${a1 - dir * 9},${axisY}`);
    gradHead.setAttribute('points', `${a1 - dir * 1},${axisY} ${a1 - dir * 11},${axisY - 6} ${a1 - dir * 11},${axisY + 6}`);
    mD.g.style.opacity = Math.abs(x(wDecay) - x(w)) < 3 ? '0' : '1';
    // chart
    const yMax = 2 * lr;
    const y = (st) => CY0 - Math.min(st, yMax) / yMax * (CY0 - CY1);
    yTop.textContent = ex ? `2η = ${(2 * lr).toPrecision(2)}` : (2 * lr).toPrecision(2); yMid.textContent = ex ? `η = ${lr.toPrecision(2)}` : lr.toPrecision(2);
    let dA = '', dS = '';
    for (let k = 0; k <= 220; k++) {
      const gAbs = Math.pow(10, -10 + 11 * k / 220);
      dA += `${k ? 'L' : 'M'}${lx(gAbs).toFixed(1)},${y(lr * gAbs / (gAbs + eps)).toFixed(1)}`;
      dS += `${k ? 'L' : 'M'}${lx(gAbs).toFixed(1)},${y(lr * gAbs).toFixed(1)}`;
    }
    adam.setAttribute('d', dA); sgd.setAttribute('d', dS);
    dot.setAttribute('cx', lx(Math.abs(g))); dot.setAttribute('cy', y(Math.abs(lr * g / (Math.abs(g) + eps))));
    lA.setAttribute('x', lx(1e-4)); lA.setAttribute('y', y(lr) - 10);
    lS.setAttribute('x', lx(0.2) - 10); lS.setAttribute('y', y(lr * 1.75) + 4); lS.setAttribute('text-anchor', 'end');
    const L = ex ? ['m (raw moment)', 'm̂ (bias-corrected)', 'v (raw)', 'v̂ (bias-corrected)', 'gradient step', 'new weight w′', 'reference w′ (step 1)']
      : ['momentum (before correction)', 'momentum (corrected)', 'squared average (before correction)', 'squared average (corrected)', 'gradient step', 'new weight', "reference implementation's new weight (step 1)"];
    const ref = s.preset ? `<div class="nnf-stat"><span>${L[6]}</span><b>${fmt(s.preset.ref, 6)}</b></div>` : '';
    readout.innerHTML = `
      <div class="nnf-stat"><span>${L[0]}</span><b>${fmt(m, 5)}</b></div>
      <div class="nnf-stat"><span>${L[1]}</span><b>${fmt(mh, 5)}</b></div>
      <div class="nnf-stat"><span>${L[2]}</span><b>${v.toExponential(3)}</b></div>
      <div class="nnf-stat"><span>${L[3]}</span><b>${vh.toExponential(3)}</b></div>
      <div class="nnf-stat"><span>${L[4]}</span><b>${fmt(-step, 5)}</b></div>
      <div class="nnf-stat"><span>${L[5]}</span><b>${fmt(wNew, 6)}</b></div>${ref}`;
    const ratio = Math.abs(raw / (step || 1));
    note.innerHTML = ctx.level === 'expert'
      ? `w′ = w(1 − ηλ) − η·m̂/(√v̂ + ε) with m̂ = m/(1 − β₁ᵗ), v̂ = v/(1 − β₂ᵗ). With a constant gradient the corrections cancel the zero start exactly; without them this step would be ${ratio.toFixed(2)}× the corrected one at t = ${t}. ${s.preset && !s.preset.decay ? 'The output bias is excluded from decay. ' : ''}Arithmetic here is binary64 with powers of β; the reference and the engines use FP32 with one rounding per operation and running FP32 products of β per update cohort, which can differ in the last bit.`
      : `The weight moves ${fmt(-step, 4)} against its gradient and ${fmt(wDecay - w, 5)} from decay. ${Math.abs(g) > 1e-6 ? 'Because AdamW divides the push by its usual size, a clear gradient of any size moves the weight by about the learning rate.' : "This gradient is tiny compared with the optimizer's safety number, so the step shrinks towards zero."} ${s.preset && !s.preset.decay ? 'The output bias is never shrunk.' : ''}`;
  }
  syncSliders();
  update();
  ctx.onLevelChange?.(() => update());
}
