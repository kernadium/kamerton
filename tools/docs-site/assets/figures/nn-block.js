// nn-block: one residual SwiGLU block, step by step, with the reference implementation's real FP32 values
// for the tiny network on the film story's two evenings (width 2). An evening switch; hover/focus a node for
// its values. Simple shows names, Expert the standard symbols. Every number comes from nn-data.js or is
// computed here from it.
import data from './nn-data.js';
import { ensureStyle, svgEl, htmlEl, fmt, vec, short, cap, digitsFor, round, defineRoles, node, edge, flow, hoverLayer, stepper } from './nn-common.js';

const STEPS = ['Residual stream in', 'RMSNorm', 'Up and gate projections', 'SwiGLU', 'Down projection', 'Residual add'];

export default function mount(stage, ctx) {
  ensureStyle();
  stage.classList.add('nnf');
  stage.innerHTML = '';
  const mode = 'fp32';
  const evenings = data.train.story.rows; // ['evening 1', 'evening 2']
  let row = 0;
  const F0 = data.forward[mode];
  const Bn = F0.residual_stream.length, D = F0.residual_stream[0].length, Fw = F0.up_projection[0].length;
  const scale0 = data.train.init['blocks.00000000.normalization_scale'];
  const W = 600, H = 780, NH = 88, CW = 200, SW = 190, cx0 = 230, UX = 120, GX = 350;
  const Y = [16, 148, 280, 412, 544, 676];
  const expert = () => ctx.level === 'expert';

  // Evening switch
  const bar = htmlEl('div', { class: 'nnf-presets', role: 'group', 'aria-label': 'Which evening to follow' });
  const chips = evenings.map((name, i) => {
    const b = htmlEl('button', { type: 'button', class: 'nnf-chip', 'aria-pressed': i === row ? 'true' : 'false', text: cap(name) });
    b.addEventListener('click', () => { row = i; chips.forEach((c, j) => c.setAttribute('aria-pressed', j === row ? 'true' : 'false')); paint(current); });
    bar.append(b);
    return b;
  });
  stage.append(bar);

  const wrap = htmlEl('div', { style: 'position:relative' });
  stage.append(wrap);
  const svg = svgEl('svg', { class: 'nnf-svg nnf-svg-narrow', viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': 'Data flow through one block: running values (residual stream), RMSNorm, up and gate projections, SwiGLU, down projection and residual add, with real values for one evening.' });
  wrap.append(svg);
  const fills = defineRoles(svg, ['act', 'w', 'mix']);
  const edgeLayer = svgEl('g', {}, svg);
  const particleLayer = svgEl('g', {}, svg);
  const nodeLayer = svgEl('g', {}, svg);

  // Node titles and sub-labels: [Simple, Expert].
  const NAMES = {
    h: [['Running values', 'one evening shown'], ['Residual h', `shape [${Bn} × ${D}], row shown`]],
    n: [['Evened out', '× learned scale'], ['RMSNorm n', '× scale s']],
    u: [['Up values', '× up rows'], ['Up u', `× W_up [${Fw} × ${D}]`]],
    g: [['Gate values', '× gate rows'], ['Gate g', `× W_gate [${Fw} × ${D}]`]],
    a: [['Neuron outputs', 'up × gate multiplier'], ['SwiGLU a', 'u ⊙ SiLU(g)']],
    d: [['Correction', '× down weights'], ['Down δ', `× W_down [${D} × ${Fw}]`]],
    o: [['New running values', 'running values + correction'], ['Next h′', 'h + δ']],
  };
  const n = {};
  const mk = (k, x, y, w, role, subRole) => { n[k] = node(nodeLayer, { x, y, w, h: NH, role, title: NAMES[k][0][0], lines: [''], sub: NAMES[k][0][1], subRole, fills }); };
  mk('h', cx0, Y[0], CW, 'act');
  mk('n', cx0, Y[1], CW, 'act', 'w');
  mk('u', UX, Y[2], SW, 'act', 'w');
  mk('g', GX, Y[2], SW, 'act', 'w');
  mk('a', cx0, Y[3], CW, 'mix');
  mk('d', cx0, Y[4], CW, 'act', 'w');
  mk('o', cx0, Y[5], CW, 'act');
  const vc = (x1, y1, x2, y2) => { const dy = Math.max(14, (y2 - y1) * 0.55); return `M${x1},${y1} C${x1},${y1 + dy} ${x2},${y2 - dy} ${x2},${y2}`; };
  const B = (k) => n[k].y + NH, T = (k) => n[k].y - 2, CX = cx0 + CW / 2;
  const e = {
    hn: edge(edgeLayer, vc(CX, B('h'), CX, T('n')), 'act'),
    nu: edge(edgeLayer, vc(CX - 40, B('n'), UX + SW / 2, T('u')), 'act'),
    ng: edge(edgeLayer, vc(CX + 40, B('n'), GX + SW / 2, T('g')), 'act'),
    ua: edge(edgeLayer, vc(UX + SW / 2, B('u'), CX - 40, T('a')), 'act'),
    ga: edge(edgeLayer, vc(GX + SW / 2, B('g'), CX + 40, T('a')), 'mix', { label: 'SiLU', labelDy: 4 }),
    ad: edge(edgeLayer, vc(CX, B('a'), CX, T('d')), 'mix'),
    do: edge(edgeLayer, vc(CX, B('d'), CX, T('o')), 'act', { label: '+ h', labelDy: 4 }),
    skip: edge(edgeLayer, `M${cx0},${Y[0] + NH / 2} C0,${Y[0] + NH / 2} 0,${Y[5] + NH / 2} ${cx0 - 2},${Y[5] + NH / 2}`, 'act', { dashed: true }),
  };
  e.ga.text.setAttribute('x', Number(e.ga.text.getAttribute('x')) + 30);
  e.do.text.setAttribute('x', Number(e.do.text.getAttribute('x')) + 22);
  const skl = svgEl('text', { class: 'nnf-edge-label', x: 66, y: Y[3] - 18 }, e.skip.g);

  const labels = () => {
    const x = expert() ? 1 : 0;
    for (const [k, nd] of Object.entries(n)) {
      const [title, sub] = NAMES[k][x];
      nd.g.querySelector('.nnf-title').textContent = title;
      nd.g.setAttribute('aria-label', title);
      nd.subEl.textContent = sub;
    }
    e.ga.text.textContent = x ? 'SiLU' : 'gate multiplier';
    e.do.text.textContent = x ? '+ h' : '+ shortcut';
    skl.textContent = x ? 'residual: h skips the block' : 'shortcut: skips the block';
  };

  const legend = htmlEl('ul', { class: 'nnf-legend', 'aria-label': 'Legend' });
  for (const [role, text] of [['act', 'Running values (residual stream) and activations'], ['mix', 'Gated hidden neurons (SwiGLU)'], ['w', 'Weights (square swatch on each node that has them)']]) {
    const li = htmlEl('li', { class: `nnf-role-${role}` }, htmlEl('i'), document.createTextNode(text));
    legend.append(li);
  }
  stage.append(legend);
  const detail = htmlEl('div', { class: 'nnf-detail', 'aria-live': 'polite' });
  stage.append(detail);

  const order = [['h'], ['n'], ['u', 'g'], ['a'], ['d'], ['o']];
  const edgesFor = [[], ['hn'], ['nu', 'ng'], ['ua', 'ga'], ['ad'], ['do', 'skip']];
  let current = 0, stopFlow = () => {};

  const tips = () => {
    const f = data.forward[mode], ev = evenings[row];
    if (expert()) {
      n.h.g.__tip = `Residual stream h, ${ev} (batch row ${row + 1})\n${vec(f.residual_stream[row], 6)}\nshape [B × D] = [${Bn} × ${D}]`;
      n.n.g.__tip = `Normalized n = h · s / rms(h)\n1/rms = ${fmt(f.inverse_root_mean_square[row], 6)}\n${vec(f.normalized[row], 6)}`;
      n.u.g.__tip = `Up projection u = n W_upᵀ\n${vec(f.up_projection[row], 6)}`;
      n.g.g.__tip = `Gate projection g = n W_gateᵀ\n${vec(f.gate_projection[row], 6)}\nSiLU(g) = ${vec(f.silu_gate[row], 4)} (not stored)`;
      n.a.g.__tip = `Gated activation a = u ⊙ SiLU(g)\n${vec(f.gated_activation[row], 6)}\none store (compound operation)`;
      n.d.g.__tip = `Block delta δ = a W_downᵀ\n${vec(f.block_delta[row], 6)}`;
      n.o.g.__tip = `Next residual h′ = h + δ\n${vec(f.next_residual_stream[row], 6)}`;
    } else {
      n.h.g.__tip = `Running values, ${ev}\n${vec(f.residual_stream[row], 6)}`;
      n.n.g.__tip = `Evened out (RMSNorm)\nmultiplied by ${fmt(f.inverse_root_mean_square[row], 6)}\n${vec(f.normalized[row], 6)}`;
      n.u.g.__tip = `Up values of the two hidden neurons\n${vec(f.up_projection[row], 6)}`;
      n.g.g.__tip = `Gate values of the two hidden neurons\n${vec(f.gate_projection[row], 6)}\ngate multipliers ${vec(f.silu_gate[row], 4)}`;
      n.a.g.__tip = `Neuron outputs: up value × gate multiplier\n${vec(f.gated_activation[row], 6)}`;
      n.d.g.__tip = `Correction (down weights recombine the outputs)\n${vec(f.block_delta[row], 6)}`;
      n.o.g.__tip = `New running values: running values + correction\n${vec(f.next_residual_stream[row], 6)}`;
    }
  };

  const text = (i) => {
    const f = data.forward[mode], ev = evenings[row];
    const h = f.residual_stream[row], nn = f.normalized[row], u = f.up_projection[row], g = f.gate_projection[row];
    const s = f.silu_gate[row], a = f.gated_activation[row], d = f.block_delta[row], o = f.next_residual_stream[row];
    const inv = f.inverse_root_mean_square[row];
    const wu = data.weights['block0.up_projection_weight'][0];
    const wd = data.weights['block0.down_projection_weight'][0];
    const ms = h.reduce((t, v) => t + v * v, 0) / h.length;
    // Decimals for each shown calculation, so that redoing it with the shown numbers gives the shown result.
    const kh = digitsFor((k) => h.every((v, j) => round(round(v, k) * round(inv, 3), 3) === round(nn[j], 3)), [3, 4, 5]);
    const ku = digitsFor((k) => round(round(nn[0], k) * round(wu[0], k) + round(nn[1], k) * round(wu[1], k), k) === round(u[0], k));
    const kg = digitsFor((k) => round(round(u[0], k) * round(s[0], 3), 3) === round(a[0], 3), [2, 3, 4]);
    let j = [0, 1].find((m) => round(round(h[m], 3) + round(d[m], 3), 3) === round(o[m], 3)), ka = 3;
    if (j === undefined) { j = 1; ka = digitsFor((k) => round(round(h[1], k) + round(d[1], k), k) === round(o[1], k), [4, 5]); }
    const plus = (x, y, k) => `${fmt(x, k)} ${y < 0 ? '−' : '+'} ${fmt(Math.abs(y), k)}`;
    const simple = [
      `The block receives the <strong>running values</strong> (the residual stream): two numbers for each evening. For ${ev} they are <span class="nnf-mono">${vec(h)}</span>. Everything the block computes is added back onto these.`,
      `<strong>Even out.</strong> RMSNorm multiplies both numbers, <span class="nnf-mono">${vec(h, kh)}</span>, by ${fmt(inv)}, so the average of their squares becomes about 1: <span class="nnf-mono">${vec(nn)}</span>. Signs and proportions stay the same. The shortcut keeps the original values.`,
      `<strong>Two gated hidden neurons weigh the result.</strong> Each has an up row and a gate row of weights. The first neuron's up row: ${fmt(nn[0], ku)} × ${fmt(wu[0], ku)} + ${fmt(nn[1], ku)} × ${fmt(wu[1], ku)} = ${fmt(u[0], ku)}. Its gate row does the same with other weights; the two gate values are <span class="nnf-mono">${vec(g)}</span>.`,
      `<strong>The gate sets a multiplier.</strong> SiLU turns each gate value into a multiplier: close to the gate value for large positive gates, near zero for strongly negative ones, negative whenever the gate is negative, and it can be above 1. The first neuron's gate ${fmt(g[0])} gives ${fmt(s[0])}, so its output is ${fmt(u[0], kg)} × ${fmt(s[0])} = ${fmt(a[0])}.`,
      `<strong>Recombine.</strong> Each neuron sends its output along its own down weights. Adding what arrives at each position gives the correction <span class="nnf-mono">${vec(d)}</span>.`,
      `<strong>Add.</strong> The correction is added to the running values that took the shortcut: ${plus(h[j], d[j], ka)} = ${fmt(o[j], ka)}. The next block (or the output head) receives <span class="nnf-mono">${vec(o)}</span>.`,
    ];
    const x = [
      `h ∈ ℝ<sup>B×D</sup>, B = ${Bn}, D = ${D}. ${cap(ev)} (batch row ${row + 1}): h = ${vec(h, 6)} (${mode.toUpperCase()} store of the input projection).`,
      `n = h ⊙ s / √(mean(h²) + ε), s = ${vec(scale0, 0)} at initialization. mean(h²) = ${fmt(ms, 6)}; 1/√(·) = ${fmt(inv, 6)} (a statistic cached for backward: binary64 in the reference, FP32 or binary64 in an engine); n = ${vec(nn, 6)}. The residual path keeps h unnormalized.`,
      `u = n W<sub>up</sub>ᵀ, g = n W<sub>gate</sub>ᵀ with W ∈ ℝ<sup>F×D</sup> (F = ${Fw}): hidden neuron j owns row j of each, and each output is a dot product accumulated in FP32 or wider and stored once. u = ${vec(u, 6)}, g = ${vec(g, 6)}.`,
      `a = u ⊙ g ⊙ σ(g): SwiGLU is one compound operation with one store; SiLU(g) = ${vec(s, 6)} is never stored. SiLU has the sign of g and no upper bound, so the multiplier can be negative or exceed 1. a = ${vec(a, 6)}.`,
      `δ = a W<sub>down</sub>ᵀ, W<sub>down</sub> ∈ ℝ<sup>D×F</sup>, column j holding hidden neuron j's outgoing weights: δ₁ = ${fmt(a[0], 4)}·${fmt(wd[0], 4)} + ${fmt(a[1], 4)}·${fmt(wd[1], 4)} = ${fmt(d[0], 6)}.`,
      `h′ = h + δ = ${vec(o, 6)}: one store. No trunk biases; the residual path is the identity, so ∂h′/∂h = I + ∂δ/∂h gives the gradient a direct identity term back to earlier blocks. The block's own term adds to it and can reinforce, weaken or cancel it.`,
    ];
    return (expert() ? x : simple)[i];
  };

  function paint(i) {
    current = i;
    const f = data.forward[mode];
    const vals = { h: f.residual_stream, n: f.normalized, u: f.up_projection, g: f.gate_projection, a: f.gated_activation, d: f.block_delta, o: f.next_residual_stream };
    const reached = new Set(order.slice(0, i + 1).flat());
    labels();
    for (const [k, nd] of Object.entries(n)) {
      const on = reached.has(k);
      nd.valueEls[0].textContent = on ? vec(vals[k][row], 4) : '[ ·, · ]';
      nd.g.classList.toggle('is-active', order[i].includes(k));
      nd.g.classList.toggle('is-dim', !on);
    }
    const active = new Set(edgesFor[i]);
    for (const [k, ed] of Object.entries(e)) ed.g.classList.toggle('is-active', active.has(k));
    stopFlow();
    stopFlow = flow(particleLayer, edgesFor[i].map((k) => ({ path: e[k].path, role: k === 'ga' || k === 'ad' ? 'mix' : 'act' })), { reducedMotion: ctx.reducedMotion });
    detail.innerHTML = text(i);
    tips();
  }
  function render() { paint(current); }

  hoverLayer(wrap, svg, Object.values(n));
  const st = stepper(stage, { steps: STEPS, onStep: paint, reducedMotion: ctx.reducedMotion, autoplay: true, interval: 3200, after: wrap });
  stage.tabIndex = -1;
  ctx.onLevelChange?.(() => render());
  return st;
}
