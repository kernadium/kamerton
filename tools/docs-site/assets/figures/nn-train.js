// nn-train: the training loop as a cycle (forward, loss, backward, update) with the reference
// implementation's real numbers for one step of the tiny network on the film story's two evenings.
// Every number comes from nn-data.js or is computed here from it; nothing is typed in.
import data from './nn-data.js';
import { ensureStyle, svgEl, htmlEl, fmt, vec, vecShort, short, pow10, defineRoles, node, edge, flow, hoverLayer, stepper } from './nn-common.js';

const STEPS = ['Forward', 'Loss', 'Backward', 'Update'];

export default function mount(stage, ctx) {
  ensureStyle();
  stage.classList.add('nnf');
  stage.innerHTML = '';
  const T = data.train;
  const out = T['run.fp32.output'], tgt = T['tiny.target'], loss = T['run.fp32.loss'];
  const B = out.length, O = out[0].length, BO = B * O;
  const dp = out.map((r, i) => r.map((p, j) => 2 * (p - tgt[i][j]) / BO));
  const bias0 = T.init['output_projection.bias'], bias1 = T.adamw_step1['output_projection.bias'];
  const sc0 = T.init['final_normalization.normalization_scale'], sc1 = T.adamw_step1['final_normalization.normalization_scale'];
  const gDown = T.grad['blocks.00000000.down_projection.weight'];
  const gBias = T.grad['output_projection.bias'];
  const nParams = Object.values(T.init).flat(Infinity).length, nTensors = T.parameter_names.length;
  const { learning_rate: lr, weight_decay: wd, optimizer_epsilon: eps } = T.optimizer;
  const lrS = fmt(lr, 2), wdS = short(wd), pct = short(lr * wd * 100), keep = fmt(1 - lr * wd, 3);
  const ev = T.story.rows; // ['evening 1', 'evening 2']
  const k = 1; // the evening the cycle follows: evening 2, the brilliant film
  const W = 640, H = 470, NW = 236, NH = 112;
  const P = { f: [12, 40], l: [392, 40], b: [392, 318], u: [12, 318] };

  const wrap = htmlEl('div', { style: 'position:relative' });
  stage.append(wrap);
  const svg = svgEl('svg', { class: 'nnf-svg', viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': `Training loop on the two evenings: forward pass, loss ${loss.toFixed(4)}, backward pass, AdamW update, then forward again.` });
  wrap.append(svg);
  const fills = defineRoles(svg, ['act', 'loss', 'grad', 'opt']);
  const edgeLayer = svgEl('g', {}, svg);
  const particleLayer = svgEl('g', {}, svg);
  const nodeLayer = svgEl('g', {}, svg);
  const expert = () => ctx.level === 'expert';

  const n = {
    f: node(nodeLayer, { x: P.f[0], y: P.f[1], w: NW, h: NH, role: 'act', title: 'Forward pass', lines: [`${ev[k]}: ${vec(out[k])}`, `target ${vecShort(tgt[k])}`], sub: 'input → block → output', fills }),
    l: node(nodeLayer, { x: P.l[0], y: P.l[1], w: NW, h: NH, role: 'loss', title: 'Loss', lines: [`loss = ${loss.toFixed(4)}`, `mean of ${BO} squared misses`], sub: 'mean squared error', fills }),
    b: node(nodeLayer, { x: P.b[0], y: P.b[1], w: NW, h: NH, role: 'grad', title: 'Backward pass', lines: [`${ev[k]}: ${vec(dp[k])}`, `${nParams} gradients, ${nTensors} tensors`], sub: 'from the scores back, stage by stage', fills }),
    u: node(nodeLayer, { x: P.u[0], y: P.u[1], w: NW, h: NH, role: 'opt', title: 'AdamW update', lines: [`bias ${short(bias0[0])} → ${fmt(bias1[0], 4)}`, `norm scale ${short(sc0[0])} → ${fmt(sc1[0], 4)}`], sub: `step ≈ ${lrS} each, decay ${pct} %`, fills }),
  };
  n.f.g.__tip = () => `Scores (FP32 run)\n${ev[0]} ${vec(out[0], 6)}\n${ev[1]} ${vec(out[1], 6)}\ntargets ${vecShort(tgt[0])} ${vecShort(tgt[1])}`;
  n.l.g.__tip = () => expert()
    ? `L = Σ(p − t)² / (B·O), B·O = ${BO}\n= ${loss.toFixed(7)}`
    : `loss = average of the ${BO} squared misses\n= ${loss.toFixed(7)}`;
  n.b.g.__tip = () => expert()
    ? `∂L/∂p = 2(p − t)/(B·O)\n${ev[0]} ${vec(dp[0], 4)}\n${ev[1]} ${vec(dp[1], 4)}\n∂L/∂W_down row 1 ${vec(gDown[0], 4)}`
    : `blame at the scores = 2 × miss ÷ ${BO}\n${ev[0]} ${vec(dp[0], 4)}\n${ev[1]} ${vec(dp[1], 4)}\noutput bias gradient ${vec(gBias, 4)}`;
  n.u.g.__tip = () => expert()
    ? `First step: w ← w(1 − ηλ) − η·g/(|g| + ε)\nη = ${lrS}, λ = ${wdS}\noutput bias (no decay): ${vec(bias0, 0)} → ${vec(bias1, 4)}\nfinal scale: ${vec(sc0, 0)} → ${vec(sc1, 4)}`
    : `First step: each weight shrinks a little,\nthen moves about ${lrS} against its gradient\noutput bias (no decay): ${vec(bias0, 0)} → ${vec(bias1, 4)}\nfinal normalization scale: ${vec(sc0, 0)} → ${vec(sc1, 4)}`;
  const cx = (key) => P[key][0] + NW / 2, cyv = (key) => P[key][1] + NH / 2;
  const e = {
    fl: edge(edgeLayer, `M${P.f[0] + NW},${cyv('f')} C${P.f[0] + NW + 60},${cyv('f') - 26} ${P.l[0] - 60},${cyv('l') - 26} ${P.l[0] - 2},${cyv('l')}`, 'act', { label: 'scores', labelDy: -10 }),
    lb: edge(edgeLayer, `M${cx('l') + 40},${P.l[1] + NH} C${cx('l') + 70},${P.l[1] + NH + 60} ${cx('b') + 70},${P.b[1] - 60} ${cx('b') + 40},${P.b[1] - 2}`, 'grad', { label: 'blame', labelDy: 4, labelAt: 0.5 }),
    bu: edge(edgeLayer, `M${P.b[0]},${cyv('b')} C${P.b[0] - 60},${cyv('b') + 26} ${P.u[0] + NW + 60},${cyv('u') + 26} ${P.u[0] + NW + 2},${cyv('u')}`, 'grad', { label: 'gradients', labelDy: 22 }),
    uf: edge(edgeLayer, `M${cx('u') - 40},${P.u[1]} C${cx('u') - 70},${P.u[1] - 60} ${cx('f') - 70},${P.f[1] + NH + 60} ${cx('f') - 40},${P.f[1] + NH + 2}`, 'opt', { label: 'new weights', labelDy: 4 }),
  };
  for (const key of ['lb', 'uf']) e[key].text?.setAttribute('text-anchor', key === 'lb' ? 'start' : 'end');
  e.lb.text?.setAttribute('x', Number(e.lb.text.getAttribute('x')) + 14);
  e.uf.text?.setAttribute('x', Number(e.uf.text.getAttribute('x')) - 14);

  // Labels with a symbol in Expert and a plain name in Simple.
  const labels = () => {
    const x = expert();
    e.fl.text.textContent = x ? 'predictions p' : 'scores';
    e.lb.text.textContent = x ? '∂L/∂p' : 'blame';
    e.bu.text.textContent = x ? 'weight gradients g' : 'gradients';
    n.l.valueEls[0].textContent = x ? `L = ${loss.toFixed(4)}` : `loss = ${loss.toFixed(4)}`;
    n.b.subEl.textContent = x ? '∂L/∂p, then stage by stage' : 'from the scores back, stage by stage';
  };

  // Centre: the number the loop is driving down.
  const centre = svgEl('g', { 'aria-hidden': 'true' }, svg);
  const big = svgEl('text', { class: 'nnf-big', x: W / 2, y: H / 2 + 4, 'text-anchor': 'middle' }, centre);
  const capEl = svgEl('text', { class: 'nnf-caption-text', x: W / 2, y: H / 2 + 28, 'text-anchor': 'middle' }, centre);

  const legend = htmlEl('ul', { class: 'nnf-legend', 'aria-label': 'Legend' });
  for (const [role, t] of [['act', 'Activations (forward)'], ['loss', 'Loss and target'], ['grad', 'Gradients (backward)'], ['opt', 'Optimizer update']]) {
    legend.append(htmlEl('li', { class: `nnf-role-${role}` }, htmlEl('i'), document.createTextNode(t)));
  }
  stage.append(legend);
  const detail = htmlEl('div', { class: 'nnf-detail', 'aria-live': 'polite' });
  stage.append(detail);

  const keys = ['f', 'l', 'b', 'u'];
  const edgeOf = ['fl', 'lb', 'bu', 'uf'];
  const roleOf = { fl: 'act', lb: 'grad', bu: 'grad', uf: 'opt' };
  const bigText = [`${vec(out[k], 3)}`, loss.toFixed(4), vec(dp[k], 3), `${fmt(bias1[0], 4)}`];
  const capText = () => [`scores for ${ev[k]} (target ${vecShort(tgt[k])})`, 'loss: mean squared error',
    expert() ? `∂L/∂p for ${ev[k]}` : `blame at the scores, ${ev[k]}`, `output bias after one step (was ${short(bias0[0])})`];
  let stopFlow = () => {}, current = 0;

  const text = (i) => {
    const simple = [
      `<strong>Forward.</strong> Both evenings go through the network. On ${ev[k]} I enjoyed the film ${short(tgt[k][0])} and felt only ${short(tgt[k][1])} sleepy, but the untrained network scores it <span class="nnf-mono">${vec(out[k])}</span>.`,
      `<strong>Loss.</strong> Each of the ${BO} misses (${B} evenings × ${O} scores) is squared and the squares are averaged: <strong>${loss.toFixed(4)}</strong>. Training is the job of making this number smaller.`,
      `<strong>Backward.</strong> The blame flows back. Each score's share is its miss times 2, divided by the ${BO} scores: for ${ev[k]} that is <span class="nnf-mono">${vec(dp[k])}</span>. Every one of the ${nParams} weights gets its own blame number, its gradient.`,
      `<strong>Update.</strong> AdamW nudges each weight against its blame by about the learning rate, ${lrS}, and shrinks it by ${pct} %. The output bias moves from ${short(bias0[0])} to ${fmt(bias1[0], 4)}; a normalization scale moves from ${short(sc0[0])} to ${fmt(sc1[0], 4)}. Then the loop starts again.`,
    ];
    const expertText = [
      `p = f(x; θ) with x ∈ ℝ<sup>${B}×${T['tiny.input'][0].length}</sup>, one row per evening, FP32 mode: p = ${vec(out[0], 4)}, ${vec(out[1], 4)} against t = ${vecShort(tgt[0])}, ${vecShort(tgt[1])}. Training retains the activation cache for backward.`,
      `L = Σ(p − t)² / (B·O) with B·O = ${BO}: L = ${loss.toFixed(7)} (reference backward, FP32 route).`,
      `∂L/∂p = 2(p − t)/(B·O) = (p − t)/${BO / 2}. Then, per block in reverse: split at the residual, down projection, SwiGLU split, up and gate projections, sum of the two normalized gradients, RMSNorm backward, combine. Σ<sub>evenings</sub> ∂L/∂p = ∂L/∂b<sub>out</sub> = ${vec(gBias, 4)} (reference).`,
      `Step 1 from zero moments: m̂ = g, v̂ = g², so w ← w(1 − ηλ) − η·g/(|g| + ε) ≈ ${keep}·w − ${lrS}·sign(g) for |g| ≫ ε (η = ${lrS}, λ = ${wdS}, ε = ${pow10(eps)}). The output bias has no decay: ${vec(bias0, 0)} → ${vec(bias1, 6)}.`,
    ];
    return (expert() ? expertText : simple)[i];
  };

  function paint(i) {
    current = i;
    keys.forEach((key, j) => { n[key].g.classList.toggle('is-active', j === i); n[key].g.classList.toggle('is-dim', j !== i && !ctx.reducedMotion); });
    edgeOf.forEach((key, j) => e[key].g.classList.toggle('is-active', j === i));
    stopFlow();
    stopFlow = flow(particleLayer, [{ path: e[edgeOf[i]].path, role: roleOf[edgeOf[i]] }], { reducedMotion: ctx.reducedMotion, count: 4, duration: 1600 });
    labels();
    big.textContent = bigText[i];
    capEl.textContent = capText()[i];
    detail.innerHTML = text(i);
  }
  hoverLayer(wrap, svg, Object.values(n));
  const st = stepper(stage, { steps: STEPS, onStep: paint, reducedMotion: ctx.reducedMotion, autoplay: true, interval: 3000, after: wrap });
  ctx.onLevelChange?.(() => paint(current));
  return st;
}
