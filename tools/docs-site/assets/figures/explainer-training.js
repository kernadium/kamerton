// Watch: training. "How the network learns from what happened": one training step of the tiny network on the
// two made-up evenings as a step-by-step video: a condensed forward pass, the loss, the backward pass (zooming
// into one weight's gradient), the optimizer step, thirty steps later, and the learning chapter (the same
// network trained on 400 fictional evenings: before and after maps, probes, the loss curve).
// The optimizer chapter, the race and the learning chapter are the steps exported by
// assets/explainer/optim/index.js (AdamW, the project's optimizer, plus derived comparisons) with a selector;
// without that module it shows a compact AdamW step of its own. Every number comes from
// data/explainer/trace.json (the learning chapter's from data/explainer/learning.json, which the trace carries
// at /learning) through assets/explainer/model.js.
//
// Two tracks (data/explainer/storyboard.json): Guided, the default, takes one idea per step (targets,
// misses, squares, the average; one row's product, then the sum) with full-name labels and recaps;
// Expert keeps the dense version with symbols. Words: narration.json; names and colours: glossary.json.
import { mountPlayer } from '../explainer/player.js';
import K from '../explainer/kit.js';
import { narrMs, beatAt } from '../explainer/kit.js';
import { trainingModel, n, np, nv, role, f } from '../explainer/model.js';
import { trackOf, inTrack, guideOr, storySteps, storyChapters, captionsFor, nameOf, Hud, titled, bridgesFor } from '../explainer/optim/guide.js';
import * as optimModule from '../explainer/optim/index.js';

const ROWS = [0, 1];
export const defaultOptimizer = 'adamw';
const OPT_PLACE = { origin: { x: 0, y: 1120 }, scale: 1600 / 960, chapter: 'optimizer', raceChapter: 'race', layer: 'optim' };
const GU = ['guided'], EX = ['expert'];

const BASE_CHAPTERS = [
  { id: 'fwd', title: 'Forward, with memory' },
  { id: 'loss', title: 'The loss: how wrong are we?' },
  { id: 'back', title: 'Backward: sharing out the blame' },
  { id: 'optimizer', title: 'The update' },
  { id: 'race', title: 'Thirty steps later' },
  { id: 'learning', title: 'It learns the rule by itself' },
];
// The storyboard's order for this page's own steps (kept for when the storyboard cannot load).
export const ORDER = [
  ['title', 'fwd'], ['forward', 'fwd'], ['g-memory', 'fwd', GU],
  ['g-targets', 'loss', GU], ['g-misses', 'loss', GU], ['g-square-misses', 'loss', GU], ['g-loss-average', 'loss', GU], ['loss-errors', 'loss', EX], ['loss-squares', 'loss', EX],
  ['back-dy', 'back'], ['back-flow', 'back'], ['g-grad-zoom', 'back', GU], ['g-grad-sum', 'back', GU], ['back-zoom', 'back', EX], ['back-all', 'back'], ['g-back-recap', 'back', GU],
];
export const TITLES = {
  title: 'How the network learns from what happened',
  forward: 'Forward, with memory',
  'g-memory': 'Keeping numbers for the way back',
  'g-targets': 'The answers we wanted',
  'g-misses': 'The misses',
  'loss-errors': 'How wrong are we?',
  'g-square-misses': 'Square every miss',
  'g-loss-average': 'The loss: one number',
  'loss-squares': 'Square the misses, then average',
  'back-dy': 'The blame on each output',
  'back-flow': 'Back through the network',
  'g-grad-zoom': 'Zoom in: one weight’s gradient',
  'g-grad-sum': 'Add up both evenings',
  'back-zoom': 'Zoom in: one weight’s gradient',
  'back-all': 'Every weight has its gradient',
  'g-back-recap': 'So far: every weight has a gradient',
};

// ---------- captions when the narration file is not available ----------
export function fallbackCaptions(M) {
  const L = M.loss, Y = L.pred, E = L.err, DY = L.dy, D = M.back.down;
  const exp = {
    title: `One step of the reference training run: forward, mean squared error, backward, update. Batch of ${M.cfg.batch_size} rows, ${M.cfg.parameter_count} trainable parameters.`,
    forward: `Predictions ${nv(Y[0])} and ${nv(Y[1])}; the activation cache keeps the forward values.`,
    'loss-errors': `e = y − t: ${n(E[0][0])}, ${n(E[0][1])}, ${n(E[1][0])}, ${n(E[1][1])}.`,
    'loss-squares': `L = Σ e² / (B·O) = ${n(L.sum, 7)} / ${L.count} → ${n(L.L, 8)}.`,
    'back-dy': `∂L/∂y = 2(y − t)/(B·O): ${nv(DY[0], 7)} and ${nv(DY[1], 7)}.`,
    'back-flow': `Backward order: ${M.back.order.slice(0, 4).join(' → ')} → …; output bias gradient ${nv(M.back.out.db)}.`,
    'back-zoom': `${role('w', 'W<sub>down</sub>[1, 1]')}: ${np(D.dy[0][0])} × ${np(D.x[0][0])} + ${np(D.dy[1][0])} × ${np(D.x[1][0])} = ${n(D.wPre[0][0])}.`,
    'back-all': `Every one of the ${M.cfg.parameter_count} parameters now has a gradient.`,
  };
  return Object.fromEntries(Object.keys(TITLES).map((id) => [id, { simple: exp[id] ?? TITLES[id], expert: exp[id] ?? TITLES[id] }]));
}

/** The compact AdamW chapter used when the optimizer module is not available. */
export function fallbackScript(M) {
  const A = M.adamw, d = A.detail['1']['blocks.00000000.down_projection.weight'], S = A.settings;
  const at = (x) => x[0][0];
  return [
    { id: 'opt-moments', chapter: 'optimizer', title: 'AdamW: two memories per weight',
      caption: { simple: `AdamW, the optimizer our engines use, keeps two ${role('opt', 'memories')} per weight: ${n(at(d.first_moment))} and ${f(at(d.second_moment), 6)}.`,
        expert: `m ← β₁m + (1 − β₁)g, v ← β₂v + (1 − β₂)g², β₁ = ${S.beta_one}, β₂ = ${S.beta_two}, from zero.` } },
    { id: 'opt-correct', chapter: 'optimizer', title: 'Bias correction, and a step of about the learning rate',
      caption: { simple: `Corrected: ${n(at(d.corrected_first))} and ${n(at(d.corrected_second))}; the ratio ${n(at(d.adaptive_direction))}: every weight moves by about the learning rate, ${S.learning_rate}.`,
        expert: `m̂/(√v̂ + ε) = ${f(at(d.adaptive_direction), 7)}, Δ = η · that = ${f(at(d.adaptive_delta), 7)}.` } },
    { id: 'opt-update', chapter: 'optimizer', title: 'Decay, then the step',
      caption: { simple: `The weight is multiplied by ${d.decay_multiplier}, then steps: ${n(at(d.parameter_before))} → ${n(at(d.parameter_after))}.`,
        expert: `w′ = fl32(w · fl32(1 − ηλ)) − fl32(η · direction) = ${f(at(d.parameter_after), 7)}.` } },
    { id: 'opt-loss', chapter: 'race', title: 'The loss falls',
      caption: { simple: `After this update the loss is ${n(A.loss.value[1])} instead of ${n(A.loss.value[0])}; thirty steps bring it to ${n(A.loss.value[A.loss.value.length - 1])}.`,
        expert: `AdamW loss after k steps, k = 0…${A.loss.value.length - 1}: ${n(A.loss.value[0])} → ${n(A.loss.value[A.loss.value.length - 1])}.` } },
  ];
}

// ---------- geometry ----------
const L0Y = 640, BOXH = 180;
const NODE = { in: [129, 140], ip: [356, 196], blk: [673, 320], fn: [990, 196], op: [1245, 196], out: [1472, 140] };
const BLK = { x: 513, y: L0Y - 90, w: 320, h: 180 };
const S1 = BLK.w / 1600;
const L1 = { cy: 520, bw: 210, bh: 118.125, rms: 339, proj: 603, swi: 867, down: 1131, add: 1335, hin: 120, hout: 1494 };
const DOWN2 = [L1.down - 99, L1.cy - 55.6875, 198];
const LOSS = { x: 1700, y: 165, w: 920 };
const ADAM = { x: 0, y: 1120, w: 1600 };
const camAt = (cx, cy, w) => ({ x: cx - w / 2, y: cy - (w * 9 / 16) / 2, w, h: w * 9 / 16 });
const rectCam = (r, pad = 1) => camAt(r.x + r.w / 2, r.y + r.w * 9 / 32, r.w * pad);
function downCam() {
  const [px, py, pw] = DOWN2;
  return { x: BLK.x + px * S1, y: BLK.y + py * S1, w: pw * S1, h: pw * S1 * 9 / 16 };
}
const CAMS = {
  title: { x: 0, y: 0, w: 1600, h: 900 },
  forward: camAt(800, 545, 1700),
  loss: rectCam(LOSS),
  flow: camAt(800, 630, 1560),
  down: downCam(),
  adam: rectCam(ADAM),
  // Guided: the loss panel framed higher, so the bars' labels stay above the subtitles.
  lossG: { x: 1645, y: 150, w: 1030, h: 1030 * 9 / 16 },
};
const CAM_OF = { title: 'title', forward: 'forward', 'g-memory': 'forward', 'g-targets': 'lossG', 'g-misses': 'lossG', 'loss-errors': 'loss', 'g-square-misses': 'lossG',
  'g-loss-average': 'lossG', 'loss-squares': 'loss', 'back-dy': 'loss', 'back-flow': 'flow', 'g-grad-zoom': 'down', 'g-grad-sum': 'down', 'back-zoom': 'down',
  'back-all': 'flow', 'g-back-recap': 'flow', 'opt-moments': 'adam', 'opt-correct': 'adam', 'opt-update': 'adam', 'opt-loss': 'adam' };
// Shared steps whose Guided framing differs (the subtitle band).
const CAM_OF_GUIDED = { 'back-dy': 'lossG' };
const CAM_DUR = { 'loss-errors': 1600, 'g-targets': 1600, 'back-flow': 1600, 'back-zoom': 2400, 'g-grad-zoom': 2400, 'back-all': 1800, 'opt-moments': 1800 };
const sub = (base, s) => `<tspan class="xs-math">${base}</tspan><tspan dy="0.3em" font-size="66%">${s}</tspan><tspan dy="-0.3em"> </tspan>`;
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');

// The you-are-here map and the legend (glossary keys) per step; optimizer steps by their scene.
const HUD = {
  title: null, // the player's cover is over the title frame
  forward: { at: 'all', where: 'Forward, through every box', legend: ['input', 'prediction', 'activation_cache'] },
  'g-targets': { at: ['out', 'loss'], tone: 'loss', where: 'The loss', legend: ['prediction', 'target'] },
  'g-misses': { at: ['out', 'loss'], tone: 'loss', where: 'The loss', legend: ['prediction', 'target', 'miss'] },
  'g-square-misses': { at: ['loss'], tone: 'loss', where: 'The loss', legend: ['miss', 'squared_miss'] },
  'g-loss-average': { at: ['loss'], tone: 'loss', where: 'The loss', legend: ['squared_miss', 'loss'] },
  'back-dy': { at: ['out', 'loss'], tone: 'grad', where: 'Backward · the outputs', legend: ['miss', 'output_gradient'] },
  'back-flow': { at: ['ip', 'blk', 'fn', 'op', 'out', 'loss'], tone: 'grad', where: 'Backward, box by box', legend: ['gradient', 'weight'] },
  zoom: { at: ['blk'], tone: 'grad', where: 'Block · one down weight', legend: ['gated', 'gradient', 'down_weights'] },
  'back-all': { at: ['ip', 'blk', 'fn', 'op'], tone: 'grad', where: 'Every weight has a gradient', legend: ['gradient', 'weight'] },
  opt: { at: ['ip', 'blk', 'fn', 'op'], tone: 'opt', where: 'The update', legend: ['weight', 'gradient', 'learning_rate'] },
};
const HUD_OF = { 'g-memory': 'forward', 'loss-errors': 'g-misses', 'loss-squares': 'g-loss-average', 'g-grad-zoom': 'zoom', 'g-grad-sum': 'zoom', 'back-zoom': 'zoom',
  'g-back-recap': 'back-all', 'opt-moments': 'opt', 'opt-correct': 'opt', 'opt-update': 'opt', 'opt-loss': 'opt' };
// Optimizer and race steps: what each one shows (legend), with the chapter's place on the map.
const OPT_LEGEND = {
  'adamw-gradient': ['weight', 'gradient'], 'adamw-moments': ['gradient', 'momentum', 'second_moment'], 'adamw-bias-correction': ['momentum', 'second_moment', 'bias_correction'],
  'g-adamw-ratio': ['corrected_momentum', 'gradient_size', 'step_direction'], 'adamw-step-size': ['step_direction', 'learning_rate', 'step'],
  'adamw-decay': ['weight', 'weight_decay', 'decay_factor'], 'adamw-exemptions': ['weight_decay', 'output_bias'], 'adamw-new-weights': ['weight', 'new_weight', 'loss'],
  'g-adamw-recap': ['weight', 'new_weight', 'loss'],
  'adam-same': ['weight', 'gradient'], 'adam-memories': ['momentum', 'second_moment', 'step'], 'adam-one-difference': ['weight', 'weight_decay'], 'adam-new-weights': ['new_weight'], 'g-adam-recap': ['new_weight'],
  'sgd-gradient': ['weight', 'gradient'], 'sgd-momentum': ['gradient', 'momentum_buffer'], 'sgd-step': ['momentum_buffer', 'learning_rate', 'step'], 'sgd-new-weights': ['new_weight', 'loss'], 'g-sgd-recap': ['new_weight', 'loss'],
  'muon-variant': ['muon'], 'g-muon-where': ['muon'], 'muon-momentum': ['gradient_matrix', 'momentum_matrix', 'lookahead'], 'muon-ellipse': ['lookahead', 'unit_circle', 'singular_values'],
  'muon-normalize': ['frobenius_norm', 'singular_values'], 'muon-newton-schulz-1': ['newton_schulz', 'singular_values'], 'muon-newton-schulz-all': ['singular_values', 'band', 'orthogonalized'],
  'muon-scale': ['shape_scale', 'orthogonalized'], 'muon-weights': ['weight'], 'muon-update': ['new_weight', 'orthogonalized', 'learning_rate'], 'g-muon-recap': ['orthogonalized', 'learning_rate'],
  'race-adamw': ['loss_curve', 'adamw'], 'race-all': ['loss_curve', 'adam', 'sgd', 'muon'], 'g-race-sgd': ['loss_curve', 'sgd'], 'race-tail': ['loss_curve'], 'g-race-recap': ['loss_curve'],
  'g-toy': ['weight', 'new_weight', 'loss'],
};
// The learning chapter: the whole network, trained on many fictional evenings.
const LEARN_HUD = { at: 'all', tone: 'act', where: 'It learns the rule by itself', legend: ['prediction', 'target', 'loss'] };
// Short, so the panel stays one line wide; the selector and the badges say which optimizers are comparisons.
const OPT_WHERE = { adamw: 'The update · AdamW', adam: 'The update · Adam', sgd: 'The update · SGD', muon: 'The update · Muon' };
// "So far" recaps of the Guided recap steps: a card in the middle of the stage while the scene steps back.
const RECAP = {
  'g-back-recap': () => 'every weight has a gradient: which way to move, and how strongly',
  'g-adamw-recap': (M) => `one full turn of the loop; the loss fell from ${f(M.adamw.loss.value[0], 3)} to ${f(M.adamw.loss.value[1], 3)}`,
  'g-adam-recap': () => 'Adam is AdamW without the pull towards zero',
  'g-sgd-recap': () => 'bigger gradients take bigger first steps',
  'g-muon-recap': () => 'Muon evens out how a whole table of weights is pushed',
};
function hudOf(id, name, M) {
  let h;
  if (/^(g-)?learn-/.test(id)) h = LEARN_HUD;
  else if (OPT_LEGEND[id]) {
    const race = id.startsWith('race-') || id.startsWith('g-race-');
    h = race ? { at: 'all', tone: 'loss', where: 'Loss over thirty steps', legend: OPT_LEGEND[id] }
      : { at: ['ip', 'blk', 'fn', 'op'], tone: 'opt', where: OPT_WHERE[name] ?? 'The update', legend: OPT_LEGEND[id] };
  } else h = HUD[HUD_OF[id] ?? id] ?? null;
  return h && RECAP[id] ? { ...h, recap: RECAP[id](M) } : h;
}

// ---------- scene ----------
function buildScene(ctx, M, track, guide) {
  const root = ctx.layers.main;
  root.textContent = '';
  const g0 = K.el('g', { class: 'xt', 'data-track': track }, root);
  const S = { root: g0, track };
  const L = M.loss;
  const GD = track !== 'expert';
  const T = (guided, expert) => (GD ? guided : expert);
  const nm = (k, form) => nameOf(guide, k, form);
  const hover = (el, k) => (GD ? el : titled(el, nameOf(guide, k)));

  // L0 network
  S.title = K.actor(g0, { o: 0 });
  K.el('text', { x: 800, y: 150, 'text-anchor': 'middle', class: 'xs-caps', text: 'Training' }, S.title);
  K.el('text', { x: 800, y: 228, 'text-anchor': 'middle', class: 'xs-title xt-hero', text: 'How the network learns from what happened' }, S.title);
  K.el('text', { x: 800, y: 282, 'text-anchor': 'middle', class: 'xs-lab', text: 'forward · loss · backward · update' }, S.title);
  const box = (k, role, title, subT) => K.box(g0, { x: NODE[k][0], y: L0Y, w: NODE[k][1], h: BOXH, role, title, sub: subT, titleSize: 34, subSize: 27 });
  S.b = {
    in: box('in', 'act', 'Input', T(undefined, '<tspan class="xs-math">x</tspan>')),
    ip: box('ip', 'w', 'Input', 'projection'),
    blk: box('blk', 'act', 'Block', T('even out · neurons', 'RMSNorm · SwiGLU')),
    fn: box('fn', 'act', 'Final', T('even out', 'RMSNorm')),
    op: box('op', 'w', 'Output', 'projection'),
    out: box('out', 'act', 'Output', T(undefined, '<tspan class="xs-math">y</tspan>')),
  };
  const order = ['in', 'ip', 'blk', 'fn', 'op', 'out'];
  S.a0 = order.slice(0, -1).map((k, i) => { const a = NODE[k], b = NODE[order[i + 1]]; return K.arrow(g0, { d: `M${a[0] + a[1] / 2 + 6} ${L0Y}H${b[0] - b[1] / 2 - 8}`, role: 'ink', width: 4, head: 14 }); });
  S.back = order.slice(1).map((k, i) => { const a = NODE[order[i]], b = NODE[k]; return K.arrow(g0, { d: `M${b[0] - b[1] / 2 - 6} ${L0Y + 40}H${a[0] + a[1] / 2 + 10}`, role: 'grad', width: 5, head: 15 }); });
  S.X = K.matrix(g0, { x: NODE.in[0] + 6, y: 420, rows: M.x, role: 'act', w: 104, h: 52, gap: 10, size: 23, digits: 1 });
  S.Y = K.matrix(g0, { x: NODE.out[0] - 20, y: 420, rows: L.pred, role: 'act', w: 118, h: 52, gap: 10, size: 23 });
  // Guided: the names go under the two tables (the top right belongs to the map and its recap).
  S.Xl = K.actor(g0, { x: NODE.in[0] + 6, y: GD ? 528 : 330 }); K.el('text', { 'text-anchor': 'middle', class: 'xs-lab', text: T('both evenings', 'batch x') }, S.Xl);
  S.Yl = K.actor(g0, { x: NODE.out[0] - 20, y: GD ? 528 : 330 }); K.el('text', { 'text-anchor': 'middle', class: 'xs-lab', text: T('their scores', 'prediction y') }, S.Yl);
  S.cache = K.actor(g0, { x: 673, y: 845, o: 0 });
  const ct = K.el('text', { 'text-anchor': 'middle', class: 'xs-lab xt-cache' }, S.cache); ct.textContent = T('activation cache: the numbers the way back will need', 'activation cache kept for the way back');
  S.badges = ['ip', 'blk', 'fn', 'op'].map((k) => {
    const a = K.actor(g0, { x: NODE[k][0], y: L0Y - BOXH / 2 - 30, o: 0, cls: 'xk-role-grad' });
    K.el('rect', { x: -58, y: -24, width: 116, height: 44, rx: 22, class: 'xt-badge' }, a);
    const t = K.el('text', { x: 0, y: 9, 'text-anchor': 'middle', class: 'xt-badge-t', text: T('gradient', '∂L/∂W') }, a);
    if (GD) { t.style.fontStyle = 'normal'; t.style.fontSize = '22px'; } else hover(t, 'gradient');
    return a;
  });
  S.pulses = [0, 1, 2, 3].map(() => new K.Pulse(g0, { r: 10, role: 'act' }));
  S.gpulses = [0, 1, 2, 3, 4].map(() => new K.Pulse(g0, { r: 10, role: 'grad' }));

  // Loss panel (to the right of the network)
  {
    const p = K.panel(g0, { ...LOSS, h: LOSS.w * 9 / 16 });
    const Z = { p }; S.L = Z;
    Z.g = K.actor(p.g, { o: 0 });
    K.el('rect', { x: -40, y: -40, width: 1680, height: 980, rx: 70, class: 'xt-panel' }, Z.g);
    K.grid(Z.g);
    // Guided: the formula, in words, is the panel's subtitle line (the top right belongs to the map).
    const hd = K.actor(Z.g, { o: 1 }); K.el('text', { x: 90, y: 136, class: 'xs-title', text: 'The loss' }, hd); if (!GD) K.el('text', { x: 90, y: 190, class: 'xs-lab', text: 'how wrong are we?' }, hd);
    Z.F = K.formula(Z.g, GD
      ? { x: 90, y: 180, w: 1300, h: 60, size: 34, o: 1, cls: 'xg-formula', html: `<span class="t c-loss">${esc(nm('loss'))}</span><span class="t op">=</span><span class="t">average of (</span><span class="t c-act">score</span><span class="t op">−</span><span class="t c-loss">${esc(nm('target'))}</span><span class="t">)²</span>` }
      : { x: 760, y: 128, w: 820, h: 96, size: 44, o: 1, html: `<span class="t"><var class="c-loss">L</var></span><span class="t op">=</span><span class="t">mean((<var class="c-act">y</var></span><span class="t op">−</span><span class="t"><var>t</var>)<sup>2</sup>)</span>` });
    Z.Y = K.matrix(Z.g, { x: 330, y: 380, rows: L.pred, role: 'act', w: 180, h: 70, gap: 12, size: 30, o: 1 });
    Z.T = K.matrix(Z.g, { x: 330, y: 640, rows: L.target, role: 'loss', w: 180, h: 70, gap: 12, size: 30, digits: 1, o: 1 });
    if (GD) {
      const yl = K.actor(Z.g, { x: 330, y: 284, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name', text: 'scores' }, yl);
      const tl_ = K.actor(Z.g, { x: 330, y: 544, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name', text: nm('target', 'plural') }, tl_);
    } else {
      const yl = K.actor(Z.g, { x: 108, y: 395, o: 1 }); hover(K.el('text', { 'text-anchor': 'middle', class: 'xt-vlabel', text: 'y' }, yl), 'prediction');
      const tl_ = K.actor(Z.g, { x: 108, y: 655, o: 1 }); hover(K.el('text', { 'text-anchor': 'middle', class: 'xt-vlabel', text: 't' }, tl_), 'target');
    }
    const e = [L.err[0][0], L.err[0][1], L.err[1][0], L.err[1][1]];
    const big = Math.max(...e.map(Math.abs));
    const sumE = e.reduce((a, v) => a + Math.abs(v), 0);
    Z.BX = [700, 830, 960, 1090]; Z.BY = 500; Z.BW = 64;
    Z.KS = Math.min(205, 236 / big, (900 - 3 * 22) / sumE);
    const dy = [L.dy[0][0], L.dy[0][1], L.dy[1][0], L.dy[1][1]];
    const sq = [L.sq[0][0], L.sq[0][1], L.sq[1][0], L.sq[1][1]];
    Z.e = e; Z.dy = dy;
    const barD = (v, i, k = 1) => { const h = Math.abs(v) * Z.KS * k; return v >= 0 ? K.rrect(Z.BX[i] - Z.BW / 2, Z.BY - h, Z.BW, h, 8) : K.rrect(Z.BX[i] - Z.BW / 2, Z.BY, Z.BW, h, 8); };
    Z.barD = barD;
    // squares laid side by side, bottom aligned
    let x = 640;
    Z.sqD = e.map((v) => { const s = Math.abs(v) * Z.KS; const d = K.rrect(x, 800 - s, s, s, 8); x += s + 22; return d; });
    const ms = Math.sqrt(L.L) * Z.KS;
    Z.meanD = K.rrect(1390 - ms / 2, 800 - ms, ms, ms, 8);
    Z.meanT = K.el('path', { d: Z.meanD, class: 'xt-hidden' }, Z.g);
    Z.axis = K.actor(Z.g, { o: 1 }); K.el('path', { d: `M630 ${Z.BY}H1150`, class: 'xs-axis' }, Z.axis);
    Z.barsG = K.actor(Z.g, { o: 1, cls: 'xk-role-loss' });
    Z.bars = e.map((v, i) => K.shape(Z.barsG, barD(v, i), 'xs-bar'));
    Z.barLab = e.map((v, i) => { const a = K.actor(Z.g, { x: Z.BX[i], y: v >= 0 ? Z.BY - Math.abs(v) * Z.KS - 18 : Z.BY + Math.abs(v) * Z.KS + 42, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xt-val', text: f(v) }, a); return a; });
    if (GD) { Z.barsHead = K.actor(Z.g, { x: 895, y: 300, o: 0 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: `${nm('miss', 'plural')}: score − ${nm('target')}` }, Z.barsHead); }
    Z.sqG = K.actor(Z.g, { o: 0, cls: 'xk-role-loss' });
    Z.sqs = e.map((v, i) => K.shape(Z.sqG, barD(v, i), 'xs-area'));
    Z.sqLab = sq.map((v, i) => { const b = Z.sqD[i].match(/M([\d.-]+) ([\d.-]+)/); const s = Math.abs(e[i]) * Z.KS; const a = K.actor(Z.g, { x: +b[1] - 8 + s / 2 + 8, y: 800 - s - 18, o: 0 }); K.el('text', { 'text-anchor': 'middle', class: 'xt-val', text: f(v) }, a); return a; });
    Z.Lval = K.actor(Z.g, { x: 1390, y: 800 - ms - 40, o: 0 });
    const lv = K.el('text', { 'text-anchor': 'middle', class: 'xt-big' }, Z.Lval); lv.innerHTML = `<tspan class="xt-big-l">${GD ? esc(nm('loss')) : 'L'}</tspan> = ${f(L.L)}`;
    Z.gradG = K.actor(Z.g, { o: 0, cls: 'xk-role-grad' });
    Z.gbars = dy.map((v, i) => K.shape(Z.gradG, barD(e[i], i), 'xs-bar'));
    Z.gLab = dy.map((v, i) => { const a = K.actor(Z.g, { x: Z.BX[i], y: v >= 0 ? Z.BY - Math.abs(v) * Z.KS - 18 : Z.BY + Math.abs(v) * Z.KS + 42, o: 0, cls: 'xk-role-grad' }); K.el('text', { 'text-anchor': 'middle', class: 'xt-val xt-gval', text: f(v) }, a); return a; });
    Z.gHead = K.actor(Z.g, { x: 890, y: 330, o: 0 });
    const gh = K.el('text', { 'text-anchor': 'middle', class: 'xt-ghead' }, Z.gHead);
    gh.innerHTML = GD ? 'blame = 2 × miss ÷ 4' : '∂<tspan class="xs-math">L</tspan>/∂<tspan class="xs-math">y</tspan> = 2(<tspan class="xs-math">y</tspan> − <tspan class="xs-math">t</tspan>) / 4';
  }

  // Block L1 (inside the block box) and the gradient zoom panel in the Down box
  {
    const p1 = K.panel(g0, BLK);
    S.l1 = K.actor(p1.g, { o: 0 });
    K.el('rect', { x: 0, y: 0, width: 1600, height: 900, rx: 130, class: 'xt-l1bg' }, S.l1);
    K.grid(S.l1);
    const b1 = (k, role, title) => K.box(S.l1, { x: L1[k], y: L1.cy, w: L1.bw, h: L1.bh, r: 20, role, title, titleSize: 31, o: 1 });
    S.c = GD ? { rms: b1('rms', 'act', 'Even out'), proj: b1('proj', 'w', 'Up and gate'), swi: b1('swi', 'gate', 'Gate'), down: b1('down', 'w', 'Recombine') }
      : { rms: b1('rms', 'act', 'RMSNorm'), proj: b1('proj', 'w', 'Projections'), swi: b1('swi', 'gate', 'SwiGLU'), down: b1('down', 'w', 'Down') };
    const plus = K.actor(S.l1, { x: L1.add, y: L1.cy, o: 1 }); K.el('circle', { r: 45, class: 'xt-plus' }, plus); K.el('path', { d: 'M-20 0H20M0 -20V20', class: 'xt-plus-x' }, plus);
    S.l1back = [[L1.add - 50, L1.down + L1.bw / 2 + 8], [L1.down - L1.bw / 2 - 6, L1.swi + L1.bw / 2 + 8], [L1.swi - L1.bw / 2 - 6, L1.proj + L1.bw / 2 + 8], [L1.proj - L1.bw / 2 - 6, L1.rms + L1.bw / 2 + 8]]
      .map(([x1, x2]) => K.arrow(S.l1, { d: `M${x1} ${L1.cy}H${x2}`, role: 'grad', width: 5, head: 16, o: 1 }));
    const hd = K.actor(S.l1, { o: 1 }); K.el('text', { x: 80, y: 130, class: 'xs-title', text: 'Blame flows back' }, hd);
    S.l1Head = hd;

    const pd = K.nested(p1, ...DOWN2);
    const Z = { p: pd }; S.D = Z;
    Z.g = K.actor(pd.g, { o: 0 });
    K.el('rect', { x: -60, y: -60, width: 1720, height: 1020, rx: 60, class: 'xt-l2bg' }, Z.g);
    K.grid(Z.g);
    const h2 = K.actor(Z.g, { o: 1 }); K.el('text', { x: 90, y: 136, class: 'xs-title', text: 'One weight’s gradient' }, h2); K.el('text', { x: 90, y: 190, class: 'xs-lab', text: T('blame that came back × number it saw', 'blame at the output × the input it saw') }, h2);
    const D = M.back.down;
    Z.W = K.matrix(Z.g, { x: 1300, y: 330, rows: D.W, role: 'w', w: 150, h: 62, gap: 10, size: 26, o: 1 });
    const wl = K.actor(Z.g, { x: 1300, y: 240, o: 1 }); const wt = K.el('text', { 'text-anchor': 'middle', class: GD ? 'xg-name-s' : 'xt-col' }, wl);
    if (GD) wt.textContent = nm('down_weights'); else { wt.innerHTML = sub('W', 'down'); hover(wt, 'down_weights'); }
    const cols = GD ? [[400, 'number it saw'], [700, 'blame'], [1000, 'share of blame']] : [[400, 'input a'], [700, 'blame ∂L/∂δ'], [1000, 'product']];
    const heads = K.actor(Z.g, { o: 1 });
    const up = GD ? 40 : 0; // Guided: above the subtitles
    for (const [x, t] of cols) K.el('text', { x, y: 400 - up, 'text-anchor': 'middle', class: 'xt-col', text: t }, heads);
    Z.rows = [0, 1].map((b) => {
      const y = [480, 610][b] - up;
      const a = K.actor(Z.g, { o: 1 });
      const ia = K.cell(a, { x: 400, y, w: 220, h: 92, value: D.x[b][0], size: 38, role: 'gate', o: 1 });
      K.el('text', { x: 550, y: y + 14, 'text-anchor': 'middle', class: 'xt-op', text: '×' }, a);
      const id = K.cell(a, { x: 700, y, w: 220, h: 92, value: D.dy[b][0], size: 38, role: 'grad', o: 1 });
      K.el('text', { x: 850, y: y + 14, 'text-anchor': 'middle', class: 'xt-op', text: '=' }, a);
      const pr = K.cell(a, { x: 1000, y, w: 220, h: 92, value: null, size: 38, role: 'grad', o: 1 });
      const rl = K.el('text', { x: 230, y: y + 12, 'text-anchor': 'end', class: 'xt-col' }, a); rl.textContent = `evening ${b + 1}`;
      return { a, ia, id, pr };
    });
    Z.rule = K.actor(Z.g, { o: 0 }); K.el('path', { d: `M870 ${680 - up}H1130`, class: 'xt-rule' }, Z.rule);
    Z.sum = K.cell(Z.g, { x: 1000, y: 760 - up, w: 260, h: 100, value: null, size: 44, role: 'grad', o: 0 });
    Z.sumL = K.actor(Z.g, { x: 845, y: 775 - up, o: 0 }); const sl = K.el('text', { 'text-anchor': 'end', class: 'xt-sum-l' }, Z.sumL);
    sl.innerHTML = GD ? `${esc(nm('gradient'))} =` : '∂<tspan class="xs-math">L</tspan>/∂<tspan class="xs-math">W</tspan> =';
  }

  // Compact AdamW (fallback chapter) below the network
  {
    const p = K.panel(g0, { ...ADAM, h: ADAM.w * 9 / 16 });
    const Z = { p }; S.A = Z;
    const A = M.adamw.detail['1']['blocks.00000000.down_projection.weight'];
    const at = (x) => x[0][0];
    Z.d = A;
    Z.g = K.actor(p.g, { o: 0 });
    K.el('rect', { x: -40, y: -40, width: 1680, height: 980, rx: 70, class: 'xt-panel' }, Z.g);
    K.grid(Z.g);
    const hd = K.actor(Z.g, { o: 1 }); K.el('text', { x: 90, y: 136, class: 'xs-title', text: 'AdamW, one weight' }, hd); K.el('text', { x: 90, y: 190, class: 'xs-lab', text: 'the optimizer our engines use' }, hd);
    Z.w = K.cell(Z.g, { x: 300, y: 380, w: 240, h: 96, value: at(A.parameter_before), size: 40, role: 'w', o: 1 });
    const wl = K.actor(Z.g, { x: 300, y: 300, o: 1 }); const wt = K.el('text', { 'text-anchor': 'middle', class: 'xt-col' }, wl); wt.innerHTML = GD ? 'one down weight' : `weight ${sub('W', 'down')}[1, 1]`;
    Z.gc = K.cell(Z.g, { x: 300, y: 600, w: 240, h: 96, value: at(A.gradient), size: 40, role: 'grad', o: 1 });
    const gl = K.actor(Z.g, { x: 300, y: 520, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xt-col', text: T('gradient', 'gradient g') }, gl);
    const meter = (x, label, frac0) => {
      const a = K.actor(Z.g, { x, y: 0, o: 1, cls: 'xk-role-opt' });
      K.el('rect', { x: -40, y: 300, width: 80, height: 400, rx: 16, class: 'xt-meter' }, a);
      const fill = K.shape(a, K.rrect(-40, 700 - 400 * frac0, 80, 400 * frac0, 12), 'xt-meter-fill');
      K.el('text', { x: 0, y: 270, 'text-anchor': 'middle', class: 'xt-col', text: label }, a);
      return { a, fill };
    };
    Z.mm = meter(760, T('momentum', 'm'), 0); Z.vm = meter(1000, T('squared avg.', 'v'), 0);
    Z.mv = new K.Num(Z.g, { x: 760, y: 770, value: null, digits: 4, cls: 'xt-num' });
    Z.vv = new K.Num(Z.g, { x: 1000, y: 770, value: null, digits: 6, cls: 'xt-num' });
    Z.frac = (v, full) => Math.max(0.012, Math.min(1, Math.abs(v / full)));
    Z.dir = K.actor(Z.g, { x: 1330, y: 470, o: 0 });
    const dt = K.el('text', { 'text-anchor': 'middle', class: 'xt-big' }, Z.dir); dt.innerHTML = `${f(at(A.adaptive_direction))}`;
    K.el('text', { y: 50, 'text-anchor': 'middle', class: 'xt-col', text: T('momentum ÷ size', 'm̂ / √v̂') }, Z.dir);
    // number line for decay and step
    Z.nl = K.actor(Z.g, { o: 0 });
    const w0 = at(A.parameter_before), wd = at(A.decayed_parameter), w1 = at(A.parameter_after);
    const lo = Math.min(w0, w1) - 0.004, hi = Math.max(w0, w1) + 0.004;
    const NX = (v) => 640 + (v - lo) / (hi - lo) * 880;
    Z.NX = NX;
    K.el('path', { d: `M620 520H1540`, class: 'xs-axis' }, Z.nl);
    for (const [v, t, up] of [[w0, `${f(w0)}`, true], [wd, `${f(wd)}`, false], [w1, `${f(w1)}`, true]]) {
      K.el('path', { d: `M${NX(v)} 505V535`, class: 'xs-axis' }, Z.nl);
      K.el('text', { x: NX(v), y: up ? 488 : 580, 'text-anchor': 'middle', class: 'xt-val', text: t }, Z.nl);
    }
    K.el('text', { x: w0 < 0 ? 1540 : 620, y: 470, 'text-anchor': w0 < 0 ? 'end' : 'start', class: 'xs-small', text: w0 < 0 ? 'toward 0 →' : '← toward 0' }, Z.nl);
    Z.marker = K.actor(Z.g, { x: NX(w0), y: 520, o: 0, cls: 'xk-role-w' }); K.el('circle', { r: 14, class: 'xs-dot' }, Z.marker);
    Z.decayArrow = K.arrow(Z.g, { d: `M${NX(w0)} 450C${NX(w0)} 420 ${NX(wd)} 420 ${NX(wd)} 450`, role: 'opt', width: 5, head: 14, label: '× decay', labelDy: -14, o: 0 });
    Z.stepArrow = K.arrow(Z.g, { d: `M${NX(wd)} 600C${NX(wd)} 660 ${NX(w1)} 660 ${NX(w1)} 600`, role: 'opt', width: 5, head: 16, label: `step ${f(-at(A.adaptive_delta))}`, labelAt: 0.5, labelDy: 48, o: 0 });
    // loss curve (AdamW, real)
    const Lv = M.adamw.loss.value;
    Z.curveG = K.actor(Z.g, { o: 0 });
    const CX = (k) => 660 + k / (Lv.length - 1) * 860, CY = (v) => 820 - v / Lv[0] * 560;
    K.el('path', { d: `M650 820H1530M650 820V240`, class: 'xs-axis' }, Z.curveG);
    Z.curve = K.el('path', { d: Lv.map((v, k) => `${k ? 'L' : 'M'}${CX(k).toFixed(1)} ${CY(v).toFixed(1)}`).join(''), class: 'xt-curve' }, Z.curveG);
    Z.curve.dataset.draw0 = '0';
    K.el('text', { x: 660, y: 870, class: 'xs-small', text: 'step 0' }, Z.curveG);
    K.el('text', { x: 1520, y: 870, 'text-anchor': 'end', class: 'xs-small', text: `step ${Lv.length - 1}` }, Z.curveG);
    K.el('text', { x: CX(0) + 16, y: CY(Lv[0]) + 10, class: 'xt-val', text: `${T('loss', 'L')} = ${f(Lv[0])}` }, Z.curveG);
    K.el('text', { x: CX(Lv.length - 1), y: CY(Lv[Lv.length - 1]) - 24, 'text-anchor': 'end', class: 'xt-val', text: f(Lv[Lv.length - 1]) }, Z.curveG);
  }
  K.resetTree(g0);
  return S;
}

function resetScene(S) {
  K.resetTree(S.root);
  S.L.sqs.forEach((p) => { p.style.opacity = ''; });
}
const show = (...gs) => gs.forEach((g) => g && K.pose(g, { o: 1 }));
const hideA = (...gs) => gs.forEach((g) => g && K.pose(g, { o: 0 }));
const L0all = (S) => [...Object.values(S.b), ...S.a0];
const zeroBar = (Z, i) => K.rrect(Z.BX[i] - Z.BW / 2, Z.BY - 0.5, Z.BW, 1, 0.5);

// ---------- states (cumulative over the track's own sequence) ----------
const ENTER = {
  title(S) { show(S.title, ...L0all(S)); },
  forward(S) { hideA(S.title); show(S.X, S.Xl, S.Y, S.Yl); if (S.track === 'expert') show(S.cache); },
  'g-memory'(S) { show(S.cache); },
  'g-targets'(S) {
    const Z = S.L;
    hideA(S.cache); show(Z.g);
    hideA(Z.barsG, ...Z.barLab); K.pose(Z.axis, { o: 0 });
    Z.bars.forEach((p, i) => K.setShape(p, zeroBar(Z, i)));
  },
  'g-misses'(S) { const Z = S.L; show(Z.barsG, ...Z.barLab, Z.axis, Z.barsHead); Z.bars.forEach((p, i) => K.setShape(p, Z.barD(Z.e[i], i))); },
  'loss-errors'(S) { hideA(S.cache); show(S.L.g); },
  'g-square-misses'(S) {
    const Z = S.L;
    hideA(Z.barsG, ...Z.barLab, Z.barsHead); K.pose(Z.axis, { o: 0 }); show(Z.sqG, ...Z.sqLab);
    Z.sqs.forEach((p, i) => K.setShape(p, Z.sqD[i]));
  },
  'g-loss-average'(S) { hideA(...S.L.sqLab); ENTER['loss-squares'](S); },
  'loss-squares'(S) {
    const Z = S.L;
    hideA(Z.barsG, ...Z.barLab); K.pose(Z.axis, { o: 0 }); show(Z.sqG, Z.Lval);
    Z.sqs.forEach((p) => { K.setShape(p, Z.meanD); });
    Z.sqs.slice(1).forEach((p) => { p.style.opacity = '0'; });
  },
  'back-dy'(S) {
    const Z = S.L;
    hideA(Z.sqG, Z.Lval); show(Z.axis, Z.gradG, ...Z.gLab, Z.gHead);
    Z.gbars.forEach((p, i) => K.setShape(p, Z.barD(Z.dy[i], i)));
  },
  'back-flow'(S) { hideA(S.L.g, S.Y, S.Yl, S.X, S.Xl); show(...S.back.map((a) => a.g)); show(S.badges[3], S.badges[2]); },
  'g-grad-zoom'(S, M) {
    show(S.l1, S.D.g); for (const c of Object.values(S.c)) K.pose(c.face, { o: 0 }); K.pose(S.l1Head, { o: 0 }); K.pose(S.b.blk.face, { o: 0 });
    S.D.rows[0].pr.num.set(M.back.down.wTerms[0][0][0]);
    S.D.W.rows[0].cells[0].ring.style.opacity = '1';
  },
  'g-grad-sum'(S, M) { ENTER['back-zoom'](S, M); K.pose(S.b.blk.face, { o: 0 }); },
  'back-zoom'(S, M) {
    show(S.l1, S.D.g, S.D.rule, S.D.sum, S.D.sumL); for (const c of Object.values(S.c)) K.pose(c.face, { o: 0 }); K.pose(S.l1Head, { o: 0 });
    S.D.rows.forEach((r, b) => r.pr.num.set(M.back.down.wTerms[0][0][b]));
    S.D.sum.num.set(M.back.down.wPre[0][0]);
    S.D.W.rows[0].cells[0].ring.style.opacity = '1';
  },
  'back-all'(S) { hideA(S.l1, S.D.g); show(...S.badges); K.pose(S.b.blk.face, { o: 1 }); },
  'g-back-recap'() {},
  'opt-moments'(S) {
    const Z = S.A, d = Z.d, at = (x) => x[0][0];
    show(Z.g);
    K.setShape(Z.mm.fill, K.rrect(-40, 700 - 400 * Z.frac(at(d.first_moment), at(d.gradient)), 80, 400 * Z.frac(at(d.first_moment), at(d.gradient)), 12));
    K.setShape(Z.vm.fill, K.rrect(-40, 700 - 400 * Z.frac(at(d.second_moment), at(d.gradient_square)), 80, 400 * Z.frac(at(d.second_moment), at(d.gradient_square)), 12));
    Z.mv.set(at(d.first_moment)); Z.vv.set(at(d.second_moment));
  },
  'opt-correct'(S) {
    const Z = S.A, d = Z.d, at = (x) => x[0][0];
    K.setShape(Z.mm.fill, K.rrect(-40, 300, 80, 400, 12)); K.setShape(Z.vm.fill, K.rrect(-40, 300, 80, 400, 12));
    Z.mv.set(at(d.corrected_first)); Z.vv.set(at(d.corrected_second)); show(Z.dir);
  },
  'opt-update'(S) {
    const Z = S.A, d = Z.d, at = (x) => x[0][0];
    hideA(Z.mm.a, Z.vm.a, Z.mv.g, Z.vv.g, Z.dir); show(Z.nl, Z.marker, Z.decayArrow.g, Z.stepArrow.g);
    K.pose(Z.marker, { x: Z.NX(at(d.parameter_after)) }); Z.w.num.set(at(d.parameter_after));
  },
  'opt-loss'(S) { const Z = S.A; hideA(Z.nl, Z.marker, Z.decayArrow.g, Z.stepArrow.g); show(Z.curveG); K.setDrawn(Z.curve, 1); },
};

// ---------- transitions ----------
const PLAY = {
  title(tl, S) {
    K.fadeIn(tl, S.title, 0, { dur: 600, rise: 16 });
    ['in', 'ip', 'blk', 'fn', 'op', 'out'].forEach((k, i) => { K.pop(tl, S.b[k].g, 300 + i * 150, { dur: 560, stagger: 0 }); if (i < 5) K.drawArrow(tl, S.a0[i], 520 + i * 150, { dur: 420 }); });
    return tl;
  },
  forward(tl, S, ctx) {
    K.fadeOut(tl, S.title, 0, { dur: 400 });
    K.fadeIn(tl, [S.Xl, S.X], 500, { dur: 500, rise: 10 });
    S.a0.forEach((a, i) => S.pulses[i % 4].run(tl, a.path, 1000 + i * 380, { dur: 520 }));
    if (S.track === 'expert') K.fadeIn(tl, S.cache, 1900, { dur: 500 });
    K.fadeIn(tl, [S.Yl, S.Y], 2900, { dur: 500, rise: 10 });
    const dur = narrMs(ctx);
    if (S.track === 'expert' && dur > 14000) {
      const b1 = beatAt(dur, 0.42, 4800, 4800);
      const b2 = beatAt(dur, 0.72, (b1 ?? 4800) + 3400, 2200);
      if (b1 !== null) {
        K.pulse(tl, S.cache, b1, { dur: 640, k: 1.07 });
        K.ring(tl, S.b.blk, b1 + 250, { hold: 900 });
        K.ring(tl, S.b.fn, b1 + 650, { hold: 900 });
      }
      if (b2 !== null) {
        S.pulses[0].run(tl, S.a0[1].path, b2, { dur: 540 });
        S.pulses[1].run(tl, S.a0[2].path, b2 + 480, { dur: 540 });
        ['ip', 'blk', 'op'].forEach((k, i) => K.ring(tl, S.b[k], b2 + 200 + i * 360, { hold: 700 }));
        K.pulse(tl, S.cache, b2 + 1200, { dur: 600, k: 1.06 });
      }
    }
    return tl;
  },
  'g-memory'(tl, S, ctx) {
    K.fadeIn(tl, S.cache, 200, { dur: 500, rise: 8 });
    K.pulse(tl, S.cache, 750, { dur: 700, k: 1.08 });
    ['ip', 'blk', 'fn', 'op'].forEach((k, i) => K.ring(tl, S.b[k], 400 + i * 220, { hold: 900 }));
    K.pulse(tl, S.Y.g, 1500, { dur: 600, k: 1.06 });
    const dur = narrMs(ctx);
    if (dur > 14000) {
      const b1 = beatAt(dur, 0.30, 4200, 8000);
      const b2 = beatAt(dur, 0.56, (b1 ?? 4200) + 3600, 4800);
      const b3 = beatAt(dur, 0.82, (b2 ?? 8400) + 3400, 2000);
      if (b1 !== null) {
        S.X.rows.forEach((rw, r) => rw.cells.forEach((c) => K.ring(tl, c, b1 + r * 260, { hold: 800 })));
        K.ring(tl, S.b.ip, b1 + 500, { hold: 800 });
        K.ring(tl, S.b.blk, b1 + 850, { hold: 800 });
        K.pulse(tl, S.cache, b1 + 1100, { dur: 620, k: 1.07 });
      }
      if (b2 !== null) {
        S.pulses[0].run(tl, S.a0[1].path, b2, { dur: 580 });
        S.pulses[1].run(tl, S.a0[2].path, b2 + 520, { dur: 580 });
        K.ring(tl, S.b.blk, b2 + 240, { hold: 900 });
        K.ring(tl, S.b.fn, b2 + 760, { hold: 900 });
      }
      if (b3 !== null) {
        ['ip', 'blk', 'fn', 'op'].forEach((k, i) => K.ring(tl, S.b[k], b3 + i * 180, { hold: 900 }));
        K.pulse(tl, S.cache, b3 + 500, { dur: 660, k: 1.08 });
      }
    }
    return tl;
  },
  'g-targets'(tl, S) {
    K.fadeOut(tl, S.cache, 0, { dur: 300 });
    K.fadeIn(tl, S.L.g, 900, { dur: 600 });
    return tl;
  },
  'g-misses'(tl, S) {
    const Z = S.L;
    K.fadeIn(tl, [Z.axis, Z.barsHead], 200, { dur: 400 });
    tl.add(Z.barsG, { opacity: [0, 1], duration: 1, ease: 'linear' }, 300); Z.barsG._pose = { ...Z.barsG._pose, o: 1 };
    Z.bars.forEach((p, i) => K.reshape(tl, p, Z.barD(Z.e[i], i), 400 + i * 260, { dur: 800, ease: 'outCubic' }));
    K.fadeIn(tl, Z.barLab, 900, { dur: 400, stagger: 260 });
    K.pulse(tl, Z.barLab[1], 2300, { dur: 600, k: 1.25 });
    return tl;
  },
  'loss-errors'(tl, S) {
    K.fadeOut(tl, S.cache, 0, { dur: 300 });
    K.fadeIn(tl, S.L.g, 900, { dur: 600 });
    return tl;
  },
  'g-square-misses'(tl, S) {
    const Z = S.L;
    tl.add(Z.sqG, { opacity: [0, 1], duration: 1, ease: 'linear' }, 0); Z.sqG._pose = { ...Z.sqG._pose, o: 1 };
    K.fadeOut(tl, [...Z.barLab, Z.barsHead], 0, { dur: 300 });
    tl.add(Z.barsG, { opacity: [1, 0], duration: 300, ease: 'linear' }, 150); Z.barsG._pose = { ...Z.barsG._pose, o: 0 };
    Z.sqs.forEach((p, i) => K.reshape(tl, p, Z.sqD[i], 200 + i * 300, { dur: 1000 }));
    K.tween(tl, Z.axis, { o: 0 }, 900, { dur: 400 });
    K.fadeIn(tl, Z.sqLab, 1500, { dur: 400, stagger: 160 });
    return tl;
  },
  'g-loss-average'(tl, S) {
    const Z = S.L;
    K.fadeOut(tl, Z.sqLab, 0, { dur: 300 });
    Z.sqs.forEach((p) => K.morph(tl, p, Z.meanT, 300, { dur: 1300 }));
    Z.sqs.slice(1).forEach((p) => tl.add(p, { opacity: [1, 0], duration: 400, ease: 'linear' }, 1300));
    K.pop(tl, Z.Lval, 1700, { dur: 700 });
    K.pulse(tl, Z.Lval, 2600, { dur: 600, k: 1.1 });
    return tl;
  },
  'loss-squares'(tl, S) {
    const Z = S.L;
    tl.add(Z.sqG, { opacity: [0, 1], duration: 1, ease: 'linear' }, 0); Z.sqG._pose = { ...Z.sqG._pose, o: 1 };
    K.fadeOut(tl, Z.barLab, 0, { dur: 300 });
    tl.add(Z.barsG, { opacity: [1, 0], duration: 300, ease: 'linear' }, 150); Z.barsG._pose = { ...Z.barsG._pose, o: 0 };
    Z.sqs.forEach((p, i) => K.reshape(tl, p, Z.sqD[i], 200 + i * 220, { dur: 900 }));
    K.tween(tl, Z.axis, { o: 0 }, 900, { dur: 400 });
    K.fadeIn(tl, Z.sqLab, 1300, { dur: 400, stagger: 120 });
    K.fadeOut(tl, Z.sqLab, 2700, { dur: 300 });
    Z.sqs.forEach((p) => K.morph(tl, p, Z.meanT, 2900, { dur: 1200 }));
    Z.sqs.slice(1).forEach((p) => tl.add(p, { opacity: [1, 0], duration: 400, ease: 'linear' }, 3800));
    K.pop(tl, Z.Lval, 4100, { dur: 600 });
    return tl;
  },
  'back-dy'(tl, S, ctx) {
    const Z = S.L;
    K.fadeOut(tl, [Z.sqG, Z.Lval], 0, { dur: 400 });
    K.tween(tl, Z.axis, { o: 1 }, 300, { dur: 300 });
    tl.add(Z.gradG, { opacity: [0, 1], duration: 400, ease: 'linear' }, 400); Z.gradG._pose = { ...Z.gradG._pose, o: 1 };
    Z.gbars.forEach((p, i) => K.reshape(tl, p, Z.barD(Z.dy[i], i), 1000 + i * 150, { dur: 900 }));
    K.fadeIn(tl, Z.gHead, 800, { dur: 500 });
    K.fadeIn(tl, Z.gLab, 1900, { dur: 400, stagger: 120 });
    const dur = narrMs(ctx);
    const b1 = dur > 13000 ? beatAt(dur, 0.52, 4600, 2600) : null;
    if (b1 !== null) {
      K.pulse(tl, Z.gHead, b1, { dur: 600, k: 1.07 });
      K.pulse(tl, Z.gLab[1], b1 + 650, { dur: 600, k: 1.2 });
    }
    return tl;
  },
  'back-flow'(tl, S) {
    K.fadeOut(tl, S.L.g, 0, { dur: 500 });
    K.fadeOut(tl, [S.Y, S.Yl, S.X, S.Xl], 600, { dur: 400 });
    const order = [4, 3, 2, 1, 0];
    order.forEach((k, j) => {
      const t = 1300 + j * 520;
      K.drawArrow(tl, S.back[k], t, { dur: 460 });
      S.gpulses[j].run(tl, S.back[k].path, t, { dur: 520 });
    });
    K.pop(tl, S.badges[3], 1850, { dur: 480 });
    K.pop(tl, S.badges[2], 2400, { dur: 480 });
    return tl;
  },
  'g-grad-zoom'(tl, S, ctx, M) {
    const Z = S.D, D = M.back.down;
    K.tween(tl, S.b.blk.face, { o: 0 }, 100, { dur: 300 });
    K.fadeIn(tl, S.l1, 300, { dur: 500 });
    for (const c of Object.values(S.c)) K.tween(tl, c.face, { o: 0 }, 1300, { dur: 400 });
    K.tween(tl, S.l1Head, { o: 0 }, 1100, { dur: 400 });
    K.fadeIn(tl, Z.g, 1400, { dur: 500 });
    K.ring(tl, Z.W.rows[0].cells[0], 2000, { hold: null });
    const r0 = Z.rows[0];
    K.ring(tl, r0.ia, 2500, { hold: 700 }); K.ring(tl, r0.id, 2800, { hold: 700 });
    r0.pr.num.roll(tl, D.wTerms[0][0][0], 3300, { dur: 480 }); K.ring(tl, r0.pr, 3300, { hold: 900 });
    return tl;
  },
  'g-grad-sum'(tl, S, ctx, M) {
    const Z = S.D, D = M.back.down, r1 = Z.rows[1];
    r1.pr.num.roll(tl, D.wTerms[0][0][1], 400, { dur: 480 }); K.ring(tl, r1.pr, 400, { hold: 700 });
    K.fadeIn(tl, [Z.rule, Z.sumL], 1300, { dur: 400 });
    K.fadeIn(tl, Z.sum.g, 1400, { dur: 300 });
    Z.sum.num.roll(tl, D.wPre[0][0], 1600, { dur: 520 });
    K.ring(tl, Z.sum, 1700, { hold: 1000 });
    const dur = narrMs(ctx);
    if (dur > 14000) {
      const b1 = beatAt(dur, 0.44, 4400, 4400);
      const b2 = beatAt(dur, 0.72, (b1 ?? 4400) + 3200, 2000);
      if (b1 !== null) {
        K.ring(tl, Z.rows[0].pr, b1, { hold: 800 });
        K.ring(tl, Z.rows[1].pr, b1 + 550, { hold: 800 });
        K.ring(tl, Z.sum, b1 + 1100, { hold: 900 });
      }
      if (b2 !== null) {
        K.ring(tl, Z.rows[0].ia, b2, { hold: 800 });
        K.ring(tl, Z.rows[1].ia, b2 + 300, { hold: 800 });
        K.pulse(tl, Z.sum.g, b2 + 700, { dur: 600, k: 1.07 });
        K.pulse(tl, Z.W.rows[0].cells[0].g, b2 + 1100, { dur: 560, k: 1.08 });
      }
    }
    return tl;
  },
  'back-zoom'(tl, S, ctx, M) {
    const Z = S.D, D = M.back.down;
    K.fadeIn(tl, S.l1, 300, { dur: 500 });
    for (const c of Object.values(S.c)) K.tween(tl, c.face, { o: 0 }, 1300, { dur: 400 });
    K.tween(tl, S.l1Head, { o: 0 }, 1100, { dur: 400 });
    K.fadeIn(tl, Z.g, 1400, { dur: 500 });
    K.ring(tl, Z.W.rows[0].cells[0], 2000, { hold: null });
    Z.rows.forEach((r, b) => { r.pr.num.roll(tl, D.wTerms[0][0][b], 2600 + b * 700, { dur: 460 }); K.ring(tl, r.pr, 2600 + b * 700, { hold: 300 }); });
    K.fadeIn(tl, [Z.rule, Z.sumL], 4000, { dur: 400 });
    K.fadeIn(tl, Z.sum.g, 4100, { dur: 300 });
    Z.sum.num.roll(tl, D.wPre[0][0], 4300, { dur: 520 });
    K.ring(tl, Z.sum, 4400, { hold: 700 });
    return tl;
  },
  'back-all'(tl, S) {
    K.fadeOut(tl, [S.D.g], 0, { dur: 400 });
    K.fadeOut(tl, S.l1, 500, { dur: 500 });
    K.tween(tl, S.b.blk.face, { o: 1 }, 800, { dur: 400 });
    K.pop(tl, [S.badges[1], S.badges[0]], 1300, { dur: 480, stagger: 260 });
    return tl;
  },
  'g-back-recap'(tl, S) {
    S.badges.forEach((b, i) => K.pulse(tl, b, 200 + i * 220, { dur: 600, k: 1.15 }));
    return tl;
  },
  'opt-moments'(tl, S) {
    const Z = S.A, d = Z.d, at = (x) => x[0][0];
    K.fadeIn(tl, Z.g, 900, { dur: 500 });
    const fm = Z.frac(at(d.first_moment), at(d.gradient)), fv = Z.frac(at(d.second_moment), at(d.gradient_square));
    K.reshape(tl, Z.mm.fill, K.rrect(-40, 700 - 400 * fm, 80, 400 * fm, 12), 1600, { dur: 700 });
    Z.mv.roll(tl, at(d.first_moment), 1700, { dur: 420 });
    K.reshape(tl, Z.vm.fill, K.rrect(-40, 700 - 400 * fv, 80, 400 * fv, 12), 2200, { dur: 700 });
    Z.vv.roll(tl, at(d.second_moment), 2300, { dur: 420 });
    return tl;
  },
  'opt-correct'(tl, S) {
    const Z = S.A, d = Z.d, at = (x) => x[0][0];
    K.reshape(tl, Z.mm.fill, K.rrect(-40, 300, 80, 400, 12), 300, { dur: 900, ease: 'outBack(1.2)' });
    Z.mv.roll(tl, at(d.corrected_first), 500, { dur: 420 });
    K.reshape(tl, Z.vm.fill, K.rrect(-40, 300, 80, 400, 12), 700, { dur: 900, ease: 'outBack(1.2)' });
    Z.vv.roll(tl, at(d.corrected_second), 900, { dur: 420 });
    K.pop(tl, Z.dir, 1900, { dur: 600 });
    return tl;
  },
  'opt-update'(tl, S) {
    const Z = S.A, d = Z.d, at = (x) => x[0][0];
    K.fadeOut(tl, [Z.mm.a, Z.vm.a, Z.mv.g, Z.vv.g, Z.dir], 0, { dur: 400 });
    K.fadeIn(tl, Z.nl, 500, { dur: 500 });
    K.pop(tl, Z.marker, 900, { dur: 400 });
    K.drawArrow(tl, Z.decayArrow, 1400, { dur: 600 });
    K.tween(tl, Z.marker, { x: Z.NX(at(d.decayed_parameter)) }, 1500, { dur: 600 });
    Z.w.num.roll(tl, at(d.decayed_parameter), 1600, { dur: 420 });
    K.drawArrow(tl, Z.stepArrow, 2500, { dur: 700 });
    K.tween(tl, Z.marker, { x: Z.NX(at(d.parameter_after)) }, 2600, { dur: 800 });
    Z.w.num.roll(tl, at(d.parameter_after), 2900, { dur: 420 });
    return tl;
  },
  'opt-loss'(tl, S) {
    const Z = S.A;
    K.fadeOut(tl, [Z.nl, Z.marker, Z.decayArrow.g, Z.stepArrow.g], 0, { dur: 400 });
    K.fadeIn(tl, Z.curveG, 500, { dur: 300 });
    K.draw(tl, Z.curve, 700, { dur: 2200, from: 0 });
    return tl;
  },
};

/** This page's chapters: the storyboard's training chapters, then the update and the race. */
function chaptersOf(guide) {
  const base = storyChapters(guide, 'training');
  if (!base) return BASE_CHAPTERS;
  const ch = (v, id, fb) => guide?.storyboard?.videos?.[v]?.chapters?.find((c) => c.id === id) ?? fb;
  return [...base, ch('optim.adamw', 'optimizer', BASE_CHAPTERS[3]), ch('optim.race', 'race', BASE_CHAPTERS[4]), ch('learning', 'learning', BASE_CHAPTERS[5])].map((c) => ({ id: c.id, title: c.title }));
}

/**
 * Compose the video: our forward/loss/backward steps, then the optimizer chapter and the race.
 * opts: { guide, track }: track 'all' keeps both tracks' steps (each with "tracks"; the player shows the
 * current track), 'guided' or 'expert' one track; the default is the Guided track.
 */
export function buildVideo(M, trace, optim, name = defaultOptimizer, opts = {}) {
  const guide0 = guideOr(opts.guide);
  const guide = guide0 && !guide0.trace ? { ...guide0, trace } : guide0;
  const want = opts.track ?? 'guided';
  const story = storySteps(guide, 'training');
  const baseDefs = (story ?? ORDER.map(([id, chapter, tracks]) => ({ id, chapter, tracks })))
    .filter((d) => ENTER[d.id] || PLAY[d.id])
    .map((d) => ({ id: d.id, chapter: d.chapter, tracks: d.tracks ?? null, hold: d.hold_ms ?? null, key: !!d.key_result }));
  const fb = fallbackCaptions(M);
  let S = null, hud = null, ctxRef = null, bridges = null;
  const ensure = (ctx) => { const tr = trackOf(ctx); if (!S || S.track !== tr) S = buildScene(ctx, M, tr, guide); return tr; };
  // The panel of a step: its map and legend, and on the last step of a chapter the bridge to the other track.
  const hudWith = (id, tr) => { const h = hudOf(id, name, M); const b = bridges?.[tr]?.get(id); return b ? { ...(h ?? {}), bridge: b } : h; };
  let optSteps = [], raceSteps = [], learnSteps = [];
  // trackNow: the player's current track, for the optimizer scenes' per-track framing.
  const optCtx = { trace, optim: OPT_PLACE, guide, trackNow: () => trackOf(ctxRef) };
  if (optim) {
    try { optSteps = optim.optimizerSteps(name, optCtx, OPT_PLACE) || []; } catch (err) { console.error('explainer: optimizer steps failed', err); optSteps = []; }
    try { raceSteps = optim.raceSteps?.(optCtx, OPT_PLACE) || []; } catch (err) { console.error('explainer: race steps failed', err); raceSteps = []; }
    try { learnSteps = optim.learningSteps?.(optCtx) || []; } catch (err) { console.error('explainer: learning steps failed', err); learnSteps = []; }
  }
  // Our own steps (the main layer); without the optimizer module, the compact AdamW chapter joins them.
  const mainDefs = optSteps.length ? baseDefs : [...baseDefs, ...fallbackScript(M).map((s) => ({ id: s.id, chapter: s.chapter, tracks: null, fb: s }))];
  const mine = mainDefs.map((d) => ({
    id: d.id, chapter: d.chapter, title: d.fb?.title ?? TITLES[d.id] ?? d.id, narration: 'training',
    ...(d.tracks ? { tracks: d.tracks } : {}),
    ...(d.hold ? { hold: d.hold } : {}),
    ...(d.key ? { keyResult: true } : {}),
    caption: captionsFor(guide, 'training', d.id) ?? d.fb?.caption ?? fb[d.id],
    layers: ['main'], cameraDur: CAM_DUR[d.id] ?? 1100,
    get camera() { return CAMS[(trackOf(ctxRef) !== 'expert' && CAM_OF_GUIDED[d.id]) || CAM_OF[d.id]]; },
    state(ctx) {
      const tr = ensure(ctx);
      resetScene(S);
      const seq = mainDefs.filter((x) => inTrack(x, tr));
      const k = seq.indexOf(d);
      for (const x of (k < 0 ? mainDefs.slice(0, mainDefs.indexOf(d) + 1) : seq.slice(0, k + 1))) ENTER[x.id]?.(S, M);
      hud?.set(hudWith(d.id, tr), tr);
    },
    play(ctx) { const tr = ensure(ctx); const tl = K.timeline(); PLAY[d.id]?.(tl, S, ctx, M); hud?.set(hudWith(d.id, tr), tr); return tl; },
  }));
  const derived = name !== 'adamw' && name !== 'muon';
  const label = optim?.OPTIMIZERS?.find((o) => o.id === name)?.label || name;
  for (const s of optSteps) {
    s.chapter = 'optimizer';
    if (name === 'muon') {
      s.prov = 'Muon: the reference implementation’s canonical optional muon_hybrid32 variant (OPT-STATE-001)';
      s.provDerived = false;
    } else if (derived) {
      s.prov = `${label}: an educational comparison computed for this explainer, not one of our engines’ optimizers`;
      s.provDerived = true;
    } else s.prov = 'AdamW: the reference implementation’s own optimizer calls (real values)';
  }
  for (const s of raceSteps) { s.chapter = 'race'; s.prov = 'AdamW and Muon: reference runs. Adam and SGD with momentum: educational comparisons, untuned, not a ranking'; s.provDerived = true; }
  for (const s of learnSteps) { s.chapter = 'learning'; s.prov = 'The same network trained by the reference implementation on fictional evenings made from a stated rule (illustrative data)'; }
  // The HUD follows the optimizer chapter, the race and the learning chapter too.
  for (const s of [...optSteps, ...raceSteps, ...learnSteps]) {
    const st = s.state, pl = s.play;
    s.state = (ctx) => { st(ctx); hud?.set(hudWith(s.id, trackOf(ctx)), trackOf(ctx)); };
    s.play = (ctx) => { const tl = pl(ctx); hud?.set(hudWith(s.id, trackOf(ctx)), trackOf(ctx)); return tl; };
  }
  const all = [...mine, ...optSteps, ...raceSteps, ...learnSteps];
  // Each chapter's bridge comes from the storyboard video that holds it.
  const videoOf = (s) => ({ optimizer: `optim.${name}`, race: 'optim.race', learning: 'learning' }[s.chapter] ?? 'training');
  bridges = bridgesFor(guide, all, videoOf);
  const steps = want === 'all' ? all : all.filter((s) => inTrack(s, want));
  const chapters = chaptersOf(guide).filter((c) => steps.some((s) => s.chapter === c.id));
  if (!optSteps.length) { const r = chapters.find((c) => c.id === 'race'); if (r) r.title = 'The loss falls'; }
  const video = {
    id: 'training', title: 'Watch: training, step by step', chapters, steps, sequence: optSteps.length ? name : defaultOptimizer, tracks: ['guided', 'expert'],
    // The default sequence keeps #step-N links; a comparison sequence names its steps (#step-<step id>).
    // N counts the steps the player shows (the current track's).
    hashFor(i) {
      const shown = ctxRef?.player?.steps ?? steps;
      return this.sequence === defaultOptimizer ? `step-${i + 1}` : `step-${shown[i]?.id ?? steps[i].id}`;
    },
    forTrack: (track) => buildVideo(M, trace, optim, name, { ...opts, track }),
    setup(ctx) { ctxRef = ctx; ctx.trace = trace; ctx.optim = OPT_PLACE; ensure(ctx); hud = new Hud(ctx, guide, 'training'); },
    reset() { if (S) resetScene(S); },
  };
  return video;
}

/** Optimizer sequences: the step ids of each (per track), and one switch used by the selector and by deep links. */
function sequences(M, trace, optim, guide) {
  const names = optim ? (optim.OPTIMIZERS || []).map((o) => o.id) : [defaultOptimizer];
  const ids = Object.fromEntries(['guided', 'expert'].map((tr) => [tr, Object.fromEntries(names.map((n) => [n, buildVideo(M, trace, optim, n, { guide, track: tr }).steps.map((s) => s.id)]))]));
  // track: null when the player picks each track's steps itself; set by trackCompat for level-only players.
  const seq = { name: defaultOptimizer, names, ids, onChange: null, track: null };
  seq.build = (name) => buildVideo(M, trace, optim, name, { guide, track: seq.track ?? 'all' });
  seq.switchTo = (api, name, keepFirstOptim = false) => {
    if (!names.includes(name) || name === seq.name) return;
    seq.name = name;
    const v = seq.build(name);
    api.setVideo(v, keepFirstOptim ? v.steps.find((s) => s.chapter === 'optimizer')?.id : undefined);
    seq.onChange?.(name);
  };
  // #step-N names step N of the default sequence in the current track; stay in the current sequence when it shares that step.
  seq.resolveHash = ({ index, sid, pct }, api) => {
    const tr = trackOf(api.ctx);
    if (index !== null) sid = ids[tr][defaultOptimizer][index] ?? null;
    if (!sid) return false;
    if (!api.steps.some((s) => s.id === sid)) {
      const name = names.find((n) => ids[tr][n].includes(sid)) ?? names.find((n) => ids[tr === 'guided' ? 'expert' : 'guided'][n].includes(sid));
      if (!name) return false;
      seq.switchTo(api, name);
    }
    return api.seekSid(sid, pct);
  };
  return seq;
}

function selector(player, optim, seq) {
  const opts = optim.OPTIMIZERS || [{ id: 'adamw', label: 'AdamW' }];
  const wrap = K.html('div', { class: 'xp-opt', role: 'radiogroup', 'aria-label': 'Optimizer shown in the update chapter' });
  const btns = opts.map((o) => {
    const b = K.html('button', { type: 'button', role: 'radio', class: 'xp-opt-b', 'data-opt': o.id, 'aria-checked': String(o.id === defaultOptimizer),
      title: o.id === 'muon' ? 'Muon: canonical optional optimizer (OPT-STATE-001), built in the reference and .NET educational engine'
        : o.provenance === 'derived-comparison' ? `${o.label}: educational comparison, not one of our engines’ optimizers` : `${o.label}: the project’s optimizer` });
    const badge = o.id === 'muon'
      ? '<span class="xp-opt-ours">optional</span>'
      : o.provenance === 'derived-comparison'
        ? '<span class="xp-opt-cmp">comparison</span>'
        : '<span class="xp-opt-ours">ours</span>';
    b.innerHTML = `<span class="xp-opt-dot" style="--c:${o.color || 'var(--viz-1)'}"></span>${o.id === 'sgd' ? 'SGD' : o.label}${badge}`;
    return b;
  });
  const lab = K.html('span', { class: 'xp-opt-l' }, 'Optimizer');
  wrap.append(lab, ...btns);
  const paint = (focus) => btns.forEach((b) => { const on = b.dataset.opt === seq.name; b.setAttribute('aria-checked', String(on)); b.tabIndex = on ? 0 : -1; if (on && focus) b.focus(); });
  const pick = (id, focus) => { seq.switchTo(player, id, true); paint(focus); };
  seq.onChange = () => paint(false);
  paint(false);
  btns.forEach((b) => b.addEventListener('click', () => pick(b.dataset.opt)));
  wrap.addEventListener('keydown', (e) => {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!d) return;
    e.preventDefault(); e.stopPropagation();
    const i = btns.findIndex((b) => b.dataset.opt === seq.name);
    pick(btns[(i + d + btns.length) % btns.length].dataset.opt, true);
  });
  return wrap;
}

/**
 * Level-only players show every step they are given and know only the Simple/Expert level: give them
 * the current track's steps and swap them when the level changes. A player that knows tracks
 * (ctx.track) filters the steps itself, so this does nothing there.
 */
const buildOrder = (seq) => {
  const all = [];
  for (const id of [...seq.ids.guided[seq.name], ...seq.ids.expert[seq.name]]) if (!all.includes(id)) all.push(id);
  return all;
};
function trackCompat(api, seq, siteCtx) {
  if (!api?.ctx || api.ctx.track === 'guided' || api.ctx.track === 'expert') return;
  const apply = () => {
    const tr = trackOf(api.ctx);
    if (tr === seq.track) return;
    const first = seq.track === null;
    seq.track = tr;
    const v = seq.build(seq.name);
    const at = api.steps[api.index]?.id;
    const order = buildOrder(seq);
    let keep = at && v.steps.some((s) => s.id === at) ? at : undefined;
    if (at && !keep) keep = order.slice(Math.max(0, order.indexOf(at))).find((id) => v.steps.some((s) => s.id === id));
    api.setVideo(v, keep);
    // The player resolved the page's deep link against every step; resolve it again for this track.
    if (first && /^#step-/.test(location.hash)) dispatchEvent(new HashChangeEvent('hashchange'));
  };
  apply();
  siteCtx?.onLevelChange?.(() => apply());
}

export default async function mount(stage, ctx) {
  const [trace, storyboard, narration, glossary, audioManifest] = await Promise.all([
    ctx.data('explainer-trace'),
    ctx.data('explainer-storyboard'),
    ctx.data('explainer-narration'),
    ctx.data('explainer-glossary'),
    ctx.data('explainer-audio-manifest'),
  ]);
  const optim = optimModule;
  const guide = { trace, storyboard, narration, glossary };
  const M = trainingModel(trace, 'fp32');
  const seq = sequences(M, trace, optim, guide);
  const video = seq.build(defaultOptimizer);
  const player = mountPlayer(stage, video, ctx, {
    transcript: document.getElementById('xp-transcript-training'),
    trace,
    narration: { narration, glossary, manifest: audioManifest, storyboard },
    provText: `Values: reference implementation, ${M.storage} · seed ${M.seed.replace(/^0x0+/, '0x')} (provisional)`,
    resolveHash: seq.resolveHash,
    // The selector exists before the first deep link is resolved, so a link into Muon shows Muon selected.
    onReady: (api) => { if (optim) api.el.insertBefore(selector(api, optim, seq), api.el.querySelector('.xp-screen')); },
  });
  trackCompat(player, seq, ctx);
  return player;
}
