// Watch: inference. "Should I watch a film tonight?" One forward pass of the tiny network on two made-up
// evenings, number by number, as a step-by-step video. The camera glides from the whole network into the
// input projection, into the block and back out. Every number shown is read from data/explainer/trace.json
// (the reference implementation, FP32) through assets/explainer/model.js; nothing is recomputed or typed in.
//
// Two tracks (data/explainer/storyboard.json): Guided, the default, builds each idea up one step at a time:
// one neuron's weighted inputs, then its sum, then the gated hidden neuron and the shortcut, then the table of
// weights that computes them all at once; full names, recaps. Expert keeps the dense version with symbols.
// Steps without "tracks" play in both. The words are data/explainer/narration.json; names, symbols and colours
// come from data/explainer/glossary.json. Neuron views draw inputs on the left and units on the right, every
// wire labelled with its weight; their regions (story.card, units.nodes, gated.nodes, down.nodes, out.nodes)
// are scene groups carrying data-region and the storyboard's focus class, so the player's camera finds them.
import { mountPlayer } from '../explainer/player.js';
import K from '../explainer/kit.js';
import { narrMs, beatAt } from '../explainer/kit.js';
import { inferenceModel, n, np, nv, role, f } from '../explainer/model.js';
import { trackOf, inTrack, guideOr, storySteps, storyChapters, storyFocus, captionsFor, nameOf, Hud, titled, bridgesFor } from '../explainer/optim/guide.js';

const ROW = 0; // the example row followed through the network: evening 1
const GU = ['guided'], EX = ['expert'];

export const CHAPTERS = [
  { id: 'intro', title: 'The question' },
  { id: 'units', title: 'Neurons: weigh and add' },
  { id: 'rms', title: 'Even out the size (RMSNorm)' },
  { id: 'gated', title: 'Gated hidden neurons (SwiGLU)' },
  { id: 'add', title: 'Recombine and add back' },
  { id: 'out', title: 'The two scores' },
];

// The storyboard's step order, kept here for when the storyboard cannot load (tests check they agree).
export const ORDER = [
  ['title', 'intro'], ['g-story', 'intro', GU], ['g-features', 'intro', GU], ['g-scores', 'intro', GU], ['g-interaction', 'intro', GU], ['story', 'intro', EX], ['input', 'intro', EX],
  ['g-units', 'units', GU], ['g-unit1', 'units', GU], ['g-unit1-sum', 'units', GU], ['g-unit2', 'units', GU], ['g-units-matrix', 'units', GU], ['units', 'units', EX],
  ['block', 'rms'], ['g-block-roads', 'rms', GU], ['rms-intro', 'rms'], ['rms-square', 'rms'], ['rms-mean', 'rms'], ['rms-root', 'rms'], ['rms-scale', 'rms'], ['g-rms-recap', 'rms', GU],
  ['g-gated', 'gated', GU], ['g-gated-up', 'gated', GU], ['g-gated-gate', 'gated', GU], ['proj-intro', 'gated', EX], ['proj-dot', 'gated', EX], ['proj-ff', 'gated', EX],
  ['silu-curve', 'gated'], ['silu-ride', 'gated'], ['g-gated-out', 'gated', GU], ['g-gated-two', 'gated', GU], ['g-gated-matrix', 'gated', GU], ['swiglu-mul', 'gated'],
  ['g-swiglu-recap', 'gated', GU],
  ['g-down', 'add', GU], ['down', 'add'], ['residual', 'add'], ['g-add-recap', 'add', GU],
  ['g-out-norm', 'out', GU], ['g-out-units', 'out', GU], ['g-out-scores', 'out', GU], ['out', 'out', EX], ['batch', 'out'], ['g-recap', 'out', GU],
];

export const TITLES = {
  title: 'Should I watch a film tonight?',
  'g-story': 'Two made-up evenings',
  'g-features': 'Two numbers go in: the input features',
  'g-scores': 'Two scores come out',
  'g-interaction': 'When tiredness depends on the film',
  story: 'The batch: two fictional evenings',
  input: 'In: the input projection',
  'g-units': 'Neurons: inputs on the left, a weight on every line',
  'g-unit1': 'One neuron weighs its inputs',
  'g-unit1-sum': 'Then it adds them up',
  'g-unit2': 'The second neuron, and the running values',
  'g-units-matrix': 'All at once: a table of weights',
  units: 'The input projection: two linear units',
  block: 'Inside the block',
  'g-block-roads': 'Two roads',
  'rms-intro': 'Even out the size',
  'rms-square': 'Square each number',
  'rms-mean': 'Average the squares',
  'rms-root': 'Take the square root',
  'rms-scale': 'Rescale the numbers',
  'g-rms-recap': 'So far: the size is evened out',
  'g-gated': 'Gated hidden neurons',
  'g-gated-up': 'The up row: weigh and add',
  'g-gated-gate': 'The gate row: weigh and add',
  'silu-curve': 'The gate multiplier: a smooth curve',
  'silu-ride': 'The gate values ride the curve',
  'g-gated-out': 'Up value times gate multiplier',
  'g-gated-two': 'The second neuron: a negative multiplier',
  'g-gated-matrix': 'All at once: two tables of weights',
  'proj-intro': 'Two neurons, an up row and a gate row each',
  'proj-dot': 'One neuron, up close',
  'proj-ff': 'Fast-forward: the other up value, then the gates',
  'swiglu-mul': 'Each neuron: up value × gate multiplier',
  'g-swiglu-recap': 'So far: one output per neuron',
  'g-down': 'Recombine: each neuron’s outgoing weights',
  down: 'Down projection: back to two numbers',
  residual: 'The two roads meet',
  'g-add-recap': 'So far: a correction, added back',
  'g-out-norm': 'Back out: even out once more',
  'g-out-units': 'Two output neurons, each with a bias',
  'g-out-scores': 'Rough first scores, shown as computed',
  out: 'Out: final RMSNorm and the output projection',
  batch: 'Both evenings, one pass',
  'g-recap': 'Recap: one forward pass',
};

// ---------- captions when the narration file is not available (Expert words; numbers from the trace) ----------
export function fallbackCaptions(M) {
  const r = ROW;
  const x = M.x[r], h = M.inProj.out[r], R = M.rms, U = M.up, G = M.gate, S = M.sw, D = M.down, A = M.res, F = M.fin, O = M.out;
  const t = U.terms[r][0];
  const H = role('act', 'h'), Wup = role('w', 'W<sub>up</sub>');
  const exp = {
    title: `The tiny network: input width ${M.cfg.input_width}, model width ${M.cfg.model_width}, ${M.cfg.intermediate_width} gated hidden neurons, ${M.cfg.block_count} block, output width ${M.cfg.output_width} with a bias, batch ${M.cfg.batch_size}.`,
    story: `Two fictional evenings: ${nv(M.x[0], 1)} and ${nv(M.x[1], 1)} (rating ÷ 10, tiredness).`,
    input: `x = ${nv(x, 1)}: evening 1, the input features.`,
    units: `${H} = x W<sub>in</sub><sup>⊤</sup>: h<sub>0</sub> = ${np(x[0], 1)} · ${np(M.inProj.W[0][0])} + ${np(x[1], 1)} · ${np(M.inProj.W[0][1])} = ${n(h[0], 4)}.`,
    block: 'Pre-norm residual SwiGLU block: h′ = h + W<sub>down</sub>(SiLU(W<sub>gate</sub> n) ⊙ W<sub>up</sub> n), with n = RMSNorm(h).',
    'rms-intro': 'n = h ⊙ s / rms(h), rms(h) = √(mean<sub>d</sub>(h<sub>d</sub><sup>2</sup>) + ε).',
    'rms-square': `h<sub>d</sub><sup>2</sup> in binary64: ${n(R.sq[r][0], 8)} and ${n(R.sq[r][1], 8)}.`,
    'rms-mean': `Σ h<sub>d</sub><sup>2</sup> = ${n(R.sum[r], 8)}; mean = ${n(R.mean[r], 8)}.`,
    'rms-root': `√(${n(R.arg[r], 9)}) = ${n(R.root[r], 9)}; 1/rms = ${n(R.inv[r], 9)}.`,
    'rms-scale': `n = h · (1/rms) · s = ${nv(R.n[r], 7)} (${M.storage}); s = ${nv(R.s, 1)}.`,
    'proj-intro': `u = n W<sub>up</sub><sup>⊤</sup>, u<sub>j</sub> = Σ<sub>k</sub> n<sub>k</sub> ${Wup}[j, k].`,
    'proj-dot': `Products ${n(t[0], 10)}, ${n(t[1], 10)}; sum ${n(U.pre[r][0], 10)} → u<sub>0</sub> = ${n(U.out[r][0], 7)}.`,
    'proj-ff': `u = ${nv(U.out[r], 7)}, g = n W<sub>gate</sub><sup>⊤</sup> = ${nv(G.out[r], 7)}.`,
    'silu-curve': 'SiLU(g) = g · σ(g), σ(g) = 1 / (1 + e<sup>−g</sup>).',
    'silu-ride': `σ(g) = ${nv(S.sig[r], 6)}; SiLU(g) = ${nv(S.silu[r], 6)}.`,
    'swiglu-mul': `a = u ⊙ SiLU(g): ${nv(S.a[r], 7)}.`,
    down: `δ = a W<sub>down</sub><sup>⊤</sup> = ${nv(D.out[r], 7)}.`,
    residual: `h′ = h + δ = ${nv(A.out[r], 7)}.`,
    out: `n<sub>f</sub> = RMSNorm(h′), 1/rms = ${n(F.inv[r], 6)}; y = ${nv(O.y[r], 7)}.`,
    batch: `Evening 2: ${nv(M.x[1], 1)} → ${nv(O.y[1])}.`,
  };
  return Object.fromEntries(Object.keys(TITLES).map((id) => [id, { simple: exp[id] ?? TITLES[id], expert: exp[id] ?? TITLES[id] }]));
}

// ---------- geometry ----------
const L0Y = 640, BOXH = 180;
const NODE = { in: [129, 140], ip: [356, 196], blk: [673, 320], fn: [990, 196], op: [1245, 196], out: [1472, 140] };
const BLK = { x: 513, y: L0Y - 90, w: 320, h: 180 };
const S1 = BLK.w / 1600;
const L1 = { cy: 520, bw: 210, bh: 118.125, rms: 339, proj: 603, swi: 867, down: 1131, add: 1335, hin: 120, hout: 1494 };
const L2 = Object.fromEntries(['rms', 'proj', 'swi', 'down', 'add'].map((k) => [k, [L1[k] - 99, L1.cy - 55.6875, 198]]));
// The two close-ups at the network's level: a 16:9 panel inside the input projection's box and one inside the
// output projection's box (local frame 1600 x 900).
const MA = { x: NODE.ip[0] - 90, y: L0Y - 50.625, w: 180 };
const OPN = { x: NODE.op[0] - 90, y: L0Y - 50.625, w: 180 };
const MAS = MA.w / 1600;
function l2Cam(key, cx = 800, cy = 450, w = 1600) {
  const [px, py, pw] = L2[key];
  const k = pw / 1600;
  const h = w * 9 / 16;
  return { x: BLK.x + (px + (cx - w / 2) * k) * S1, y: BLK.y + (py + (cy - h / 2) * k) * S1, w: w * k * S1, h: h * k * S1 };
}
/** A frame on the block's own (L1) coordinates: top-left (x, y), width w. */
const l1Cam = (x, y, w) => ({ x: BLK.x + x * S1, y: BLK.y + y * S1, w: w * S1, h: w * 9 / 16 * S1 });
const camAt = (cx, cy, w) => ({ x: cx - w / 2, y: cy - (w * 9 / 16) / 2, w, h: w * 9 / 16 });
const panelCam = (P) => (cx = 800, cy = 450, w = 1600) => ({ x: P.x + (cx - w / 2) * MAS, y: P.y + (cy - w * 9 / 32) * MAS, w: w * MAS, h: w * 9 / 16 * MAS });
const maCam = panelCam(MA), opCam = panelCam(OPN);

// SiLU plot geometry (inside the SwiGLU panel)
const PLOT = { x0: 120, x1: 1000, y0: 230, y1: 800, gx0: -3, gx1: 2, gy0: -0.6, gy1: 2.0 };
const PX = (g) => PLOT.x0 + (g - PLOT.gx0) / (PLOT.gx1 - PLOT.gx0) * (PLOT.x1 - PLOT.x0);
const PY = (v) => PLOT.y1 - (v - PLOT.gy0) / (PLOT.gy1 - PLOT.gy0) * (PLOT.y1 - PLOT.y0);
const silu = (x) => x / (1 + Math.exp(-x)); // drawing the curve's shape only; labels show trace values

// Neuron views. Units view (input projection panel): inputs at UX.in, units at UX.unit, weight chips at UX.chip.
const UX = { in: 320, unit: 1230, chip: 800 }, UY = [420, 660];
const UCY = [[390, 450], [630, 690]]; // chip y of unit j's wire from input k
// Gated view and down view: on the block's L1 coordinates, in place of its row of boxes; the shortcut arc
// above them is the block's own.
const GV = { src: 214, chip: 460, capL: 650, capR: 1150, upCell: 840, mul: 1050, out: 1222, r: 54, ro: 50 }, GY = [478, 693];
const GCY = [{ up: [420, 458], gate: [498, 536] }, { up: [635, 673], gate: [713, 751] }];
const DV = { src: 300, chip: 545, tgt: 930 }, DY = [478, 693];
const DCY = [[445, 511], [660, 726]]; // chip y of neuron j's outgoing wire to correction i
// Output view (output projection panel).
const OX = { src: 300, chip: 700, unit: 1060, scale0: 1170, scale1: 1560 }, OY = [420, 660];
const OCY = [[390, 450], [630, 690]];

// Cameras. Guided frames keep the bottom 16% of the stage (the subtitles' place) and its top right (the panel)
// free of labels.
function cameras(M, track = 'expert') {
  const g = M.gate.out[ROW], sv = M.sw.silu[ROW];
  const vx = (PX(g[0]) + PX(g[1])) / 2, vy = (PY(sv[0]) + PY(sv[1])) / 2;
  const GD = track !== 'expert';
  return {
    title: { x: 0, y: 0, w: 1600, h: 900 },
    story: GD ? camAt(800, 190, 1300) : camAt(800, 200, 1300),
    input: camAt(400, 520, 1000),
    outR: camAt(1290, 530, 900),
    block: camAt(BLK.x + BLK.w / 2, BLK.y + BLK.h / 2, BLK.w * 1.1),
    rms: l2Cam('rms'), proj: l2Cam('proj'), swi: l2Cam('swi'), valley: GD ? l2Cam('swi', vx + 2, vy - 76, 1040) : l2Cam('swi', vx + 60, vy - 90, 1040),
    down: l2Cam('down'), add: l2Cam('add'),
    gated: l1Cam(0, 120, 1440),
    // Guided: a little lower, so the vector names stay clear of the panel (top right).
    out: GD ? camAt(1060, 515, 1120) : camAt(1060, 545, 1120),
    outNorm: camAt(840, 515, 1150),
    batch: camAt(790, 540, 1700),
    ma: GD ? maCam(800, 470, 1640) : maCam(800, 450, 1600),
    op: GD ? opCam(800, 470, 1640) : opCam(800, 450, 1600),
  };
}
const CAM_OF = { title: 'title', 'g-story': 'story', 'g-features': 'input', 'g-scores': 'outR', 'g-interaction': 'story', story: 'story', input: 'input',
  'g-units': 'ma', 'g-unit1': 'ma', 'g-unit1-sum': 'ma', 'g-unit2': 'ma', 'g-units-matrix': 'ma', units: 'ma',
  block: 'block', 'g-block-roads': 'block', 'rms-intro': 'rms', 'rms-square': 'rms', 'rms-mean': 'rms', 'rms-root': 'rms', 'rms-scale': 'rms', 'g-rms-recap': 'rms',
  'g-gated': 'gated', 'g-gated-up': 'gated', 'g-gated-gate': 'gated', 'silu-curve': 'swi', 'silu-ride': 'valley', 'g-gated-out': 'gated', 'g-gated-two': 'gated',
  'g-gated-matrix': 'proj', 'proj-intro': 'proj', 'proj-dot': 'proj', 'proj-ff': 'proj', 'swiglu-mul': 'swi', 'g-swiglu-recap': 'swi',
  'g-down': 'gated', down: 'down', residual: 'add', 'g-add-recap': 'add',
  'g-out-norm': 'outNorm', 'g-out-units': 'op', 'g-out-scores': 'op', out: 'out', batch: 'batch', 'g-recap': 'batch' };
// Phone framing (the player's follow camera): what a step is about when its narration names no value. The
// storyboard's focus wins; these are for the steps it leaves open. Guided only.
const FOCUS = { 'rms-intro': '.xs-bar', 'g-features': '.xi-in-nodes', 'g-scores': '.xi-out-nodes', 'g-interaction': '.xi-ev2, .xi-note' };
const CAM_DUR = { 'g-story': 1700, 'g-features': 1600, 'g-scores': 1700, 'g-interaction': 1600, story: 1600, 'rms-intro': 1500, 'proj-intro': 1600, 'silu-curve': 1600,
  down: 1600, residual: 1600, out: 1800, block: 1500, 'g-units': 2000, units: 2000, 'g-gated': 1800, 'g-gated-out': 1700, 'g-gated-matrix': 1700, 'g-down': 1500,
  'g-out-norm': 1800, 'g-out-units': 2000, 'g-recap': 900, batch: 1600 };

// The you-are-here map and legend per step (glossary keys; Guided shows names, Expert symbols).
const HUD = {
  // The title frame has the player's cover over it: no map there.
  title: null,
  story: { at: ['in'], where: 'Two made-up evenings', legend: ['film_rating', 'tiredness'] },
  'g-features': { at: ['in'], where: 'Input features', legend: ['input_feature'] },
  'g-scores': { at: ['out'], where: 'The two scores', legend: ['prediction'] },
  input: { at: ['in', 'ip'], legend: ['input', 'input_weights', 'hidden'] },
  units: { at: ['ip'], where: 'Input projection · neurons', legend: ['input_feature', 'neuron', 'residual_stream'] },
  'g-units-matrix': { at: ['ip'], where: 'Input projection · all at once', legend: ['input', 'input_weights', 'residual_stream'] },
  block: { at: ['blk'], where: 'Block', legend: ['residual_stream', 'normalized', 'gated', 'correction'] },
  rms: { at: ['blk'], where: 'Block · even out the size', legend: ['residual_stream', 'normalized', 'gain', 'rms_epsilon'] },
  gated: { at: ['blk'], where: 'Block · gated hidden neurons', legend: ['normalized', 'weight', 'gate'] },
  swi: { at: ['blk'], where: 'Block · the gate multiplier', legend: ['gate', 'silu', 'sigmoid'] },
  mul: { at: ['blk'], where: 'Block · gated hidden neurons', legend: ['up', 'silu', 'gated'] },
  proj: { at: ['blk'], where: 'Block · all at once', legend: ['normalized', 'up_weights', 'gate'] },
  down: { at: ['blk'], where: 'Block · recombine', legend: ['gated', 'down_weights', 'correction'] },
  add: { at: ['blk'], where: 'Block · add back', legend: ['residual_stream', 'correction', 'new_hidden'] },
  'g-out-norm': { at: ['fn'], where: 'Final evening out', legend: ['new_hidden', 'final_normalized'] },
  'g-out-units': { at: ['op', 'out'], where: 'Output projection · two neurons', legend: ['final_normalized', 'output_weights', 'prediction'] },
  'g-out-scores': { at: ['out'], where: 'The two scores', legend: ['prediction'] },
  out: { at: ['fn', 'op', 'out'], legend: ['final_normalized', 'output_weights', 'output_bias', 'prediction'] },
  batch: { at: 'all', legend: ['batch', 'input', 'prediction'] },
};
const HUD_OF = { 'g-story': 'story', 'g-interaction': 'story', 'g-units': 'units', 'g-unit1': 'units', 'g-unit1-sum': 'units', 'g-unit2': 'units',
  'g-block-roads': 'block', 'rms-intro': 'rms', 'rms-square': 'rms', 'rms-mean': 'rms', 'rms-root': 'rms', 'rms-scale': 'rms', 'g-rms-recap': 'rms',
  'g-gated': 'gated', 'g-gated-up': 'gated', 'g-gated-gate': 'gated', 'silu-curve': 'swi', 'silu-ride': 'swi', 'g-gated-out': 'mul', 'g-gated-two': 'mul',
  'g-gated-matrix': 'proj', 'proj-intro': 'proj', 'proj-dot': 'proj', 'proj-ff': 'proj', 'swiglu-mul': 'mul', 'g-swiglu-recap': 'mul',
  'g-down': 'down', residual: 'add', 'g-add-recap': 'add', 'g-recap': 'batch' };
// "So far" recaps of the Guided recap steps: a card in the middle of the stage while the scene steps back.
// Every number is one the step's narration or storyboard values name.
const RECAP = {
  'g-rms-recap': (M) => `the running values are evened out: ${f(M.rms.n[ROW][0], 2)} and ${f(M.rms.n[ROW][1], 2)}, the same direction, a typical size of 1`,
  'g-swiglu-recap': (M) => `each gated hidden neuron gives one number: ${f(M.sw.a[ROW][0], 3)} and ${f(M.sw.a[ROW][1], 3)}`,
  'g-add-recap': (M) => `the block adds a correction (${f(M.res.out[ROW][0], 2)} and ${f(M.res.out[ROW][1], 2)}); the shortcut gives values and blame a direct path`,
  'g-recap': () => 'weigh and add · even out · gate · recombine and add back · even out · weigh and add. The weights never changed.',
};
function hudOf(id, M) {
  const h = HUD[HUD_OF[id] ?? id] ?? null;
  if (!h || !RECAP[id]) return h;
  return { ...h, recap: RECAP[id](M), ...(id === 'g-add-recap' ? { recapMode: 'light' } : {}) };
}

// SVG text with a math subscript: base in italic, subscript small.
const sub = (base, s, cls = 'xs-math') => `<tspan class="${cls}">${base}</tspan><tspan dy="0.3em" font-size="66%">${s}</tspan><tspan dy="-0.3em"> </tspan>`;
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
/** A factor in a written product: negative values in parentheses. */
const par = (v, d) => (v < 0 && Number(Math.abs(v).toFixed(d)) !== 0 ? `(${f(v, d)})` : f(v, d));
const cap = (s) => String(s).charAt(0).toUpperCase() + String(s).slice(1);
/** Mark a scene group as a storyboard region (findable by the player's camera and by tests). */
function region(g, name, cls) { g.dataset.region = name; if (cls) g.classList.add(cls); return g; }

// ---------- scene ----------
function buildScene(ctx, M, track, guide) {
  const root = ctx.layers.main;
  root.textContent = '';
  const g0 = K.el('g', { class: 'xi', 'data-track': track }, root);
  const r = ROW;
  const S = { root: g0, track };
  const GD = track !== 'expert';
  const T = (guided, expert) => (GD ? guided : expert);
  const nm = (k, form) => esc(nameOf(guide, k, form));
  // A label: the full name (Guided) or the symbol in italics with its name on hover (Expert).
  const name = (k, cls = 'xg-name', form) => `<tspan class="${cls}">${nm(k, form)}</tspan>`;
  const hover = (el, k) => (GD ? el : titled(el, nameOf(guide, k)));
  const st = M.story;
  const running = nameOf(guide, 'residual_stream');

  // ===== L0: the network =====
  S.title = K.actor(g0, { o: 0 });
  K.el('text', { x: 800, y: 150, 'text-anchor': 'middle', class: 'xs-caps', text: T('Inference', 'Inference · FP32') }, S.title);
  K.el('text', { x: 800, y: 228, 'text-anchor': 'middle', class: 'xs-title xi-hero', text: st.title }, S.title);
  K.el('text', { x: 800, y: 282, 'text-anchor': 'middle', class: 'xs-lab', text: T('two numbers in, two scores out, every value from the reference implementation', 'one forward pass of the reference network, value by value') }, S.title);

  const box = (k, role, title, subT) => K.box(g0, { x: NODE[k][0], y: L0Y, w: NODE[k][1], h: BOXH, role, title, sub: subT, titleSize: 34, subSize: 27 });
  S.b = {
    in: box('in', 'act', 'Input', T(undefined, `<tspan class="xs-math">x</tspan>`)),
    ip: box('ip', 'w', 'Input', 'projection'),
    blk: box('blk', 'act', 'Block', T('even out · neurons', 'RMSNorm · SwiGLU')),
    fn: box('fn', 'act', 'Final', T('even out', 'RMSNorm')),
    op: box('op', 'w', 'Output', 'projection'),
    out: box('out', 'act', 'Output', T(undefined, `<tspan class="xs-math">y</tspan>`)),
  };
  const order = ['in', 'ip', 'blk', 'fn', 'op', 'out'];
  S.a0 = order.slice(0, -1).map((k, i) => {
    const a = NODE[k], b = NODE[order[i + 1]];
    return K.arrow(g0, { d: `M${a[0] + a[1] / 2 + 6} ${L0Y}H${b[0] - b[1] / 2 - 8}`, role: 'ink', width: 4, head: 14 });
  });
  const chipV = (k, vals, key, symbol, label, digits = 4) => {
    const v = K.vector(g0, { x: NODE[k][0], y: 430, values: vals, dir: 'col', role: 'act', w: 156, h: 58, gap: 10, size: 28, digits,
      label: GD ? `<tspan class="xg-name-s">${esc(label ?? nameOf(guide, key))}</tspan>` : `<tspan class="xs-math">${symbol}</tspan>`, bracket: false });
    v.lab.setAttribute('font-size', '34');
    hover(v.lab, key);
    return v;
  };
  S.vx = chipV('in', M.x[r], 'input', 'x', undefined, 1);
  S.vh = chipV('ip', M.inProj.out[r], 'hidden', 'h');
  S.vhp = chipV('blk', M.res.out[r], 'new_hidden', 'h′', 'new running values');
  S.vnf = chipV('fn', M.fin.n[r], 'final_normalized', 'n', 'evened out again');
  S.vy = chipV('out', M.out.y[r], 'prediction', 'y');
  S.X = K.matrix(g0, { x: NODE.in[0], y: 420, rows: M.x, role: 'act', w: 104, h: 52, gap: 10, size: 23, digits: 1 });
  S.Y = K.matrix(g0, { x: NODE.out[0] - 20, y: 420, rows: M.out.y, role: 'act', w: 118, h: 52, gap: 10, size: 23 });
  // Guided: the names go under the two tables (the top right belongs to the map and its recap).
  S.Xl = K.actor(g0, { x: NODE.in[0], y: GD ? 528 : 330 }); K.el('text', { 'text-anchor': 'middle', class: 'xs-lab', text: T('both evenings', 'batch x, 2 rows') }, S.Xl);
  S.Yl = K.actor(g0, { x: NODE.out[0] - 20, y: GD ? 528 : 330 }); K.el('text', { 'text-anchor': 'middle', class: 'xs-lab', text: T('their scores', 'prediction y') }, S.Yl);
  S.pulse0 = new K.Pulse(g0, { r: 9, role: 'act' });
  S.pulse1 = new K.Pulse(g0, { r: 9, role: 'act' });

  // Guided: evening 1's two input features as nodes above the input box, and the two scores above the output box.
  if (GD) {
    S.inNG = K.actor(g0, { o: 0, cls: 'xi-in-nodes' });
    S.inN = [0, 1].map((k) => K.node(S.inNG, { x: NODE.in[0], y: [380, 488][k], r: 40, value: M.x[r][k], digits: 1, size: 30, o: 1,
      label: esc(st.features[k].name), labelAt: 'right', labelCls: 'xg-name-s', gap: 18 }));
    S.outNG = K.actor(g0, { o: 0, cls: 'xi-out-nodes' });
    S.outN = [0, 1].map((i) => {
      const y = [400, 504][i];
      const nd = K.node(S.outNG, { x: NODE.out[0], y, r: 34, value: null, size: 26, o: 1, label: nm(['enjoyment_score', 'sleepiness_score'][i]), labelAt: 'left', labelCls: 'xg-name-s', gap: 16 });
      // The 0-to-1 target scale beside the score.
      const sc = K.el('g', { class: 'xi-scale' }, S.outNG);
      K.el('path', { d: K.rrect(NODE.out[0] + 50, y - 32, 12, 64, 6), class: 'xi-scale-band' }, sc);
      K.el('text', { x: NODE.out[0] + 72, y: y - 20, class: 'xi-scale-t', text: '1' }, sc);
      K.el('text', { x: NODE.out[0] + 72, y: y + 36, class: 'xi-scale-t', text: '0' }, sc);
      return nd;
    });
  }

  // ===== The story card (story.card) =====
  {
    const sg = region(K.actor(g0, { o: 0 }), 'story.card', 'xs-story');
    S.story = sg;
    K.el('text', { x: 190, y: -86, class: 'xs-caps xi-illus', text: T('made-up examples · fictional, illustrative', 'fictional illustrative examples · not observed data') }, sg);
    K.el('text', { x: 190, y: -20, class: 'xs-title', text: st.title }, sg);
    S.storyNote = K.actor(sg, { o: 0 });
    if (GD) {
      const what = ['enjoyed it · a bit sleepy after', 'enjoyed it more · kept me awake'];
      S.cards = [0, 1].map((b) => {
        const x0 = [190, 830][b], y0 = 22, w = 580, h = 300;
        const c = K.actor(sg, { x: x0, y: y0, o: 1, cls: `xi-ev xi-ev${b + 1} xk-role-act` });
        K.el('path', { d: K.rrect(0, 0, w, h, 28), class: 'xi-ev-bg' }, c);
        const ring = K.el('path', { d: K.rrect(-8, -8, w + 16, h + 16, 34), class: 'xk-box-ring' }, c);
        ring.style.opacity = '0';
        K.el('text', { x: 36, y: 66, class: 'xs-h', text: cap(st.rows[b]) }, c);
        const rows = [[`film rated ${st.ratingOutOf10[b]}/10`, st.x[b][0]], [nameOf(guide, 'tiredness'), st.x[b][1]]];
        rows.forEach(([lab, v], k) => {
          const y = [124, 208][k];
          K.el('text', { x: 36, y, class: 'xg-name', text: lab }, c);
          K.el('text', { x: w - 36, y, 'text-anchor': 'end', class: 'xi-ev-v', text: f(v, 1) }, c);
          K.el('path', { d: K.rrect(36, y + 20, w - 72, 14, 7), class: 'xi-bar-track' }, c);
          K.el('path', { d: K.rrect(36, y + 20, Math.max(14, (w - 72) * v), 14, 7), class: 'xi-bar-fill' }, c);
        });
        const foot = K.actor(c, { o: 0 });
        K.el('text', { x: 36, y: 276, class: 'xi-ev-foot', text: what[b] }, foot);
        return { g: c, ring, foot, w, h };
      });
      // The plain-words note, under evening 2's card (a phone's camera can frame the card and its note).
      const note = K.actor(S.storyNote, { x: 866, y: 0, o: 1, cls: 'xi-note' });
      K.el('path', { d: K.rrect(-24, 340, 6, 66, 3), class: 'xi-note-bar' }, note);
      K.el('text', { x: 0, y: 364, class: 'xi-note-t', text: 'the effect of tiredness' }, note);
      K.el('text', { x: 0, y: 400, class: 'xi-note-t', text: 'depends on the film' }, note);
    } else {
      S.storyX = K.matrix(sg, { x: 520, y: 205, rows: st.x, role: 'act', w: 150, h: 70, gap: 14, size: 34, digits: 1, o: 1 });
      st.rows.forEach((rw, b) => K.el('text', { x: 342, y: 205 + (b ? 42 : -42) + 11, 'text-anchor': 'end', class: 'xs-lab', text: rw }, sg));
      st.features.forEach((ft, k) => K.el('text', { x: 520 + (k ? 82 : -82), y: 100, 'text-anchor': 'middle', class: 'xs-small', text: k ? ft.short : 'rating ÷ 10' }, sg));
      const xl = K.el('text', { x: 520, y: 330, 'text-anchor': 'middle', class: 'xi-vlabel-s' }, sg);
      xl.innerHTML = '<tspan class="xs-math">x</tspan><tspan class="xs-small xi-upright" dx="12">rows: the batch · columns: input features</tspan>';
      hover(xl, 'input');
      const lineGroups = [
        [['targets t: enjoyment score and', 'xs-lab'], ['sleepiness score after watching, 0 to 1', 'xs-lab']],
        [['regression estimates under MSE:', 'xs-lab'], ['unbounded, uncalibrated, not probabilities', 'xs-lab']],
      ];
      S.storyLines = lineGroups.map((pair, gi) => {
        const lg = K.actor(sg, { o: 0 });
        pair.forEach(([t, cls], li) => K.el('text', { x: 760, y: 128 + (gi * 2 + li) * 52, class: cls, text: t }, lg));
        return lg;
      });
      K.tag(S.storyNote, { x: 800, y: 410, size: 28, cls: 'xk-tag xi-note xk-role-gate', html: 'the targets contain an interaction: the effect of tiredness depends on the rating', o: 1 });
    }
  }

  // ===== The input projection close-up (units.nodes): a panel inside its box =====
  {
    const p = K.panel(g0, { ...MA, h: MA.w * 9 / 16 });
    const Z = { p }; S.U = Z;
    Z.g = region(K.actor(p.g, { o: 0 }), 'units.nodes', 'xs-units');
    const g = Z.g, IP = M.inProj;
    K.el('rect', { x: -60, y: -60, width: 1720, height: 1020, rx: 60, class: 'xi-l2bg' }, g);
    K.grid(g, { cls: 'xi-l2grid' });
    Z.head = K.actor(g, { o: 1 });
    K.el('text', { x: 90, y: 150, class: 'xs-title', text: 'Input projection' }, Z.head);
    Z.subT = K.actor(g, { o: GD ? 1 : 0 });
    K.el('text', { x: 90, y: 204, class: 'xs-lab', text: 'two neurons: each one weighs both inputs, then adds them up' }, Z.subT);
    // the node view
    Z.view = K.actor(g, { o: 1 });
    const dU = GD ? 3 : 4;
    Z.wires = [0, 1].map((j) => [0, 1].map((k) => K.wire(Z.view, { from: { x: UX.in + 56, y: UY[k] }, to: { x: UX.unit - 64, y: UY[j] }, chipX: UX.chip, chipY: UCY[j][k],
      w: 150, h: 50, value: IP.W[j][k], digits: dU, size: 28, role: 'w' })));
    Z.inN = [0, 1].map((k) => K.node(Z.view, { x: UX.in, y: UY[k], r: 56, value: M.x[r][k], digits: 1, size: 40, o: 1,
      label: GD ? esc(st.features[k].name) : `<tspan class="xs-math">x</tspan><tspan dy="0.3em" font-size="66%">${k}</tspan>`, labelAt: 'left', labelCls: GD ? 'xg-name' : 'xi-vlabel-s' }));
    if (!GD) Z.inN.forEach((nd, k) => hover(nd.lab, ['film_rating', 'tiredness'][k]));
    Z.unitN = [0, 1].map((j) => K.node(Z.view, { x: UX.unit, y: UY[j], r: 70, role: 'w', value: GD ? null : IP.out[r][j], digits: dU, size: GD ? 34 : 30, o: 1, cls: 'xk-unit' }));
    Z.unitLab = [0, 1].map((j) => {
      const a = K.actor(Z.view, { x: UX.unit, y: UY[j] - 70 - 24, o: 1 });
      const t = K.el('text', { 'text-anchor': 'middle', class: GD ? 'xg-name-s' : 'xi-vlabel-s' }, a);
      if (GD) t.textContent = `neuron ${j + 1}`; else { t.innerHTML = `<tspan class="xs-math">h</tspan><tspan dy="0.3em" font-size="66%">${j}</tspan>`; hover(t, 'linear_unit'); }
      return a;
    });
    if (GD) {
      Z.unitTag = K.actor(Z.view, { x: UX.unit, y: UY[0] - 70 - 24, o: 0 });
      K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: 'neuron 1 · a linear unit' }, Z.unitTag);
      Z.tIn = [0, 1].map((j) => [0, 1].map((k) => K.tag(Z.view, { x: UX.chip - 75 - 12, y: UCY[j][k], html: `${f(M.x[r][k], 1)} ×`, anchor: 'end', size: 26 })));
      Z.tOut = [0, 1].map((j) => [0, 1].map((k) => K.tag(Z.view, { x: UX.chip + 75 + 12, y: UCY[j][k], html: `= ${f(IP.terms[r][j][k], 3)}`, anchor: 'start', size: 26 })));
      // The sum, written out on the strip under the title.
      Z.sum = [0, 1].map((j) => {
        const a = K.actor(Z.view, { x: 90, y: 272, o: 0 });
        const t = IP.terms[r][j];
        const e = K.el('text', { class: 'xi-sum xi-sum-s' }, a);
        e.innerHTML = `neuron ${j + 1}: ${f(t[0], 3)} + ${par(t[1], 3)} = <tspan class="xi-sum-v">${f(IP.out[r][j], 3)}</tspan>`;
        return a;
      });
      // The running values leave to the right as a band.
      Z.band = K.actor(Z.view, { o: 0, cls: 'xk-role-act' });
      for (const j of [0, 1]) K.el('path', { d: K.cubic(UX.unit + 70, UY[j], 1352, 540 + (j ? 16 : -16), 50), class: 'xi-band-link' }, Z.band);
      K.el('path', { d: K.rrect(1336, 506, 420, 68, 34), class: 'xi-band' }, Z.band);
      K.el('text', { x: 1364, y: 549, class: 'xi-band-t', text: running }, Z.band);
      Z.pulses = [0, 1].map(() => new K.Pulse(Z.view, { r: 12, role: 'act' }));
    } else {
      Z.F = K.formula(g, { x: 760, y: 128, w: 820, h: 96, size: 44, o: 1,
        html: '<span class="t"><var class="c-act">h</var></span><span class="t op">=</span><span class="t"><var class="c-act">x</var></span><span class="t op">·</span><span class="t"><var class="c-w">W</var><sub>in</sub><sup>⊤</sup></span>' });
      const t = IP.terms[r][0];
      Z.dot = K.formula(g, { x: 90, y: 236, w: 1460, h: 64, size: 34, o: 1,
        html: `<span class="t"><var class="c-act">h</var><sub>0</sub></span><span class="t op">=</span><span class="t num">${f(M.x[r][0], 1)}</span><span class="t op">·</span><span class="t num">${par(IP.W[0][0], 4)}</span><span class="t op">+</span><span class="t num">${f(M.x[r][1], 1)}</span><span class="t op">·</span><span class="t num">${par(IP.W[0][1], 4)}</span><span class="t op">=</span><span class="t num">${f(t[0], 4)}</span><span class="t op">+</span><span class="t num">${par(t[1], 4)}</span><span class="t op">=</span><span class="t num"><b>${f(IP.out[r][0], 4)}</b></span>` });
    }
    // the matrix view ("all at once"), Guided
    if (GD) {
      Z.mat = K.actor(g, { o: 0 });
      Z.x = K.vector(Z.mat, { x: 700, y: 300, values: M.x[r], role: 'act', w: 250, h: 92, gap: 40, size: 40, digits: 1, label: name('input'), o: 1 });
      Z.W = K.matrix(Z.mat, { x: 700, y: 560, rows: IP.W, role: 'w', w: 250, h: 92, gap: 40, size: 40, o: 1 });
      Z.WL = K.actor(Z.mat, { x: 360, y: 575, o: 1 }); K.el('text', { 'text-anchor': 'end', class: 'xg-name', text: nameOf(guide, 'input_weights') }, Z.WL);
      Z.h = K.vector(Z.mat, { x: 1215, y: 560, values: IP.out[r], dir: 'col', role: 'act', w: 220, h: 92, gap: 40, size: 40, label: `<tspan class="xg-name-s">${esc(running)}</tspan>`, o: 1, bracket: false });
      Z.rowTag = [0, 1].map((j) => { const a = K.actor(Z.mat, { x: 1360, y: 560 + (j ? 66 : -66) + 10, o: 1 }); K.el('text', { class: 'xg-name-s', text: `neuron ${j + 1}` }, a); return a; });
      Z.F = K.formula(g, { x: 90, y: 204, w: 1300, h: 64, size: 34, o: 0, cls: 'xg-formula',
        html: `<span class="t c-act">${esc(running)}</span><span class="t op">=</span><span class="t c-act">${esc(nameOf(guide, 'input'))}</span><span class="t op">×</span><span class="t c-w">${esc(nameOf(guide, 'input_weights'))}</span>` });
      Z.cap = K.actor(Z.mat, { x: 700, y: 742, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xs-lab', text: 'a table of weights (a matrix): one row per neuron, both rows at once' }, Z.cap);
    }
  }

  // ===== L1: inside the block (a panel on the block's rectangle) =====
  const p1 = K.panel(g0, BLK);
  S.p1 = p1;
  S.l1 = K.actor(p1.g, { o: 0 });
  K.el('rect', { x: 0, y: 0, width: 1600, height: 900, rx: 60, class: 'xi-l1bg' }, S.l1);
  K.grid(S.l1, { x: 0, y: 0, w: 1600, h: 900, cls: 'xi-l1grid' });
  S.l1Head = K.actor(S.l1, { o: 1 });
  K.el('text', { x: 80, y: 130, class: 'xs-title', text: 'Inside the block' }, S.l1Head);
  K.el('text', { x: 80, y: 186, class: 'xs-lab', text: T('two roads: the shortcut, and the road that works out a correction', 'two roads: the residual path and the transform') }, S.l1Head);
  S.hin = K.vector(S.l1, { x: L1.hin, y: L1.cy, values: M.res.h[r], dir: 'col', role: 'act', w: 120, h: 56, gap: 10, size: 25, bracket: false, o: 1 });
  if (GD) K.el('text', { x: 60, y: 108, 'text-anchor': 'middle', class: 'xg-name-s', text: running }, S.hin.g);
  else hover(K.el('text', { x: 0, y: 118, 'text-anchor': 'middle', class: 'xi-vlabel-s', text: 'h' }, S.hin.g), 'hidden');
  S.hout = K.vector(S.l1, { x: L1.hout, y: L1.cy, values: M.res.out[r], dir: 'col', role: 'act', w: 120, h: 56, gap: 10, size: 25, label: GD ? '' : '<tspan class="xs-math">h′</tspan>', bracket: false, o: 0 });
  if (GD) K.el('text', { x: 60, y: 108, 'text-anchor': 'end', class: 'xg-name-s', text: 'new running values' }, S.hout.g);
  else hover(S.hout.lab, 'new_hidden');
  S.road = K.actor(S.l1, { o: 1 });
  const b1 = (k, role, title, subT) => K.box(S.road, { x: L1[k], y: L1.cy, w: L1.bw, h: L1.bh, r: 20, role, title, sub: subT, titleSize: 31, subSize: 22, o: 1 });
  S.c = GD
    ? { rms: b1('rms', 'act', 'Even out', 'the size'), proj: b1('proj', 'w', 'Up and gate', 'two rows each'), swi: b1('swi', 'gate', 'Gate', 'up × multiplier'), down: b1('down', 'w', 'Recombine', 'down weights') }
    : { rms: b1('rms', 'act', 'RMSNorm', 'even out'), proj: b1('proj', 'w', 'Projections', 'up and gate'), swi: b1('swi', 'gate', 'SwiGLU', 'gate'), down: b1('down', 'w', 'Down', 'projection') };
  S.plus = K.actor(S.l1, { x: L1.add, y: L1.cy, o: 1, cls: 'xk-role-act' });
  K.el('circle', { r: 45, class: 'xi-plus' }, S.plus);
  K.el('path', { d: 'M-20 0H20M0 -20V20', class: 'xi-plus-x' }, S.plus);
  const ar = (x1, x2, label) => K.arrow(S.road, { d: `M${x1} ${L1.cy}H${x2}`, role: 'ink', width: 5, head: 16, label: GD ? undefined : label, labelDy: -22, o: 1 });
  S.a1 = [
    ar(L1.hin + 66, L1.rms - L1.bw / 2 - 8), ar(L1.rms + L1.bw / 2 + 6, L1.proj - L1.bw / 2 - 8, '<tspan class="xs-math">n</tspan>'),
    ar(L1.proj + L1.bw / 2 + 6, L1.swi - L1.bw / 2 - 8, '<tspan class="xs-math">u, g</tspan>'), ar(L1.swi + L1.bw / 2 + 6, L1.down - L1.bw / 2 - 8, '<tspan class="xs-math">a</tspan>'),
    ar(L1.down + L1.bw / 2 + 6, L1.add - 53, '<tspan class="xs-math">δ</tspan>'),
  ];
  S.aOut = K.arrow(S.l1, { d: `M${L1.add + 49} ${L1.cy}H${L1.hout - 66}`, role: 'ink', width: 5, head: 16, o: 1 });
  if (!GD) S.a1.forEach((a, i) => hover(a.text, [null, 'normalized', 'up', 'gated', 'correction'][i]));
  S.skip = K.arrow(S.l1, { d: `M${L1.hin} ${L1.cy - 100} C${L1.hin} 300 ${L1.hin + 120} 300 640 300 S${L1.add} 300 ${L1.add} ${L1.cy - 53}`, role: 'act', width: 5, head: 16,
    label: T('shortcut: the running values go around', 'residual path: h skips the block'), labelAt: 0.5, labelDy: -24, dashed: true, o: 1 });
  S.skipPulse = new K.Pulse(S.l1, { r: 16, role: 'act' });
  S.legend = K.actor(S.l1, { x: 80, y: 820, o: GD ? 0 : 1 });
  if (!GD) {
    [['act', 'activations (the residual stream)'], ['w', 'weights'], ['gate', 'gated activations']].reduce((x, [rl, t]) => {
      const it = K.el('g', { class: `xk-role-${rl}`, transform: `translate(${x} 0)` }, S.legend);
      K.el('rect', { x: 0, y: -22, width: 26, height: 26, rx: 7, class: 'xi-key' }, it);
      K.el('text', { x: 40, y: 0, class: 'xs-lab', text: t }, it);
      return x + 60 + t.length * 16.5;
    }, 0);
  }

  // ===== Guided: the gated hidden neurons (gated.nodes), on the block's coordinates =====
  if (GD) {
    const Z = {}; S.GV = Z;
    Z.g = region(K.actor(S.l1, { o: 0 }), 'gated.nodes', 'xs-gated');
    const g = Z.g;
    Z.title = K.actor(g, { o: 1 }); K.el('text', { x: 380, y: 215, class: 'xs-title', text: 'Gated hidden neurons' }, Z.title);
    const srcLab = K.actor(g, { x: 150, y: GY[0] - GV.r - 26, o: 1 }); K.el('text', { class: 'xg-name-s', text: 'evened-out values' }, srcLab);
    Z.wires = [0, 1].map((j) => ({
      up: [0, 1].map((k) => K.wire(g, { from: { x: GV.src + GV.r, y: GY[k] }, to: { x: GV.capL, y: GY[j] - 37 }, chipX: GV.chip, chipY: GCY[j].up[k], w: 120, h: 34, value: M.up.W[j][k], digits: 3, size: 22, role: 'w' })),
      gate: [0, 1].map((k) => K.wire(g, { from: { x: GV.src + GV.r, y: GY[k] }, to: { x: GV.capL, y: GY[j] + 37 }, chipX: GV.chip, chipY: GCY[j].gate[k], w: 120, h: 34, value: M.gate.W[j][k], digits: 3, size: 22, role: 'gate' })),
    }));
    Z.src = [0, 1].map((k) => K.node(g, { x: GV.src, y: GY[k], r: GV.r, value: M.rms.n[r][k], digits: 3, size: 25, o: 1 }));
    Z.tags = [0, 1].map((j) => ({
      up: [0, 1].map((k) => K.tag(g, { x: GV.chip + 60 + 8, y: GCY[j].up[k], html: `= ${f(M.up.terms[r][j][k], 3)}`, anchor: 'start', size: 22 })),
      gate: [0, 1].map((k) => K.tag(g, { x: GV.chip + 60 + 8, y: GCY[j].gate[k], html: `= ${f(M.gate.terms[r][j][k], 3)}`, anchor: 'start', size: 22 })),
    }));
    Z.neurons = [0, 1].map((j) => {
      const y = GY[j];
      const a = K.actor(g, { o: 1, cls: 'xk-role-gate' });
      K.el('path', { d: K.rrect(GV.capL, y - 72, GV.capR - GV.capL, 144, 34), class: 'xi-cap' }, a);
      const ring = K.el('path', { d: K.rrect(GV.capL - 8, y - 80, GV.capR - GV.capL + 16, 160, 40), class: 'xk-box-ring' }, a);
      ring.style.opacity = '0';
      K.el('text', { x: (GV.capL + GV.capR) / 2, y: y - 88, 'text-anchor': 'middle', class: 'xg-name-s', text: `neuron ${j + 1}` }, a);
      K.el('circle', { cx: GV.capL, cy: y - 37, r: 9, class: 'xi-port xk-role-w' }, a);
      K.el('circle', { cx: GV.capL, cy: y + 37, r: 9, class: 'xi-port xk-role-gate' }, a);
      K.el('text', { x: GV.capL + 22, y: y - 29, class: 'xi-port-t', text: 'up' }, a);
      K.el('text', { x: GV.capL + 22, y: y + 45, class: 'xi-port-t', text: 'gate' }, a);
      const up = K.cell(a, { x: GV.upCell, y: y - 37, w: 160, h: 50, value: null, digits: 3, size: 26, role: 'act', o: 1 });
      const gate = K.cell(a, { x: GV.upCell, y: y + 37, w: 160, h: 50, value: null, digits: 3, size: 26, role: 'gate', o: 1 });
      // gate value → the curve → its multiplier; up value × multiplier → the neuron's output
      const mulG = K.actor(a, { o: 0 });
      K.el('path', { d: `M${GV.upCell + 84} ${y + 37}H${GV.mul - 64}`, class: 'xi-flow' }, mulG);
      // a small badge with the multiplier's curve: gate value in, multiplier out
      const bx = (GV.upCell + 80 + GV.mul - 65) / 2;
      K.el('path', { d: K.rrect(bx - 19, y + 18, 38, 38, 10), class: 'xi-glyph-bg' }, mulG);
      let gd = '';
      for (let i = 0; i <= 24; i++) { const gx = -4 + 6 * i / 24; gd += `${i ? 'L' : 'M'}${(bx - 13 + i * 26 / 24).toFixed(1)} ${(y + 44 + 4 - silu(gx) * 7.5).toFixed(1)}`; }
      K.el('path', { d: gd, class: 'xi-glyph' }, mulG);
      const mul = K.cell(mulG, { x: GV.mul, y: y + 37, w: 130, h: 50, value: null, digits: 3, size: 24, role: 'gate', o: 1 });
      mul.num.format = (v) => `× ${f(v, 3)}`;
      const outG = K.actor(a, { o: 0 });
      K.el('path', { d: `M${GV.upCell + 84} ${y - 37}H${GV.mul - 20}`, class: 'xi-flow' }, outG);
      K.el('path', { d: `M${GV.mul} ${y + 11}V${y - 18}`, class: 'xi-flow' }, outG);
      K.el('circle', { cx: GV.mul, cy: y - 37, r: 19, class: 'xi-junction' }, outG);
      K.el('text', { x: GV.mul, y: y - 28, 'text-anchor': 'middle', class: 'xi-junction-t', text: '×' }, outG);
      K.el('path', { d: K.cubic(GV.mul + 19, y - 37, GV.out - GV.ro, y, 50), class: 'xi-flow' }, outG);
      const out = K.node(outG, { x: GV.out, y, r: GV.ro, role: 'gate', value: null, digits: 3, size: 23, o: 1 });
      return { a, ring, up, gate, mulG, mul, outG, out };
    });
    Z.outLab = K.actor(g, { x: GV.out, y: GY[0] - GV.ro - 22, o: 0 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: 'outputs' }, Z.outLab);
    Z.pulses = [0, 1].map(() => new K.Pulse(g, { r: 9, role: 'w' }));
  }

  // ===== Guided: the down recombination (down.nodes), on the block's coordinates =====
  if (GD) {
    const Z = {}; S.DV = Z;
    Z.g = region(K.actor(S.l1, { o: 0 }), 'down.nodes', 'xs-down');
    const g = Z.g, W = M.down.W;
    Z.title = K.actor(g, { o: 1 }); K.el('text', { x: 380, y: 215, class: 'xs-title', text: 'Recombine' }, Z.title);
    Z.chipLab = K.actor(g, { x: DV.chip, y: 404, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: 'outgoing weights' }, Z.chipLab);
    Z.wires = [0, 1].map((j) => [0, 1].map((i) => K.wire(g, { from: { x: DV.src + 44, y: DY[j] }, to: { x: DV.tgt - 50, y: DY[i] }, chipX: DV.chip, chipY: DCY[j][i], w: 130, h: 40, value: W[i][j], digits: 3, size: 24, role: 'w' })));
    Z.src = [0, 1].map((j) => K.node(g, { x: DV.src, y: DY[j], r: 44, role: 'gate', value: M.sw.a[r][j], digits: 3, size: 26, o: 1 }));
    Z.tgt = [0, 1].map((i) => K.node(g, { x: DV.tgt, y: DY[i], r: 50, role: 'act', value: null, digits: 3, size: 28, o: 1 }));
    const sl = K.actor(g, { x: DV.src, y: DY[0] - 44 - 30, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: 'neuron outputs' }, sl);
    const tl = K.actor(g, { x: DV.tgt, y: DY[0] - 50 - 30, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: nameOf(guide, 'correction') }, tl);
    Z.toPlus = [0, 1].map((i) => K.arrow(g, { d: K.cubic(DV.tgt + 52, DY[i], L1.add - 50, L1.cy + (i ? 22 : -22), 120), role: 'act', width: 4, head: 14, o: 1 }));
    Z.pulses = [0, 1, 2, 3].map(() => new K.Pulse(g, { r: 9, role: 'gate' }));
  }

  // ===== L2 scenes: one panel inside each L1 box =====
  const l2 = (key) => {
    const p = K.nested(p1, ...L2[key]);
    const sc = K.actor(p.g, { o: 0 });
    K.el('rect', { x: -60, y: -60, width: 1720, height: 1020, rx: 60, class: 'xi-l2bg' }, sc);
    K.grid(sc, { cls: 'xi-l2grid' });
    return { p, g: sc };
  };
  // Guided: the formula, in words, is the panel's subtitle line (the top right stays free for the map).
  const head2 = (parent, title, subT) => { const a = K.actor(parent, { o: 1 }); K.el('text', { x: 90, y: 136, class: 'xs-title', text: title }, a); if (!GD) K.el('text', { x: 90, y: 190, class: 'xs-lab', text: subT }, a); return a; };
  const fpos = GD ? { x: 90, y: 180, w: 1300, h: 60, size: 34, cls: 'xg-formula' } : { x: 760, y: 128, w: 820, h: 96, size: 44 };
  const word = (k, c, text) => `<span class="${c}">${esc(text ?? nameOf(guide, k))}</span>`;

  // --- RMSNorm ---
  {
    const Z = l2('rms'); S.R = Z;
    const g = Z.g, R = M.rms;
    head2(g, T('Even out the size', 'RMSNorm'), T('make the typical size about 1', 'make the average square about 1'));
    // The number line's scale fits the largest value shown (the normalised ones), so every bar stays in frame.
    const big = Math.max(...R.h[r].map(Math.abs), ...R.n[r].map(Math.abs));
    const AX = 960, KS = Math.min(500, 560 / big), BAR = 40, RY = [470, 620], MX = AX + 250, MY = 545;
    Z.AX = AX; Z.KS = KS; Z.RY = RY; Z.MX = MX; Z.MY = MY;
    Z.cells = [0, 1].map((i) => K.cell(g, { x: 330, y: RY[i], w: 270, h: 110, value: R.h[r][i], size: 46, role: 'act', o: 1 }));
    if (GD) {
      Z.labH = K.actor(g, { x: 330, y: 388, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name', text: running }, Z.labH);
      Z.labN = K.actor(g, { x: 330, y: 388, o: 0 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name', text: 'evened-out values' }, Z.labN);
    } else {
      Z.labH = K.actor(g, { x: 150, y: 562, o: 1 }); hover(K.el('text', { 'text-anchor': 'middle', class: 'xi-vlabel', text: 'h' }, Z.labH), 'hidden');
      Z.labN = K.actor(g, { x: 150, y: 562, o: 0 }); hover(K.el('text', { 'text-anchor': 'middle', class: 'xi-vlabel', text: 'n' }, Z.labN), 'normalized');
    }
    Z.axis = K.actor(g, { o: 1 }); K.el('path', { d: `M${AX} ${RY[0] - 80}V${RY[1] + 80}`, class: 'xs-axis' }, Z.axis);
    // Guided: beside the axis's foot, above where a two-line subtitle reaches.
    K.el('text', { x: GD ? AX + 16 : AX, y: GD ? RY[1] + 100 : RY[1] + 120, 'text-anchor': GD ? 'start' : 'middle', class: 'xs-small', text: '0' }, Z.axis);
    const barD = (v, y) => v < 0 ? K.rrect(AX + v * KS, y - BAR / 2, -v * KS, BAR, 8) : K.rrect(AX, y - BAR / 2, v * KS, BAR, 8);
    const sqD = (v, y) => { const s = Math.abs(v) * KS; return v < 0 ? K.rrect(AX - s, y - s / 2, s, s, 8) : K.rrect(AX, y - s / 2, s, s, 8); };
    Z.barD = barD; Z.sqD = sqD;
    Z.barsG = K.actor(g, { o: 1, cls: 'xk-role-act' });
    Z.bars = [0, 1].map((i) => K.shape(Z.barsG, barD(R.h[r][i], RY[i]), 'xs-bar'));
    Z.sqG = K.actor(g, { o: 0, cls: 'xk-role-act' });
    Z.sqs = [0, 1].map((i) => K.shape(Z.sqG, barD(R.h[r][i], RY[i]), 'xs-area'));
    Z.sqLab = [0, 1].map((i) => {
      const v = R.h[r][i], s = Math.abs(v) * KS;
      const a = K.actor(g, { x: v < 0 ? AX - s - 22 : AX + s + 22, y: RY[i] + 12, o: 0 });
      const t = K.el('text', { 'text-anchor': v < 0 ? 'end' : 'start', class: 'xi-area-lab' }, a);
      t.innerHTML = GD
        ? `${v < 0 ? `(${f(v)})` : f(v)}<tspan dy="-0.8em" font-size="66%">2</tspan><tspan dy="0.8em"> = ${f(R.sq[r][i])}</tspan>`
        : `<tspan class="xs-math">h</tspan><tspan dy="0.3em" font-size="66%">${i}</tspan><tspan dy="-0.8em" font-size="66%">2</tspan><tspan dy="0.5em"> = ${f(R.sq[r][i])}</tspan>`;
      return a;
    });
    const ms = Math.sqrt(R.mean[r]) * KS;
    Z.meanD = K.rrect(MX - ms / 2, MY - ms / 2, ms, ms, 8);
    Z.meanT = K.el('path', { d: Z.meanD, class: 'xi-hidden' }, g);
    Z.meanLab = K.actor(g, { x: MX, y: MY + ms / 2 + 58, o: 0 });
    K.el('text', { 'text-anchor': 'middle', class: 'xi-area-lab', text: `${T('average', 'mean')} = ${f(R.mean[r])}` }, Z.meanLab);
    Z.dim = K.actor(g, { o: 0, cls: 'xk-role-act' });
    const dx = MX - ms / 2 - 30;
    K.el('path', { d: `M${dx} ${MY - ms / 2}V${MY + ms / 2}M${dx - 12} ${MY - ms / 2}H${dx + 12}M${dx - 12} ${MY + ms / 2}H${dx + 12}`, class: 'xi-dim' }, Z.dim);
    const dt = K.el('text', { x: dx - 26, y: MY + 12, 'text-anchor': 'end', class: 'xi-area-lab' }, Z.dim);
    dt.innerHTML = `${T('size', 'rms')} = ${f(R.root[r])}`;
    Z.inv = K.actor(g, GD ? { x: MX + 210, y: 420, o: 0 } : { x: MX - 30, y: 790, o: 0 });
    const it = K.el('text', { 'text-anchor': 'middle', class: 'xi-big' }, Z.inv);
    it.innerHTML = `<tspan class="xi-big-op">×</tspan> ${f(R.inv[r])}`;
    K.el('text', { y: 44, 'text-anchor': 'middle', class: 'xs-small', text: T('= 1 ÷ size', '= 1 / rms') }, Z.inv);
    const F1 = GD
      ? `<span class="t c-act" data-k="lhs">size</span><span class="t op" data-k="eq">=</span><span class="t" data-k="open">√(</span><span class="t" data-k="mean">${esc(nameOf(guide, 'mean_square'))}</span><span class="t op" data-k="plus">+</span><span class="t" data-k="eps">${esc(nameOf(guide, 'rms_epsilon'))}</span><span class="t" data-k="close">)</span>`
      : `<span class="t" data-k="lhs">rms(<var class="c-act">h</var>)</span><span class="t op" data-k="eq">=</span><span class="t" data-k="open">√(</span><span class="t" data-k="mean">mean(<var class="c-act">h</var><sup>2</sup>)</span><span class="t op" data-k="plus">+</span><span class="t" data-k="eps"><var>ε</var></span><span class="t" data-k="close">)</span>`;
    const F2 = GD
      ? `<span class="t c-act" data-k="lhs">size</span><span class="t op" data-k="eq">=</span><span class="t" data-k="open">√(</span><span class="t num" data-k="meanv">${f(R.mean[r])}</span><span class="t op" data-k="plus">+</span><span class="t" data-k="eps">${esc(nameOf(guide, 'rms_epsilon'))}</span><span class="t" data-k="close">)</span><span class="t op" data-k="eq2">=</span><span class="t num" data-k="val">${f(R.root[r])}</span>`
      : `<span class="t" data-k="lhs">rms(<var class="c-act">h</var>)</span><span class="t op" data-k="eq">=</span><span class="t" data-k="open">√(</span><span class="t num" data-k="meanv">${f(R.mean[r])}</span><span class="t op" data-k="plus">+</span><span class="t" data-k="eps"><var>ε</var></span><span class="t" data-k="close">)</span><span class="t op" data-k="eq2">=</span><span class="t num" data-k="val">${f(R.root[r])}</span>`;
    const F3 = GD
      ? `<span class="t" data-k="n">${word('normalized', 'c-act', 'evened-out values')}</span><span class="t op" data-k="eq">=</span><span class="t" data-k="h">${word('residual_stream', 'c-act')}</span><span class="t op" data-k="div">÷</span><span class="t" data-k="lhs">size</span><span class="t op" data-k="dot">×</span><span class="t" data-k="s">${word('gain', 'c-w')}</span>`
      : `<span class="t" data-k="n"><var class="c-act">n</var></span><span class="t op" data-k="eq">=</span><span class="t" data-k="h"><var class="c-act">h</var></span><span class="t op" data-k="dot">·</span><span class="t" data-k="s"><var class="c-w">s</var></span><span class="t op" data-k="div">/</span><span class="t" data-k="lhs">rms(<var class="c-act">h</var>)</span>`;
    Z.F1 = K.formula(g, { ...fpos, o: 1, html: F1 });
    Z.F2 = K.formula(g, { ...fpos, o: 0, html: F2 });
    Z.F3 = K.formula(g, { ...fpos, o: 0, html: F3 });
    Z.sNote = K.actor(g, { x: 90, y: GD ? 290 : 830, o: 0 });
    K.el('text', { class: 'xs-small', text: `${T('× gain', '× gain s')} = [${R.s.map((v) => f(v, 1)).join(', ')}] (learned, starts at 1)` }, Z.sNote);
  }

  // --- Projections: Expert, one table at a time; Guided, both tables at once ---
  {
    const Z = l2('proj'); S.P = Z;
    const g = Z.g;
    if (GD) {
      Z.head = K.actor(g, { o: 1 }); K.el('text', { x: 90, y: 136, class: 'xs-title', text: 'All at once: two tables of weights' }, Z.head);
      Z.F = K.formula(g, { ...fpos, o: 1, html: `<span class="t">${word('up', 'c-act')}</span><span class="t op">and</span><span class="t">${word('gate', 'c-gate')}</span><span class="t op">=</span><span class="t">${word('normalized', 'c-act', 'evened-out values')}</span><span class="t op">×</span><span class="t">${word('matrix', 'c-w', 'two tables of weights')}</span>` });
      Z.n = K.vector(g, { x: 800, y: 312, values: M.rms.n[r], role: 'act', w: 210, h: 82, gap: 30, size: 36, o: 1 });
      const nl = K.actor(g, { x: 532, y: 324, o: 1 }); K.el('text', { 'text-anchor': 'end', class: 'xg-name-s', text: 'evened-out values' }, nl);
      const mat = (x, W, key, cx, vals, lab, rl) => {
        const m = K.matrix(g, { x, y: 590, rows: W, role: 'w', w: 170, h: 76, gap: 22, size: 30, o: 1 });
        const ml = K.actor(g, { x, y: 470, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: nameOf(guide, key) }, ml);
        const col = K.vector(g, { x: cx, y: 590, values: vals, dir: 'col', role: rl, w: 170, h: 76, gap: 22, size: 30, o: 1, bracket: false });
        const cl = K.actor(g, { x: cx, y: 470, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: lab }, cl);
        return { m, col };
      };
      Z.U = mat(380, M.up.W, 'up_weights', 720, [null, null], nameOf(guide, 'up'), 'act');
      Z.G = mat(1080, M.gate.W, 'gate_weights', 1420, [null, null], nameOf(guide, 'gate'), 'gate');
      Z.cap = K.actor(g, { x: 800, y: 742, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xs-lab', text: 'one row per neuron: both tables use the same evened-out values' }, Z.cap);
    } else {
      Z.head = head2(g, 'Up projection', 'each neuron: one dot product');
      Z.headG = K.actor(g, { o: 0 }); K.el('text', { x: 90, y: 136, class: 'xs-title', text: 'Gate projection' }, Z.headG); K.el('text', { x: 90, y: 190, class: 'xs-lab', text: 'same mechanism, its own weights' }, Z.headG);
      Z.n = K.vector(g, { x: 700, y: 300, values: M.rms.n[r], role: 'act', w: 250, h: 100, gap: 40, size: 44, label: '<tspan class="xs-math">n</tspan>', o: 1 });
      hover(Z.n.lab, 'normalized');
      Z.Wu = K.matrix(g, { x: 700, y: 625, rows: M.up.W, role: 'w', w: 250, h: 92, gap: 40, size: 40, o: 1 });
      Z.Wg = K.matrix(g, { x: 700, y: 625, rows: M.gate.W, role: 'w', w: 250, h: 92, gap: 40, size: 40, o: 0 });
      const wlab = (key, s) => { const a = K.actor(g, { x: 360, y: 640, o: key === 'up_weights' ? 1 : 0 }); const t = K.el('text', { 'text-anchor': 'end', class: 'xi-vlabel' }, a); t.innerHTML = sub('W', s); hover(t, key); return a; };
      Z.WuL = wlab('up_weights', 'up');
      Z.WgL = wlab('gate_weights', 'gate');
      Z.rowY = [559, 691];
      Z.dockY = 446 - 625; // relative to the matrix centre
      Z.times = K.actor(g, { o: 0 });
      for (const x of [555, 845]) K.el('text', { x, y: 412, 'text-anchor': 'middle', class: 'xi-times-s', text: '×' }, Z.times);
      Z.u = K.vector(g, { x: 1215, y: 625, values: [null, null], dir: 'col', role: 'act', w: 220, h: 92, gap: 40, size: 40, label: '<tspan class="xs-math">u</tspan>', o: 1, bracket: false });
      Z.gv = K.vector(g, { x: 1450, y: 625, values: [null, null], dir: 'col', role: 'act', w: 220, h: 92, gap: 40, size: 40, label: '<tspan class="xs-math">g</tspan>', o: 0, bracket: false });
      hover(Z.u.lab, 'up'); hover(Z.gv.lab, 'gate');
      const prods = (terms) => terms.map((row, j) => row.map((v, k) => K.cell(g, { x: [555, 845][k], y: Z.rowY[j], w: 230, h: 84, value: v, size: 38, role: 'act', o: 0, cls: 'xi-prod' })));
      Z.pu = prods(M.up.terms[r]);
      Z.pg = prods(M.gate.terms[r]);
      Z.sumF = K.actor(g, { x: 800, y: 828, o: 0 });
      const sf = K.el('text', { 'text-anchor': 'middle', class: 'xi-sum' }, Z.sumF);
      const t = M.up.terms[r][0];
      sf.innerHTML = `<tspan class="xs-math">u</tspan><tspan dy="0.3em" font-size="66%">0</tspan><tspan dy="-0.3em"> = ${f(t[0])} + ${f(t[1])} = </tspan><tspan class="xi-sum-v">${f(M.up.pre[r][0])}</tspan>`;
      Z.F = K.formula(g, { ...fpos, o: 1, html: '<span class="t"><var class="c-act">u</var></span><span class="t op">=</span><span class="t"><var class="c-act">n</var></span><span class="t op">·</span><span class="t"><var class="c-w">W</var><sub>up</sub><sup>⊤</sup></span>' });
      Z.FG = K.formula(g, { ...fpos, o: 0, html: '<span class="t"><var class="c-act">g</var></span><span class="t op">=</span><span class="t"><var class="c-act">n</var></span><span class="t op">·</span><span class="t"><var class="c-w">W</var><sub>gate</sub><sup>⊤</sup></span>' });
    }
  }

  // --- The gate multiplier (SwiGLU) ---
  {
    const Z = l2('swi'); S.W = Z;
    const g = Z.g;
    head2(g, T('The gate multiplier', 'SwiGLU'), T('', 'the gate scales each up value'));
    Z.plot = K.actor(g, { o: 1 });
    const pg = Z.plot;
    for (const gx of [-2, -1, 1]) K.el('path', { d: `M${PX(gx)} ${PLOT.y0}V${PLOT.y1}`, class: 'xs-gridline' }, pg);
    for (const gy of [1]) K.el('path', { d: `M${PLOT.x0} ${PY(gy)}H${PLOT.x1}`, class: 'xs-gridline' }, pg);
    K.el('path', { d: `M${PLOT.x0} ${PY(0)}H${PLOT.x1 + 20}`, class: 'xs-axis' }, pg);
    K.el('path', { d: `M${PX(0)} ${PLOT.y1}V${PLOT.y0 - 10}`, class: 'xs-axis' }, pg);
    for (const gx of [-2, -1, 1]) K.el('text', { x: PX(gx), y: PY(0) + 44, 'text-anchor': 'middle', class: 'xs-small', text: f(gx, 0) }, pg);
    K.el('text', { x: PX(0) - 18, y: PY(1) + 9, 'text-anchor': 'end', class: 'xs-small', text: '1' }, pg);
    if (GD) {
      // Axis names inside the frame the camera rides into (the dip), above the axis.
      K.el('text', { x: PLOT.x1, y: PY(0) - 18, 'text-anchor': 'end', class: 'xg-name-s', text: 'gate value →' }, pg);
      K.el('text', { x: PX(0) + 20, y: PLOT.y0 + 6, class: 'xg-name-s', text: 'gate multiplier' }, pg);
    } else {
      hover(K.el('text', { x: PLOT.x1 + 34, y: PY(0) + 10, class: 'xi-axis-lab', text: 'g' }, pg), 'gate');
      const yl = K.el('text', { x: PX(0) + 20, y: PLOT.y0 + 6, class: 'xi-axis-lab' }, pg); yl.innerHTML = 'SiLU(<tspan class="xs-math">g</tspan>)'; hover(yl, 'silu');
    }
    let d = '';
    for (let i = 0; i <= 160; i++) { const gx = PLOT.gx0 + (PLOT.gx1 - PLOT.gx0) * i / 160; d += `${i ? 'L' : 'M'}${PX(gx).toFixed(2)} ${PY(silu(gx)).toFixed(2)}`; }
    Z.curve = K.el('path', { d, class: 'xs-curve' }, pg);
    Z.curve.dataset.draw0 = '0';
    K.setDrawn(Z.curve, 0);
    Z.F = K.formula(g, { ...fpos, o: 1, html: GD
      ? `<span class="t c-gate">gate multiplier</span><span class="t op">=</span><span class="t c-gate">gate value</span><span class="t op">×</span><span class="t">${esc(nameOf(guide, 'sigmoid'))} of the gate value</span>`
      : '<span class="t">SiLU(<var class="c-act">g</var>)</span><span class="t op">=</span><span class="t"><var class="c-act">g</var></span><span class="t op">·</span><span class="t">σ(<var class="c-act">g</var>)</span>' });
    const G = M.gate.out[r], SV = M.sw.silu[r];
    Z.dots = [0, 1].map((j) => {
      const a = K.actor(g, { o: 0, cls: 'xk-role-gate' });
      const guide2 = K.el('path', { d: `M${PX(G[j])} ${PY(0)}V${PY(SV[j])}H${PX(0)}`, class: 'xs-guide' }, a);
      const c = K.el('circle', { r: 13, cx: PX(G[j]), cy: PY(SV[j]), class: 'xs-dot' }, a);
      return { a, guide: guide2, c };
    });
    Z.riders = [0, 1].map(() => { const c = K.el('circle', { r: 13, class: 'xs-dot xk-role-gate', cx: PX(0), cy: PY(0) }, g); c.style.opacity = '0'; return c; });
    Z.ptr = K.actor(g, { o: 0, cls: 'xi-silu-ptr xk-role-gate' });
    Z.ptr.dataset.ptr = 'silu';
    Z.ptrGuide = K.el('path', { d: `M${PX(0)} ${PY(0)}V${PY(0)}H${PX(0)}`, class: 'xs-guide' }, Z.ptr);
    Z.ptrHalo = K.el('circle', { r: 24, cx: PX(0), cy: PY(0), class: 'xi-ptr-halo' }, Z.ptr);
    Z.ptrDot = K.el('circle', { r: 13, cx: PX(0), cy: PY(0), class: 'xs-dot' }, Z.ptr);
    Z.gIn = [0, 1].map((j) => { const a = K.actor(g, { x: PX(G[j]), y: PY(0), o: 0, cls: 'xk-role-act' }); K.el('circle', { r: 11, class: 'xs-dot' }, a); return a; });
    Z.lab = [0, 1].map((j) => {
      const right = j === 0;
      if (GD) {
        // Guided: a readout in the empty upper left of the dip's frame (clear of the curve and the subtitles),
        // and a small index badge beside each point.
        const ax = 150, ay = 528 + j * 50;
        const a = K.actor(g, { x: ax, y: ay, o: 0 });
        const t = K.el('text', { class: 'xi-pt-lab xi-readout' }, a);
        t.innerHTML = `neuron ${j + 1}: gate ${f(G[j], 3)} <tspan class="xi-pt-strong">→ multiplier ${f(SV[j], 3)}</tspan>`;
        const bd = K.el('g', { transform: `translate(${PX(G[j]) + (right ? 30 : -30) - ax} ${PY(SV[j]) - 30 - ay})` }, a);
        K.el('circle', { r: 17, class: 'xi-idx' }, bd);
        K.el('text', { y: 8, 'text-anchor': 'middle', class: 'xi-idx-t', text: String(j + 1) }, bd);
        return a;
      }
      // Expert: under the points; the right one below the axis's numbers, clear of the 1.
      const a = K.actor(g, { x: PX(G[j]) + (right ? 30 : -30), y: PY(SV[j]) + (right ? 112 : 66), o: 0 });
      const t1 = K.el('text', { 'text-anchor': right ? 'start' : 'end', class: 'xi-pt-lab' }, a);
      t1.innerHTML = `<tspan class="xs-math">g</tspan><tspan dy="0.3em" font-size="66%">${j}</tspan><tspan dy="-0.3em"> = ${f(G[j])}</tspan>`;
      const t2 = K.el('text', { y: 40, 'text-anchor': right ? 'start' : 'end', class: 'xi-pt-lab xi-pt-strong' }, a);
      t2.innerHTML = `SiLU = ${f(SV[j])}`;
      return a;
    });
    // up value times gate multiplier: the plot steps aside
    Z.mul = [0, 1].map((j) => {
      const y = [430, 610][j];
      const a = K.actor(g, { o: 0 });
      const u = K.cell(a, { x: 900, y, w: 200, h: 96, value: M.sw.u[r][j], size: 40, role: 'act', o: 1 });
      K.el('text', { x: 1030, y: y + 14, 'text-anchor': 'middle', class: 'xi-times', text: '×' }, a);
      const s = K.cell(a, { x: 1160, y, w: 200, h: 96, value: M.sw.silu[r][j], size: 40, role: 'gate', o: 1 });
      K.el('text', { x: 1290, y: y + 14, 'text-anchor': 'middle', class: 'xi-times', text: '=' }, a);
      const out = K.cell(a, { x: 1420, y, w: 200, h: 96, value: null, size: 40, role: 'gate', o: 1 });
      return { a, u, s, out };
    });
    Z.mulHead = K.actor(g, { o: 0 });
    const heads = GD ? [[900, 'up value'], [1160, 'multiplier'], [1420, 'output']] : [[900, 'u'], [1160, 'SiLU(g)'], [1420, 'a']];
    for (const [x, t] of heads) {
      const e = K.el('text', { x, y: 340, 'text-anchor': 'middle', class: GD ? 'xg-name-s' : 'xi-col-lab' }, Z.mulHead);
      if (GD) e.textContent = t; else { e.innerHTML = t === 'SiLU(g)' ? 'SiLU(<tspan class="xs-math">g</tspan>)' : `<tspan class="xs-math">${t}</tspan>`; hover(e, { u: 'up', 'SiLU(g)': 'silu', a: 'gated' }[t]); }
    }
  }

  // --- Down projection ---
  {
    const Z = l2('down'); S.D = Z;
    const g = Z.g;
    head2(g, 'Down projection', 'recombine the neurons into two numbers');
    Z.a = K.vector(g, { x: 700, y: 300, values: M.sw.a[r], role: 'gate', w: 250, h: 100, gap: 40, size: 44, label: GD ? name('gated', 'xg-name', 'short') : '<tspan class="xs-math">a</tspan>', o: 1 });
    if (!GD) hover(Z.a.lab, 'gated');
    Z.W = K.matrix(g, { x: 700, y: 625, rows: M.down.W, role: 'w', w: 250, h: 92, gap: 40, size: 40, o: 1 });
    Z.WL = K.actor(g, { x: 360, y: 640, o: 1 }); const wl = K.el('text', { 'text-anchor': 'end', class: GD ? 'xg-name' : 'xi-vlabel' }, Z.WL);
    if (GD) wl.textContent = nameOf(guide, 'down_weights'); else { wl.innerHTML = sub('W', 'down'); hover(wl, 'down_weights'); }
    Z.dockY = 446 - 625; Z.rowY = [559, 691];
    Z.times = K.actor(g, { o: 0 });
    for (const x of [555, 845]) K.el('text', { x, y: 412, 'text-anchor': 'middle', class: 'xi-times-s', text: '×' }, Z.times);
    Z.d = K.vector(g, { x: 1250, y: 625, values: [null, null], dir: 'col', role: 'act', w: 220, h: 92, gap: 40, size: 40, label: GD ? name('correction', 'xg-name-s') : '<tspan class="xs-math">δ</tspan>', o: 1, bracket: false });
    if (!GD) hover(Z.d.lab, 'correction');
    Z.p = M.down.terms[r].map((row, j) => row.map((v, k) => K.cell(g, { x: [555, 845][k], y: Z.rowY[j], w: 230, h: 84, value: v, size: 38, role: 'act', o: 0, cls: 'xi-prod' })));
    Z.F = K.formula(g, { ...fpos, o: 1, html: GD
      ? `<span class="t">${word('correction', 'c-act')}</span><span class="t op">=</span><span class="t">${word('gated', 'c-gate', 'neuron outputs')}</span><span class="t op">×</span><span class="t">${word('down_weights', 'c-w')}</span>`
      : '<span class="t"><var class="c-act">δ</var></span><span class="t op">=</span><span class="t"><var class="c-gate">a</var></span><span class="t op">·</span><span class="t"><var class="c-w">W</var><sub>down</sub><sup>⊤</sup></span>' });
  }

  // --- Residual add ---
  {
    const Z = l2('add'); S.A = Z;
    const g = Z.g, A = M.res;
    head2(g, T('Add back', 'Residual add'), 'the block only adds a correction');
    Z.F = K.formula(g, { ...fpos, o: 1, html: GD
      ? `<span class="t">${word('new_hidden', 'c-act', 'new running values')}</span><span class="t op">=</span><span class="t">${word('residual_stream', 'c-act')}</span><span class="t op">+</span><span class="t">${word('correction', 'c-act')}</span>`
      : '<span class="t"><var class="c-act">h</var>′</span><span class="t op">=</span><span class="t"><var class="c-act">h</var></span><span class="t op">+</span><span class="t"><var class="c-act">δ</var></span>' });
    const X = [820, 1120];
    Z.h = K.vector(g, { x: 970, y: 340, values: A.h[r], role: 'act', w: 260, h: 100, gap: 40, size: 44, o: 1, bracket: false });
    Z.d = K.vector(g, { x: 970, y: 490, values: A.d[r], role: 'act', w: 260, h: 100, gap: 40, size: 44, o: 1, bracket: false });
    Z.hp = K.vector(g, { x: 970, y: 680, values: [null, null], role: 'act', w: 260, h: 100, gap: 40, size: 44, o: 1, bracket: false });
    Z.labs = K.actor(g, { o: 1 });
    const labs = GD ? [[356, running], [506, nameOf(guide, 'correction')], [696, 'new running values']] : [[356, 'h'], [506, 'δ'], [696, 'h′']];
    for (const [y, t] of labs) {
      const e = K.el('text', { x: 660, y, 'text-anchor': 'end', class: GD ? 'xg-name' : 'xi-vlabel-s' }, Z.labs);
      e.textContent = t;
      if (!GD) hover(e, { h: 'hidden', 'δ': 'correction', 'h′': 'new_hidden' }[t]);
    }
    // Guided names are longer than the symbols: the roads and the plus sign stop short of them.
    Z.plusSign = K.actor(g, { x: GD ? 400 : 560, y: 510, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xi-plus-sign', text: '+' }, Z.plusSign);
    Z.rule = K.actor(g, { o: 1 }); K.el('path', { d: `M${X[0] - 300} 585H${X[1] + 150}`, class: 'xi-rule' }, Z.rule);
    Z.inSkip = K.arrow(g, { d: `M70 240C240 240 330 340 ${GD ? 360 : X[0] - 230} 340`, role: 'act', width: 5, head: 18, label: T('shortcut', 'skip path'), labelAt: 0.3, labelDy: -26, dashed: true, o: 0 });
    Z.inBlock = K.arrow(g, { d: `M70 490H${GD ? 380 : X[0] - 300}`, role: 'act', width: 5, head: 18, label: GD ? undefined : 'from the block', labelAt: 0.45, labelDy: -26, o: 0 });
    Z.ghosts = [0, 1].map((i) => [K.cell(g, { x: X[i], y: 340, w: 260, h: 100, value: A.h[r][i], size: 44, role: 'act', o: 0 }), K.cell(g, { x: X[i], y: 490, w: 260, h: 100, value: A.d[r][i], size: 44, role: 'act', o: 0 })]);
    Z.skipPulse = new K.Pulse(g, { r: 12, role: 'act' });
    Z.backPulse = new K.Pulse(g, { r: 12, role: 'grad' });
  }

  // ===== The output projection close-up (out.nodes): a panel inside its box =====
  {
    const p = K.panel(g0, { ...OPN, h: OPN.w * 9 / 16 });
    const Z = { p }; S.O = Z;
    Z.g = region(K.actor(p.g, { o: 0 }), 'out.nodes', 'xs-out');
    const g = Z.g, O = M.out;
    K.el('rect', { x: -60, y: -60, width: 1720, height: 1020, rx: 60, class: 'xi-l2bg' }, g);
    K.grid(g, { cls: 'xi-l2grid' });
    const hd = K.actor(g, { o: 1 }); K.el('text', { x: 90, y: 150, class: 'xs-title', text: 'Output projection' }, hd);
    if (GD) { const sb = K.actor(g, { o: 1 }); K.el('text', { x: 90, y: 204, class: 'xs-lab', text: 'two output neurons: weigh, add, then add a bias' }, sb); }
    const dO = 2;
    Z.wires = [0, 1].map((i) => [0, 1].map((k) => K.wire(g, { from: { x: OX.src + 54, y: OY[k] }, to: { x: OX.unit - 62, y: OY[i] }, chipX: OX.chip, chipY: OCY[i][k], w: 150, h: 50, value: O.W[i][k], digits: 3, size: 28, role: 'w' })));
    Z.src = [0, 1].map((k) => K.node(g, { x: OX.src, y: OY[k], r: 54, value: M.fin.n[r][k], digits: 3, size: 32, o: 1 }));
    const sl = K.actor(g, { x: OX.src, y: OY[1] + 54 + 46, o: 1 }); K.el('text', { 'text-anchor': 'middle', class: 'xg-name-s', text: 'evened-out values' }, sl);
    Z.bias = [0, 1].map((i) => {
      const y = i ? 540 : 300;
      const a = K.actor(g, { o: 1 });
      K.el('path', { d: `M${OX.unit} ${y + 22}V${OY[i] - 62}`, class: 'xi-flow' }, a);
      const c = K.chip(a, { x: OX.unit, y, w: 150, h: 44, value: O.b[i], digits: 3, size: 26, role: 'w' });
      K.el('text', { x: OX.unit - 75 - 14, y: y + 9, 'text-anchor': 'end', class: 'xi-port-t', text: 'bias +' }, a);
      return { a, c };
    });
    Z.unit = [0, 1].map((i) => K.node(g, { x: OX.unit, y: OY[i], r: 62, role: 'w', value: null, digits: dO, size: 36, o: 1, cls: 'xk-unit' }));
    Z.outLab = [0, 1].map((i) => { const a = K.actor(g, { x: OX.scale0, y: OY[i] - 30, o: 1 }); K.el('text', { class: 'xg-name', text: nameOf(guide, ['enjoyment_score', 'sleepiness_score'][i]) }, a); return a; });
    // The 0-to-1 target scale beside each score; the axis reaches far enough for the scores (nothing clipped).
    const lo = Math.min(0, ...O.y[r]) * 1.15, hi = 1;
    const sx = (v) => OX.scale0 + (v - lo) / (hi - lo) * (OX.scale1 - OX.scale0);
    Z.scales = [0, 1].map((i) => {
      const y = OY[i] + 40;
      const a = K.actor(g, { o: 0 });
      K.el('path', { d: `M${OX.scale0} ${y}H${OX.scale1}`, class: 'xs-axis' }, a);
      K.el('path', { d: K.rrect(sx(0), y - 12, sx(1) - sx(0), 24, 12), class: 'xi-scale-band' }, a);
      K.el('text', { x: sx(0), y: y + 44, 'text-anchor': 'middle', class: 'xi-scale-t', text: '0' }, a);
      K.el('text', { x: sx(1), y: y + 44, 'text-anchor': 'middle', class: 'xi-scale-t', text: '1' }, a);
      const m = K.actor(a, { x: sx(O.y[r][i]), y, o: 1, cls: 'xk-role-act' });
      K.el('circle', { r: 13, class: 'xs-dot' }, m);
      K.el('text', { y: -24, 'text-anchor': 'middle', class: 'xi-scale-v', text: f(O.y[r][i], 2) }, m);
      return a;
    });
    Z.pulses = [0, 1, 2, 3].map(() => new K.Pulse(g, { r: 10, role: 'act' }));
  }
  K.resetTree(g0);
  return S;
}

// ---------- states (instant, cumulative over the track's own sequence) ----------
const show = (...gs) => gs.forEach((g) => g && K.pose(g.g || g, { o: 1 }));
const hideA = (...gs) => gs.forEach((g) => g && K.pose(g.g || g, { o: 0 }));
const L0all = (S) => [...Object.values(S.b), ...S.a0];
const lit = (w, on = true) => K.pose(w.glow, { o: on ? 1 : 0 });
const wiresOf = (Z) => Z.wires.flat().flatMap((w) => (w.up ? [...w.up, ...w.gate] : [w]));

const ENTER = {
  title(S) { show(S.title, ...L0all(S)); },
  // The question: two made-up evenings, the input features, the two scores, the interaction.
  'g-story'(S) { hideA(S.title); show(S.story); },
  'g-features'(S) { hideA(S.story); show(S.inNG); },
  'g-scores'(S) { show(S.outNG); },
  'g-interaction'(S) { hideA(S.inNG, S.outNG); show(S.story, S.storyNote, ...S.cards.map((c) => c.foot)); S.cards[1].ring.style.opacity = '1'; },
  story(S) { hideA(S.title); show(S.story, ...(S.storyLines || []), S.storyNote); },
  input(S) { hideA(S.title, S.story); show(S.vx, S.vh); },
  // Neurons: the input projection's node view, one neuron at a time, then the table.
  'g-units'(S) { hideA(S.story); K.pose(S.b.ip.face, { o: 0 }); show(S.U.g); },
  'g-unit1'(S) { const Z = S.U; Z.wires[0].forEach((w) => lit(w)); Z.wires[1].forEach((w) => K.pose(w.g, { o: 0.25 })); show(...Z.tIn[0], ...Z.tOut[0]); },
  'g-unit1-sum'(S, M) { const Z = S.U; hideA(...Z.tOut[0]); show(Z.sum[0], Z.unitTag); hideA(Z.unitLab[0]); Z.unitN[0].num.set(M.inProj.out[ROW][0]); },
  'g-unit2'(S, M) {
    const Z = S.U;
    hideA(...Z.tIn[0], Z.sum[0]); Z.wires[0].forEach((w) => { lit(w, false); K.pose(w.g, { o: 1 }); });
    Z.wires[1].forEach((w) => { K.pose(w.g, { o: 1 }); lit(w); });
    show(Z.sum[1], Z.band); Z.unitN[1].num.set(M.inProj.out[ROW][1]);
  },
  'g-units-matrix'(S) { const Z = S.U; hideA(Z.view, Z.subT); show(Z.mat, Z.F); },
  units(S) { hideA(S.story); K.pose(S.b.ip.face, { o: 0 }); show(S.U.g); },
  block(S) { hideA(S.vx, S.vh, S.U.g); show(S.l1); for (const b of Object.values(S.b)) K.pose(b.face, { o: 1 }); K.pose(S.b.blk.face, { o: 0 }); },
  'rms-intro'(S) { faces(S, 0); show(S.R.g); },
  'rms-square'(S, M) { const Z = S.R; hideA(Z.barsG); show(Z.sqG, ...Z.sqLab); Z.sqs.forEach((p, i) => K.setShape(p, Z.sqD(M.rms.h[ROW][i], Z.RY[i]))); },
  'rms-mean'(S) { const Z = S.R; K.pose(Z.axis, { o: 0 }); hideA(...Z.sqLab); Z.sqs.forEach((p) => K.setShape(p, Z.meanD)); Z.sqs[1].style.opacity = '0'; show(Z.meanLab); },
  'rms-root'(S) { const Z = S.R; show(Z.dim, Z.inv, Z.F2); hideA(Z.F1); },
  'rms-scale'(S, M) {
    const Z = S.R, R = M.rms;
    hideA(Z.sqG, Z.meanLab, Z.dim, Z.inv, Z.F2, Z.labH); show(Z.barsG, Z.F3, Z.labN, Z.sNote, Z.axis);
    Z.bars.forEach((p, i) => K.setShape(p, Z.barD(R.n[ROW][i], Z.RY[i])));
    Z.cells.forEach((c, i) => c.num.set(R.n[ROW][i]));
  },
  'g-rms-recap'() {},
  // Gated hidden neurons (Guided): the node view on the block's coordinates, the shortcut above.
  'g-gated'(S) { hideA(S.R.g, S.road, S.l1Head, S.hin); K.pose(S.plus, { o: 0.4 }); K.pose(S.aOut.g, { o: 0 }); show(S.GV.g); },
  'g-gated-up'(S, M) { const N = S.GV.neurons[0]; S.GV.wires[0].up.forEach((w) => lit(w)); show(...S.GV.tags[0].up); N.up.num.set(M.up.out[ROW][0]); },
  'g-gated-gate'(S, M) {
    const Z = S.GV, N = Z.neurons[0], N2 = Z.neurons[1];
    hideA(...Z.tags[0].up); Z.wires[0].gate.forEach((w) => lit(w)); show(...Z.tags[0].gate); N.gate.num.set(M.gate.out[ROW][0]);
    N2.up.num.set(M.up.out[ROW][1]); N2.gate.num.set(M.gate.out[ROW][1]);
  },
  'silu-curve'(S) { hideA(S.R.g, S.GV?.g, S.P.g); show(S.W.g); K.setDrawn(S.W.curve, 1); },
  'silu-ride'(S) { show(...S.W.dots.map((d) => d.a), ...S.W.lab); },
  'g-gated-out'(S, M) {
    const Z = S.GV, N = Z.neurons[0];
    hideA(S.W.g, ...Z.tags[0].gate); wiresOf(Z).forEach((w) => lit(w, false));
    show(Z.g, N.mulG, N.outG, Z.outLab);
    N.up.num.set(M.up.out[ROW][0]); N.gate.num.set(M.gate.out[ROW][0]); N.mul.num.set(M.sw.silu[ROW][0]); N.out.num.set(M.sw.a[ROW][0]);
  },
  'g-gated-two'(S, M) {
    const N = S.GV.neurons[1];
    show(N.mulG, N.outG);
    N.up.num.set(M.up.out[ROW][1]); N.gate.num.set(M.gate.out[ROW][1]); N.mul.num.set(M.sw.silu[ROW][1]); N.out.num.set(M.sw.a[ROW][1]);
  },
  'g-gated-matrix'(S, M) { const Z = S.P; hideA(S.GV.g); show(Z.g); Z.U.col.cells.forEach((c, j) => c.num.set(M.up.out[ROW][j])); Z.G.col.cells.forEach((c, j) => c.num.set(M.gate.out[ROW][j])); },
  'proj-intro'(S) { hideA(S.R.g, S.W.g); show(S.P.g); },
  'proj-dot'(S, M) { const Z = S.P; Z.u.cells[0].num.set(M.up.out[ROW][0]); show(Z.sumF); },
  'proj-ff'(S, M) {
    const Z = S.P;
    hideA(Z.sumF, Z.Wu, Z.WuL, Z.head, Z.F); show(Z.Wg, Z.WgL, Z.headG, Z.FG, Z.gv);
    Z.u.cells[1].num.set(M.up.out[ROW][1]);
    Z.gv.cells.forEach((c, j) => c.num.set(M.gate.out[ROW][j]));
  },
  'swiglu-mul'(S, M) {
    const Z = S.W;
    hideA(S.P.g, S.GV?.g); show(Z.g); K.setDrawn(Z.curve, 1);
    K.pose(Z.plot, { o: 0.22 }); hideA(...Z.lab); Z.dots.forEach((d) => K.pose(d.a, { o: 0.22 }));
    show(...Z.mul.map((m) => m.a), Z.mulHead);
    Z.mul.forEach((m, j) => m.out.num.set(M.sw.a[ROW][j]));
  },
  'g-swiglu-recap'() {},
  // Recombine (Guided): the down weights as each neuron's outgoing lines, the shortcut above.
  'g-down'(S, M) { hideA(S.W.g); show(S.DV.g); S.DV.tgt.forEach((t, i) => t.num.set(M.down.out[ROW][i])); },
  down(S, M) { hideA(S.W.g, S.DV?.g); show(S.D.g); S.D.d.cells.forEach((c, j) => c.num.set(M.down.out[ROW][j])); },
  residual(S, M) { hideA(S.D.g); show(S.A.g, S.A.inSkip.g, S.A.inBlock.g, S.hout); S.A.hp.cells.forEach((c, j) => c.num.set(M.res.out[ROW][j])); },
  'g-add-recap'() {},
  'g-out-norm'(S) {
    hideA(S.A.g, S.l1); faces(S, 1); show(S.road, S.hin, S.aOut); K.pose(S.plus, { o: 1 });
    K.pose(S.b.blk.face, { o: 1 }); show(S.vhp, S.vnf);
  },
  'g-out-units'(S, M) { hideA(S.vhp, S.vnf); K.pose(S.b.op.face, { o: 0 }); show(S.O.g); S.O.unit.forEach((u, i) => u.num.set(M.out.y[ROW][i])); },
  'g-out-scores'(S) { show(...S.O.scales); },
  out(S) { ENTER['g-out-norm'](S); show(S.vy); },
  batch(S) { hideA(S.vhp, S.vnf, S.vy, S.O.g); K.pose(S.b.op.face, { o: 1 }); show(S.X, S.Y, S.Xl, S.Yl); },
  'g-recap'() {},
};
function resetScene(S) {
  K.resetTree(S.root);
  S.R.sqs.forEach((p) => { p.style.opacity = ''; });
  S.W.riders.forEach((c) => { c.style.opacity = '0'; c.setAttribute('cx', String(PX(0))); c.setAttribute('cy', String(PY(0))); });
  if (S.W.ptr) {
    S.W.ptr.style.opacity = '0';
    S.W.ptrDot.setAttribute('cx', String(PX(0))); S.W.ptrDot.setAttribute('cy', String(PY(0)));
    S.W.ptrHalo.setAttribute('cx', String(PX(0))); S.W.ptrHalo.setAttribute('cy', String(PY(0))); S.W.ptrHalo.setAttribute('r', '24');
    S.W.ptrGuide.setAttribute('d', `M${PX(0)} ${PY(0)}V${PY(0)}H${PX(0)}`);
  }
  S.cards?.forEach((c) => { c.ring.style.opacity = '0'; });
  if (S.GV) for (const N of S.GV.neurons) N.ring.style.opacity = '0';
}
function faces(S, o) { for (const c of Object.values(S.c)) K.pose(c.face, { o }); K.pose(S.l1Head, { o }); }

// ---------- transitions (timelines from the previous state) ----------
function dotProduct(tl, Z, W, prods, out, j, at, { speed = 1, sum = null, dockY = Z.dockY, keepRow = false, products = true } = {}) {
  const row = W.rows[j];
  const k = 1 / speed;
  const y0 = row.g._home.y;
  K.ring(tl, row.cells[0], at, { hold: 500 * k }); K.ring(tl, row.cells[1], at, { hold: 500 * k });
  K.tween(tl, row.g, { y: dockY }, at + 120 * k, { dur: 700 * k });
  if (Z.times && !Array.isArray(Z.times)) K.tween(tl, Z.times, { o: 1 }, at + 700 * k, { dur: 200 * k, fade: 200 * k });
  let t = at + 860 * k;
  if (products) prods.forEach((p, i) => K.pop(tl, p.g, t + i * 420 * k, { dur: 460 * k }));
  t += prods.length * 420 * k + 300 * k;
  // products fly into the output cell; the output rolls through the recorded running sums
  const oc = out.g._pose;
  const target = { x: out.vecX + oc.x, y: out.vecY + oc.y };
  prods.forEach((p, i) => {
    const tt = t + i * 380 * k;
    K.tween(tl, p.g, { x: target.x, y: target.y, s: 0.5, o: 0 }, tt, { dur: 520 * k, fade: 520 * k });
    out.cell.num.roll(tl, sum ? sum[i] : null, tt + 380 * k, { dur: 420 * k });
  });
  t += prods.length * 380 * k + 500 * k;
  if (Z.times && !Array.isArray(Z.times)) K.tween(tl, Z.times, { o: 0 }, t - 100 * k, { dur: 200 * k, fade: 200 * k });
  if (!keepRow) K.tween(tl, row.g, { y: y0 }, t, { dur: 600 * k });
  return t + 600 * k;
}
const outCell = (vec, j) => ({ g: vec.g, vecX: vec.cells[j].g._pose.x, vecY: vec.cells[j].g._pose.y, cell: vec.cells[j] });
/** Light a wire: its glow fades in and a pulse runs from the source through the chip to the target. */
function fire(tl, w, pulse, at, { dur = 900 } = {}) {
  K.tween(tl, w.glow, { o: 1 }, at, { dur: 300, fade: 300 });
  K.ring(tl, w.chip, at + 120, { hold: 500 });
  pulse?.run(tl, w.track, at + 80, { dur });
  return at + dur;
}
/** A product tag flies into a cell or node and fades; the value there rolls to the recorded sum. */
function flyInto(tl, tg, to, at, { dur = 560 } = {}) {
  K.tween(tl, tg.g, { x: to.x, y: to.y, s: 0.55, o: 0 }, at, { dur, fade: dur });
  return at + dur;
}
const easeIO = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);

/** Moving pointer along the SiLU gate curve: visits the narrated regions as a pure function of progress. */
function siluTour(tl, Z, startAt, dur, guided) {
  if (!Z.ptr) return startAt;
  const span = Math.max(5600, Math.min(Math.max(dur, 10000) - startAt - 1200, Math.round(Math.max(dur, 10000) * 0.86) - startAt));
  // Piecewise segments [u0, u1, g0, g1, dwell]: glides along SiLU(g) with gentle pauses on each narrated region.
  const segs = guided
    ? [
      [0.00, 0.08, 0.00, 0.00, false],
      [0.08, 0.18, 0.00, 0.00, true],
      [0.18, 0.36, 0.00, 1.85, false],
      [0.36, 0.48, 1.85, 1.85, true],
      [0.48, 0.70, 1.85, -1.28, false],
      [0.70, 0.82, -1.28, -1.28, true],
      [0.82, 0.94, -1.28, 0.35, false],
      [0.94, 1.00, 0.35, 0.35, false],
    ]
    : [
      [0.00, 0.08, -2.70, -2.70, false],
      [0.08, 0.18, -2.70, -2.70, true],
      [0.18, 0.42, -2.70, 1.85, false],
      [0.42, 0.56, 1.85, 1.85, true],
      [0.56, 0.78, 1.85, -1.28, false],
      [0.78, 0.92, -1.28, -1.28, true],
      [0.92, 1.00, -1.28, -1.28, false],
    ];
  const ptr = Z.ptr, dot = Z.ptrDot, halo = Z.ptrHalo, guide = Z.ptrGuide;
  const x0 = PX(0), y0 = PY(0);
  const proxy = { u: 0 };
  tl.add(proxy, {
    u: [0, 1], duration: span, ease: 'linear',
    modifier: (raw) => {
      const u = Math.max(0, Math.min(1, raw));
      const seg = segs.find((s) => u <= s[1]) || segs[segs.length - 1];
      const f = seg[1] > seg[0] ? Math.max(0, Math.min(1, (u - seg[0]) / (seg[1] - seg[0]))) : 1;
      const gx = seg[2] + (seg[3] - seg[2]) * easeIO(f);
      const cx = PX(gx), cy = PY(silu(gx));
      const fadeIn = u < 0.08 ? u / 0.08 : 1;
      const fadeOut = u > 0.92 ? Math.max(0, (1 - u) / 0.08) : 1;
      const op = u <= 0 || u >= 1 ? 0 : Math.min(fadeIn, fadeOut);
      const hr = seg[4] ? 24 + 7 * Math.sin(Math.PI * f) : 22;
      dot.setAttribute('cx', cx.toFixed(2)); dot.setAttribute('cy', cy.toFixed(2));
      halo.setAttribute('cx', cx.toFixed(2)); halo.setAttribute('cy', cy.toFixed(2)); halo.setAttribute('r', hr.toFixed(2));
      guide.setAttribute('d', `M${cx.toFixed(2)} ${y0.toFixed(2)}V${cy.toFixed(2)}H${x0.toFixed(2)}`);
      ptr.style.opacity = op.toFixed(3);
      return raw;
    },
  }, startAt);
  return startAt + span;
}

const PLAY = {
  title(tl, S) {
    K.fadeIn(tl, S.title, 0, { dur: 600, rise: 16 });
    const items = ['in', 'ip', 'blk', 'fn', 'op', 'out'];
    items.forEach((k, i) => { K.pop(tl, S.b[k].g, 300 + i * 150, { dur: 560, stagger: 0 }); if (i < 5) K.drawArrow(tl, S.a0[i], 520 + i * 150, { dur: 420 }); });
    return tl;
  },
  'g-story'(tl, S) {
    K.fadeOut(tl, S.title, 0, { dur: 400 });
    K.fadeIn(tl, S.story, 500, { dur: 600, rise: 14 });
    S.cards.forEach((c, i) => K.pop(tl, c.g, 900 + i * 260, { dur: 600, stagger: 0, from: 0.9 }));
    return tl;
  },
  'g-features'(tl, S) {
    K.fadeOut(tl, S.story, 0, { dur: 500 });
    K.ring(tl, S.b.in, 900, { hold: 900 });
    K.pop(tl, S.inNG, 1000, { dur: 600, from: 0.85 });
    S.inN.forEach((nd, i) => K.ring(tl, nd, 1500 + i * 400, { hold: 700 }));
    return tl;
  },
  'g-scores'(tl, S) {
    K.ring(tl, S.b.out, 600, { hold: 900 });
    K.pop(tl, S.outNG, 900, { dur: 600, from: 0.85 });
    S.outN.forEach((nd, i) => K.ring(tl, nd, 1400 + i * 400, { hold: 700 }));
    return tl;
  },
  'g-interaction'(tl, S, ctx) {
    K.fadeOut(tl, [S.inNG, S.outNG], 0, { dur: 400 });
    K.fadeIn(tl, S.story, 400, { dur: 500 });
    K.fadeIn(tl, S.cards.map((c) => c.foot), 1200, { dur: 500, stagger: 300, rise: 8 });
    K.ring(tl, S.cards[1], 1900, { hold: null });
    K.fadeIn(tl, S.storyNote, 2500, { dur: 600, rise: 10 });
    const dur = narrMs(ctx);
    const b1 = dur > 14000 ? beatAt(dur, 0.56, 5200, 3200) : null;
    if (b1 !== null) {
      K.ring(tl, S.cards[0], b1, { hold: 900 });
      K.pulse(tl, S.storyNote, b1 + 1100, { dur: 640, k: 1.06 });
    }
    return tl;
  },
  story(tl, S, ctx) {
    K.fadeOut(tl, S.title, 0, { dur: 400 });
    K.fadeIn(tl, S.story, 500, { dur: 600, rise: 14 });
    const dur = narrMs(ctx);
    const lines = S.storyLines || [];
    if (dur > 16000 && lines.length >= 2) {
      S.storyX?.rows.forEach((rw, i) => rw.cells.forEach((c) => K.ring(tl, c, 1500 + i * 700, { hold: 600 })));
      const b1 = beatAt(dur, 0.28, 3600, 9000) ?? 3600;
      const b2 = beatAt(dur, 0.48, b1 + 2600, 6000) ?? (b1 + 2600);
      const b3 = beatAt(dur, 0.68, b2 + 2600, 2200) ?? (b2 + 2600);
      K.fadeIn(tl, lines[0], b1, { dur: 600, rise: 10 });
      K.fadeIn(tl, lines[1], b2, { dur: 600, rise: 10 });
      K.fadeIn(tl, S.storyNote, b3, { dur: 600, rise: 10 });
      K.pulse(tl, S.storyNote, b3 + 900, { dur: 600, k: 1.04 });
    } else {
      lines.forEach((lg, i) => K.fadeIn(tl, lg, 900 + i * 350, { dur: 500, rise: 8 }));
      K.fadeIn(tl, S.storyNote, 1600, { dur: 600, rise: 10 });
    }
    return tl;
  },
  input(tl, S) {
    K.fadeOut(tl, S.story, 0, { dur: 400 });
    K.pop(tl, S.vx.g, 700, { dur: 560 });
    S.pulse0.run(tl, S.a0[0].path, 1300, { dur: 800 });
    K.ring(tl, S.b.ip, 1900, { hold: 600 });
    K.pop(tl, S.vh.g, 2300, { dur: 560 });
    return tl;
  },
  'g-units'(tl, S) {
    const Z = S.U;
    K.fadeOut(tl, S.story, 0, { dur: 300 });
    S.pulse0.run(tl, S.a0[0].path, 0, { dur: 800 });
    K.tween(tl, S.b.ip.face, { o: 0 }, 600, { dur: 400 });
    K.fadeIn(tl, Z.g, 800, { dur: 700 });
    wiresOf(Z).forEach((w, i) => K.ring(tl, w.chip, 1700 + i * 220, { hold: 500 }));
    return tl;
  },
  'g-unit1'(tl, S) {
    const Z = S.U;
    Z.wires[1].forEach((w) => K.tween(tl, w.g, { o: 0.25 }, 0, { dur: 500 }));
    [0, 1].forEach((k) => {
      const at = 400 + k * 1500;
      fire(tl, Z.wires[0][k], Z.pulses[k], at);
      K.fadeIn(tl, Z.tIn[0][k], at + 300, { dur: 400 });
      K.pop(tl, Z.tOut[0][k].g, at + 900, { dur: 520 });
    });
    return tl;
  },
  'g-unit1-sum'(tl, S, ctx, M) {
    const Z = S.U, nd = Z.unitN[0];
    const sums = [M.inProj.terms[ROW][0][0], M.inProj.out[ROW][0]];
    Z.tOut[0].forEach((tg, k) => { flyInto(tl, tg, { x: nd.x, y: nd.y }, 300 + k * 700); nd.num.roll(tl, sums[k], 700 + k * 700, { dur: 420 }); });
    K.ring(tl, nd, 1900, { hold: 900 });
    K.fadeIn(tl, Z.sum[0], 2100, { dur: 500, rise: 8 });
    K.fadeOut(tl, Z.unitLab[0], 2700, { dur: 300 });
    K.fadeIn(tl, Z.unitTag, 2900, { dur: 400 });
    return tl;
  },
  'g-unit2'(tl, S, ctx, M) {
    const Z = S.U, nd = Z.unitN[1];
    K.fadeOut(tl, [...Z.tIn[0], Z.sum[0]], 0, { dur: 300 });
    Z.wires[0].forEach((w) => { K.tween(tl, w.glow, { o: 0 }, 0, { dur: 300, fade: 300 }); K.tween(tl, w.g, { o: 1 }, 300, { dur: 400 }); });
    Z.wires[1].forEach((w) => K.tween(tl, w.g, { o: 1 }, 0, { dur: 400 }));
    [0, 1].forEach((k) => fire(tl, Z.wires[1][k], Z.pulses[k], 500 + k * 500, { dur: 800 }));
    nd.num.roll(tl, M.inProj.terms[ROW][1][0], 1500, { dur: 400 });
    nd.num.roll(tl, M.inProj.out[ROW][1], 2000, { dur: 420 });
    K.ring(tl, nd, 2000, { hold: 700 });
    K.fadeIn(tl, Z.sum[1], 2300, { dur: 500, rise: 8 });
    K.fadeIn(tl, Z.band, 3000, { dur: 700 });
    return tl;
  },
  'g-units-matrix'(tl, S) {
    const Z = S.U;
    // The node view folds into the table: each weight chip flies to its cell, one row per neuron.
    const cellAt = (j, k) => ({ x: Z.W.g._pose.x + Z.W.rows[j].cells[k].g._pose.x, y: Z.W.g._pose.y + Z.W.rows[j].g._pose.y });
    K.fadeOut(tl, [Z.band, ...Z.sum, Z.unitTag, ...Z.unitLab, Z.subT], 0, { dur: 300 });
    Z.wires.forEach((row, j) => row.forEach((w, k) => {
      K.tween(tl, w.glow, { o: 0 }, 0, { dur: 300, fade: 300 });
      const c = cellAt(j, k);
      K.tween(tl, w.chip.g, { x: c.x, y: c.y, s: 1.6 }, 300 + (j * 2 + k) * 120, { dur: 900 });
    }));
    K.tween(tl, Z.view, { o: 0 }, 1500, { dur: 500 });
    K.fadeIn(tl, Z.mat, 1350, { dur: 600 });
    K.fadeIn(tl, Z.F, 2000, { dur: 600 });
    Z.W.rows.forEach((rw, i) => rw.cells.forEach((c) => K.ring(tl, c, 2400 + i * 350, { hold: 800 })));
    return tl;
  },
  units(tl, S) {
    const Z = S.U;
    K.fadeOut(tl, [S.vx.g, S.vh.g], 0, { dur: 300 });
    S.pulse0.run(tl, S.a0[0].path, 0, { dur: 800 });
    K.tween(tl, S.b.ip.face, { o: 0 }, 600, { dur: 400 });
    K.fadeIn(tl, Z.g, 800, { dur: 700 });
    wiresOf(Z).forEach((w, i) => K.ring(tl, w.chip, 1700 + i * 200, { hold: 400 }));
    Z.unitN.forEach((nd, i) => K.ring(tl, nd, 2600 + i * 300, { hold: 600 }));
    return tl;
  },
  block(tl, S, ctx) {
    K.fadeOut(tl, [S.vx.g, S.vh.g, S.U.g], 0, { dur: 300 });
    K.tween(tl, S.b.ip.face, { o: 1 }, 100, { dur: 300 });
    K.tween(tl, S.b.blk.face, { o: 0 }, 250, { dur: 400 });
    K.fadeIn(tl, S.l1, 500, { dur: 700 });
    const dur = narrMs(ctx);
    if (S.track === 'expert' && dur > 11000) {
      const b1 = beatAt(dur, 0.22, 1800, 6000);
      const b2 = beatAt(dur, 0.44, (b1 ?? 1800) + 2200, 3600);
      const b3 = beatAt(dur, 0.72, (b2 ?? 4200) + 2400, 1800);
      if (b1 !== null) S.skipPulse.run(tl, S.skip.path, b1, { dur: 1500 });
      if (b2 !== null) {
        ['rms', 'proj', 'swi', 'down'].forEach((k, i) => K.ring(tl, S.c[k], b2 + i * 380, { hold: 450 }));
        K.pulse(tl, S.plus, b2 + 1650, { dur: 560, k: 1.3 });
      }
      if (b3 !== null) S.skipPulse.run(tl, S.skip.path, b3, { dur: 1500 });
    }
    return tl;
  },
  'g-block-roads'(tl, S) {
    S.skipPulse.run(tl, S.skip.path, 300, { dur: 1600 });
    ['rms', 'proj', 'swi', 'down'].forEach((k, i) => K.ring(tl, S.c[k], 2100 + i * 380, { hold: 420 }));
    K.pulse(tl, S.plus, 3700, { dur: 600, k: 1.35 });
    return tl;
  },
  'rms-intro'(tl, S, ctx) {
    tl.add(S.l1Head, { opacity: [S.l1Head._pose?.o ?? 1, 0], duration: 300, ease: 'linear' }, 0); S.l1Head._pose = { ...S.l1Head._pose, o: 0 };
    for (const c of Object.values(S.c)) K.tween(tl, c.face, { o: 0 }, 300, { dur: 500 });
    K.fadeIn(tl, S.R.g, 500, { dur: 700 });
    const dur = narrMs(ctx);
    const b1 = dur > 12500 ? beatAt(dur, 0.48, 3200, 2600) : null;
    if (b1 !== null) {
      S.R.cells.forEach((c, i) => K.ring(tl, c, b1 + i * 420, { hold: 900 }));
      K.pulse(tl, S.R.barsG, b1 + 700, { dur: 640, k: 1.03 });
    }
    return tl;
  },
  'rms-square'(tl, S, ctx, M) {
    const Z = S.R;
    tl.add(Z.sqG, { opacity: [0, 1], duration: 1, ease: 'linear' }, 0); Z.sqG._pose = { ...Z.sqG._pose, o: 1 };
    tl.add(Z.barsG, { opacity: [1, 0.25], duration: 300, ease: 'linear' }, 0);
    Z.sqs.forEach((p, i) => K.reshape(tl, p, Z.sqD(M.rms.h[ROW][i], Z.RY[i]), 200 + i * 450, { dur: 900 }));
    tl.add(Z.barsG, { opacity: [0.25, 0], duration: 300, ease: 'linear' }, 1400); Z.barsG._pose = { ...Z.barsG._pose, o: 0 };
    K.fadeIn(tl, Z.sqLab, 1100, { dur: 400, stagger: 450 });
    return tl;
  },
  'rms-mean'(tl, S) {
    const Z = S.R;
    K.fadeOut(tl, Z.sqLab, 0, { dur: 300 });
    K.tween(tl, Z.axis, { o: 0 }, 200, { dur: 500 });
    K.morph(tl, Z.sqs[0], Z.meanT, 300, { dur: 1300 });
    K.morph(tl, Z.sqs[1], Z.meanT, 300, { dur: 1300 });
    tl.add(Z.sqs[1], { opacity: [1, 0], duration: 400, ease: 'linear' }, 1300);
    K.fadeIn(tl, Z.meanLab, 1500, { dur: 500, rise: 12 });
    return tl;
  },
  'rms-root'(tl, S) {
    const Z = S.R;
    K.fadeIn(tl, Z.dim, 200, { dur: 500 });
    K.formulaMorph(tl, Z.F1, Z.F2, 600, { dur: 1000 });
    K.pop(tl, Z.inv, 1800, { dur: 600 });
    return tl;
  },
  'rms-scale'(tl, S, ctx, M) {
    const Z = S.R, R = M.rms;
    K.fadeOut(tl, [Z.sqG, Z.meanLab, Z.dim, Z.F2], 0, { dur: 400 });
    K.tween(tl, Z.axis, { o: 1 }, 300, { dur: 400 });
    K.tween(tl, Z.inv, { x: Z.AX, y: 360, s: 0.8 }, 200, { dur: 800 });
    K.fadeIn(tl, Z.barsG, 300, { dur: 300 });
    Z.bars.forEach((p, i) => K.reshape(tl, p, Z.barD(R.n[ROW][i], Z.RY[i]), 900, { dur: 1100, ease: 'inOutCubic' }));
    Z.cells.forEach((c, i) => c.num.roll(tl, R.n[ROW][i], 1200 + i * 140, { dur: 520 }));
    K.tween(tl, Z.labH, { o: 0 }, 1200, { dur: 300 }); K.fadeIn(tl, Z.labN, 1350, { dur: 350 });
    K.fadeOut(tl, Z.inv, 1700, { dur: 400 });
    K.fadeIn(tl, Z.F3, 1900, { dur: 500 });
    K.fadeIn(tl, Z.sNote, 2200, { dur: 500 });
    return tl;
  },
  'g-rms-recap'(tl, S) {
    const Z = S.R;
    Z.cells.forEach((c, i) => K.ring(tl, c, 200 + i * 200, { hold: 1600 }));
    K.pulse(tl, Z.barsG, 400, { dur: 700, k: 1.03 });
    return tl;
  },
  'g-gated'(tl, S) {
    const Z = S.GV;
    K.fadeOut(tl, S.R.g, 0, { dur: 500 });
    K.fadeOut(tl, [S.road, S.l1Head, S.hin, S.aOut.g], 300, { dur: 500 });
    K.tween(tl, S.plus, { o: 0.4 }, 300, { dur: 500 });
    K.fadeIn(tl, Z.g, 900, { dur: 700 });
    S.skipPulse.run(tl, S.skip.path, 1700, { dur: 1500 });
    Z.neurons.forEach((N, j) => K.ring(tl, { ring: N.ring }, 2300 + j * 500, { hold: 700 }));
    return tl;
  },
  'g-gated-up'(tl, S, ctx, M) {
    const Z = S.GV, N = Z.neurons[0];
    Z.wires[0].up.forEach((w, k) => { fire(tl, w, Z.pulses[k], 300 + k * 900, { dur: 800 }); K.pop(tl, Z.tags[0].up[k].g, 900 + k * 900, { dur: 500 }); });
    N.up.num.roll(tl, M.up.terms[ROW][0][0], 2500, { dur: 400 });
    N.up.num.roll(tl, M.up.out[ROW][0], 3000, { dur: 420 });
    K.ring(tl, N.up, 3000, { hold: 900 });
    return tl;
  },
  'g-gated-gate'(tl, S, ctx, M) {
    const Z = S.GV, N = Z.neurons[0];
    K.fadeOut(tl, Z.tags[0].up, 0, { dur: 300 });
    Z.wires[0].gate.forEach((w, k) => { fire(tl, w, Z.pulses[k], 300 + k * 800, { dur: 800 }); K.pop(tl, Z.tags[0].gate[k].g, 900 + k * 800, { dur: 500 }); });
    N.gate.num.roll(tl, M.gate.terms[ROW][0][0], 2400, { dur: 400 });
    N.gate.num.roll(tl, M.gate.out[ROW][0], 2900, { dur: 420 });
    K.ring(tl, N.gate, 2900, { hold: 900 });
    // The second neuron, the same way in fast-forward: its rows weigh and add into its up and gate values.
    const N2 = Z.neurons[1];
    ctx.badge(3700, 2400, 'Fast-forward');
    [...Z.wires[1].up, ...Z.wires[1].gate].forEach((w, i) => { K.tween(tl, w.glow, { o: 1 }, 3800 + i * 120, { dur: 260, fade: 260 }); K.tween(tl, w.glow, { o: 0 }, 5200, { dur: 400, fade: 400 }); });
    N2.up.num.roll(tl, M.up.out[ROW][1], 4300, { dur: 420 });
    K.ring(tl, N2.up, 4300, { hold: 700 });
    N2.gate.num.roll(tl, M.gate.out[ROW][1], 4700, { dur: 420 });
    K.ring(tl, N2.gate, 4700, { hold: 700 });
    return tl;
  },
  'silu-curve'(tl, S, ctx) {
    K.fadeOut(tl, [S.R.g, S.P.g], 0, { dur: 400 });
    if (S.GV) K.fadeOut(tl, S.GV.g, 0, { dur: 500 });
    K.fadeIn(tl, S.W.g, 700, { dur: 500 });
    K.draw(tl, S.W.curve, 1100, { dur: 1600 });
    siluTour(tl, S.W, 2900, narrMs(ctx, 18000), S.track !== 'expert');
    return tl;
  },
  'silu-ride'(tl, S, ctx, M) {
    const Z = S.W, G = M.gate.out[ROW], SV = M.sw.silu[ROW];
    ctx.camera(0, cameras(M, trackOf(ctx)).valley, 1400);
    [0, 1].forEach((j) => {
      const at = 700 + j * 900;
      K.pop(tl, Z.gIn[j], at, { dur: 400 });
      const c = Z.riders[j];
      const p = { t: 0 };
      tl.add(p, { t: [0, 1], duration: 1300, ease: 'inOutSine', modifier: (u) => {
        const gx = G[j] * u;
        const yv = u >= 1 ? SV[j] : silu(gx);
        c.setAttribute('cx', PX(gx).toFixed(2)); c.setAttribute('cy', PY(yv).toFixed(2));
        c.style.opacity = u <= 0 ? '0' : '1';
        return u;
      } }, at + 300);
      tl.add(c, { opacity: [1, 0], duration: 1, ease: 'linear' }, at + 1650);
      K.fadeIn(tl, Z.dots[j].a, at + 1600, { dur: 300 });
      K.fadeIn(tl, Z.lab[j], at + 1650, { dur: 400 });
      K.tween(tl, Z.gIn[j], { o: 0 }, at + 1650, { dur: 300 });
    });
    return tl;
  },
  'g-gated-out'(tl, S, ctx, M) {
    const Z = S.GV, N = Z.neurons[0];
    K.fadeOut(tl, S.W.g, 0, { dur: 500 });
    K.fadeOut(tl, Z.tags[0].gate, 0, { dur: 1 });
    wiresOf(Z).forEach((w) => K.tween(tl, w.glow, { o: 0 }, 0, { dur: 1, fade: 1 }));
    K.fadeIn(tl, Z.g, 500, { dur: 600 });
    K.fadeIn(tl, N.mulG, 1300, { dur: 500 });
    N.mul.num.roll(tl, M.sw.silu[ROW][0], 1500, { dur: 420 });
    K.ring(tl, N.mul, 1500, { hold: 700 });
    K.fadeIn(tl, N.outG, 2300, { dur: 500 });
    K.fadeIn(tl, Z.outLab, 2300, { dur: 500 });
    N.out.num.roll(tl, M.sw.a[ROW][0], 2700, { dur: 420 });
    K.ring(tl, N.out, 2700, { hold: 900 });
    return tl;
  },
  'g-gated-two'(tl, S, ctx, M) {
    // Its up and gate values are already there (computed before the curve): now its multiplier and output.
    const Z = S.GV, N = Z.neurons[1];
    K.ring(tl, N.up, 200, { hold: 600 });
    K.ring(tl, N.gate, 500, { hold: 600 });
    K.fadeIn(tl, N.mulG, 1000, { dur: 400 });
    N.mul.num.roll(tl, M.sw.silu[ROW][1], 1200, { dur: 420 });
    K.ring(tl, N.mul, 1200, { hold: 900 });
    K.fadeIn(tl, N.outG, 1900, { dur: 400 });
    N.out.num.roll(tl, M.sw.a[ROW][1], 2200, { dur: 420 });
    K.ring(tl, N.out, 2200, { hold: 1000 });
    return tl;
  },
  'g-gated-matrix'(tl, S, ctx, M) {
    const Z = S.P;
    K.fadeOut(tl, S.GV.g, 200, { dur: 600 });
    K.fadeIn(tl, Z.g, 900, { dur: 600 });
    [Z.U, Z.G].forEach((T, t) => {
      T.m.rows.forEach((rw, i) => rw.cells.forEach((c) => K.ring(tl, c, 1700 + t * 500 + i * 200, { hold: 600 })));
      T.col.cells.forEach((c, j) => c.num.roll(tl, (t ? M.gate.out : M.up.out)[ROW][j], 2300 + t * 500 + j * 150, { dur: 420 }));
    });
    return tl;
  },
  'proj-intro'(tl, S, ctx) {
    K.fadeOut(tl, [S.R.g, S.W.g], 0, { dur: 400 });
    K.fadeIn(tl, S.P.g, 700, { dur: 600 });
    const dur = narrMs(ctx);
    const b1 = S.P.Wu && dur > 12500 ? beatAt(dur, 0.46, 3000, 2600) : null;
    if (b1 !== null) S.P.Wu.rows.forEach((rw, i) => rw.cells.forEach((c) => K.ring(tl, c, b1 + i * 700, { hold: 700 })));
    return tl;
  },
  'proj-dot'(tl, S, ctx, M) {
    const Z = S.P;
    const out = outCell(Z.u, 0);
    const end = dotProduct(tl, Z, Z.Wu, Z.pu[0], out, 0, 0, { sum: [M.up.terms[ROW][0][0], M.up.pre[ROW][0]] });
    K.fadeIn(tl, Z.sumF, end - 1400, { dur: 500, rise: 10 });
    out.cell.num.roll(tl, M.up.out[ROW][0], end - 200, { dur: 360 });
    return tl;
  },
  'proj-ff'(tl, S, ctx, M) {
    const Z = S.P;
    ctx.badge(0, 5200, 'Fast-forward');
    K.fadeOut(tl, Z.sumF, 0, { dur: 300 });
    let t = dotProduct(tl, Z, Z.Wu, Z.pu[1], outCell(Z.u, 1), 1, 100, { speed: 2.4, sum: [M.up.terms[ROW][1][0], M.up.out[ROW][1]] });
    // switch to the gate weights
    K.fadeOut(tl, [Z.Wu.g, Z.WuL, Z.head, Z.F], t, { dur: 300 });
    K.fadeIn(tl, [Z.Wg.g, Z.WgL, Z.headG, Z.FG, Z.gv.g], t + 200, { dur: 400 });
    t += 700;
    for (let j = 0; j < 2; j++) t = dotProduct(tl, Z, Z.Wg, Z.pg[j], outCell(Z.gv, j), j, t, { speed: 3, sum: [M.gate.terms[ROW][j][0], M.gate.out[ROW][j]] });
    return tl;
  },
  'swiglu-mul'(tl, S, ctx, M) {
    const Z = S.W;
    K.fadeOut(tl, S.P.g, 0, { dur: 500 });
    if (S.GV) K.fadeOut(tl, S.GV.g, 0, { dur: 1 });
    K.fadeIn(tl, Z.g, 500, { dur: 500 });
    K.tween(tl, Z.plot, { o: 0.22 }, 700, { dur: 600 });
    Z.dots.forEach((d) => K.tween(tl, d.a, { o: 0.22 }, 700, { dur: 600 }));
    K.fadeOut(tl, Z.lab, 700, { dur: 400 });
    K.fadeIn(tl, Z.mulHead, 1200, { dur: 400 });
    Z.mul.forEach((m, j) => {
      K.fadeIn(tl, m.a, 1400 + j * 300, { dur: 400, rise: 14 });
      m.out.num.roll(tl, M.sw.a[ROW][j], 2200 + j * 500, { dur: 500 });
      K.ring(tl, m.out, 2200 + j * 500, { hold: 500 });
    });
    const dur = narrMs(ctx);
    const b1 = dur > 14000 ? beatAt(dur, 0.52, 5200, 3200) : null;
    if (b1 !== null) {
      K.ring(tl, Z.mul[0].s, b1, { hold: 800 });
      K.ring(tl, Z.mul[0].out, b1 + 300, { hold: 800 });
      K.ring(tl, Z.mul[1].s, b1 + 1200, { hold: 800 });
      K.ring(tl, Z.mul[1].out, b1 + 1500, { hold: 800 });
    }
    return tl;
  },
  'g-swiglu-recap'(tl, S) {
    S.W.mul.forEach((m, j) => K.ring(tl, m.out, 200 + j * 200, { hold: 1600 }));
    return tl;
  },
  'g-down'(tl, S, ctx, M) {
    const Z = S.DV;
    K.fadeOut(tl, S.W.g, 0, { dur: 500 });
    K.fadeIn(tl, Z.g, 700, { dur: 600 });
    S.skipPulse.run(tl, S.skip.path, 1300, { dur: 1400 });
    Z.wires.forEach((row, j) => row.forEach((w, i) => fire(tl, w, Z.pulses[j * 2 + i], 1600 + j * 700 + i * 250, { dur: 800 })));
    Z.tgt.forEach((t, i) => { t.num.roll(tl, M.down.out[ROW][i], 3200 + i * 300, { dur: 450 }); K.ring(tl, t, 3200 + i * 300, { hold: 800 }); });
    Z.wires.flat().forEach((w) => K.tween(tl, w.glow, { o: 0 }, 4300, { dur: 400, fade: 400 }));
    return tl;
  },
  down(tl, S, ctx, M) {
    const Z = S.D;
    ctx.badge(900, 5000, 'Fast-forward');
    K.fadeOut(tl, S.W.g, 0, { dur: 400 });
    if (S.DV) K.fadeOut(tl, S.DV.g, 0, { dur: 500 });
    K.fadeIn(tl, Z.g, 700, { dur: 500 });
    let t = 1400;
    for (let j = 0; j < 2; j++) t = dotProduct(tl, Z, Z.W, Z.p[j], outCell(Z.d, j), j, t, { speed: 2.2, sum: [M.down.terms[ROW][j][0], M.down.out[ROW][j]] });
    return tl;
  },
  residual(tl, S, ctx, M) {
    const Z = S.A;
    K.fadeOut(tl, S.D.g, 0, { dur: 400 });
    K.fadeIn(tl, Z.g, 700, { dur: 500 });
    K.drawArrow(tl, Z.inSkip, 1100, { dur: 700 });
    K.drawArrow(tl, Z.inBlock, 1300, { dur: 600 });
    K.pulse(tl, Z.plusSign, 2000, { dur: 500, k: 1.4 });
    K.fadeIn(tl, S.hout, 3600, { dur: 300 });
    [0, 1].forEach((i) => {
      const at = 2300 + i * 600;
      const [gh, gd] = Z.ghosts[i];
      K.tween(tl, gh.g, { o: 1 }, at, { dur: 1, fade: 1 });
      K.tween(tl, gd.g, { o: 1 }, at, { dur: 1, fade: 1 });
      K.tween(tl, gh.g, { y: 680, s: 0.7, o: 0 }, at + 20, { dur: 650, fade: 650 });
      K.tween(tl, gd.g, { y: 680, s: 0.7, o: 0 }, at + 20, { dur: 650, fade: 650 });
      Z.hp.cells[i].num.roll(tl, M.res.out[ROW][i], at + 450, { dur: 450 });
      K.ring(tl, Z.hp.cells[i], at + 450, { hold: 400 });
    });
    return tl;
  },
  'g-add-recap'(tl, S, ctx) {
    const Z = S.A;
    Z.hp.cells.forEach((c, i) => K.ring(tl, c, 200 + i * 200, { hold: 1600 }));
    K.pulse(tl, Z.plusSign, 600, { dur: 600, k: 1.3 });
    const dur = narrMs(ctx);
    if (dur > 14000) {
      const b1 = beatAt(dur, 0.38, 4200, 6000);
      const b2 = beatAt(dur, 0.68, (b1 ?? 4200) + 3200, 2200);
      if (b1 !== null) {
        Z.h.cells.forEach((c, i) => K.ring(tl, c, b1 + i * 240, { hold: 900 }));
        Z.skipPulse.run(tl, Z.inSkip.path, b1 + 300, { dur: 1400 });
        K.pulse(tl, Z.plusSign, b1 + 1400, { dur: 520, k: 1.25 });
      }
      if (b2 !== null) {
        Z.backPulse.run(tl, Z.inSkip.path, b2, { dur: 1500, reverse: true });
        Z.hp.cells.forEach((c, i) => K.ring(tl, c, b2 + 400 + i * 240, { hold: 900 }));
      }
    }
    return tl;
  },
  'g-out-norm'(tl, S) {
    K.fadeOut(tl, S.A.g, 0, { dur: 400 });
    K.fadeOut(tl, S.l1, 600, { dur: 600 });
    K.tween(tl, S.b.blk.face, { o: 1 }, 900, { dur: 500 });
    for (const c of Object.values(S.c)) K.tween(tl, c.face, { o: 1 }, 1150, { dur: 1, fade: 1 });
    for (const g of [S.l1Head, S.road, S.hin.g, S.aOut.g]) K.tween(tl, g, { o: 1 }, 1150, { dur: 1, fade: 1 });
    K.tween(tl, S.plus, { o: 1 }, 1150, { dur: 1, fade: 1 });
    K.pop(tl, S.vhp.g, 1400, { dur: 500 });
    S.pulse0.run(tl, S.a0[2].path, 1900, { dur: 700 });
    K.ring(tl, S.b.fn, 2500, { hold: 500 });
    K.pop(tl, S.vnf.g, 2800, { dur: 500 });
    return tl;
  },
  'g-out-units'(tl, S, ctx, M) {
    const Z = S.O;
    K.fadeOut(tl, [S.vhp.g, S.vnf.g], 0, { dur: 400 });
    S.pulse0.run(tl, S.a0[3].path, 200, { dur: 800 });
    K.tween(tl, S.b.op.face, { o: 0 }, 700, { dur: 400 });
    K.fadeIn(tl, Z.g, 900, { dur: 700 });
    [0, 1].forEach((i) => {
      const at = 1900 + i * 1300;
      Z.wires[i].forEach((w, k) => fire(tl, w, Z.pulses[i * 2 + k], at + k * 250, { dur: 800 }));
      K.ring(tl, Z.bias[i].c, at + 700, { hold: 500 });
      Z.unit[i].num.roll(tl, M.out.y[ROW][i], at + 1000, { dur: 450 });
      K.ring(tl, Z.unit[i], at + 1000, { hold: 700 });
      Z.wires[i].forEach((w) => K.tween(tl, w.glow, { o: 0 }, at + 1700, { dur: 400, fade: 400 }));
    });
    const dur = narrMs(ctx);
    if (dur > 14000) {
      const b1 = beatAt(dur, 0.46, 6500, 5000);
      const b2 = beatAt(dur, 0.74, (b1 ?? 6500) + 3200, 2000);
      if (b1 !== null) {
        K.ring(tl, Z.bias[0].c, b1, { hold: 900 });
        K.ring(tl, Z.bias[1].c, b1 + 500, { hold: 1100 });
        K.pulse(tl, Z.bias[1].c, b1 + 600, { dur: 560, k: 1.12 });
        K.ring(tl, Z.unit[1], b1 + 1000, { hold: 800 });
      }
      if (b2 !== null) {
        Z.src.forEach((nd, k) => K.ring(tl, nd, b2 + k * 350, { hold: 800 }));
        Z.wires[1].forEach((w, k) => K.ring(tl, w.chip, b2 + 500 + k * 320, { hold: 700 }));
      }
    }
    return tl;
  },
  'g-out-scores'(tl, S, ctx) {
    const Z = S.O;
    Z.scales.forEach((a, i) => K.fadeIn(tl, a, 300 + i * 500, { dur: 600, rise: 8 }));
    Z.unit.forEach((u, i) => K.ring(tl, u, 1500 + i * 400, { hold: 900 }));
    const dur = narrMs(ctx);
    if (dur > 14000) {
      const b1 = beatAt(dur, 0.42, 4200, 4800);
      const b2 = beatAt(dur, 0.72, (b1 ?? 4200) + 3200, 2000);
      if (b1 !== null) {
        Z.bias.forEach((b, i) => K.ring(tl, b.c, b1 + i * 360, { hold: 1000 }));
        Z.scales.forEach((a, i) => K.pulse(tl, a, b1 + 800 + i * 420, { dur: 520, k: 1.05 }));
      }
      if (b2 !== null) {
        Z.bias.forEach((b, i) => { K.ring(tl, b.c, b2 + i * 320, { hold: 1000 }); K.pulse(tl, b.c, b2 + i * 320, { dur: 520, k: 1.1 }); });
      }
    }
    return tl;
  },
  out(tl, S, ctx) {
    K.fadeOut(tl, S.A.g, 0, { dur: 400 });
    K.fadeOut(tl, S.l1, 600, { dur: 600 });
    K.tween(tl, S.b.blk.face, { o: 1 }, 900, { dur: 500 });
    for (const c of Object.values(S.c)) K.tween(tl, c.face, { o: 1 }, 1150, { dur: 1, fade: 1 });
    K.tween(tl, S.l1Head, { o: 1 }, 1150, { dur: 1, fade: 1 });
    K.pop(tl, S.vhp.g, 1400, { dur: 500 });
    S.pulse0.run(tl, S.a0[2].path, 1800, { dur: 600 });
    K.ring(tl, S.b.fn, 2300, { hold: 400 });
    K.pop(tl, S.vnf.g, 2500, { dur: 500 });
    S.pulse0.run(tl, S.a0[3].path, 2900, { dur: 600 });
    K.ring(tl, S.b.op, 3400, { hold: 400 });
    K.pop(tl, S.vy.g, 3700, { dur: 560 });
    const dur = narrMs(ctx);
    const b1 = dur > 15000 ? beatAt(dur, 0.56, 5600, 2600) : null;
    if (b1 !== null) {
      K.ring(tl, S.b.op, b1, { hold: 900 });
      S.vy.cells.forEach((c, i) => K.ring(tl, c, b1 + 450 + i * 350, { hold: 900 }));
    }
    return tl;
  },
  batch(tl, S, ctx) {
    K.fadeOut(tl, [S.vhp.g, S.vnf.g, S.vy.g, S.O.g], 0, { dur: 400 });
    K.tween(tl, S.b.op.face, { o: 1 }, 300, { dur: 400 });
    K.fadeIn(tl, [S.Xl, S.X.g], 500, { dur: 500, rise: 10 });
    S.pulse0.run(tl, S.a0[0].path, 1000, { dur: 500 });
    S.pulse0.run(tl, S.a0[4].path, 1500, { dur: 500 });
    K.fadeIn(tl, [S.Yl, S.Y.g], 1900, { dur: 500, rise: 10 });
    const dur = narrMs(ctx);
    if (dur > 13000) {
      const b1 = beatAt(dur, 0.36, 4200, 4200);
      const b2 = dur > 17000 ? beatAt(dur, 0.64, (b1 ?? 4200) + 3400, 2400) : null;
      if (b1 !== null) {
        S.X.rows.forEach((rw, r) => rw.cells.forEach((c) => K.ring(tl, c, b1 + r * 320, { hold: 800 })));
        ['ip', 'blk', 'op'].forEach((k, i) => K.ring(tl, S.b[k], b1 + 700 + i * 380, { hold: 700 }));
      }
      if (b2 !== null) {
        ['ip', 'blk', 'op'].forEach((k, i) => {
          K.ring(tl, S.b[k], b2 + i * 420, { hold: 800 });
          K.pulse(tl, S.b[k].g, b2 + i * 420, { dur: 520, k: 1.05 });
        });
        S.pulse0.run(tl, S.a0[0].path, b2 + 120, { dur: 540 });
        S.pulse1.run(tl, S.a0[3].path, b2 + 620, { dur: 540 });
        S.pulse0.run(tl, S.a0[4].path, b2 + 1120, { dur: 540 });
        S.Y.rows.forEach((rw, r) => rw.cells.forEach((c) => K.ring(tl, c, b2 + 1400 + r * 300, { hold: 800 })));
      }
    }
    return tl;
  },
  'g-recap'(tl, S) {
    Object.values(S.b).forEach((b, i) => K.ring(tl, b, 200 + i * 220, { hold: 900 }));
    S.pulse0.run(tl, S.a0[0].path, 300, { dur: 450 });
    [1, 2, 3, 4].forEach((k, i) => S.pulse0.run(tl, S.a0[k].path, 760 + i * 460, { dur: 450 }));
    return tl;
  },
};

/**
 * The video for the player. opts: { guide (storyboard, narration, glossary, trace), track }.
 * track 'all' returns the steps of both tracks (each with its "tracks"; the player shows the current
 * track's steps); 'guided' or 'expert' returns one track; the default is the Guided track.
 */
export function buildVideo(M, opts = {}) {
  const guide = guideOr(opts.guide);
  const want = opts.track ?? 'guided';
  const story = storySteps(guide, 'inference');
  const defs = (story ?? ORDER.map(([id, chapter, tracks]) => ({ id, chapter, tracks })))
    .filter((d) => ENTER[d.id] || PLAY[d.id])
    .map((d) => ({ id: d.id, chapter: d.chapter, tracks: d.tracks ?? null, hold: d.hold_ms ?? null, key: !!d.key_result }));
  const chapters = storyChapters(guide, 'inference') ?? CHAPTERS;
  const camsBy = { guided: cameras(M, 'guided'), expert: cameras(M, 'expert') };
  const focusBy = { ...FOCUS, ...storyFocus(guide, 'inference') };
  const bridges = bridgesFor(guide, defs, () => 'inference');
  const fb = fallbackCaptions(M);
  let S = null, hud = null, ctxRef = null;
  const ensure = (ctx) => { const tr = trackOf(ctx); if (!S || S.track !== tr) S = buildScene(ctx, M, tr, guide); return tr; };
  const hudFor = (id, tr) => { const h = hudOf(id, M); const b = bridges[tr]?.get(id); return b ? { ...(h ?? {}), bridge: b } : h; };
  const all = defs.map((d) => ({
    id: d.id, chapter: d.chapter, title: TITLES[d.id] ?? d.id, narration: 'inference',
    ...(d.tracks ? { tracks: d.tracks } : {}),
    ...(d.hold ? { hold: d.hold } : {}),
    ...(d.key ? { keyResult: true } : {}),
    caption: captionsFor(guide, 'inference', d.id) ?? fb[d.id],
    layers: ['main'],
    // The camera follows the player's current track (Guided keeps the subtitle band clear).
    get camera() { return camsBy[trackOf(ctxRef) === 'expert' ? 'expert' : 'guided'][CAM_OF[d.id]]; },
    cameraDur: CAM_DUR[d.id] ?? 1100,
    get focus() { return trackOf(ctxRef) === 'expert' ? undefined : focusBy[d.id]; },
    state(ctx) {
      const tr = ensure(ctx);
      resetScene(S);
      const seq = defs.filter((x) => inTrack(x, tr));
      const k = seq.indexOf(d);
      for (const x of (k < 0 ? defs.slice(0, defs.indexOf(d) + 1) : seq.slice(0, k + 1))) ENTER[x.id]?.(S, M);
      hud?.set(hudFor(d.id, tr), tr);
    },
    play(ctx) {
      const tr = ensure(ctx);
      const tl = K.timeline();
      PLAY[d.id]?.(tl, S, ctx, M);
      hud?.set(hudFor(d.id, tr), tr);
      return tl;
    },
  }));
  const steps = want === 'all' ? all : all.filter((s) => inTrack(s, want));
  return {
    id: 'inference', title: 'Watch: inference, step by step', chapters, steps, tracks: ['guided', 'expert'],
    /** The same video for one track (for players that install one track at a time). */
    forTrack: (track) => buildVideo(M, { ...opts, track }),
    setup(ctx) { ctxRef = ctx; ensure(ctx); hud = new Hud(ctx, guide, 'inference'); },
    reset() { if (S) resetScene(S); },
  };
}

/**
 * Level-only players show every step they are given and know only the Simple/Expert level: give them
 * the current track's steps and swap them when the level changes. A player that knows tracks
 * (ctx.track) filters the steps itself, so this does nothing there.
 */
export function trackCompat(api, video, siteCtx) {
  if (!api?.ctx || api.ctx.track === 'guided' || api.ctx.track === 'expert') return;
  let cur = null;
  const apply = () => {
    const tr = trackOf(api.ctx);
    if (tr === cur) return;
    const v = video.forTrack(tr);
    const at = api.steps[api.index]?.id;
    const all = video.steps.map((s) => s.id);
    // Keep the place: the same step if this track has it, else the next one that it has.
    let keep = at;
    if (keep && !v.steps.some((s) => s.id === keep)) keep = all.slice(Math.max(0, all.indexOf(keep))).find((id) => v.steps.some((s) => s.id === id)) ?? undefined;
    const first = cur === null;
    cur = tr;
    api.setVideo(v, keep ?? undefined);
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
  const guide = { trace, storyboard, narration, glossary };
  const M = inferenceModel(trace, 'fp32');
  const video = buildVideo(M, { guide, track: 'all' });
  const player = mountPlayer(stage, video, ctx, {
    transcript: document.getElementById('xp-transcript-inference'),
    trace,
    narration: { narration, glossary, manifest: audioManifest, storyboard },
    provText: `Values: reference implementation, ${M.storage} · seed ${M.seed.replace(/^0x0+/, '0x')} (provisional) · the evenings are fictional and illustrative`,
  });
  trackCompat(player, video, ctx);
  return player;
}
