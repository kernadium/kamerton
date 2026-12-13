// Trace adapter for the explainer videos. Reads data/explainer/trace.json (schema
// kamerton.docs-explainer-trace/v1, written by gen/explainer_trace.py from the reference
// implementation) into the small shapes the scenes use. Pure: no DOM, importable from Node.
// Every number a scene shows is read here, by name, from the trace; nothing is recomputed.

export const TRACE_PATH = 'explainer-trace';

function need(obj, path) {
  let cur = obj;
  for (const k of path) {
    if (cur === null || cur === undefined || !(k in cur)) throw new Error(`trace: missing /${path.join('/')}`);
    cur = cur[k];
  }
  return cur;
}

/** Values of one named forward step: v('values key') → the recorded value. */
function stepReader(trace, mode, step, branch = 'inference') {
  const s = need(trace, [branch, mode, 'steps', step]);
  return (key) => need(s, ['values', key, 'value']);
}

function rmsOf(trace, mode, step) {
  const v = stepReader(trace, mode, step);
  return {
    h: v('residual_stream'), s: v('scale'), sq: v('squares'), sum: v('square_sum'), mean: v('mean_square'), eps: v('rms_epsilon'),
    arg: v('root_argument'), root: v('root_mean_square'), inv: v('inverse_root_mean_square'), nPre: v('normalized_pre_round'), n: v('normalized'),
  };
}

function projOf(trace, mode, step, outKey) {
  const v = stepReader(trace, mode, step);
  return { W: v('weight'), terms: v('terms'), pre: v(`${outKey}_pre_round`), out: v(outKey) };
}

/**
 * The film story as the trace records it (/network/story, /network/input, /network/target): the two
 * fictional evenings, the names of the two input features and the two scores, and the ratings out of 10
 * as written (decimal text labels, never recomputed from the inputs).
 */
export function storyOf(trace) {
  const s = need(trace, ['network', 'story']);
  return {
    title: need(s, ['title']),
    status: need(s, ['status']),
    rows: need(s, ['rows']),
    features: need(s, ['features']),
    outputs: need(s, ['outputs']),
    ratingOutOf10: need(s, ['rating_out_of_10', 'value']),
    x: need(trace, ['network', 'input', 'value']),
    t: need(trace, ['network', 'target', 'value']),
  };
}

/**
 * The learning chapter's data: data/explainer/learning.json, which the trace carries whole at /learning
 * (tests/explainer/check_trace.py checks that /learning is learning.json copied in whole). Accepts the trace
 * or the learning document itself. Every number the chapter shows is read here; nothing is recomputed.
 * Grid layout (learning.json /grid/layout): point i = (rating[i % columns], tiredness[floor(i / columns)]),
 * each prediction [enjoyment, sleepiness].
 */
export function learningModel(source) {
  const L = source && typeof source.schema === 'string' && source.schema.includes('learning') ? source : need(source, ['learning']);
  const about = need(L, ['about']);
  const rating = need(L, ['grid', 'rating']), tiredness = need(L, ['grid', 'tiredness']);
  const cols = rating.length, rows = tiredness.length;
  const grid = { rating, tiredness, cols, rows, before: need(L, ['grid', 'before']), after: need(L, ['grid', 'after']), rule: need(L, ['grid', 'rule']) };
  for (const k of ['before', 'after', 'rule']) if (grid[k].length !== cols * rows) throw new Error(`learning: grid/${k} has ${grid[k].length} points, not ${cols * rows}`);
  /** Index of grid point (rating column c, tiredness row r). */
  grid.at = (c, r) => r * cols + c;
  /** Column and row of a probe or evening input, when it lies on the grid (exact recorded values). */
  grid.cell = (input) => {
    const c = rating.indexOf(input[0]), r = tiredness.indexOf(input[1]);
    return c >= 0 && r >= 0 ? { c, r } : null;
  };
  return {
    about,
    rule: need(about, ['rule']),
    count: need(about, ['evening_count']),
    dataSeed: need(about, ['data_seed']),
    orderSeed: need(about, ['order_seed']),
    training: need(about, ['training']),
    steps: need(about, ['training', 'steps']),
    passes: need(about, ['training', 'passes']),
    batch: need(about, ['training', 'batch_size']),
    evenings: { x: need(L, ['evenings', 'input']), t: need(L, ['evenings', 'target']) },
    loss: need(L, ['loss', 'value']),
    grid,
    probes: need(L, ['probes']),
    measured: need(L, ['measured']),
    learned: need(L, ['what_it_learned']),
    couldNot: need(L, ['what_it_could_not']),
  };
}

export function inferenceModel(trace, mode = 'fp32') {
  const cfg = need(trace, ['network', 'configuration']);
  const inp = stepReader(trace, mode, 'input');
  const ip = stepReader(trace, mode, 'input_projection');
  const sw = stepReader(trace, mode, 'block0.swiglu');
  const ra = stepReader(trace, mode, 'block0.residual_add');
  const op = stepReader(trace, mode, 'output_projection');
  return {
    mode, cfg,
    storage: mode === 'fp32' ? 'FP32' : 'BF16',
    x: inp('input'),
    inProj: { W: ip('weight'), terms: ip('terms'), pre: ip('residual_stream_pre_round'), out: ip('residual_stream') },
    rms: rmsOf(trace, mode, 'block0.rmsnorm'),
    up: projOf(trace, mode, 'block0.up_projection', 'up_projection'),
    gate: projOf(trace, mode, 'block0.gate_projection', 'gate_projection'),
    sw: { u: sw('up_projection'), g: sw('gate_projection'), sig: sw('sigmoid_gate'), silu: sw('silu_gate'), pre: sw('gated_activation_pre_round'), a: sw('gated_activation') },
    down: projOf(trace, mode, 'block0.down_projection', 'block_delta'),
    res: { h: ra('residual_stream'), d: ra('block_delta'), pre: ra('next_residual_stream_pre_round'), out: ra('next_residual_stream') },
    fin: rmsOf(trace, mode, 'final_rmsnorm'),
    out: { W: op('weight'), terms: op('terms'), b: op('bias'), sum: op('matmul_sum'), pre: op('output_pre_round'), y: op('output') },
    params: need(trace, ['network', 'parameters']),
    target: need(trace, ['network', 'target', 'value']),
    story: storyOf(trace),
    commit: trace.about?.reference?.repository_commit || '',
    seed: trace.about?.seed?.value || '',
  };
}

export function trainingModel(trace, mode = 'fp32') {
  const inf = inferenceModel(trace, mode);
  const tr = need(trace, ['training', mode]);
  const L = (k) => need(tr, ['loss', 'values', k, 'value']);
  const B = (step) => { const s = need(tr, ['backward', 'steps', step]); return (k) => need(s, ['values', k, 'value']); };
  const ob = B('output_projection');
  const db = B('block0.down_projection');
  const fb = B('final_rmsnorm');
  const opt = need(trace, ['optimizers']);
  return {
    ...inf,
    loss: {
      pred: L('prediction'), target: L('target'), err: L('error'), sq: L('squares'), sum: L('loss_sum'), count: L('element_count'),
      pre: L('loss_pre_round'), L: L('loss'), num: L('output_gradient_numerator'), dyPre: L('output_gradient_pre_round'), dy: L('output_gradient'),
    },
    back: {
      order: need(tr, ['backward', 'order']),
      steps: need(tr, ['backward', 'steps']),
      out: { dy: ob('incoming_gradient'), x: ob('layer_input'), W: ob('weight'), wTerms: ob('weight_gradient_terms'), wPre: ob('weight_gradient_pre_round'), dW: ob('weight_gradient'),
        bPre: ob('bias_gradient_pre_round'), db: ob('bias_gradient'), dx: ob('input_gradient') },
      down: { dy: db('incoming_gradient'), x: db('layer_input'), W: db('weight'), wTerms: db('weight_gradient_terms'), wPre: db('weight_gradient_pre_round'), dW: db('weight_gradient') },
      blockIn: fb('input_gradient'),
    },
    grads: Object.fromEntries(Object.entries(need(tr, ['gradients'])).map(([k, v]) => [k, v.value])),
    optim: opt,
    adamw: need(opt, ['adamw']),
  };
}

/** Load the trace through the site's bundled figure data context. */
export async function loadTrace(ctx) {
  if (ctx?.data) return ctx.data('explainer-trace');
  const bundled = globalThis.KAMERTON?.data;
  if (bundled && 'explainer-trace' in bundled) return bundled['explainer-trace'];
  throw new Error('explainer trace data is not bundled with this page');
}

// ---------- caption formatting (pure) ----------
const MINUS = '−';
export function f(v, d = 4) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return String(v);
  const s = Math.abs(v).toFixed(d);
  return (v < 0 && Number(s) !== 0 ? MINUS : '') + s;
}
/** A number in running text: never breaks, tabular. */
export const n = (v, d = 4) => `<span class="n">${f(v, d)}</span>`;
/** A number as a factor or addend: negative values in parentheses, so −a × −b reads unambiguously. */
export const np = (v, d = 4) => (typeof v === 'number' && v < 0 && Number(Math.abs(v).toFixed(d)) !== 0 ? `(${n(v, d)})` : n(v, d));
export const nv = (a, d = 4) => `<span class="n">[${a.map((x) => f(x, d)).join(', ')}]</span>`;
/** Role word with a colour key (the text stays ink). */
export const role = (r, text) => `<span class="xc xc-${r}">${text}</span>`;
export const sci = (v, d = 2) => {
  if (!Number.isFinite(v) || v === 0) return f(v, d);
  const e = Math.floor(Math.log10(Math.abs(v)));
  if (e >= -3 && e <= 3) return f(v, Math.max(d, 1 - e + 2));
  const m = v / 10 ** e;
  const sup = String(e).replace('-', '⁻').replace(/\d/g, (c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]);
  return `${f(m, d)} × 10${sup}`;
};
