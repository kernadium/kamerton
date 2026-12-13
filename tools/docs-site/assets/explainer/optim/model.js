// Trace adapter: reads data/explainer/trace.json (generated from the canonical reference) and
// returns the small model the optimizer scenes draw. Every number a scene prints is read here from
// the trace; scenes only derive geometry (positions, lengths, outlines) from these values.
//
// Pointers used (JSON Pointer into the trace):
//   /network/parameter_order
//   /optimizers/{adamw|adam}/settings, /exempt_from_weight_decay, /loss/value, /detail/1/{tensor}/...
//   /optimizers/sgd_momentum/settings, /definition, /loss/value, /detail/1/{tensor}/...
//   /optimizers/muon/source_variant, /definition, /settings, /loss/value, /detail/1/{matrix}/...,
//     /newton_schulz/1/{matrix}/{input, input_singular_values, frobenius_norm, normalizer, iterates,
//     singular_values, ellipse, scalar_map, polar_factor}

const CAST = [
  { key: 'r1', tensor: 'input_projection.weight', index: [0, 1], name: 'input projection', sym: 'w₁₂' },
  { key: 'r2', tensor: 'blocks.00000000.up_projection.weight', index: [0, 0], name: 'up projection', sym: 'w₁₁' },
  { key: 'r3', tensor: 'output_projection.bias', index: [0], name: 'output bias', sym: 'b₁' },
];
export const MUON_MATRIX = 'blocks.00000000.up_projection.weight';
const STEP = '1';

const pick = (v, index) => (Array.isArray(v) ? index.reduce((a, k) => (a === undefined ? undefined : a[k]), v) : v);
function req(v, what) {
  if (v === undefined || v === null || (typeof v === 'number' && !Number.isFinite(v))) throw new Error(`optim: trace is missing ${what}`);
  return v;
}

export function buildModel(trace) {
  if (!trace || typeof trace !== 'object') throw new Error('optim: no trace');
  const O = req(trace.optimizers, '/optimizers');
  const S = req(O.adamw?.settings, '/optimizers/adamw/settings');
  const H = {
    lr: req(S.learning_rate, 'learning_rate'), beta1: req(S.beta_one, 'beta_one'), beta2: req(S.beta_two, 'beta_two'),
    eps: req(S.optimizer_epsilon, 'optimizer_epsilon'), wd: req(S.weight_decay, 'weight_decay'),
  };
  const order = trace.network?.parameter_order ?? Object.keys(O.adamw.detail?.[STEP] ?? {});
  const model = { hyper: H, order, steps: O.steps, provisional: trace.about?.seed?.status === 'provisional' };

  const boardOf = (det) => ({
    before: Object.fromEntries(order.filter((n) => det[n]).map((n) => [n, det[n].parameter_before])),
    after: Object.fromEntries(order.filter((n) => det[n]).map((n) => [n, det[n].parameter_after])),
  });

  // AdamW and Adam: the same per-element arithmetic (Adam has weight decay 0).
  const adaptive = (id) => {
    const src = req(O[id], `/optimizers/${id}`);
    const det = req(src.detail?.[STEP], `/optimizers/${id}/detail/${STEP}`);
    const exempt = new Set(src.exempt_from_weight_decay ?? []);
    const rows = CAST.map((c) => {
      const d = req(det[c.tensor], `/optimizers/${id}/detail/${STEP}/${c.tensor}`);
      const f = (name) => req(pick(d[name], c.index), `${id} ${c.tensor} ${name}`);
      return {
        ...c, exempt: exempt.has(c.tensor),
        w: f('parameter_before'), g: f('gradient'), m: f('first_moment'), v: f('second_moment'),
        c1: f('first_bias_correction'), c2: f('second_bias_correction'),
        mh: f('corrected_first'), vh: f('corrected_second'), root: f('second_moment_root'), den: f('denominator'),
        dir: f('adaptive_direction'), decMult: f('decay_multiplier'), dec: f('decayed_parameter'),
        delta: f('adaptive_delta'), wn: f('parameter_after'),
      };
    });
    const loss = req(src.loss?.value, `/optimizers/${id}/loss/value`);
    const decayed = rows.find((r) => !r.exempt && r.decMult !== 1);
    return {
      id, label: src.label ?? id, provenance: src.provenance, step: Number(STEP), settings: src.settings,
      definition: src.definition, notAResult: src.not_a_result,
      loss: loss[0], lossNext: loss[1], c1: rows[0].c1, c2: rows[0].c2,
      decayMultiplier: decayed ? decayed.decMult : 1, weightDecay: src.settings?.weight_decay, rows, ...boardOf(det),
    };
  };
  model.adamw = adaptive('adamw');
  if (O.adam) model.adam = adaptive('adam');

  const sg = O.sgd_momentum;
  if (sg) {
    const det = req(sg.detail?.[STEP], '/optimizers/sgd_momentum/detail/1');
    const loss = req(sg.loss?.value, '/optimizers/sgd_momentum/loss/value');
    model.sgd = {
      id: 'sgd', label: sg.label ?? 'SGD with momentum', provenance: sg.provenance, step: Number(STEP),
      settings: sg.settings, definition: sg.definition, notAResult: sg.not_a_result,
      lr: sg.settings?.learning_rate, momentum: sg.settings?.momentum, weightDecay: sg.settings?.weight_decay,
      loss: loss[0], lossNext: loss[1], ...boardOf(det),
      rows: CAST.map((c) => {
        const d = req(det[c.tensor], `/optimizers/sgd_momentum/detail/1/${c.tensor}`);
        return {
          ...c, w: req(pick(d.parameter_before, c.index), 'sgd parameter_before'), g: req(pick(d.gradient, c.index), 'sgd gradient'),
          b: req(pick(d.momentum, c.index), 'sgd momentum'), delta: pick(d.delta, c.index), wn: req(pick(d.parameter_after, c.index), 'sgd parameter_after'),
        };
      }),
    };
  }

  const mu = O.muon;
  if (mu) {
    const det = req(mu.detail?.[STEP]?.[MUON_MATRIX], `/optimizers/muon/detail/1/${MUON_MATRIX}`);
    const ns = req(mu.newton_schulz?.[STEP]?.[MUON_MATRIX], `/optimizers/muon/newton_schulz/1/${MUON_MATRIX}`);
    const def = req(mu.definition, '/optimizers/muon/definition');
    const nsd = def.newton_schulz ?? {};
    const co = nsd.coefficients ?? {};
    model.muon = {
      id: 'muon', label: mu.label ?? 'Muon', provenance: mu.provenance, parameter: MUON_MATRIX, step: Number(STEP),
      source: mu.source_variant, definition: def, settings: mu.settings, notAResult: mu.not_a_result,
      beta: def.momentum?.beta ?? mu.settings?.momentum, nesterov: def.momentum?.nesterov ?? mu.settings?.nesterov,
      coeffs: [co.a, co.b, co.c], iterations: nsd.iterations ?? mu.settings?.newton_schulz_iterations,
      nsEps: nsd.epsilon, band: nsd.band ? [nsd.band.low, nsd.band.high] : null,
      split: def.parameter_split ?? {},
      G: det.gradient, M: det.momentum, U: det.nesterov_input ?? ns.input,
      svIn: ns.input_singular_values, fro: ns.frobenius_norm, normalizer: ns.normalizer,
      iterates: req(ns.iterates, 'muon iterates'), sv: req(ns.singular_values, 'muon singular values'),
      axes: ns.ellipse?.semi_axes, rotation: ns.ellipse?.rotation_degrees, scalarMap: ns.scalar_map,
      polar: ns.polar_factor, O: det.orthogonalized, scale: det.scale, adjustedLr: det.adjusted_learning_rate, update: det.update,
      decayMultiplier: det.decay_multiplier, dec: det.decayed_parameter, delta: det.delta,
      W: req(det.parameter_before, 'muon parameter_before'), Wn: req(det.parameter_after, 'muon parameter_after'),
      lr: mu.settings?.learning_rate, wd: mu.settings?.weight_decay,
    };
  }

  model.race = (O.order ?? ['adamw', 'adam', 'sgd_momentum', 'muon']).filter((k) => O[k]?.loss?.value?.length).map((k) => ({
    id: k === 'sgd_momentum' ? 'sgd' : k, label: O[k].label ?? k, provenance: O[k].provenance, losses: O[k].loss.value,
  }));
  return model;
}

// Plain-English parameter names for on-screen labels.
export function tensorLabel(name) {
  const map = {
    'input_projection.weight': 'input projection',
    'blocks.00000000.normalization_scale': 'block norm gain',
    'blocks.00000000.up_projection.weight': 'up projection',
    'blocks.00000000.gate_projection.weight': 'gate projection',
    'blocks.00000000.down_projection.weight': 'down projection',
    'final_normalization.normalization_scale': 'final norm gain',
    'output_projection.weight': 'head',
    'output_projection.bias': 'output bias',
  };
  return map[name] ?? name;
}
