// The model calculator's readouts and detail tables, as HTML built from the current choices.
// No DOM work here: nn-config.js owns the page and the controls; these functions only describe
// what the numbers are, so they can be read and tested on their own. Every text has its guided
// and expert wording (lv); both carry the same facts.
import {WEIGHT_FORMATS, elementsToBytes, ternaryEntropyMinBytes} from '../labs/model.mjs';
import {
  STATE_AS_OPTIMIZER, applicableRules, chosenDevice, configuredMemory, crossoverBatch, devicePrediction,
  factValue, inferenceTraffic, linkTarget, optionRule, rowStateBytes, stepWork, storage, typeStatus,
} from '../labs/configurator.mjs';
import {esc, exactValue, lv, prov} from './kit.js';
import {grouped, size} from './kit-format.js';

export const FORMAT = new Map(WEIGHT_FORMATS.map((format) => [format.id, format]));
export const TYPES = WEIGHT_FORMATS.map((format) => format.id);
export const ROLE_TEXT = {
  master: ['Master weights', 'The copy the optimizer updates, kept between steps.', 'Updated in place by the optimizer; NUMERICS-001 keeps it in FP32.'],
  working: ['Working weights', 'The copy the matrix products read.', 'Rounded from the masters; read by every matrix product of the pass.'],
  activations: ['Activations', 'The numbers passed from layer to layer, and their gradients.', 'Stored activations, activation gradients, inputs, outputs and targets.'],
  optimizer_state: ['Optimizer state', 'The optimizer\'s running averages for every weight.', 'Moments per tensor plus the per-cohort step ages (OPT-STATE-001, OPT-AGE-001).'],
};
export const GROUPS = [
  ['fixed', 'Fixed', 'Needed whatever the batch: the weights, their gradients and the optimizer state.', 'Independent of B: weight copies, FP32 gradients and optimizer state.'],
  ['grows', 'Grows with batch', 'Needed once for every example in the batch: its inputs, activations and their gradients.', 'Linear in B: inputs, outputs, targets, retained activations and activation gradients.'],
  ['temporary', 'Temporary', 'Scratch space used for a moment, counted at the busiest moment of the step.', 'Per-phase peak: max(compute phase, optimizer phase); the phases never overlap.'],
];
const PART_TEXT = {
  master: ['The full-precision copy of every weight. The optimizer adds each small update to it.', 'Master payload in the chosen type; small updates accumulate here (NUMERICS-001).'],
  working: ['A second, smaller copy of the weights that the matrix products read. When it is made again each step it needs no space here.', 'Working payload in the chosen type; zero when recomputed or when it is the master itself.'],
  gradients: ['One number per weight saying which way lowers the loss, always in FP32 so small changes are not lost.', '4 B per parameter: weight gradients accumulate in FP32 (NUMERICS-001).'],
  optimizer_state: ['The optimizer\'s running averages, so each step is smoothed and scaled.', 'Moments per tensor (exact per OPT-STATE-001 for the optimizer\'s own format, else an estimate with FP32 block scales) plus 8 B per cohort (OPT-AGE-001).'],
  io: ['Each example\'s input, its prediction and, when training, its target.', 'B × (i + o) activation values, plus targets: B × o values, or 4 B per example for class labels.'],
  retained: ['Values saved on the way forward, so the way back can work out every slope.', '(2L + 2) × B × d + 3L × B × f activation values + 4 B × (L + 1) × B for the RMS scales.'],
  activation_gradients: ['The error signal flowing back through one block at a time.', '2 × B × d + 3 × B × f + B × o activation values: one block\'s buffers, reused.'],
  live: ['Only one block\'s numbers at a time: prediction forgets each block as soon as the next has them.', '2 × B × d + 2 × B × f activation values; independent of L.'],
  accumulation: ['Sums inside a matrix product are kept in FP32 before they are rounded.', '4 B × B × max(d, f, o): FP32 accumulation staging (NUMERICS-001); vendor libraries may add their own.'],
  cast: ['One weight matrix made from the masters just before it is used.', 'Largest matrix in the working type, when working weights are recomputed.'],
  muon: ['Muon\'s extra space to straighten one block\'s update.', '4 B × (2mn + 3m²) for one block matrix, m = min(d, f), n = max(d, f): five Newton–Schulz steps.'],
  staging: ['Room to unpack and repack the 8-bit state of one matrix.', 'FP32 decode and encode staging for the largest blockwise 8-bit matrix.'],
};
// Each part's colour family in the bar; the shade within a family tells the parts apart.
const PART_KIND = {
  master: 'weights', working: 'weights-2', gradients: 'gradients', optimizer_state: 'state', io: 'activations-2',
  retained: 'activations', activation_gradients: 'activations-3', live: 'activations', temporary: 'scratch',
};
const GROUP_KINDS = {fixed: [['weights', 'weights'], ['gradients', 'gradients'], ['state', 'state']], grows: [['activations', 'activations']], temporary: [['scratch', 'scratch']]};
export const VERDICT = {not_possible: 'Not possible', not_recommended: 'Not recommended', unusual: 'Unusual'};
export const INSTRUCTION = {native: 'yes', emulated: 'emulated', none: 'no', unknown: 'not published'};
const FIT = {fits: 'Fits', tight: 'Tight', no: 'Does not fit'};
export const PREDICTION_NOTE = 'This is a prediction from the hardware\'s published limits, not a measurement and not proof. '
  + 'Whether an engine uses these instructions depends on the engine: its kernels, libraries and matrix shapes. '
  + 'Measured results are on the <a href="results.html">results page</a>.';
const PROVENANCE = {published: 'published', measured: 'measured on our machine', derived: 'derived', example: 'example', input: 'your figure'};

export const signed = (bytes) => (bytes === 0n ? '±0' : `${bytes > 0n ? '+' : '−'}${size(bytes > 0n ? bytes : -bytes)}`);
export const seconds = (value) => (value >= 1 ? `${value.toPrecision(3)} s` : value >= 1e-3 ? `${(value * 1e3).toPrecision(3)} ms` : `${(value * 1e6).toPrecision(3)} µs`);
const perSecond = (value) => `${size(BigInt(Math.round(value)))}/s`;
const opsText = (value) => {
  const [unit, scale] = value >= 1e15 ? ['quadrillion', 1e15] : value >= 1e12 ? ['trillion', 1e12] : value >= 1e9 ? ['billion', 1e9] : ['million', 1e6];
  return `${(value / scale).toPrecision(3)} ${unit} per second`;
};
const factText = (fact, format) => (factValue(fact) === null ? (fact?.kind === 'not_applicable' ? 'not applicable' : 'not published')
  : `${format(factValue(fact))} <span class="cfg-prov">(${PROVENANCE[fact.kind]})</span>`);
export const badge = (kind, text) => `<span class="cfg-badge ${kind}">${text}</span>`;
export const statusBadge = (status) => badge(status.implemented ? 'ok' : 'no', status.implemented ? 'implemented' : status.code === 'refused_by_spec' ? 'refused by spec' : 'not implemented');
const maths = (key, body) => `<details class="cfg-maths" data-level="simple" data-key="${key}"><summary>Show me the maths</summary>${body}</details>`;
const timeText = (result) => (result.status === 'not_published' ? 'not published' : `${seconds(result.seconds)}${result.status === 'memory_only' ? lv(' (memory only)', ' (bandwidth term only)') : ''}`);

/** A cited source: its title, linked only when its address is a real http(s) one. */
export function sourceLink(source) {
  const target = linkTarget(source?.url);
  const title = esc(source?.title ?? 'untitled source');
  return target ? `<a href="${esc(target)}" rel="noopener">${title}</a>` : title;
}

export const shownRoles = (choices) => ({inference: ['working', 'activations'], gradients: ['master', 'working', 'activations'], training: ['master', 'working', 'activations', 'optimizer_state']}[choices.task]);

/** Everything the views read, computed once per change. */
export function snapshot(choices, inputs) {
  const memory = configuredMemory(choices);
  const device = chosenDevice(choices, inputs.hardware);
  return {...inputs, choices, memory, device, prediction: devicePrediction(choices, device, inputs.hardware.types), found: applicableRules(choices, inputs.rules)};
}

// ---- readouts ----
function bar(v) {
  const {memory} = v;
  const total = Number(memory.total) || 1;
  const changed = (entry) => v.previous?.has(entry.id) && v.previous.get(entry.id) !== entry.bytes;
  const segments = [];
  for (const [group, name] of GROUPS) {
    const entries = group === 'temporary' ? [{id: 'temporary', label: 'Temporary peak', bytes: memory.groups.temporary}] : memory.parts[group];
    for (const entry of entries.filter((item) => item.bytes > 0n)) {
      segments.push(`<button type="button" class="cfg-seg k-${PART_KIND[entry.id]}${changed(entry) ? ' is-changed' : ''}" style="flex-grow:${(Number(entry.bytes) / total).toFixed(5)}" `
        + `data-tip="${esc(entry.label)}" data-group="${name}" data-bytes="${entry.bytes}" aria-label="${esc(entry.label)}, ${size(entry.bytes)}, ${name}"></button>`);
    }
  }
  const marks = GROUPS.filter(([id]) => memory.groups[id] > 0n).map(([id]) => `<i class="cfg-group-mark m-${id}" style="flex-grow:${(Number(memory.groups[id]) / total).toFixed(5)}"></i>`);
  // One legend: the three groups with their totals, then the colour of each kind of part.
  const totals = GROUPS.map(([id, name, guided, expert]) => `<li><span class="cfg-legend-name" tabindex="0" data-tip-text="${esc(guided)}" data-tip-expert="${esc(expert)}">${name}</span> <b>${size(memory.groups[id])}</b></li>`);
  const kinds = GROUPS.flatMap(([id]) => GROUP_KINDS[id]).map(([kind, text]) => `<li><i class="cfg-swatch k-${kind}"></i>${text}</li>`);
  return `<div class="cfg-bar" role="group" aria-label="Memory by part">${segments.join('')}</div><div class="cfg-groups" aria-hidden="true">${marks.join('')}</div>`
    + `<ul class="cfg-group-totals">${totals.join('')}</ul><ul class="cfg-kinds">${kinds.join('')}</ul>`;
}

export function memoryCard(v) {
  const {choices, memory, prediction} = v;
  const verb = {training: 'Training this network needs', gradients: 'One forward and backward pass needs', inference: 'Running this network needs'}[choices.task];
  const name = prediction.device ? esc(prediction.device.short) : '';
  const fit = !prediction.device ? lv('No device profile: type in your own figures to see whether it fits.', 'Fit: no device profile.')
    : prediction.fit === 'unknown' ? `${lv('Usable memory of', 'Usable memory,')} ${name}: not published.`
      : `<span class="k-state" data-s="${prediction.fit}">${FIT[prediction.fit]}</span> ${lv('on', 'on')} ${name}: ${(prediction.share * 100).toFixed(prediction.share < 0.01 ? 2 : 0)}% of ${size(BigInt(Math.round(prediction.usable)))}`;
  const least = `${lv('One inference of the batch takes at least', 'Pass at B, lower bound:')} <b>${timeText(prediction.many)}</b>`;
  return `<section class="cfg-card cfg-memory" aria-labelledby="cfg-h-memory"><div class="cfg-card-head"><h2 id="cfg-h-memory">Memory</h2>${prov('derived')}</div>
    <p class="cfg-headline">${verb} <span class="cfg-total">${exactValue(memory.total, size(memory.total))}</span>.</p>
    <p class="cfg-kpi">${fit}<span class="cfg-kpi-time">${least} <span class="cfg-badge prediction">Prediction</span></span></p>
    ${bar(v)}</section>`;
}

export function speedCard(v) {
  const {choices, prediction} = v;
  const one = inferenceTraffic(choices, 1);
  const many = inferenceTraffic(choices);
  const ridge = prediction.peak && prediction.bandwidth ? prediction.peak / prediction.bandwidth : null;
  const bound = (intensity) => (ridge === null ? 'not published' : intensity < ridge ? lv('waits for memory', 'memory-bound') : lv('waits for arithmetic', 'compute-bound'));
  const instruction = prediction.instruction;
  const names = (instruction.entries ?? []).flatMap((entry) => entry.names ?? []);
  const source = instruction.source && prediction.device?.sources?.[instruction.source];
  const type = FORMAT.get(choices.working).shortLabel;
  const device = prediction.device
    ? `${lv('Predicted for', 'Device:')} <b>${esc(prediction.device.short)}</b>${choices.device === 'default' ? lv(' (the default; change it in Device)', ' (default; see Device)') : ''}.`
    : `${lv('No device profile is in the repository.', 'No device profile available.')} <button type="button" class="cfg-link" data-action="enter-device">${lv('Enter your device figures', 'Enter custom device figures')}</button>`;
  const limits = prediction.device ? `<p class="cfg-limits">${lv('Memory speed', 'Bandwidth')}: ${factText(prediction.bandwidthFact, perSecond)} · ${lv(`${type} peak`, `${type} dense peak (FP32 acc.)`)}: ${factText(prediction.peakFact, (value) => opsText(value * 1e6))}</p>` : '';
  return `<section class="cfg-card cfg-speed" aria-labelledby="cfg-h-speed"><div class="cfg-card-head"><h2 id="cfg-h-speed">Speed</h2><span class="cfg-badge prediction">Prediction</span></div>
    <p class="cfg-sub">${device}</p>${limits}
    <table class="cfg-mini"><thead><tr><th scope="col"><span class="k-sr">Figure</span></th><th scope="col">${lv('One example', 'Batch 1')}</th><th scope="col">${lv(`${grouped(choices.batch)} examples`, `Batch ${grouped(choices.batch)}`)}</th></tr></thead><tbody>
    <tr><th scope="row">${lv('Bytes moved', 'Bytes per pass')}</th><td>${exactValue(one.bytes, size(one.bytes))}</td><td>${exactValue(many.bytes, size(many.bytes))}<span class="cfg-each">${size(many.bytes / BigInt(choices.batch))} ${lv('each', 'per item')}</span></td></tr>
    <tr><th scope="row">${lv('Sums per byte', 'Intensity, op/B')}</th><td>${one.intensity.toFixed(1)}</td><td>${many.intensity.toFixed(1)}</td></tr>
    <tr><th scope="row">${lv('Limited by', 'Roofline')}</th><td>${bound(one.intensity)}</td><td>${bound(many.intensity)}</td></tr>
    <tr><th scope="row">${lv('At least', 'Lower bound')}</th><td>${timeText(prediction.one)}</td><td>${timeText(prediction.many)}</td></tr>
    </tbody></table>
    <p class="cfg-instr">${lv('Matrix instructions', 'Matrix instructions')} for ${type} on this device: <b>${prediction.device ? INSTRUCTION[instruction.status] : 'not published'}</b>${names.length ? ` (${names.map(esc).join(', ')})` : ''}.${source ? ` <span class="cfg-source">${lv('Source', 'Source')}: ${sourceLink(source)}${source.version ? `, ${esc(source.version)}` : ''}, ${lv('read', 'retrieved')} ${esc(source.retrieved)}.</span>` : ''}</p>
    <p class="cfg-disclaimer">${PREDICTION_NOTE}</p></section>`;
}

export function adviceCard(v) {
  const {choices, rules, found, implemented} = v;
  const items = found.map((rule) => `<li class="cfg-advice v-${rule.verdict}"><strong>${VERDICT[rule.verdict]}: ${esc(rule.title)}.</strong> `
    + `${lv(esc(rule.guided), esc(rule.expert))} <span class="cfg-basis">(${lv('From', 'Basis')}: ${esc(rule.basis)})</span></li>`);
  const roles = choices.task === 'inference' ? ['working', 'activations'] : ['master', 'working', 'activations'];
  const missing = [...new Set(roles.map((role) => choices[role]))].filter((type) => !typeStatus(type, implemented).implemented);
  if (missing.length) {
    items.push(`<li class="cfg-advice v-unusual"><strong>${missing.map((type) => FORMAT.get(type).shortLabel).join(', ')}: ${lv('no engine computes in this type yet', 'not implemented (PROTOCOL-001)')}.</strong> `
      + `${lv('Its figures are estimates of storage only.', 'Figures for it are storage estimates only.')}</li>`);
  }
  const marked = shownRoles(choices).flatMap((role) => TYPES.map((type) => [role, type, type === choices[role] ? null : optionRule(choices, role, type, rules)]))
    .filter(([, , rule]) => rule && !found.includes(rule));
  const byRule = new Map();
  for (const [role, type, rule] of marked) byRule.set(rule, [...(byRule.get(rule) ?? []), `${ROLE_TEXT[role][0].toLowerCase()} in ${FORMAT.get(type).shortLabel}`]);
  const others = [...byRule].map(([rule, where]) => `<li class="cfg-advice v-${rule.verdict}"><strong>${VERDICT[rule.verdict]}: ${esc(rule.title)}</strong> (${where.join(', ')}). ${lv(esc(rule.guided), esc(rule.expert))}</li>`);
  return `<section class="cfg-card cfg-advice-card" aria-labelledby="cfg-h-advice"><div class="cfg-card-head"><h2 id="cfg-h-advice">Fit and advice</h2></div>
    ${items.length ? `<ul class="cfg-advice-list">${items.join('')}</ul>` : `<p class="cfg-ok">${lv('No warnings: this combination follows the project\'s rules.', 'No rule applies to this combination.')}</p>`}
    ${others.length ? `<details class="cfg-marked" data-key="marked"><summary>${lv(`Why ${others.length === 1 ? 'one other option is' : `${others.length} other kinds of option are`} marked`, `Rules behind the marked options (${others.length})`)}</summary><ul class="cfg-advice-list">${others.join('')}</ul></details>` : ''}</section>`;
}

/** The slim bar shown while the readouts are scrolled away: total, groups, time and advice. */
export function pinnedBar(v) {
  const {memory, prediction, found} = v;
  return `<span class="cfg-pin-total">${size(memory.total)}</span>`
    + `<span class="cfg-pin-bar" aria-hidden="true">${GROUPS.map(([id]) => `<i class="g-${id}" style="flex-grow:${(Number(memory.groups[id]) / Number(memory.total || 1n)).toFixed(5)}"></i>`).join('')}</span>`
    + `<span class="cfg-pin-time">${prediction.many.status === 'not_published' ? '' : `≥ ${seconds(prediction.many.seconds)}`}</span>`
    + `<span class="cfg-pin-advice${found.length ? ` v-${found[0].verdict}` : ''}">${found.length ? VERDICT[found[0].verdict] : 'No warnings'}</span>`;
}

/** One sentence for screen readers after a change. */
export function liveSummary(v) {
  const {memory, prediction, found} = v;
  const fit = prediction.device && prediction.fit !== 'unknown' ? ` ${FIT[prediction.fit]} on ${prediction.device.short}.` : '';
  const advice = found.length ? ` ${VERDICT[found[0].verdict]}: ${found[0].title}.` : ' No warnings.';
  return `${size(memory.total)} in total.${fit}${advice}`;
}

// ---- details below the configurator ----
// Exact: the decision files fix the figure (an implemented type, the optimizer's own state).
// Estimate: a type no engine computes in, a state format of the reader's choosing, or scratch.
function basisOf(id, choices, implemented) {
  const implementedType = (type) => typeStatus(type, implemented).implemented;
  if (id === 'master' || id === 'working') return implementedType(choices[id]);
  if (id === 'gradients') return true;
  if (id === 'optimizer_state') return choices.optimizer_state === STATE_AS_OPTIMIZER;
  if (['io', 'retained', 'activation_gradients', 'live'].includes(id)) return implementedType(choices.activations);
  return false;
}

function partsTable(v) {
  const {memory, choices, implemented} = v;
  const rows = GROUPS.map(([id, name, guided, expert]) => {
    const head = `<tr class="cfg-row-group"><th scope="rowgroup"><span class="cfg-swatch g-${id}"></span>${name}</th><td>${exactValue(memory.groups[id], size(memory.groups[id]))}</td><td class="cfg-row-note">${lv(guided, expert)}</td></tr>`;
    const body = memory.parts[id].map((entry) => {
      const [plain, formula] = PART_TEXT[entry.id];
      const tag = `<span class="cfg-phase">${basisOf(entry.id, choices, implemented) ? 'exact' : 'estimate'}</span>`;
      const phase = entry.phase ? ` <span class="cfg-phase">${entry.phase === 'compute' ? lv('during the matrix products', 'compute phase') : lv('during the optimizer step', 'optimizer phase')}</span>` : '';
      return `<tr><th scope="row">${esc(entry.label)}${phase} ${tag}</th><td>${exactValue(entry.bytes, size(entry.bytes))}</td><td class="cfg-why"><span data-level="simple">${plain}</span>${maths(`part-${entry.id}`, `<p>${formula}</p><p>${plain}</p>`)}<span data-level="expert">${formula}</span></td></tr>`;
    }).join('');
    return head + body;
  }).join('');
  return `<h2 id="cfg-parts">${lv('Where every byte goes', 'Every part')}</h2><div class="table-wrap cfg-scroll"><table class="cfg-table cfg-parts"><thead><tr><th scope="col">Part</th><th scope="col">Bytes</th><th scope="col">${lv('What it is', 'Formula')}</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function typeTable(v) {
  const {choices, implemented} = v;
  const baseline = configuredMemory({...choices, working: 'fp32', activations: 'fp32'}).total;
  const parameters = storage(choices).parameters;
  const rows = TYPES.map((type) => {
    const format = FORMAT.get(type);
    const next = {...choices, working: type, activations: format.activationFormatId};
    const total = configuredMemory(next).total;
    const weights = configuredMemory({...next, task: 'inference'}).parts.fixed[0].bytes;
    const floor = type === 'ternary' ? ` <span class="cfg-floor">(${lv('smallest possible', 'log<sub>2</sub>3 floor')}: ${size(ternaryEntropyMinBytes(parameters))})</span>` : '';
    const width = format.activationFormatId === type ? format.bitsLabel : `${format.bitsLabel} / ${FORMAT.get(format.activationFormatId).shortLabel}`;
    return `<tr${type === choices.working ? ' class="is-current"' : ''}><th scope="row">${format.shortLabel}</th><td>${width}</td><td>${statusBadge(typeStatus(type, implemented))}</td>`
      + `<td>${size(weights)}${floor}</td><td>${size(total)}</td><td>${type === 'fp32' ? lv('the baseline', 'baseline') : signed(total - baseline)}</td></tr>`;
  }).join('');
  return `<h2 id="cfg-types">${lv('Every type side by side', 'Type comparison')}</h2>
    <p class="cfg-caption">${lv('Working weights and activations in each type, everything else as chosen above. Integer and few-level types keep their activations in BF16.', 'Working type varied with its default activation type; other roles as chosen. Integer and ternary rows model weight-only quantization with BF16 activations.')}</p>
    <div class="table-wrap cfg-scroll"><table class="cfg-table"><thead><tr><th scope="col">Type</th><th scope="col">${lv('Bits (weights / activations)', 'Width (w / act.)')}</th><th scope="col">Status</th><th scope="col">${lv('One copy of the weights', 'Weight payload')}</th><th scope="col">Total</th><th scope="col">vs FP32</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

/** Per tensor: the working payload as stored (packed exactly as the memory total counts it) and
 * the optimizer state of the chosen state type, which only a training step keeps. */
export function tensorRows(choices) {
  return storage(choices).rows.map((row) => ({
    name: row.name, count: row.count, elements: row.elements,
    bytes: elementsToBytes(row.elements, choices.working), state: rowStateBytes(row, choices),
  }));
}

function tensorTable(v) {
  const {choices} = v;
  const type = FORMAT.get(choices.working).shortLabel;
  const rows = tensorRows(choices).map((row) => `<tr><th scope="row">${esc(row.name)}</th><td>${grouped(row.count)}</td><td>${grouped(row.elements)}</td><td>${grouped(row.bytes)}</td><td>${grouped(row.state)}</td></tr>`).join('');
  return `<h2 id="cfg-tensors">${lv('The weights, tensor by tensor', 'Per-tensor payloads')}</h2><div class="table-wrap cfg-scroll"><table class="cfg-table"><thead><tr><th scope="col">${lv('Weights', 'Tensor role')}</th><th scope="col">Copies</th><th scope="col">${lv('Numbers in each', 'Elements / tensor')}</th><th scope="col">${type} ${lv('bytes each', 'bytes / tensor')}</th><th scope="col">${lv('Optimizer bytes each', 'State bytes / tensor')}</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

/** Memory against batch on log scales, drawn at the width it is shown, so text stays readable. */
function curve(v) {
  const {choices} = v;
  const width = Math.max(300, Math.round(v.width || 640));
  const height = width < 480 ? 230 : 250;
  const [left, right, top, bottom] = [width < 480 ? 58 : 70, 14, 14, 40];
  const batches = [...new Set([1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, Math.min(choices.batch, 65536)])].sort((a, b) => a - b);
  const points = batches.map((batch) => ({batch, ...configuredMemory({...choices, batch}).groups, total: configuredMemory({...choices, batch}).total}));
  const values = points.flatMap((point) => [point.fixed, point.grows, point.total]).map(Number).filter((value) => value > 0);
  const low = 10 ** Math.floor(Math.log10(Math.min(...values)));
  const high = 10 ** Math.ceil(Math.log10(Math.max(...values)));
  const x = (batch) => left + (Math.log2(batch) / Math.log2(65536)) * (width - left - right);
  const y = (bytes) => top + (1 - (Math.log10(Math.max(Number(bytes), low)) - Math.log10(low)) / (Math.log10(high) - Math.log10(low))) * (height - top - bottom);
  const line = (key, cls) => `<polyline class="${cls}" points="${points.map((point) => `${x(point.batch).toFixed(1)},${y(point[key]).toFixed(1)}`).join(' ')}"/>`;
  const decades = [];
  for (let value = low; value <= high * 1.0001; value *= 10) decades.push(value);
  const step = Math.ceil(decades.length / 6);
  const ticks = decades.filter((_, index) => index % step === 0).map((value) => `<g class="cfg-tick"><line x1="${left}" x2="${width - right}" y1="${y(value).toFixed(1)}" y2="${y(value).toFixed(1)}"/><text x="${left - 8}" y="${(y(value) + 4).toFixed(1)}" text-anchor="end">${size(BigInt(Math.round(value)))}</text></g>`).join('');
  const labels = (width < 480 ? [1, 256, 65536] : [1, 16, 256, 4096, 65536]).map((batch) => `<text class="cfg-axis" x="${x(batch).toFixed(1)}" y="${height - 20}" text-anchor="${batch === 1 ? 'start' : batch === 65536 ? 'end' : 'middle'}">${grouped(batch)}</text>`).join('')
    + `<text class="cfg-axis" data-level="simple" x="${left + (width - left - right) / 2}" y="${height - 4}" text-anchor="middle">examples at once</text>`
    + `<text class="cfg-axis" data-level="expert" x="${left + (width - left - right) / 2}" y="${height - 4}" text-anchor="middle">batch size B</text>`;
  const here = points.find((point) => point.batch === choices.batch);
  const cross = crossoverBatch(choices);
  const crossMark = cross !== null && cross <= 65536
    ? `<line class="c-cross" x1="${x(cross).toFixed(1)}" x2="${x(cross).toFixed(1)}" y1="${top}" y2="${height - bottom}"/><text class="cfg-axis c-cross-label" x="${(x(cross) + 6).toFixed(1)}" y="${top + 12}">crossover ${grouped(cross)}</text>` : '';
  const crossText = cross === null ? lv('The part that grows with the batch never overtakes the fixed part here.', 'Batch-dependent memory stays below fixed memory up to B = 1,048,576.')
    : lv(`From a batch of ${grouped(cross)}, the part that grows with the batch is at least as large as the fixed part (the dashed line).`, `Batch-dependent memory reaches fixed memory at B = ${grouped(cross)} (dashed line).`);
  const label = `Total, fixed and batch-dependent memory for batches from 1 to 65,536, both scales logarithmic. ${cross === null ? 'No crossover.' : `Crossover at ${grouped(cross)}.`}`;
  return `<h2 id="cfg-batch">${lv('Memory against batch', 'Memory against batch size')}</h2><p class="cfg-caption">${crossText} ${lv('Both scales step by multiples, so small and large batches both show.', 'Log–log axes.')}</p>
    <div class="cfg-curve-box"><svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" class="cfg-curve" role="img" aria-label="${label}">${ticks}${crossMark}${line('fixed', 'c-fixed')}${line('grows', 'c-grows')}${line('total', 'c-total')}${labels}`
    + `${here ? `<circle class="c-here" cx="${x(here.batch).toFixed(1)}" cy="${y(here.total).toFixed(1)}" r="5"/>` : ''}</svg></div>
    <ul class="cfg-legend"><li><span class="cfg-swatch c-total"></span>Total</li><li><span class="cfg-swatch g-fixed"></span>${lv('Fixed (flat)', 'Fixed')}</li><li><span class="cfg-swatch g-grows"></span>Grows with batch</li><li><span class="cfg-swatch c-cross"></span>${lv('Crossover', 'Crossover')}</li><li><span class="cfg-swatch c-here"></span>${lv('Your batch', 'Current B')}</li></ul>`;
}

function compareTable(v) {
  const {choices, hardware} = v;
  const list = [...hardware.devices, ...(choices.device === 'custom' ? [chosenDevice(choices, hardware)] : [])];
  if (!list.length) {
    return `<h2 id="cfg-devices">${lv('Devices side by side', 'Device comparison')}</h2><p class="cfg-caption">${lv('No device profiles are in the repository yet.', 'The hardware settings are not in the repository yet.')}</p>`;
  }
  const type = FORMAT.get(choices.working).shortLabel;
  const rows = list.map((device) => {
    const result = devicePrediction(choices, device, hardware.types);
    const fit = result.fit === 'unknown' ? 'not published' : `<span class="k-state" data-s="${result.fit}">${FIT[result.fit]}</span>`;
    return `<tr${device.id === v.device?.id ? ' class="is-current"' : ''}><th scope="row">${esc(device.short)}</th><td>${factText(device.memory?.usable_bytes, (value) => size(BigInt(value)))}</td><td>${fit}</td>`
      + `<td>${factText(result.bandwidthFact, perSecond)}</td><td>${factText(result.peakFact, (value) => opsText(value * 1e6))}</td><td>${timeText(result.many)}</td><td>${INSTRUCTION[result.instruction.status]}</td></tr>`;
  }).join('');
  const sources = list.flatMap((device) => Object.values(device.sources ?? {}).map((source) => `<li>${esc(device.short)}: ${sourceLink(source)}${source.version ? `, ${esc(source.version)}` : ''}${source.location ? `, ${esc(source.location)}` : ''}; ${lv('read', 'retrieved')} ${esc(source.retrieved)}.</li>`));
  return `<h2 id="cfg-devices">${lv('Devices side by side', 'Device comparison')} <span class="cfg-badge prediction">Prediction</span></h2>
    <p class="cfg-caption">${lv(`The same choices on every device. Speeds are the least time for one inference of ${grouped(choices.batch)} examples in ${type}.`, `Same configuration per device; time is the lower bound for one pass at B = ${grouped(choices.batch)}, ${type} working weights, dense FP32-accumulate peak.`)}</p>
    <div class="table-wrap cfg-scroll"><table class="cfg-table cfg-compare"><thead><tr><th scope="col">Device</th><th scope="col">${lv('Usable memory', 'Usable bytes')}</th><th scope="col">Fit</th><th scope="col">${lv('Memory speed', 'Bandwidth')}</th><th scope="col">${lv(`Matrix peak, ${type}`, `${type} dense peak`)}</th><th scope="col">${lv('At least', 'Lower bound')}</th><th scope="col">${lv('Matrix instructions', 'Matrix ISA')}</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${sources.length ? `<details class="cfg-sources" data-key="sources"><summary>${lv('Where these figures come from', 'Sources')} (${sources.length})</summary><ul>${sources.join('')}</ul></details>` : ''}
    <p class="cfg-disclaimer">${PREDICTION_NOTE}</p>`;
}

function workTable(v) {
  const work = stepWork(v.choices);
  return `<h2 id="cfg-work">${lv('Matrix work and the least traffic', 'Matrix work and logical traffic')}</h2><div class="table-wrap cfg-scroll"><table class="cfg-table"><tbody>
    <tr><th scope="row">${lv('Weights', 'Parameters')}</th><td>${grouped(work.parameters)}</td></tr>
    <tr><th scope="row">${lv('Multiplications and additions in the matrix products of this pass', 'Matrix FLOPs of the selected pass (2 per multiply-add; backward ×2)')}</th><td>${grouped(work.matrixFlops)}</td></tr>
    <tr><th scope="row">${lv('Bytes the optimizer step reads and writes, at least', 'Optimizer step read + write: 2 × master + gradients + 2 × state')}</th><td>${exactValue(work.optimizerTraffic, size(work.optimizerTraffic))}</td></tr>
    <tr><th scope="row">${lv('Extra reading of the masters when working weights are made again', 'Extra master read per pass when recomputing')}</th><td>${exactValue(work.recomputeTraffic, size(work.recomputeTraffic))}</td></tr>
    </tbody></table></div>
    <p class="cfg-caption">${lv('These are least amounts worked out from the sizes, not measurements of a real memory system or its caches.', 'Logical lower bounds; not measured bandwidth or cache behaviour.')}</p>`;
}

export const details = (v) => partsTable(v) + typeTable(v) + curve(v) + compareTable(v) + tensorTable(v) + workTable(v);
