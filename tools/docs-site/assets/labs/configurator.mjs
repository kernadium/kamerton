/** The model calculator's maths: memory per role and type, option differences, combination
 * rules, bytes read per inference and the hardware prediction. It builds on model.mjs, whose
 * tested formulas it reproduces exactly for the settings model.mjs covers. */
import {DEFAULT_IMPLEMENTED_DTYPES, WEIGHT_FORMATS, elementsToBytes, modelStorage, resolveFormatStatus} from './model.mjs';

export const ROLES = Object.freeze(['master', 'working', 'activations', 'optimizer_state']);
export const OPTIMIZERS = Object.freeze(['adamw32', 'hybrid_blockwise_adamw8bit', 'muon_hybrid32', 'muon_hybrid_blockwise8bit']);
export const STATE_AS_OPTIMIZER = 'as_optimizer';
/** training: forward, backward and the optimizer step; gradients: forward and backward only. */
export const TASKS = Object.freeze(['training', 'gradients', 'inference']);
export const LOSSES = Object.freeze(['mse', 'cross_entropy']);
const FORMAT_BY_ID = new Map(WEIGHT_FORMATS.map((format) => [format.id, format]));
const FAMILIES = {fp32: 'float', bf16: 'float', fp16: 'float', fp8_e4m3: 'float', fp8_e5m2: 'float', int8: 'integer', int4: 'integer', int2: 'integer', ternary: 'quantized', binary: 'quantized'};
const SCALE_BLOCK = 256n;
const maxBig = (...values) => values.reduce((best, value) => (value > best ? value : best));
const divideUp = (value, divisor) => (value + divisor - 1n) / divisor;

/** Whole-network precision choices, each a setting of every role at once. */
export const PRECISIONS = Object.freeze([
  {id: 'mixed_bf16', master: 'fp32', working: 'bf16', activations: 'bf16', optimizer_state: STATE_AS_OPTIMIZER},
  {id: 'fp32', master: 'fp32', working: 'fp32', activations: 'fp32', optimizer_state: STATE_AS_OPTIMIZER},
  {id: 'fp8', master: 'fp32', working: 'fp8_e4m3', activations: 'fp8_e4m3', optimizer_state: STATE_AS_OPTIMIZER},
  {id: 'int4_weights', master: 'fp32', working: 'int4', activations: 'bf16', optimizer_state: STATE_AS_OPTIMIZER},
]);

/** The precision preset the choices match, or null when the roles are set one by one. */
export function matchingPrecision(choices) {
  return PRECISIONS.find((preset) => ROLES.every((role) => choices[role] === preset[role])) ?? null;
}

/** A link target only for a real http(s) address; anything else is shown as text. */
export function linkTarget(url) {
  return typeof url === 'string' && /^https?:\/\/[^\s"<>]+$/.test(url) ? url : null;
}

/** The settings a reader starts from: Network 1's shape when given, else a small network. */
export function defaultChoices(network) {
  return {
    network: network?.id ?? 'custom',
    inputWidth: network?.inputWidth ?? 32, width: network?.width ?? 512,
    intermediateWidth: network?.intermediateWidth ?? 1376, blocks: network?.blocks ?? 4,
    outputWidth: network?.outputWidth ?? 1, outputBias: network?.outputBias ?? false,
    task: 'training', loss: 'mse', batch: 1024, optimizer: 'adamw32', workingMode: 'stored',
    master: 'fp32', working: 'bf16', activations: 'bf16', optimizer_state: STATE_AS_OPTIMIZER,
    device: 'default', memoryBytes: null, bandwidth: null, peak: null,
  };
}

export function formatFamily(formatId) {
  if (!(formatId in FAMILIES)) throw new Error(`Unknown type: ${formatId}`);
  return FAMILIES[formatId];
}

export function formatBits(formatId) {
  const format = FORMAT_BY_ID.get(formatId);
  if (!format) throw new Error(`Unknown type: ${formatId}`);
  return format.bitsPerElement;
}

/** The tensor rows, parameter count and optimizer figures of model.mjs for the chosen shape. */
export function storage(choices) {
  return modelStorage({
    inputWidth: choices.inputWidth, width: choices.width, intermediateWidth: choices.intermediateWidth,
    blocks: choices.blocks, outputWidth: choices.outputWidth, outputBias: choices.outputBias,
    optimizer: choices.optimizer, computeBytes: 2,
  });
}

const payload = (rows, formatId) => rows.reduce((total, row) => total + elementsToBytes(row.elements, formatId) * row.count, 0n);
const values = (count, formatId) => elementsToBytes(count, formatId);

/** The optimizer-state bytes of one tensor of a row: the optimizer's own exact figure, or, for
 * a chosen state type, its moments in that type plus one FP32 scale per 256-value block under 16
 * bits. A step that does not update the weights keeps no state. */
export function rowStateBytes(row, choices) {
  if (choices.task !== 'training') return 0n;
  if (choices.optimizer_state === STATE_AS_OPTIMIZER) return row.stateBytes;
  const fmt = choices.optimizer_state;
  const moments = choices.optimizer.startsWith('muon_') && row.muon ? 1n : 2n;
  const scales = formatBits(fmt) < 16 ? 4n * divideUp(row.elements, SCALE_BLOCK) : 0n;
  return moments * (elementsToBytes(row.elements, fmt) + scales);
}

function optimizerStateBytes(core, choices) {
  return core.rows.reduce((total, row) => total + row.count * rowStateBytes(row, choices), core.cohortBytes);
}

/** Scratch space in two phases that never overlap: the matrix products (FP32 accumulation and,
 * when recomputing, one cast matrix) and the optimizer step (Muon's workspace, 8-bit staging). */
function temporaryParts(core, choices, single, backward) {
  const {width: d, intermediateWidth: f, outputWidth: o} = choices;
  const batch = BigInt(choices.batch);
  const largest = maxBig(...core.rows.filter((row) => row.matrix).map((row) => row.elements));
  const recompute = backward && !single && choices.workingMode === 'recomputed' ? elementsToBytes(largest, choices.working) : 0n;
  const step = choices.task === 'training';
  const small = BigInt(Math.min(d, f));
  const large = BigInt(Math.max(d, f));
  const muon = step && choices.optimizer.startsWith('muon_') ? 4n * (2n * small * large + 3n * small * small) : 0n;
  let staging = 0n;
  if (step && choices.optimizer === 'hybrid_blockwise_adamw8bit') {
    const eligible = core.rows.filter((row) => row.matrix && row.elements >= 4096n).map((row) => row.elements);
    staging = eligible.length ? 8n * maxBig(...eligible) : 0n;
  } else if (step && choices.optimizer === 'muon_hybrid_blockwise8bit') {
    staging = 4n * BigInt(d) * BigInt(f);
  }
  return [
    {...part('accumulation', 'Matrix product accumulation (FP32)', 4n * batch * maxBig(BigInt(d), BigInt(f), BigInt(o))), phase: 'compute'},
    {...part('cast', 'One weight matrix cast from the masters', recompute), phase: 'compute'},
    {...part('muon', 'Muon orthogonalization workspace (FP32)', muon), phase: 'optimizer'},
    {...part('staging', '8-bit state decode and encode staging (FP32)', staging), phase: 'optimizer'},
  ].filter((entry) => entry.bytes > 0n || entry.id === 'accumulation');
}

/** The temporary peak: the larger of the two phases. */
export function temporaryPeak(parts) {
  const phase = (name) => parts.filter((entry) => entry.phase === name).reduce((total, entry) => total + entry.bytes, 0n);
  return maxBig(phase('compute'), phase('optimizer'));
}

/** Memory for the choices, in parts grouped as Fixed, Grows with batch and Temporary. */
export function configuredMemory(choices) {
  const core = storage(choices);
  const training = choices.task !== 'inference';
  const step = choices.task === 'training';
  const single = choices.working === choices.master;
  const batch = BigInt(choices.batch);
  const {inputWidth: i, width: d, intermediateWidth: f, outputWidth: o, blocks: l} = choices;
  const act = choices.activations;
  const fixed = training
    ? [
        part('master', 'Master weights', payload(core.rows, choices.master)),
        part('working', single ? 'Working weights (the masters themselves)' : 'Working weights', single || choices.workingMode === 'recomputed' ? 0n : payload(core.rows, choices.working)),
        part('gradients', 'Gradients (FP32)', 4n * core.parameters),
        ...(step ? [part('optimizer_state', 'Optimizer state', optimizerStateBytes(core, choices))] : []),
      ]
    : [part('working', 'Weights', payload(core.rows, choices.working))];
  const targets = choices.loss === 'cross_entropy' ? 4n * batch : values(batch * BigInt(o), act);
  const io = values(batch * BigInt(i), act) + values(batch * BigInt(o), act) + (training ? targets : 0n);
  const grows = training
    ? [
        part('io', 'Inputs, outputs and targets', io),
        part('retained', 'Activations kept for the backward pass',
          (2n * BigInt(l) + 2n) * values(batch * BigInt(d), act) + 3n * BigInt(l) * values(batch * BigInt(f), act) + 4n * (BigInt(l) + 1n) * batch),
        part('activation_gradients', 'Activation gradients',
          2n * values(batch * BigInt(d), act) + 3n * values(batch * BigInt(f), act) + values(batch * BigInt(o), act)),
      ]
    : [
        part('io', 'Inputs and outputs', io),
        part('live', 'Activations of one block at a time', 2n * values(batch * BigInt(d), act) + 2n * values(batch * BigInt(f), act)),
      ];
  const temporary = temporaryParts(core, choices, single, training);
  const sum = (parts) => parts.reduce((total, entry) => total + entry.bytes, 0n);
  const groups = {fixed: sum(fixed), grows: sum(grows), temporary: temporaryPeak(temporary)};
  return {parameters: core.parameters, parts: {fixed, grows, temporary}, groups, total: groups.fixed + groups.grows + groups.temporary};
}

function part(id, label, bytes) {
  return {id, label, bytes};
}

/** Every option of a choice with the memory difference it would make, before it is picked. */
export function optionDifferences(choices, key, options) {
  const current = configuredMemory(choices).total;
  return options.map((option) => {
    const next = {...choices, [key]: option};
    return {option, difference: configuredMemory(next).total - current};
  });
}

/** Bytes read and written by one forward pass, the matrix work and its arithmetic intensity. */
export function inferenceTraffic(choices, batchSize = choices.batch) {
  const core = storage(choices);
  const batch = BigInt(batchSize);
  const {inputWidth: i, width: d, intermediateWidth: f, outputWidth: o, blocks: l} = choices;
  // Every activation a pass stores is written once and read once; the input is read and the
  // output written once. Weights are read once per pass, whatever the batch.
  const storedPerItem = 2n * BigInt(d) + BigInt(l) * (2n * BigInt(d) + 3n * BigInt(f));
  const perItem = 2n * values(storedPerItem, choices.activations) + values(BigInt(i) + BigInt(o), choices.activations);
  const weights = payload(core.rows, choices.working);
  const bytes = weights + batch * perItem;
  const operations = batch * core.forwardMatrixFlopsPerExample;
  return {batch, weights, perItem, bytes, operations, intensity: Number(operations) / Number(bytes)};
}

/** Matrix work of the chosen pass and the logical lower bounds on the step's extra traffic:
 * the optimizer reads and writes the masters and the state and reads the gradients; recomputed
 * working weights read the masters once more per pass. Model.mjs's traffic lab, generalised. */
export function stepWork(choices) {
  const core = storage(choices);
  const memory = configuredMemory(choices);
  const fixed = Object.fromEntries(memory.parts.fixed.map((entry) => [entry.id, entry.bytes]));
  const passes = choices.task === 'inference' ? 1n : 3n;
  const step = choices.task === 'training';
  const recomputing = choices.task !== 'inference' && choices.working !== choices.master && choices.workingMode === 'recomputed';
  return {
    parameters: core.parameters,
    matrixFlops: core.forwardMatrixFlopsPerExample * BigInt(choices.batch) * passes,
    optimizerTraffic: step ? 2n * fixed.master + fixed.gradients + 2n * fixed.optimizer_state : 0n,
    recomputeTraffic: recomputing ? fixed.master : 0n,
  };
}

/** The smallest batch from which the batch-dependent memory exceeds the fixed memory, or null. */
export function crossoverBatch(choices, limit = 1 << 20) {
  const over = (batch) => {
    const groups = configuredMemory({...choices, batch}).groups;
    return groups.grows >= groups.fixed;
  };
  if (!over(limit)) return null;
  let low = 1;
  let high = limit;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (over(middle)) high = middle; else low = middle + 1;
  }
  return low;
}

/** The "at least" time and the bound, from a bandwidth and a peak; either may be unpublished. */
export function predictTime(traffic, bandwidth, peak) {
  if (!bandwidth) return {status: 'not_published'};
  const memorySeconds = Number(traffic.bytes) / bandwidth;
  if (!peak) return {status: 'memory_only', seconds: memorySeconds, bound: 'unknown'};
  const computeSeconds = Number(traffic.operations) / peak;
  return {
    status: 'ok', seconds: Math.max(memorySeconds, computeSeconds), memorySeconds, computeSeconds,
    bound: memorySeconds >= computeSeconds ? 'memory' : 'compute', ridge: peak / bandwidth,
  };
}

const VALUED = new Set(['published', 'measured', 'derived', 'example', 'input']);
/** A provenance-tagged fact's value, or null when it is not published or not applicable. */
export const factValue = (fact) => (fact && VALUED.has(fact.kind) && Number.isFinite(fact.value) && fact.value > 0 ? fact.value : null);

/** The hardware type a format id names: its own id or one of its aliases. */
export function hardwareType(formatId, types = []) {
  return types.find((type) => type.id === formatId || (type.aliases ?? []).includes(formatId))?.id ?? formatId;
}

/** A device's memory bandwidth: the published figure, else the first measured one. */
export function deviceBandwidth(device) {
  const slot = device?.memory?.bandwidth_bytes_per_second ?? {};
  if (factValue(slot.published)) return slot.published;
  return (slot.measured ?? []).find((fact) => factValue(fact)) ?? slot.published ?? {kind: 'not_published', value: null};
}

/** The dense matrix peak with FP32 accumulation (NUMERICS-001) for a type, in operations per second. */
export function devicePeak(device, typeId) {
  const entries = device?.peaks_mops_per_second?.[typeId]?.matrix ?? [];
  const entry = entries.find((item) => item.sparsity === 'dense' && item.accumulate === 'fp32');
  if (!entry) return {fact: {kind: 'not_published', value: null}, opsPerSecond: null};
  const fact = factValue(entry.published) ? entry.published : (entry.measured ?? []).find((item) => factValue(item)) ?? entry.published;
  return {fact, entry, opsPerSecond: factValue(fact) === null ? null : factValue(fact) * 1e6};
}

/** A device described by the reader, in the shape of the hardware settings; never stored. */
export function customDevice(choices, types = []) {
  const fact = (value) => (value ? {kind: 'input', value} : {kind: 'not_published', value: null});
  const type = hardwareType(choices.working, types);
  return {
    id: 'custom', name: 'Your own figures', short: 'Your device', vendor: '', sources: {}, instructions: {},
    memory: {usable_bytes: fact(choices.memoryBytes), bandwidth_bytes_per_second: {published: fact(choices.bandwidth), measured: []}},
    peaks_mops_per_second: {[type]: {matrix: [{sparsity: 'dense', accumulate: 'fp32', published: fact(choices.peak ? Math.round(choices.peak / 1e6) : null)}]}},
  };
}

/** The device the readouts use: the reader's own, a catalogue device, else the catalogue default. */
export function chosenDevice(choices, hardware) {
  if (choices.device === 'custom') return customDevice(choices, hardware?.types);
  const devices = hardware?.devices ?? [];
  return devices.find((device) => device.id === choices.device)
    ?? devices.find((device) => device.id === hardware?.catalog?.default_compare?.[0]) ?? null;
}

/** Fit, matrix instructions and the predicted time on a device, for batch 1 and the chosen batch. */
export function devicePrediction(choices, device, types = []) {
  const total = configuredMemory(choices).total;
  const type = hardwareType(choices.working, types);
  const usable = factValue(device?.memory?.usable_bytes);
  const bandwidthFact = deviceBandwidth(device);
  const bandwidth = factValue(bandwidthFact);
  const peak = devicePeak(device, type);
  const share = usable ? Number(total) / usable : null;
  const fit = share === null ? 'unknown' : share > 1 ? 'no' : share > 0.9 ? 'tight' : 'fits';
  const instruction = device?.instructions?.[type]?.matrix ?? {status: 'unknown'};
  return {
    device, type, usable, bandwidth, bandwidthFact, peak: peak.opsPerSecond, peakFact: peak.fact, share, fit, instruction,
    one: predictTime(inferenceTraffic(choices, 1), bandwidth, peak.opsPerSecond),
    many: predictTime(inferenceTraffic(choices), bandwidth, peak.opsPerSecond),
  };
}

function holds(clause, choices) {
  if ('task' in clause) return choices.task === clause.task;
  if ('wider' in clause) {
    const [left, right] = clause.wider;
    return formatBits(choices[left]) > formatBits(choices[right]);
  }
  if ('narrower_than' in clause) {
    const [role, bits] = clause.narrower_than;
    return choices[role] !== STATE_AS_OPTIMIZER && formatBits(choices[role]) < bits;
  }
  if ('family' in clause) {
    const [role, families] = clause.family;
    return choices[role] !== STATE_AS_OPTIMIZER && families.includes(formatFamily(choices[role]));
  }
  throw new Error(`Unknown rule clause: ${Object.keys(clause).join(', ')}`);
}

/** The combination rules that apply to the choices, strongest first. */
export function applicableRules(choices, rules) {
  const order = {not_possible: 0, not_recommended: 1, unusual: 2};
  return rules.rules
    .filter((rule) => rule.when.every((clause) => holds(clause, choices)))
    .sort((left, right) => order[left.verdict] - order[right.verdict]);
}

function mentions(rule, key) {
  return rule.when.some((clause) => {
    const [kind, value] = Object.entries(clause)[0];
    if (kind === 'task') return key === 'task';
    return kind === 'wider' ? value.includes(key) : value[0] === key;
  });
}

/** The verdict an option would bring, so the option can show it before it is picked: the
 * strongest rule that would hold with the option and that names the option's own choice. */
export function optionVerdict(choices, key, option, rules) {
  return optionRule(choices, key, option, rules)?.verdict ?? null;
}

/** The rule behind an option's verdict, so its reason can be shown with the option. */
export function optionRule(choices, key, option, rules) {
  return applicableRules({...choices, [key]: option}, rules).find((rule) => mentions(rule, key)) ?? null;
}

export function typeStatus(formatId, implemented = DEFAULT_IMPLEMENTED_DTYPES) {
  return resolveFormatStatus(formatId, implemented);
}

const HASH_KEYS = ['network', 'inputWidth', 'width', 'intermediateWidth', 'blocks', 'outputWidth', 'outputBias', 'task', 'loss', 'batch', 'optimizer', 'workingMode', ...ROLES, 'device', 'memoryBytes', 'bandwidth', 'peak'];
const NUMBER_KEYS = new Set(['inputWidth', 'width', 'intermediateWidth', 'blocks', 'outputWidth', 'batch']);
const DEVICE_KEYS = new Set(['memoryBytes', 'bandwidth', 'peak']);

/** The choices as a shareable address fragment, and back; unknown or invalid entries are ignored. */
export function encodeChoices(choices) {
  return HASH_KEYS.filter((key) => choices[key] !== undefined && choices[key] !== null)
    .map((key) => `${key}=${encodeURIComponent(String(choices[key]))}`).join('&');
}

export function decodeChoices(fragment, base) {
  try {
    return decodeEntries(fragment, base);
  } catch {
    return {...base}; // a malformed address (a broken %-escape) is ignored as a whole
  }
}

function decodeEntries(fragment, base) {
  const decoded = {...base};
  for (const pair of String(fragment).replace(/^#/, '').split('&')) {
    const [key, raw] = pair.split('=');
    if (!HASH_KEYS.includes(key) || raw === undefined) continue;
    const value = decodeURIComponent(raw);
    if (key === 'outputBias') {
      if (value === 'true' || value === 'false') decoded.outputBias = value === 'true';
    } else if (DEVICE_KEYS.has(key)) {
      const number = Number(value);
      if (Number.isFinite(number) && number > 0 && number <= 1e21) decoded[key] = number;
    } else if (NUMBER_KEYS.has(key)) {
      const number = Number(value);
      if (Number.isInteger(number) && number >= 1 && number <= 1048576) decoded[key] = number;
    } else if (allowedValue(key, value)) {
      decoded[key] = value;
    }
  }
  return decoded;
}

function allowedValue(key, value) {
  if (key === 'task') return TASKS.includes(value);
  if (key === 'loss') return LOSSES.includes(value);
  if (key === 'workingMode') return value === 'stored' || value === 'recomputed';
  if (key === 'optimizer') return OPTIMIZERS.includes(value);
  if (key === 'optimizer_state' && value === STATE_AS_OPTIMIZER) return true;
  if (ROLES.includes(key)) return FORMAT_BY_ID.has(value);
  return /^[a-z0-9_-]{1,40}$/.test(value);
}
