/** Closed GRAPH/optimizer storage arithmetic and explicitly scoped memory breakdowns. */
const divideUp = (value, divisor) => (value + divisor - 1n) / divisor;
const maxBigInt = (...values) => values.reduce((best, value) => (value > best ? value : best));

const OPTIMIZERS = ['adamw32', 'hybrid_blockwise_adamw8bit', 'muon_hybrid32', 'muon_hybrid_blockwise8bit'];
const PASSES = ['forward', 'backward', 'training'];
const LOSSES = ['mse', 'cross_entropy'];
const WORKING_WEIGHT_MODES = ['stored', 'recomputed'];
export const DEFAULT_IMPLEMENTED_DTYPES = Object.freeze(['bf16', 'fp32']);

export const WEIGHT_FORMATS = Object.freeze([
  Object.freeze({
    id: 'fp32',
    label: 'FP32 (32-bit float)',
    shortLabel: 'FP32',
    bitsLabel: '32 bits',
    bitsPerElement: 32,
    bytesPerElement: 4n,
    valuesPerByte: null,
    activationFormatId: 'fp32',
    packingNote: '4 bytes per value (IEEE binary32); master and compute share one copy.',
    activationScopeNote: 'Weights, activations, inputs/outputs, MSE targets and activation gradients all use FP32.',
  }),
  Object.freeze({
    id: 'bf16',
    label: 'BF16 (16-bit brain float)',
    shortLabel: 'BF16',
    bitsLabel: '16 bits',
    bitsPerElement: 16,
    bytesPerElement: 2n,
    valuesPerByte: null,
    activationFormatId: 'bf16',
    packingNote: '2 bytes per value (1 sign, 8 exponent, 7 fraction bits); exact NUMERICS-001 storage.',
    activationScopeNote: 'Working weights, activations, inputs/outputs, MSE targets and activation gradients use BF16; sums, weight gradients, master weights and optimizer state stay in FP32.',
  }),
  Object.freeze({
    id: 'fp16',
    label: 'FP16 (16-bit half float)',
    shortLabel: 'FP16',
    bitsLabel: '16 bits',
    bitsPerElement: 16,
    bytesPerElement: 2n,
    valuesPerByte: null,
    activationFormatId: 'fp16',
    packingNote: '2 bytes per value; explicitly excluded from Kamerton engines (ARCH-001 refusal / PROTOCOL-001).',
    activationScopeNote: 'Hypothetical FP16 weights and activations shown for comparison only; ARCH-001 and PROTOCOL-001 refuse FP16 everywhere.',
  }),
  Object.freeze({
    id: 'fp8_e4m3',
    label: 'FP8 E4M3 (8-bit float)',
    shortLabel: 'FP8 E4M3',
    bitsLabel: '8 bits',
    bitsPerElement: 8,
    bytesPerElement: 1n,
    valuesPerByte: null,
    activationFormatId: 'fp8_e4m3',
    packingNote: '1 byte per value (4 exponent, 3 fraction bits); optional per-group scale metadata excluded.',
    activationScopeNote: 'Exploratory FP8 estimate: models working weights, activations, inputs/outputs, MSE targets and activation gradients at 1 byte/value.',
  }),
  Object.freeze({
    id: 'fp8_e5m2',
    label: 'FP8 E5M2 (8-bit float)',
    shortLabel: 'FP8 E5M2',
    bitsLabel: '8 bits',
    bitsPerElement: 8,
    bytesPerElement: 1n,
    valuesPerByte: null,
    activationFormatId: 'fp8_e5m2',
    packingNote: '1 byte per value (5 exponent, 2 fraction bits); optional per-group scale metadata excluded.',
    activationScopeNote: 'Exploratory FP8 estimate: models working weights, activations, inputs/outputs, MSE targets and activation gradients at 1 byte/value.',
  }),
  Object.freeze({
    id: 'int8',
    label: 'INT8 (8-bit integer)',
    shortLabel: 'INT8',
    bitsLabel: '8 bits',
    bitsPerElement: 8,
    bytesPerElement: 1n,
    valuesPerByte: null,
    activationFormatId: 'bf16',
    packingNote: '1 byte per weight (distinct from OPT-STATE-001 nonlinear 8-bit optimizer moments); scales excluded.',
    activationScopeNote: 'Exploratory W8A16 weight-only estimate: working weights use INT8 while activations, inputs/outputs, MSE targets and activation gradients remain in BF16.',
  }),
  Object.freeze({
    id: 'int4',
    label: 'INT4 (4-bit integer)',
    shortLabel: 'INT4',
    bitsLabel: '4 bits',
    bitsPerElement: 4,
    bytesPerElement: null,
    valuesPerByte: 2n,
    activationFormatId: 'bf16',
    packingNote: 'Packed 2 weights per byte: ceil(elements / 2) bytes per tensor; group scales excluded.',
    activationScopeNote: 'Exploratory W4A16 weight-only estimate: working weights use packed INT4 while activations, inputs/outputs, MSE targets and activation gradients remain in BF16.',
  }),
  Object.freeze({
    id: 'int2',
    label: '2-bit (4 levels)',
    shortLabel: '2-bit',
    bitsLabel: '2 bits',
    bitsPerElement: 2,
    bytesPerElement: null,
    valuesPerByte: 4n,
    activationFormatId: 'bf16',
    packingNote: 'Packed 4 weights per byte: ceil(elements / 4) bytes per tensor; group scales excluded.',
    activationScopeNote: 'Exploratory W2A16 weight-only estimate: working weights use packed 2-bit while activations, inputs/outputs, MSE targets and activation gradients remain in BF16.',
  }),
  Object.freeze({
    id: 'ternary',
    label: '~1.5-bit (ternary {-1, 0, +1})',
    shortLabel: '~1.5-bit ternary',
    bitsLabel: '~1.585 bits (1.6 packed)',
    bitsPerElement: Math.log2(3),
    bytesPerElement: null,
    valuesPerByte: 5n,
    activationFormatId: 'bf16',
    packingNote: 'Byte-packed 5 trits per byte (3^5 = 243 <= 256, 1.60 bits/weight, ceil(elements / 5) per tensor); information-theoretic floor is log2(3) ≈ 1.585 bits/weight.',
    activationScopeNote: 'Exploratory W1.58A16 weight-only estimate: working weights use byte-packed ternary while activations, inputs/outputs, MSE targets and activation gradients remain in BF16.',
  }),
  Object.freeze({
    id: 'binary',
    label: '1-bit (two levels, {-1, +1})',
    shortLabel: '1-bit',
    bitsLabel: '1 bit',
    bitsPerElement: 1,
    bytesPerElement: null,
    valuesPerByte: 8n,
    activationFormatId: 'bf16',
    packingNote: 'Packed 8 weights per byte: ceil(elements / 8) bytes per tensor; group scales excluded.',
    activationScopeNote: 'Exploratory W1A16 weight-only estimate: working weights use packed 1-bit signs while activations, inputs/outputs, MSE targets and activation gradients remain in BF16.',
  }),
]);

const FORMAT_BY_ID = new Map(WEIGHT_FORMATS.map(entry => [entry.id, entry]));

function parseDimension(value, label) {
  if (typeof value === 'bigint') {
    if (value < 1n || value > 1000000n) throw new Error(`${label} must be a whole number in 1..1000000`);
    return value;
  }
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1 || value > 1000000) {
    throw new Error(`${label} must be a whole number in 1..1000000`);
  }
  return BigInt(value);
}

function parseNonNegativeBigInt(value, label) {
  if (typeof value === 'bigint') {
    if (value < 0n) throw new Error(`${label} must be nonnegative`);
    return value;
  }
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a nonnegative whole number`);
  }
  return BigInt(value);
}

export function formatCount(value) {
  return parseNonNegativeBigInt(value, 'Count').toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

export function formatBytes(value) {
  const bytes = parseNonNegativeBigInt(value, 'Byte count');
  if (bytes < 1024n) return `${bytes} B`;
  const scaled = (unit) => (Number((bytes * 100n) / unit) / 100).toFixed(2);
  if (bytes < 1048576n) return `${scaled(1024n)} KiB`;
  if (bytes < 1073741824n) return `${scaled(1048576n)} MiB`;
  if (bytes < 1099511627776n) return `${scaled(1073741824n)} GiB`;
  return `${scaled(1099511627776n)} TiB`;
}

export function resolveFormatStatus(formatId, implementedDtypes = DEFAULT_IMPLEMENTED_DTYPES) {
  if (!FORMAT_BY_ID.has(formatId)) throw new Error(`Unknown weight format: ${formatId}`);
  if (!Array.isArray(implementedDtypes) || !implementedDtypes.every(item => typeof item === 'string')) {
    throw new Error('implementedDtypes must be a list of dtype identifiers');
  }
  if (implementedDtypes.includes(formatId)) {
    return {code: 'implemented', label: 'Implemented', implemented: true};
  }
  if (formatId === 'fp16') {
    return {code: 'refused_by_spec', label: 'Not implemented (refused by spec)', implemented: false};
  }
  return {code: 'not_implemented', label: 'Not implemented (estimate)', implemented: false};
}

export function elementsToBytes(elements, formatId) {
  const count = parseNonNegativeBigInt(elements, 'Element count');
  const format = FORMAT_BY_ID.get(formatId);
  if (!format) throw new Error(`Unknown weight format: ${formatId}`);
  if (count === 0n) return 0n;
  return format.bytesPerElement !== null ? count * format.bytesPerElement : divideUp(count, format.valuesPerByte);
}

export function ternaryEntropyMinBytes(elements) {
  const count = parseNonNegativeBigInt(elements, 'Element count');
  if (count === 0n) return 0n;
  // Exact integer upper bound for ceil(count * log2(3) / 8), log2(3) = 1.58496250072115618...
  return divideUp(count * 15849625007211562n, 80000000000000000n);
}

function modelCore(configuration) {
  const inputWidth = parseDimension(configuration.inputWidth, 'Input width');
  const width = parseDimension(configuration.width, 'Model width');
  const intermediateWidth = parseDimension(configuration.intermediateWidth, 'Intermediate width');
  const blocks = parseDimension(configuration.blocks, 'Residual blocks');
  const outputWidth = parseDimension(configuration.outputWidth, 'Output width');
  if (typeof configuration.outputBias !== 'boolean') throw new Error('Explicit boolean outputBias required');
  const optimizer = configuration.optimizer;
  if (!OPTIMIZERS.includes(optimizer)) throw new Error('Optimizer is outside the explicit current variants');
  const rows = [
    {name: 'Input projection', elements: width * inputWidth, count: 1n, matrix: true, muon: false},
    {name: 'Block normalization', elements: width, count: blocks, matrix: false, muon: false},
    {name: 'Up projection', elements: intermediateWidth * width, count: blocks, matrix: true, muon: true},
    {name: 'Gate projection', elements: intermediateWidth * width, count: blocks, matrix: true, muon: true},
    {name: 'Down projection', elements: width * intermediateWidth, count: blocks, matrix: true, muon: true},
    {name: 'Final normalization', elements: width, count: 1n, matrix: false, muon: false},
    {name: 'Output projection', elements: outputWidth * width, count: 1n, matrix: true, muon: false},
  ];
  if (configuration.outputBias) {
    rows.push({name: 'Output bias', elements: outputWidth, count: 1n, matrix: false, muon: false});
  }
  for (const row of rows) {
    if (optimizer.startsWith('muon_') && row.muon) {
      row.stateBytes = optimizer === 'muon_hybrid32'
        ? 4n * row.elements
        : row.elements + 4n * intermediateWidth * divideUp(width, 256n);
    } else if (optimizer === 'hybrid_blockwise_adamw8bit' && row.matrix && row.elements >= 4096n) {
      row.stateBytes = 2n * (row.elements + 4n * divideUp(row.elements, 256n));
    } else {
      row.stateBytes = 8n * row.elements;
    }
  }
  const parameters = rows.reduce((total, row) => total + row.elements * row.count, 0n);
  const cohortCount = 2n * width + blocks * (width + intermediateWidth) + outputWidth;
  const cohortBytes = 8n * cohortCount + 8n;
  const optimizerBytes = rows.reduce((total, row) => total + row.stateBytes * row.count, cohortBytes);
  const masterBytes = 4n * parameters;
  const gradientBytes = masterBytes;
  const multiplyAccumulatesPerExample = inputWidth * width + blocks * 3n * width * intermediateWidth + width * outputWidth;
  return {
    inputWidth, width, intermediateWidth, blocks, outputWidth,
    outputBias: configuration.outputBias, optimizer, rows, parameters,
    cohortCount, cohortBytes, optimizerBytes, masterBytes, gradientBytes,
    forwardMatrixFlopsPerExample: 2n * multiplyAccumulatesPerExample,
  };
}

export function modelStorage(configuration) {
  const core = modelCore(configuration);
  if (![2, 4].includes(configuration.computeBytes)) throw new Error('Explicit dtype width and bias flag required');
  const computeBytes = BigInt(configuration.computeBytes) * core.parameters;
  return {
    rows: core.rows,
    parameters: core.parameters,
    cohortCount: core.cohortCount,
    cohortBytes: core.cohortBytes,
    optimizerBytes: core.optimizerBytes,
    masterBytes: core.masterBytes,
    computeBytes,
    gradientBytes: core.gradientBytes,
    persistentTrainingBytes: core.masterBytes + computeBytes + core.gradientBytes + core.optimizerBytes,
    forwardMatrixFlopsPerExample: core.forwardMatrixFlopsPerExample,
  };
}

function tensorPayloadBytes(rows, formatId) {
  return rows.reduce((total, row) => total + elementsToBytes(row.elements, formatId) * row.count, 0n);
}

function computeTotalsForFormat(core, batch, pass, loss, formatId, workingWeightsMode, implementedDtypes) {
  const format = FORMAT_BY_ID.get(formatId);
  const activationFormat = FORMAT_BY_ID.get(format.activationFormatId);
  const actFormatId = activationFormat.id;
  const status = resolveFormatStatus(formatId, implementedDtypes);
  const workingPayload = tensorPayloadBytes(core.rows, formatId);
  const largestMatrixElements = maxBigInt(...core.rows.filter(row => row.matrix).map(row => row.elements));
  const largestMatrixWorkingBytes = elementsToBytes(largestMatrixElements, formatId);

  const isForward = pass === 'forward';
  const isTraining = pass === 'training';
  const isFp32 = formatId === 'fp32';
  const weightBasis = status.implemented ? 'exact' : 'estimate';
  const weightBasisLabel = status.implemented ? 'Exact (NUMERICS-001)' : 'Estimate (unimplemented)';

  // Group 1: Fixed (independent of batch size)
  const masterBytes = isForward ? (isFp32 ? core.masterBytes : 0n) : core.masterBytes;
  const storedWorkingBytes = isFp32
    ? 0n
    : (isForward || workingWeightsMode === 'stored' ? workingPayload : 0n);
  const gradientBytes = isForward ? 0n : core.gradientBytes;
  const optimizerBytes = isTraining ? core.optimizerBytes : 0n;

  // Group 2: Batch-dependent (scales linearly with batch size; uses activationFormatId)
  const inputBytes = elementsToBytes(batch * core.inputWidth, actFormatId);
  const outputBytes = elementsToBytes(batch * core.outputWidth, actFormatId);
  const targetBytes = isForward
    ? 0n
    : (loss === 'cross_entropy' ? 4n * batch : elementsToBytes(batch * core.outputWidth, actFormatId));
  const ioTargetsBytes = inputBytes + outputBytes + targetBytes;

  const oneBlockForwardBytes =
    2n * elementsToBytes(batch * core.width, actFormatId) +
    2n * elementsToBytes(batch * core.intermediateWidth, actFormatId);
  const forwardLiveBytes = isForward ? oneBlockForwardBytes : 0n;
  const retainedComputeBytes = isForward
    ? 0n
    : (2n * core.blocks + 2n) * elementsToBytes(batch * core.width, actFormatId) +
      (3n * core.blocks) * elementsToBytes(batch * core.intermediateWidth, actFormatId);
  const retainedRmsScalarBytes = isForward ? 0n : 4n * (core.blocks + 1n) * batch;
  const retainedActivationsBytes = retainedComputeBytes + retainedRmsScalarBytes;
  const activationGradientBytes = isForward
    ? 0n
    : 2n * elementsToBytes(batch * core.width, actFormatId) +
      3n * elementsToBytes(batch * core.intermediateWidth, actFormatId) +
      elementsToBytes(batch * core.outputWidth, actFormatId);

  // Group 3: Temporary within a step — true per-phase peak across non-overlapping phases
  const recomputeScratchBytes = (!isForward && !isFp32 && workingWeightsMode === 'recomputed')
    ? largestMatrixWorkingBytes
    : 0n;
  const widestProjection = maxBigInt(core.width, core.intermediateWidth, core.outputWidth);
  const gemmScratchBytes = 4n * batch * widestProjection;
  const smallDim = core.width < core.intermediateWidth ? core.width : core.intermediateWidth;
  const largeDim = core.width < core.intermediateWidth ? core.intermediateWidth : core.width;
  const muonWorkspaceBytes = (isTraining && core.optimizer.startsWith('muon_'))
    ? 4n * (2n * smallDim * largeDim + 3n * smallDim * smallDim)
    : 0n;
  let largestQuantizedMatrix = 0n;
  let q8MomentCount = 0n;
  if (isTraining && core.optimizer === 'hybrid_blockwise_adamw8bit') {
    const quantized = core.rows.filter(row => row.matrix && row.elements >= 4096n).map(row => row.elements);
    largestQuantizedMatrix = quantized.length ? maxBigInt(...quantized) : 0n;
    q8MomentCount = largestQuantizedMatrix > 0n ? 2n : 0n;
  } else if (isTraining && core.optimizer === 'muon_hybrid_blockwise8bit') {
    largestQuantizedMatrix = core.width * core.intermediateWidth;
    q8MomentCount = 1n;
  }
  const q8StagingBytes = 4n * q8MomentCount * largestQuantizedMatrix;

  const computePhaseBytes = gemmScratchBytes + recomputeScratchBytes;
  const optimizerPhaseBytes = isTraining ? muonWorkspaceBytes + q8StagingBytes : 0n;
  const temporaryBytes = maxBigInt(computePhaseBytes, optimizerPhaseBytes);
  const temporaryPeakPhase = computePhaseBytes >= optimizerPhaseBytes
    ? (isForward ? 'forward' : 'forward_backward')
    : 'optimizer';

  const fixedBytes = masterBytes + storedWorkingBytes + gradientBytes + optimizerBytes;
  const batchBytes = ioTargetsBytes + forwardLiveBytes + retainedActivationsBytes + activationGradientBytes;

  return {
    format, activationFormat, status, workingPayload, largestMatrixElements, largestMatrixWorkingBytes,
    widestProjection, smallDim, largeDim, largestQuantizedMatrix, q8MomentCount,
    weightBasis, weightBasisLabel,
    masterBytes, storedWorkingBytes, gradientBytes, optimizerBytes,
    ioTargetsBytes, inputBytes, outputBytes, targetBytes,
    forwardLiveBytes, retainedActivationsBytes, retainedComputeBytes, retainedRmsScalarBytes,
    activationGradientBytes,
    recomputeScratchBytes, gemmScratchBytes, muonWorkspaceBytes, q8StagingBytes,
    computePhaseBytes, optimizerPhaseBytes, temporaryPeakPhase,
    fixedBytes, batchBytes, temporaryBytes, totalBytes: fixedBytes + batchBytes + temporaryBytes,
  };
}

export function memoryBreakdown(configuration) {
  const core = modelCore(configuration);
  const batch = parseDimension(configuration.batch, 'Batch size');
  const weightFormat = configuration.weightFormat ?? 'bf16';
  if (!FORMAT_BY_ID.has(weightFormat)) throw new Error(`Unknown weight format: ${weightFormat}`);
  const workingWeightsMode = configuration.workingWeightsMode ?? 'stored';
  if (!WORKING_WEIGHT_MODES.includes(workingWeightsMode)) {
    throw new Error(`Unknown working-weights mode: ${workingWeightsMode}`);
  }
  const pass = configuration.pass ?? 'training';
  if (!PASSES.includes(pass)) throw new Error(`Unknown pass: ${pass}`);
  const loss = configuration.loss ?? 'mse';
  if (!LOSSES.includes(loss)) throw new Error(`Unknown loss: ${loss}`);
  const implementedDtypes = configuration.implementedDtypes ?? DEFAULT_IMPLEMENTED_DTYPES;

  const current = computeTotalsForFormat(core, batch, pass, loss, weightFormat, workingWeightsMode, implementedDtypes);
  const storedView = computeTotalsForFormat(core, batch, pass, loss, weightFormat, 'stored', implementedDtypes);
  const recomputedView = computeTotalsForFormat(core, batch, pass, loss, weightFormat, 'recomputed', implementedDtypes);
  const fp32Baseline = computeTotalsForFormat(core, batch, pass, loss, 'fp32', workingWeightsMode, implementedDtypes);

  const isForward = pass === 'forward';
  const isFp32 = weightFormat === 'fp32';
  const formatName = current.format.shortLabel;
  const actFormatName = current.activationFormat.shortLabel;
  const pText = formatCount(core.parameters);
  const bText = formatCount(batch);
  const dText = formatCount(core.width);
  const fText = formatCount(core.intermediateWidth);
  const lText = formatCount(core.blocks);

  const masterAssumedDropped = isForward && !isFp32;
  const fixedItems = [
    {
      id: 'master_weights',
      name: isFp32
        ? (isForward ? 'FP32 model weights' : 'FP32 weights (master & compute — single copy)')
        : 'FP32 master weights',
      bytes: current.masterBytes,
      basis: masterAssumedDropped ? 'estimate' : 'exact',
      basisLabel: masterAssumedDropped ? 'Estimate (assumption)' : 'Exact (NUMERICS-001)',
      active: current.masterBytes > 0n,
      tooltip: {
        what: isFp32
          ? 'The full-precision parameter values used directly for forward, backward and updates.'
          : 'Full-precision 32-bit copies of every parameter kept so tiny optimizer updates do not vanish under rounding.',
        formula: masterAssumedDropped
          ? '0 B assumed in forward-only inference (neither NUMERICS-001 nor PROTOCOL-001 requires dropping FP32 masters)'
          : `4 B × ${pText} parameters = ${formatBytes(current.masterBytes)}`,
        why: isFp32
          ? 'Because compute is already FP32, no second lower-precision weight buffer is needed.'
          : (masterAssumedDropped
            ? 'Standalone inference is modeled here as holding only working weights without FP32 masters; engines that keep a training checkpoint loaded still hold them.'
            : 'NUMERICS-001 keeps master weights in FP32 so small gradient updates accumulate accurately even when forward/backward runs in a narrower format.'),
      },
    },
    {
      id: 'working_weights',
      name: isFp32
        ? 'Separate working weights'
        : (isForward
          ? `Model weights (${formatName})`
          : (workingWeightsMode === 'stored'
            ? `Stored working weights (${formatName})`
            : `Stored working weights (${formatName} — recomputed)`)),
      bytes: current.storedWorkingBytes,
      basis: current.weightBasis,
      basisLabel: current.weightBasisLabel,
      active: current.storedWorkingBytes > 0n || (!isFp32 && !isForward),
      tooltip: {
        what: isFp32
          ? 'No separate working copy is needed when computing in FP32.'
          : (workingWeightsMode === 'recomputed' && !isForward
            ? `No persistent ${formatName} copy is stored; each matrix is cast from FP32 master weights on the fly during the step.`
            : `The ${formatName} copy of the weights read by matrix multiplications during the pass.`),
        formula: isFp32
          ? '0 B (single FP32 copy above)'
          : (workingWeightsMode === 'recomputed' && !isForward
            ? `0 B stored (saves ${formatBytes(current.workingPayload)} fixed vs stored; adds ${formatBytes(current.largestMatrixWorkingBytes)} compute-phase cast scratch)`
            : `Per-tensor ${current.format.bitsLabel} payload across ${pText} parameters = ${formatBytes(current.storedWorkingBytes)}`),
        why: current.format.packingNote,
      },
    },
    {
      id: 'parameter_gradients',
      name: 'FP32 parameter gradients',
      bytes: current.gradientBytes,
      basis: 'exact',
      basisLabel: 'Exact (NUMERICS-001)',
      active: !isForward,
      tooltip: {
        what: 'One accumulated gradient number per weight telling the optimizer which direction lowers the loss.',
        formula: isForward ? '0 B in forward-only inference' : `4 B × ${pText} parameters = ${formatBytes(current.gradientBytes)}`,
        why: 'NUMERICS-001 requires weight gradients in FP32 regardless of compute format so sums across a batch do not underflow or lose small changes.',
      },
    },
    {
      id: 'optimizer_state',
      name: `Optimizer state (${core.optimizer})`,
      bytes: current.optimizerBytes,
      basis: 'exact',
      basisLabel: 'Exact (OPT-STATE-001)',
      active: pass === 'training',
      tooltip: {
        what: 'Running averages (moments) and per-cohort step-age trackers that smooth and scale each parameter update.',
        formula: pass !== 'training'
          ? '0 B outside training (no optimizer step runs)'
          : `Tensor state + ${formatCount(core.cohortCount)} cohort ages (${formatBytes(core.cohortBytes)}) = ${formatBytes(current.optimizerBytes)}`,
        why: core.optimizer === 'adamw32'
          ? 'AdamW32 keeps two FP32 moments per weight (8 B/param) plus two FP32 beta-product scalars per update cohort and one 8-byte step counter.'
          : core.optimizer === 'hybrid_blockwise_adamw8bit'
            ? 'Matrices with >= 4,096 elements pack both moments into 8-bit codes with one FP32 scale per 256-value block; smaller tensors and 1D parameters stay FP32 (8 B/param).'
            : core.optimizer === 'muon_hybrid32'
              ? 'Block matrices keep one FP32 Muon momentum buffer (4 B/param); remaining tensors keep two FP32 AdamW moments (8 B/param).'
              : 'Block matrices pack Muon momentum into 1-byte per-neuron blocks (256-value slices along model width) with FP32 scales; remaining tensors keep FP32 AdamW moments.',
      },
    },
  ];

  const ioTargetsBasis = current.status.implemented ? 'exact' : 'estimate';
  const ioTargetsBasisLabel = current.status.implemented
    ? 'Exact (GRAPH-001)'
    : (current.activationFormat.id !== current.format.id
      ? `Estimate (${actFormatName} activations)`
      : 'Estimate (unimplemented)');

  const batchItems = [
    {
      id: 'io_targets',
      name: isForward
        ? `Batch inputs & outputs (${actFormatName})`
        : `Batch inputs, outputs & targets (${actFormatName})`,
      bytes: current.ioTargetsBytes,
      basis: ioTargetsBasis,
      basisLabel: ioTargetsBasisLabel,
      active: true,
      tooltip: {
        what: 'The batch of input vectors fed into the network, the predictions coming out, and (when training) the ground-truth targets.',
        formula: isForward
          ? `input [${bText}, ${formatCount(core.inputWidth)}] (${formatBytes(current.inputBytes)}) + output [${bText}, ${formatCount(core.outputWidth)}] (${formatBytes(current.outputBytes)}) in ${actFormatName}`
          : `input (${formatBytes(current.inputBytes)}) + output (${formatBytes(current.outputBytes)}) in ${actFormatName} + ${loss === 'cross_entropy' ? `uint32 class targets [${bText}]` : `MSE target [${bText}, ${formatCount(core.outputWidth)}] in ${actFormatName}`} (${formatBytes(current.targetBytes)})`,
        why: `Every example in the batch needs its own input, output and target vector, so this scales strictly in proportion to batch size B. ${current.format.activationScopeNote}`,
      },
    },
    ...(isForward
      ? [{
          id: 'forward_live_activations',
          name: `Live forward activations (${actFormatName}, one block reused)`,
          bytes: current.forwardLiveBytes,
          basis: 'estimate',
          basisLabel: 'Estimate',
          active: true,
          tooltip: {
            what: 'The current hidden vector and temporary gate/up activations needed while stepping through one residual block.',
            formula: `2 × [${bText}, ${dText}] + 2 × [${bText}, ${fText}] in ${actFormatName} = ${formatBytes(current.forwardLiveBytes)}`,
            why: 'Inference does not need a backward pass, so buffers are overwritten block by block — memory scales with batch size B and width, NOT with block count L.',
          },
        }]
      : [
          {
            id: 'retained_activations',
            name: `Retained forward activations (${actFormatName} backward cache)`,
            bytes: current.retainedActivationsBytes,
            basis: 'estimate',
            basisLabel: 'Estimate (GRAPH-001 layout)',
            active: true,
            tooltip: {
              what: 'Intermediate values saved during the forward pass so the backward pass can compute derivatives through every block.',
              formula: `(2×${lText}+2)×[${bText},${dText}] + 3×${lText}×[${bText},${fText}] in ${actFormatName} (${formatBytes(current.retainedComputeBytes)}) + (${lText}+1)×${bText} FP32 inverse-RMS scalars (${formatBytes(current.retainedRmsScalarBytes)})`,
              why: 'Without activation checkpointing, each of the L blocks keeps its normalized input, up/gate/gated activations, residual stream and RMS scale for every example in the batch (canonical float64 reference stores 8 B/scalar RMS).',
            },
          },
          {
            id: 'activation_gradients',
            name: `Live backward activation gradients (${actFormatName})`,
            bytes: current.activationGradientBytes,
            basis: 'estimate',
            basisLabel: 'Estimate',
            active: true,
            tooltip: {
              what: 'Error signals propagated backward through the currently active residual block plus the output loss gradient.',
              formula: `2 × [${bText}, ${dText}] (d_residual, d_normalized) + 3 × [${bText}, ${fText}] (d_up, d_gate, d_gated) + [${bText}, ${formatCount(core.outputWidth)}] (loss gradient) in ${actFormatName} = ${formatBytes(current.activationGradientBytes)}`,
              why: 'Backward sweeps from the output and last block back to the first, reusing the block gradient buffers one block at a time instead of keeping all L blocks live simultaneously.',
            },
          },
        ]),
  ];

  const temporaryItems = [
    {
      id: 'recompute_weight_scratch',
      name: `Transient cast buffer (${formatName} from FP32)`,
      bytes: current.recomputeScratchBytes,
      phase: 'compute',
      phaseLabel: 'Compute phase',
      basis: 'estimate',
      basisLabel: 'Estimate',
      active: current.recomputeScratchBytes > 0n,
      tooltip: {
        what: 'Short-lived compute-phase buffer holding one matrix cast from FP32 master weights into the working format right before a matrix multiply.',
        formula: current.recomputeScratchBytes > 0n
          ? `Largest matrix (${formatCount(current.largestMatrixElements)} elements) in ${formatName} = ${formatBytes(current.recomputeScratchBytes)}`
          : '0 B (working weights are stored persistently, already FP32, or running forward-only)',
        why: 'Recomputing working weights frees the full fixed working-weight copy, needing only one matrix-sized scratch buffer during forward/backward at the cost of extra FP32 reads and casts per step.',
      },
    },
    {
      id: 'gemm_accumulation_scratch',
      name: 'Matrix multiply FP32 accumulation staging',
      bytes: current.gemmScratchBytes,
      phase: 'compute',
      phaseLabel: 'Compute phase',
      basis: 'estimate',
      basisLabel: 'Estimate',
      active: true,
      tooltip: {
        what: 'Temporary compute-phase FP32 workspace used to accumulate dot-product sums before rounding back to the storage format.',
        formula: `4 B × ${bText} × max(${dText}, ${fText}, ${formatCount(core.outputWidth)}) = 4 B × ${bText} × ${formatCount(current.widestProjection)} = ${formatBytes(current.gemmScratchBytes)}`,
        why: 'NUMERICS-001 requires matrix products to accumulate in at least FP32; actual vendor libraries (hipBLASLt, BLAS, XLA) may allocate additional implementation-specific scratch.',
      },
    },
    {
      id: 'muon_workspace',
      name: 'Muon Newton–Schulz orthogonalization workspace',
      bytes: current.muonWorkspaceBytes,
      phase: 'optimizer',
      phaseLabel: 'Optimizer phase',
      basis: 'estimate',
      basisLabel: 'Estimate (canonical NS)',
      active: current.muonWorkspaceBytes > 0n,
      tooltip: {
        what: 'Temporary optimizer-phase FP32 matrices used during Muon’s 5 Newton–Schulz iterations to orthogonalize one block weight update.',
        formula: current.muonWorkspaceBytes > 0n
          ? `m=${formatCount(current.smallDim)}, n=${formatCount(current.largeDim)}: 4 B × (2mn + 3m²) = ${formatBytes(current.muonWorkspaceBytes)}`
          : '0 B (only active during training with a Muon optimizer)',
        why: 'Canonical Newton–Schulz holds working [m,n], gram [m,m], gram_squared [m,m], polynomial [m,m] and projected [m,n] in FP32 for one block matrix at a time; this runs after backward GEMMs finish.',
      },
    },
    {
      id: 'q8_staging_scratch',
      name: '8-bit optimizer blockwise decode/encode staging',
      bytes: current.q8StagingBytes,
      phase: 'optimizer',
      phaseLabel: 'Optimizer phase',
      basis: 'estimate',
      basisLabel: 'Estimate',
      active: current.q8StagingBytes > 0n,
      tooltip: {
        what: core.optimizer === 'hybrid_blockwise_adamw8bit'
          ? 'Temporary optimizer-phase FP32 buffers holding both dequantized moments (first and second) while updating the largest quantized weight matrix.'
          : 'Temporary optimizer-phase FP32 buffer holding the single dequantized Muon momentum tensor while updating one block weight matrix.',
        formula: current.q8StagingBytes > 0n
          ? `${current.q8MomentCount} ${current.q8MomentCount === 2n ? 'moments' : 'momentum'} × 4 B × ${formatCount(current.largestQuantizedMatrix)} elements = ${formatBytes(current.q8StagingBytes)}`
          : '0 B (only active during training with an 8-bit optimizer when a matrix qualifies)',
        why: core.optimizer === 'hybrid_blockwise_adamw8bit'
          ? 'Hybrid 8-bit AdamW decodes both first and second moments (8 B/element) to FP32 for the arithmetic update and re-encodes per 256-value block; fused kernels can reduce this to per-tile registers.'
          : '8-bit Muon decodes its single momentum buffer (4 B/element) to FP32 before Newton–Schulz orthogonalization and re-encodes per 256-value block; fused kernels can reduce this.',
      },
    },
  ];

  const exactBytes = [...fixedItems, ...batchItems]
    .filter(item => item.basis === 'exact')
    .reduce((sum, item) => sum + item.bytes, 0n);
  const estimateBytes = current.totalBytes - exactBytes;

  const passMultiplier = {forward: 1n, backward: 3n, training: 3n}[pass];
  const workingWeightsApplicable = !isForward && !isFp32;
  const peakPhaseLabel = current.temporaryPeakPhase === 'optimizer'
    ? 'optimizer phase'
    : (isForward ? 'forward compute phase' : 'forward/backward compute phase');
  const formatComparison = WEIGHT_FORMATS.map(entry => {
    const view = computeTotalsForFormat(core, batch, pass, loss, entry.id, workingWeightsMode, implementedDtypes);
    const savingsBytes = fp32Baseline.totalBytes - view.totalBytes;
    const savingsPercent = fp32Baseline.totalBytes > 0n
      ? Number((savingsBytes * 10000n) / fp32Baseline.totalBytes) / 100
      : 0;
    return {
      id: entry.id,
      label: entry.label,
      shortLabel: entry.shortLabel,
      bitsLabel: entry.bitsLabel,
      activationFormatId: view.activationFormat.id,
      activationFormatLabel: view.activationFormat.shortLabel,
      status: view.status,
      workingWeightBytes: view.workingPayload,
      theoreticalMinBytes: entry.id === 'ternary' ? ternaryEntropyMinBytes(core.parameters) : null,
      totalBytes: view.totalBytes,
      savingsVsFp32Bytes: savingsBytes,
      savingsVsFp32Percent: savingsPercent,
    };
  });

  return {
    parameters: core.parameters,
    cohortCount: core.cohortCount,
    cohortBytes: core.cohortBytes,
    optimizerBytes: core.optimizerBytes,
    masterBytes: core.masterBytes,
    gradientBytes: core.gradientBytes,
    workingWeightPayloadBytes: current.workingPayload,
    largestMatrixElements: current.largestMatrixElements,
    largestMatrixWorkingBytes: current.largestMatrixWorkingBytes,
    forwardMatrixFlopsPerExample: core.forwardMatrixFlopsPerExample,
    selectedPassMatrixFlops: core.forwardMatrixFlopsPerExample * batch * passMultiplier,
    weightFormat,
    activationFormat: current.activationFormat.id,
    formatSpec: current.format,
    activationFormatSpec: current.activationFormat,
    formatStatus: current.status,
    workingWeightsMode,
    pass,
    loss,
    optimizer: core.optimizer,
    batch,
    rows: core.rows.map(row => ({
      ...row,
      weightBytes: elementsToBytes(row.elements, weightFormat),
    })),
    temporaryPhases: {
      computePhaseBytes: current.computePhaseBytes,
      optimizerPhaseBytes: current.optimizerPhaseBytes,
      peakPhase: current.temporaryPeakPhase,
      peakPhaseLabel,
    },
    groups: {
      fixed: {
        id: 'fixed',
        title: 'Fixed (independent of batch size)',
        subtitle: 'Stays constant whether batch size is 1 or 16,384.',
        colorToken: 'var(--viz-2)',
        totalBytes: current.fixedBytes,
        items: fixedItems,
      },
      batch: {
        id: 'batch',
        title: 'Grows with batch size',
        subtitle: `Scales linearly with batch size B = ${bText} (activations in ${actFormatName}).`,
        colorToken: 'var(--viz-3)',
        totalBytes: current.batchBytes,
        items: batchItems,
      },
      temporary: {
        id: 'temporary',
        title: 'Temporary within a step (per-phase peak)',
        subtitle: `Peak = max(compute phase ${formatBytes(current.computePhaseBytes)}, optimizer phase ${formatBytes(current.optimizerPhaseBytes)}) — set by ${peakPhaseLabel}. Individual buffers below belong to separate phases and do not all coexist.`,
        colorToken: 'var(--viz-5)',
        totalBytes: current.temporaryBytes,
        items: temporaryItems,
      },
    },
    totals: {
      fixedBytes: current.fixedBytes,
      batchBytes: current.batchBytes,
      temporaryBytes: current.temporaryBytes,
      totalBytes: current.totalBytes,
      exactBytes,
      estimateBytes,
    },
    workingWeightsComparison: {
      applicable: workingWeightsApplicable,
      storedFixedBytes: storedView.fixedBytes,
      recomputedFixedBytes: recomputedView.fixedBytes,
      fixedSavedBytes: workingWeightsApplicable ? storedView.fixedBytes - recomputedView.fixedBytes : 0n,
      recomputeScratchBytes: workingWeightsApplicable ? recomputedView.recomputeScratchBytes : 0n,
      peakTemporaryDeltaBytes: workingWeightsApplicable ? recomputedView.temporaryBytes - storedView.temporaryBytes : 0n,
      storedTotalBytes: storedView.totalBytes,
      recomputedTotalBytes: recomputedView.totalBytes,
      netPeakDeltaBytes: workingWeightsApplicable ? storedView.totalBytes - recomputedView.totalBytes : 0n,
    },
    formatComparison,
  };
}

export function batchScalingSeries(configuration, batchSizes = [1, 4, 16, 64, 256, 1024, 4096]) {
  if (!Array.isArray(batchSizes) || !batchSizes.length) {
    throw new Error('batchSizes must be a non-empty list of positive integers');
  }
  const unique = [...new Set(batchSizes.map(size => Number(parseDimension(size, 'Batch size'))))].sort((a, b) => a - b);
  const points = unique.map(size => {
    const view = memoryBreakdown({...configuration, batch: size});
    return {
      batch: size,
      fixedBytes: view.totals.fixedBytes,
      batchBytes: view.totals.batchBytes,
      temporaryBytes: view.totals.temporaryBytes,
      totalBytes: view.totals.totalBytes,
    };
  });
  const base = memoryBreakdown({...configuration, batch: 1});
  let crossoverBatch = null;
  if (base.totals.fixedBytes === 0n) {
    crossoverBatch = 1n;
  } else if (base.totals.batchBytes > 0n) {
    const atMax = memoryBreakdown({...configuration, batch: 1000000});
    if (atMax.totals.batchBytes >= base.totals.fixedBytes) {
      let low = 1;
      let high = 1000000;
      while (low < high) {
        const mid = Math.floor((low + high) / 2);
        const probe = memoryBreakdown({...configuration, batch: mid});
        if (probe.totals.batchBytes >= probe.totals.fixedBytes) high = mid;
        else low = mid + 1;
      }
      crossoverBatch = BigInt(low);
    } else {
      crossoverBatch = divideUp(base.totals.fixedBytes * 1000000n, atMax.totals.batchBytes);
    }
  }
  return {points, crossoverBatch};
}

export function waveGeometry(workItems, groupSize, residentGroups) {
  if (![workItems, groupSize, residentGroups].every(value => Number.isSafeInteger(value) && value > 0)) throw new Error('Positive whole-number geometry required');
  const groups = Math.ceil(workItems / groupSize);
  const waves = Math.ceil(groups / residentGroups);
  return {groups, waves, allocatedLanes: groups * groupSize, usefulLaneFraction: workItems / (groups * groupSize),
    lastWaveGroups: groups - (waves - 1) * residentGroups,
    finalWaveFill: (groups - (waves - 1) * residentGroups) / residentGroups};
}

export function roofline(workFlops, trafficBytes, bandwidth, computeRate) {
  if (![workFlops, trafficBytes].every(value => Number.isFinite(value) && value > 0)) throw new Error('Positive work and traffic required');
  if(![bandwidth,computeRate].every(value=>Number.isFinite(value)&&value>=0))throw new Error('Hardware assumptions must be finite and nonnegative');
  if (!(bandwidth > 0 && computeRate > 0)) return {status: 'not_measured', reason: 'Enter explicitly assumed or separately observed bandwidth and compute rate'};
  const arithmeticIntensity = workFlops / trafficBytes;
  return {status: 'user_input_projection_not_measurement', arithmeticIntensity,
    projectedFlopsPerSecond: Math.min(computeRate, arithmeticIntensity * bandwidth),
    bound: arithmeticIntensity * bandwidth < computeRate ? 'bandwidth' : 'compute'};
}

export function matrixVectorRoofline(rows, columns, elementBytes, bandwidth, computeRate) {
  if (![rows, columns, elementBytes].every(value => Number.isSafeInteger(value) && value > 0)) {
    throw new Error('Positive whole matrix dimensions and element width required');
  }
  const workFlops = 2 * rows * columns;
  const trafficBytes = elementBytes * (rows * columns + rows + columns);
  return {
    workFlops,
    trafficBytes,
    ...roofline(workFlops, trafficBytes, bandwidth, computeRate),
  };
}

export function pipelineSchedule(taskCount, latency, chainCount) {
  if (![taskCount,latency,chainCount].every(value=>Number.isSafeInteger(value)&&value>0) || taskCount>32 || latency>16 || chainCount>8) throw new Error('Use 1..32 tasks, 1..16 latency slots and 1..8 chains');
  const chains = Array.from({length:chainCount},(_unused,index)=>({remaining:Math.floor(taskCount/chainCount)+(index<taskCount%chainCount?1:0),ready:0}));
  const schedule = [];
  let completed = 0, cycle = 0;
  while(completed<taskCount){
    const selected = chains.findIndex(chain=>chain.remaining>0&&chain.ready<=cycle);
    schedule.push({cycle,chain:selected});
    if(selected>=0){chains[selected].remaining-=1;chains[selected].ready=cycle+latency;completed+=1;}
    cycle+=1;
  }
  return {schedule,issueSlots:cycle,emptyIssueSlots:schedule.filter(slot=>slot.chain<0).length,completionSlot:cycle-1+latency};
}
