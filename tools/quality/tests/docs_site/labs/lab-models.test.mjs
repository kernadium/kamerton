import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {formats, formatFacts, roundFormat, inspectFormattedNumber, parseFormatInput, exactDecimal, representableSteps} from '../../../../docs-site/assets/labs/numbers.mjs';
import {
  WEIGHT_FORMATS,
  batchScalingSeries,
  elementsToBytes,
  formatBytes,
  matrixVectorRoofline,
  memoryBreakdown,
  modelStorage,
  pipelineSchedule,
  resolveFormatStatus,
  roofline,
  ternaryEntropyMinBytes,
  waveGeometry,
} from '../../../../docs-site/assets/labs/model.mjs';
import {
  OPTIMIZERS, STATE_AS_OPTIMIZER, applicableRules, chosenDevice, configuredMemory, crossoverBatch, decodeChoices, defaultChoices,
  devicePrediction, encodeChoices, inferenceTraffic, optionDifferences, optionRule, optionVerdict, stepWork, storage,
} from '../../../../docs-site/assets/labs/configurator.mjs';
import {sourceLink, tensorRows} from '../../../../docs-site/assets/figures/nn-config-views.js';
import {philoxWords, uniformFraction, wordsAtAddress} from '../../../../docs-site/assets/labs/random.mjs';
import {frameNarration} from '../../../../docs-site/assets/labs/trace_views.mjs';

const reference = JSON.parse(readFileSync(new URL('../../../../docs-site/data/reference-examples.json', import.meta.url)));
const doubleFromHex = hexadecimal => {
  const bytes = Buffer.from(hexadecimal, 'hex');
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat64(0, false);
};

test('should preserve the same store facts when explanation presentation changes', () => {
  // Given: one captured store with a phase, storage format and non-scalar shape.
  const frame = {phase:'forward',site:'blocks.00000000.up_projection',numeric_mode:'bf16',shape:[2,3]};
  // When: the same observation is explained to either audience.
  const simple = frameNarration(frame, 'simple');
  const technical = frameNarration(frame, 'technical');
  // Then: neither audience loses the rounding, precision, shape or evidence caveat.
  assert.equal(frameNarration(frame), simple);
  for (const narration of [simple, technical]) {
    for (const fact of ['forward','bf16','2 by 3','round','binary64','captured reference values','not animation estimates']) assert.ok(narration.includes(fact), fact);
  }
  assert.match(simple, /64-bit floating-point/);
  assert.match(frameNarration({...frame,shape:[]}), /scalar/);
  assert.throws(()=>frameNarration(frame,'unknown'), /Unknown explanation/);
});

test('should change the grid quantum when adjacent values cross a binade or leave zero',()=>{
  assert.deepEqual(representableSteps(formats.bf16,4,1.9921875),[1.9921875,2,2.015625,2.03125]);
  assert.deepEqual(representableSteps(formats.bf16,3,0),[0,2**-133,2**-132]);
  assert.deepEqual(representableSteps(formats.e4m3fn,4,448),[448]);
  for(const format of Object.values(formats))for(const value of representableSteps(format,128,1))assert.equal(roundFormat(value,format).value,value);
});

test('should preserve direct FP32 rounding when random binary64 inputs cover the exponent range',()=>{
  for(const row of reference.rounding){const value=doubleFromHex(row.input_binary64_hex);assert.equal(roundFormat(value,formats.fp32).value,Math.fround(value));}
});

test('should model dependency bubbles explicitly when independent toy chains are supplied',()=>{
  assert.equal(pipelineSchedule(8,4,1).emptyIssueSlots,21);
  assert.equal(pipelineSchedule(8,4,4).emptyIssueSlots,0);
  assert.throws(()=>roofline(1,1,Infinity,1));
  assert.throws(()=>representableSteps(formats.bf16,1,NaN));
});

test('should match canonical BF16 bits when values straddle direct binary64 midpoint ties', () => {
  for (const row of reference.rounding) {
    assert.equal(roundFormat(doubleFromHex(row.input_binary64_hex), formats.bf16).bits.toString(16).padStart(4, '0'), row.bf16_bits);
  }
});

test('should match canonical state payload counts when models cross q8 and rectangular boundaries', () => {
  for (const row of reference.storage) {
    const result = modelStorage({inputWidth:2, width:row.width, intermediateWidth:row.intermediate_width,
      blocks:row.blocks, outputWidth:2, outputBias:row.output_bias, optimizer:row.optimizer, computeBytes:2});
    assert.equal(result.parameters, BigInt(row.parameter_count));
    assert.equal(result.optimizerBytes, BigInt(row.optimizer_payload_bytes));
    assert.equal(result.cohortCount, BigInt(row.cohort_count));
  }
});

test('should match the canonical generator when Philox counters include every uint32 extreme', () => {
  for (const row of reference.random) {
    const words = philoxWords(row.counter, row.key);
    assert.deepEqual(words, row.words);
    assert.deepEqual(words.map(uniformFraction), row.uniform);
  }
  assert.deepEqual(wordsAtAddress('0','0'), reference.random[0].words);
});

test('should preserve signed zero and exact decimal text when formatting stored values', () => {
  assert.equal(exactDecimal(-0), '-0');
  assert.equal(exactDecimal(0.125), '0.125');
  assert.equal(exactDecimal(1 + 2 ** -7), '1.0078125');
  assert.equal(exactDecimal(Infinity), 'Infinity');
  assert.equal(roundFormat(-0, formats.bf16).bits, 0x8000);
  assert.equal(formatFacts(formats.bf16).distinctFinite, 65279);
});

test('should expose unavailable hardware inputs when roof observations have not been supplied', () => {
  assert.equal(roofline(100,10,0,0).status, 'not_measured');
  const result = roofline(100,10,2,100);
  assert.equal(result.status, 'user_input_projection_not_measurement');
  assert.equal(result.projectedFlopsPerSecond,20);
  assert.equal(waveGeometry(257,256,4).lastWaveGroups,2);
});

test('should refuse unsupported or hostile arguments when numerical controls are called directly', () => {
  for (const value of ['-1','../escape','0x10000000000000000']) assert.throws(()=>wordsAtAddress(value,'0'));
  assert.throws(()=>philoxWords([0,0,0,-1],[0,0]));
  assert.throws(()=>waveGeometry(1,0,1));
  assert.throws(()=>modelStorage({inputWidth:0,width:2,intermediateWidth:2,blocks:1,outputWidth:2,outputBias:true,optimizer:'adamw32',computeBytes:2}));
  assert.throws(()=>matrixVectorRoofline(0,4,4,100,100));
  assert.throws(()=>parseFormatInput(''));
  assert.throws(()=>parseFormatInput('   '));
  assert.throws(()=>parseFormatInput('not-a-number'));
});

test('should include full matrix traffic when computing a matrix-vector roofline projection', () => {
  // Given: a 4096x4096 FP32 matrix-vector multiply (y = A x) under explicit hardware assumptions.
  // When: matrixVectorRoofline computes work, minimum traffic and roofline bound.
  const large = matrixVectorRoofline(4096, 4096, 4, 256e9, 50e12);
  const small = matrixVectorRoofline(4, 4, 4, 300, 1000);
  // Then: work = 2*R*C, traffic = 4*(R*C + R + C), and 4096x4096 has ~0.5 FLOP/byte (bandwidth-bound).
  assert.equal(large.workFlops, 33554432);
  assert.equal(large.trafficBytes, 67141632);
  assert.ok(Math.abs(large.arithmeticIntensity - 0.4997559785261103) < 1e-12);
  assert.equal(large.bound, 'bandwidth');
  assert.equal(small.workFlops, 32);
  assert.equal(small.trafficBytes, 96);
  assert.equal(small.projectedFlopsPerSecond, 100);
  assert.equal(small.bound, 'bandwidth');
});

test('should keep stored bits, hex, status and plus-one consistent when flushing subnormals or inspecting integer NaN', () => {
  // Given: BF16 subnormals (+/- 2^-133), an FP8 E4M3FNUZ negative subnormal (-2^-9), and INT8 NaN.
  // When: each value is inspected with subnormal flushing enabled or disabled.
  const kept = inspectFormattedNumber(2 ** -133, formats.bf16, false);
  const flushedPos = inspectFormattedNumber(2 ** -133, formats.bf16, true);
  const flushedNeg = inspectFormattedNumber(-(2 ** -133), formats.bf16, true);
  const flushedFnuz = inspectFormattedNumber(-(2 ** -9), formats.e4m3fnuz, true);
  const intNan = inspectFormattedNumber('NaN', formats.int8, false);
  const fnNegOverflow = roundFormat(-480, formats.e4m3fn);
  const fnPosOverflow = roundFormat(480, formats.e4m3fn);
  // Then: flushed values zero out bits/hex/status consistently, integer NaN has no bit pattern, and FN overflow keeps sign.
  assert.equal(kept.displayed.bits, 0x0001);
  assert.equal(kept.hex, '0001');
  assert.equal(kept.displayed.status, 'exact');
  assert.ok(Object.is(flushedPos.displayed.value, 0));
  assert.equal(flushedPos.displayed.bits, 0x0000);
  assert.equal(flushedPos.hex, '0000');
  assert.equal(flushedPos.binary, '0000000000000000');
  assert.equal(flushedPos.displayed.status, 'flushed_to_zero');
  assert.equal(flushedPos.plusOne.value, 1);
  assert.ok(Object.is(flushedNeg.displayed.value, -0));
  assert.equal(flushedNeg.displayed.bits, 0x8000);
  assert.equal(flushedNeg.hex, '8000');
  assert.equal(flushedNeg.binary, '1000000000000000');
  assert.equal(flushedNeg.displayed.status, 'flushed_to_zero');
  assert.equal(flushedNeg.plusOne.value, 1);
  assert.ok(Object.is(flushedFnuz.displayed.value, 0));
  assert.equal(flushedFnuz.displayed.bits, 0x00);
  assert.equal(flushedFnuz.hex, '00');
  assert.equal(flushedFnuz.displayed.status, 'flushed_to_zero');
  assert.equal(intNan.displayed.bits, null);
  assert.equal(intNan.displayed.status, 'unrepresentable');
  assert.equal(intNan.hex, null);
  assert.equal(intNan.binary, null);
  assert.equal(intNan.plusOne.bits, null);
  assert.equal(fnNegOverflow.bits, 0xff);
  assert.equal(fnPosOverflow.bits, 0x7f);
});

test('should distinguish TF32 memory storage bits, 19 encoding bits and 11-bit significand precision', () => {
  // Given: format metadata for FP32, TF32, BF16 and INT8 plus two TF32 midpoint ties.
  // When: formatFacts inspects each format and roundFormat rounds the TF32 midpoint ties.
  const fp32 = formatFacts(formats.fp32);
  const tf32 = formatFacts(formats.tf32);
  const bf16 = formatFacts(formats.bf16);
  const int8 = formatFacts(formats.int8);
  const tieEvenDown = roundFormat(1 + 2 ** -11, formats.tf32);
  const tieEvenUp = roundFormat(1 + 3 * 2 ** -11, formats.tf32);
  // Then: storage bits, encoding bits, significand precision and ties-to-even rounding all match.
  assert.equal(fp32.storageBits, 32);
  assert.equal(fp32.bits, 32);
  assert.equal(fp32.significandPrecision, 24);
  assert.equal(tf32.storageBits, 32);
  assert.equal(tf32.bits, 19);
  assert.equal(tf32.significandPrecision, 11);
  assert.equal(tf32.storageNote, '32 (FP32 container)');
  assert.equal(tf32.distinctFinite, 522239);
  assert.equal(tieEvenDown.value, 1);
  assert.equal(tieEvenUp.value, 1.001953125);
  assert.equal(bf16.storageBits, 16);
  assert.equal(bf16.bits, 16);
  assert.equal(bf16.significandPrecision, 8);
  assert.equal(int8.storageBits, 8);
  assert.equal(int8.bits, 8);
});

test('should size all ten weight formats accurately and mark unimplemented formats from spec', () => {
  // Given: all 10 calculator formats plus small odd counts and Network 1 (8,473,600 params).
  const expectedIds = ['fp32', 'bf16', 'fp16', 'fp8_e4m3', 'fp8_e5m2', 'int8', 'int4', 'int2', 'ternary', 'binary'];
  assert.deepEqual(WEIGHT_FORMATS.map(entry => entry.id), expectedIds);
  // When: elementsToBytes, ternaryEntropyMinBytes and resolveFormatStatus run with explicit inputs.
  // Then: byte counts and implementation status flags match independent handwritten calculations.
  assert.equal(elementsToBytes(0, 'fp32'), 0n);
  assert.equal(elementsToBytes(5, 'int4'), 3n);
  assert.equal(elementsToBytes(5, 'int2'), 2n);
  assert.equal(elementsToBytes(5, 'ternary'), 1n);
  assert.equal(elementsToBytes(6, 'ternary'), 2n);
  assert.equal(elementsToBytes(8, 'binary'), 1n);
  assert.equal(elementsToBytes(9, 'binary'), 2n);
  assert.equal(ternaryEntropyMinBytes(5), 1n);
  assert.equal(ternaryEntropyMinBytes(6), 2n);
  assert.equal(ternaryEntropyMinBytes(8473600), 1678793n);
  assert.equal(formatBytes(0n), '0 B');
  assert.equal(formatBytes(512n), '512 B');
  assert.equal(formatBytes(1024n), '1.00 KiB');
  assert.equal(formatBytes(1048576n), '1.00 MiB');
  assert.equal(formatBytes(1073741824n), '1.00 GiB');
  assert.equal(formatBytes(1099511627776n), '1.00 TiB');

  assert.deepEqual(resolveFormatStatus('bf16'), {code: 'implemented', label: 'Implemented', implemented: true});
  assert.deepEqual(resolveFormatStatus('fp32'), {code: 'implemented', label: 'Implemented', implemented: true});
  assert.equal(resolveFormatStatus('fp16').code, 'refused_by_spec');
  assert.equal(resolveFormatStatus('fp16').implemented, false);
  for (const unimplemented of ['fp8_e4m3', 'fp8_e5m2', 'int8', 'int4', 'int2', 'ternary', 'binary']) {
    assert.equal(resolveFormatStatus(unimplemented).code, 'not_implemented', unimplemented);
    assert.equal(resolveFormatStatus(unimplemented).implemented, false, unimplemented);
  }
  assert.equal(resolveFormatStatus('fp8_e4m3', ['bf16', 'fp32', 'fp8_e4m3']).implemented, true);
});

test('should compute exact Network 1 and Network 2 breakdowns for stored vs recomputed working weights', () => {
  // Given: Benchmark Network 1 (32/512/1376/4/1, B=1024, AdamW32, MSE) and Network 2 (75,535,872 params).
  const net1Base = {
    inputWidth: 32, width: 512, intermediateWidth: 1376, blocks: 4, outputWidth: 1,
    outputBias: false, batch: 1024, optimizer: 'adamw32', loss: 'mse', pass: 'training',
  };
  // When: BF16 stored, BF16 recomputed, pass FLOPs, Q8/Muon staging, B=1, ternary W1.58A16 and Network 2 are computed.
  const stored = memoryBreakdown({...net1Base, weightFormat: 'bf16', workingWeightsMode: 'stored'});
  const recomputed = memoryBreakdown({...net1Base, weightFormat: 'bf16', workingWeightsMode: 'recomputed'});
  const forwardOnly = memoryBreakdown({...net1Base, pass: 'forward', weightFormat: 'bf16'});
  const fwdBwdOnly = memoryBreakdown({...net1Base, pass: 'backward', weightFormat: 'bf16'});
  const net1Q8 = memoryBreakdown({...net1Base, optimizer: 'hybrid_blockwise_adamw8bit', weightFormat: 'bf16'});
  const net1Q8B1Stored = memoryBreakdown({...net1Base, batch: 1, optimizer: 'hybrid_blockwise_adamw8bit', weightFormat: 'bf16', workingWeightsMode: 'stored'});
  const net1Q8B1Recomp = memoryBreakdown({...net1Base, batch: 1, optimizer: 'hybrid_blockwise_adamw8bit', weightFormat: 'bf16', workingWeightsMode: 'recomputed'});
  const net1MuonQ8B1 = memoryBreakdown({...net1Base, batch: 1, optimizer: 'muon_hybrid_blockwise8bit', weightFormat: 'bf16', workingWeightsMode: 'stored'});
  const net1B1 = memoryBreakdown({...net1Base, batch: 1, weightFormat: 'bf16', workingWeightsMode: 'stored'});
  const net1Ternary = memoryBreakdown({...net1Base, weightFormat: 'ternary', workingWeightsMode: 'stored'});
  const net2Fp32 = memoryBreakdown({
    inputWidth: 32, width: 768, intermediateWidth: 2048, blocks: 16, outputWidth: 1,
    outputBias: false, batch: 1, optimizer: 'adamw32', loss: 'mse', pass: 'training',
    weightFormat: 'fp32', workingWeightsMode: 'stored',
  });
  // Then: every fixed, batch, per-phase peak temporary, FLOP multiplier, delta and per-format total matches hand calculation.
  assert.equal(stored.parameters, 8473600n);
  assert.equal(stored.cohortCount, 8577n);
  assert.equal(stored.cohortBytes, 68624n);
  assert.equal(stored.optimizerBytes, 67857424n);
  assert.equal(stored.totals.fixedBytes, 152593424n);
  assert.equal(stored.totals.batchBytes, 54945792n);
  assert.equal(stored.totals.temporaryBytes, 5636096n);
  assert.equal(stored.totals.totalBytes, 213175312n);
  assert.equal(stored.totals.exactBytes + stored.totals.estimateBytes, stored.totals.totalBytes);

  // Forward = 1x, Forward + backward = 3x, Training = 3x forward matrix FLOPs.
  assert.equal(forwardOnly.selectedPassMatrixFlops, 17348689920n);
  assert.equal(fwdBwdOnly.selectedPassMatrixFlops, 52046069760n);
  assert.equal(stored.selectedPassMatrixFlops, 52046069760n);

  assert.equal(recomputed.totals.fixedBytes, 135646224n);
  assert.equal(recomputed.totals.batchBytes, 54945792n);
  assert.equal(recomputed.totals.temporaryBytes, 7045120n);
  assert.equal(recomputed.totals.totalBytes, 197637136n);
  assert.equal(stored.workingWeightsComparison.applicable, true);
  assert.equal(stored.workingWeightsComparison.fixedSavedBytes, 16947200n);
  assert.equal(stored.workingWeightsComparison.recomputeScratchBytes, 1409024n);
  assert.equal(stored.workingWeightsComparison.peakTemporaryDeltaBytes, 1409024n);
  assert.equal(stored.workingWeightsComparison.netPeakDeltaBytes, 15538176n);

  const byId = Object.fromEntries(stored.formatComparison.map(row => [row.id, row]));
  assert.equal(byId.fp32.workingWeightBytes, 33894400n);
  assert.equal(byId.bf16.workingWeightBytes, 16947200n);
  assert.equal(byId.fp16.workingWeightBytes, 16947200n);
  assert.equal(byId.fp8_e4m3.workingWeightBytes, 8473600n);
  assert.equal(byId.fp8_e5m2.workingWeightBytes, 8473600n);
  assert.equal(byId.int8.workingWeightBytes, 8473600n);
  assert.equal(byId.int4.workingWeightBytes, 4236800n);
  assert.equal(byId.int2.workingWeightBytes, 2118400n);
  assert.equal(byId.ternary.workingWeightBytes, 1694731n);
  assert.equal(byId.ternary.theoreticalMinBytes, 1678793n);
  assert.equal(byId.ternary.activationFormatId, 'bf16');
  assert.equal(byId.fp8_e4m3.activationFormatId, 'fp8_e4m3');
  // Sub-8-bit weight-only quantization keeps BF16 activations/IO/activation gradients.
  assert.equal(net1Ternary.activationFormat, 'bf16');
  assert.equal(net1Ternary.totals.batchBytes, stored.totals.batchBytes);

  // Hybrid 8-bit AdamW decodes 2 FP32 moments (8 B/elem = 5,636,096 B); per-phase peak = max(compute, optimizer).
  assert.equal(net1Q8.optimizerBytes, 17298960n);
  const q8Scratch = net1Q8.groups.temporary.items.find(item => item.id === 'q8_staging_scratch');
  assert.equal(q8Scratch.bytes, 5636096n);
  assert.equal(net1Q8.temporaryPhases.computePhaseBytes, 5636096n);
  assert.equal(net1Q8.temporaryPhases.optimizerPhaseBytes, 5636096n);
  assert.equal(net1Q8.totals.temporaryBytes, 5636096n);

  // At B=1 with hybrid 8-bit AdamW, optimizer phase (5,636,096 B) dominates compute phase (5,504 B / 1,414,528 B),
  // so recomputing working weights adds 0 B to peak temporary memory and saves the full 16,947,200 B net peak.
  assert.equal(net1Q8B1Stored.temporaryPhases.peakPhase, 'optimizer');
  assert.equal(net1Q8B1Stored.totals.temporaryBytes, 5636096n);
  assert.equal(net1Q8B1Recomp.totals.temporaryBytes, 5636096n);
  assert.equal(net1Q8B1Stored.workingWeightsComparison.peakTemporaryDeltaBytes, 0n);
  assert.equal(net1Q8B1Stored.workingWeightsComparison.netPeakDeltaBytes, 16947200n);

  // Muon 8-bit decodes 1 FP32 momentum (4 B/elem = 2,818,048 B) + Newton-Schulz workspace (8,781,824 B) = 11,599,872 B.
  assert.equal(net1MuonQ8B1.groups.temporary.items.find(item => item.id === 'q8_staging_scratch').bytes, 2818048n);
  assert.equal(net1MuonQ8B1.temporaryPhases.optimizerPhaseBytes, 11599872n);
  assert.equal(net1MuonQ8B1.totals.temporaryBytes, 11599872n);

  const b1Bf16Row = net1B1.formatComparison.find(row => row.id === 'bf16');
  assert.equal(b1Bf16Row.savingsVsFp32Bytes, -16893562n);

  assert.equal(net2Fp32.parameters, 75535872n);
  assert.equal(net2Fp32.masterBytes, 302143488n);
  assert.equal(net2Fp32.groups.fixed.items.find(item => item.id === 'working_weights').bytes, 0n);
  assert.equal(net2Fp32.workingWeightsComparison.applicable, false);
});

test('should distinguish inference, cross-entropy targets, Muon workspace, tooltips and batch crossover', () => {
  // Given: a small cross-entropy Muon model (4/8/12/2/5, B=3) and Network 1 batch scaling.
  const muonTrain = memoryBreakdown({
    inputWidth: 4, width: 8, intermediateWidth: 12, blocks: 2, outputWidth: 5,
    outputBias: true, batch: 3, optimizer: 'muon_hybrid32', loss: 'cross_entropy',
    pass: 'training', weightFormat: 'bf16', workingWeightsMode: 'stored',
  });
  const muonInfer = memoryBreakdown({
    inputWidth: 4, width: 8, intermediateWidth: 12, blocks: 2, outputWidth: 5,
    outputBias: true, batch: 3, optimizer: 'muon_hybrid32', loss: 'cross_entropy',
    pass: 'forward', weightFormat: 'bf16', workingWeightsMode: 'recomputed',
  });
  const scaling = batchScalingSeries({
    inputWidth: 32, width: 512, intermediateWidth: 1376, blocks: 4, outputWidth: 1,
    outputBias: false, optimizer: 'adamw32', loss: 'mse', pass: 'training',
    weightFormat: 'bf16', workingWeightsMode: 'stored',
  });
  // Then: cross-entropy targets, Muon NS peak, inference assumption badge, tooltips and crossover match.
  assert.equal(muonTrain.groups.batch.items.find(item => item.id === 'io_targets').bytes, 66n);
  assert.equal(muonTrain.groups.temporary.items.find(item => item.id === 'muon_workspace').bytes, 1536n);
  assert.equal(muonTrain.temporaryPhases.computePhaseBytes, 144n);
  assert.equal(muonTrain.temporaryPhases.optimizerPhaseBytes, 1536n);
  assert.equal(muonTrain.totals.temporaryBytes, 1536n);
  assert.equal(muonTrain.totals.exactBytes + muonTrain.totals.estimateBytes, muonTrain.totals.totalBytes);
  const actGradItem = muonTrain.groups.batch.items.find(item => item.id === 'activation_gradients');
  assert.equal(actGradItem.bytes, 342n);
  assert.match(actGradItem.tooltip.formula, /d_gated/);
  assert.match(actGradItem.tooltip.formula, /loss gradient/);

  const inferMaster = muonInfer.groups.fixed.items.find(item => item.id === 'master_weights');
  assert.equal(inferMaster.bytes, 0n);
  assert.equal(inferMaster.basis, 'estimate');
  assert.equal(inferMaster.basisLabel, 'Estimate (assumption)');
  assert.equal(muonInfer.groups.fixed.items.find(item => item.id === 'parameter_gradients').bytes, 0n);
  assert.equal(muonInfer.groups.fixed.items.find(item => item.id === 'optimizer_state').bytes, 0n);
  assert.equal(muonInfer.groups.batch.items.find(item => item.id === 'io_targets').bytes, 54n);
  assert.equal(muonInfer.groups.batch.items.find(item => item.id === 'forward_live_activations').bytes, 240n);
  assert.equal(muonInfer.groups.temporary.items.find(item => item.id === 'muon_workspace').bytes, 0n);
  for (const group of Object.values(muonTrain.groups)) {
    for (const item of group.items) {
      assert.ok(item.tooltip.what.length > 0 && item.tooltip.formula.length > 0 && item.tooltip.why.length > 0, item.id);
      assert.ok(item.basis === 'exact' || item.basis === 'estimate', item.id);
    }
  }
  for (const item of muonTrain.groups.temporary.items) assert.equal(item.basis, 'estimate', item.id);
  assert.equal(scaling.crossoverBatch, 2844n);
  assert.throws(() => memoryBreakdown({inputWidth: 4, width: 8, intermediateWidth: 12, blocks: 2, outputWidth: 5, outputBias: true, batch: 1, optimizer: 'adamw32', weightFormat: 'fp4'}));
  assert.throws(() => memoryBreakdown({inputWidth: 4, width: 8, intermediateWidth: 12, blocks: 2, outputWidth: 5, outputBias: true, batch: 1, optimizer: 'adamw32', workingWeightsMode: 'cached'}));
  assert.throws(() => memoryBreakdown({inputWidth: 4, width: 8, intermediateWidth: 12, blocks: 2, outputWidth: 5, outputBias: true, batch: 1, optimizer: 'adamw32', loss: 'huber'}));
  assert.throws(() => elementsToBytes(true, 'bf16'));
  assert.throws(() => elementsToBytes(-1, 'bf16'));
  assert.throws(() => batchScalingSeries({inputWidth: 4, width: 8, intermediateWidth: 12, blocks: 2, outputWidth: 5, outputBias: true, optimizer: 'adamw32'}, []));
});

// ---- the model calculator (configurator.mjs) ----
const rulesFile = JSON.parse(readFileSync(new URL('../../../../docs-site/data/configurator-rules.json', import.meta.url)));
// The repository's hardware settings, as the build bundles them (catalogue order).
const settings = (name) => JSON.parse(readFileSync(new URL(`../../../../../benchmarks/hardware/${name}`, import.meta.url)));
const hardwareCatalog = settings('catalog.json');
const hardwareSettings = {
  available: true,
  types: settings('data-types.json').types,
  catalog: hardwareCatalog,
  devices: hardwareCatalog.groups.flatMap((group) => group.devices).map((id) => settings(`devices/${id}.json`)),
};
const network1 = {id: 'network_1', inputWidth: 32, width: 512, intermediateWidth: 1376, blocks: 4, outputWidth: 1, outputBias: false};

test('should reproduce the tested lab memory exactly when the calculator uses the lab settings', () => {
  // Given: three shapes, every optimizer, type, working-weight policy, pass, loss and three batches.
  const shapes = [network1, {...network1, width: 768, intermediateWidth: 2048, blocks: 16}, {inputWidth: 2, width: 64, intermediateWidth: 65, blocks: 1, outputWidth: 2, outputBias: true}];
  const tasks = {training: 'training', backward: 'gradients', forward: 'inference'};
  let compared = 0;
  // When: both models size every combination the lab covers (FP32 masters, the format's own activations).
  for (const shape of shapes) for (const optimizer of OPTIMIZERS) for (const format of WEIGHT_FORMATS)
    for (const mode of ['stored', 'recomputed']) for (const [pass, task] of Object.entries(tasks)) for (const loss of ['mse', 'cross_entropy']) for (const batch of [1, 37, 1024]) {
      const old = memoryBreakdown({...shape, batch, optimizer, weightFormat: format.id, workingWeightsMode: mode, pass, loss});
      const now = configuredMemory({...defaultChoices(), ...shape, batch, optimizer, task, loss, master: 'fp32', working: format.id,
        activations: format.activationFormatId, optimizer_state: STATE_AS_OPTIMIZER, workingMode: mode});
      // Then: every group and the total agree to the byte.
      assert.deepEqual([now.groups.fixed, now.groups.grows, now.groups.temporary, now.total],
        [old.totals.fixedBytes, old.totals.batchBytes, old.totals.temporaryBytes, old.totals.totalBytes], `${format.id} ${optimizer} ${pass}`);
      compared += 1;
    }
  assert.equal(compared, 4320);
});

test('should show each option the exact total difference when an option is previewed', () => {
  // Given: Network 1 as the project trains it, and every type for every role.
  const choices = defaultChoices(network1);
  for (const role of ['master', 'working', 'activations', 'optimizer_state']) {
    const options = role === 'optimizer_state' ? [STATE_AS_OPTIMIZER, ...WEIGHT_FORMATS.map((format) => format.id)] : WEIGHT_FORMATS.map((format) => format.id);
    // When: the previews are computed before any option is picked.
    const previews = optionDifferences(choices, role, options);
    // Then: each preview equals the recomputed total after picking it, minus the current total.
    for (const {option, difference} of previews) {
      assert.equal(difference, configuredMemory({...choices, [role]: option}).total - configuredMemory(choices).total, `${role} ${option}`);
    }
  }
  assert.equal(optionDifferences(choices, 'master', ['fp32'])[0].difference, 0n);
});

test('should move the exact bytes of one inference when Network 1 runs in BF16 and FP32', () => {
  // Given: Network 1 (8,473,600 weights; per example 2d + L(2d + 3f) = 21,632 stored activations,
  // each written and read once, plus 33 input and output values).
  const cases = [
    // BF16: weights 16,947,200 B; per example (2 x 21,632 + 33) x 2 B = 86,594 B.
    ['bf16', 1, 17033794n, 86594n],
    ['bf16', 1024, 105619456n, 86594n],
    // FP32: weights 33,894,400 B; per example 43,297 x 4 B = 173,188 B.
    ['fp32', 1, 34067588n, 173188n],
    ['fp32', 1024, 211238912n, 173188n],
  ];
  for (const [type, batch, bytes, perItem] of cases) {
    // When: the traffic of one forward pass is computed.
    const traffic = inferenceTraffic({...defaultChoices(network1), working: type, activations: type}, batch);
    // Then: bytes per pass and per item match the hand calculation; matrix work is 2 x 8,471,040 per example.
    assert.equal(traffic.bytes, bytes, `${type} ${batch}`);
    assert.equal(traffic.perItem, perItem, `${type} ${batch}`);
    assert.equal(traffic.operations, 16942080n * BigInt(batch));
  }
});

test('should refuse, warn and explain each combination when a rule of the rules file applies', () => {
  // Given: Network 1 and one setting per rule that makes it hold.
  const base = defaultChoices(network1);
  const cases = {
    'working-wider-than-master': {master: 'bf16', working: 'fp32'},
    'integer-master-weights': {master: 'int8'},
    'narrow-float-master-weights': {master: 'bf16'},
    'integer-working-weights-in-training': {working: 'int4'},
    'narrow-optimizer-state': {optimizer_state: 'int4'},
  };
  assert.deepEqual(Object.keys(cases).sort(), rulesFile.rules.map((rule) => rule.id).sort());
  for (const [id, change] of Object.entries(cases)) {
    // When: the rules are applied to that setting.
    const found = applicableRules({...base, ...change}, rulesFile);
    const rule = found.find((entry) => entry.id === id);
    // Then: the rule holds with its verdict and both reasons, and the option shows the same verdict.
    assert.ok(rule, id);
    assert.ok(rule.guided.length > 40 && rule.expert.length > 40 && rule.basis.length > 10, id);
    const [key, value] = Object.entries(change).at(-1);
    assert.equal(optionRule({...base, ...change}, key, value, rulesFile)?.verdict, found.find((entry) => entry.when.some((clause) => JSON.stringify(clause).includes(key)))?.verdict, id);
  }
  // A not-possible rule is listed first, and the project's own setting draws no warning.
  assert.equal(applicableRules({...base, master: 'int8', working: 'fp32'}, rulesFile)[0].verdict, 'not_possible');
  assert.deepEqual(applicableRules(base, rulesFile), []);
  assert.equal(optionVerdict(base, 'master', 'ternary', rulesFile), 'not_possible');
  assert.equal(optionVerdict(base, 'activations', 'int4', rulesFile), null);
});

test('should restore the same choices when a shared address is opened', () => {
  // Given: a configuration with a custom shape, a custom device and every role set.
  const base = defaultChoices(network1);
  const chosen = {...base, network: 'custom', width: 640, blocks: 6, outputBias: true, task: 'gradients', loss: 'cross_entropy', batch: 96,
    optimizer: 'muon_hybrid32', workingMode: 'recomputed', master: 'fp32', working: 'fp8_e4m3', activations: 'bf16', optimizer_state: 'int8',
    device: 'custom', memoryBytes: 24e9, bandwidth: 5e11, peak: 1e14};
  // When: it is written to the address fragment and read back, also with planted invalid entries.
  const fragment = encodeChoices(chosen);
  const restored = decodeChoices(`#${fragment}`, base);
  const hostile = decodeChoices('#master=fp64&batch=-3&width=1e9&task=sleep&outputBias=maybe&device=%3Cscript%3E&peak=Infinity', base);
  // Then: the round trip is exact, and every invalid entry keeps the starting value.
  assert.deepEqual(restored, chosen);
  assert.deepEqual(hostile, base);
});

test('should find the batch where memory that grows passes fixed memory when the lab finds it', () => {
  // Given: Network 1 with BF16 working weights, as the lab's batch chart sets it.
  const choices = defaultChoices(network1);
  // When: the calculator and the lab look for the crossover.
  const lab = batchScalingSeries({...network1, batch: 1024, optimizer: 'adamw32', weightFormat: 'bf16', workingWeightsMode: 'stored', pass: 'training', loss: 'mse'});
  // Then: both find the same batch.
  assert.equal(BigInt(crossoverBatch(choices)), lab.crossoverBatch);
  assert.equal(crossoverBatch(choices), 2844);
});

test('should predict fit, instructions and least time from the settings when a device is chosen', () => {
  // Given: Network 1 at batch 1,024 on two devices of the settings: the GeForce RTX 5090, whose
  // bandwidth (1,792 GB/s) and dense BF16 peak with FP32 accumulation (209.5 TFLOPS) are
  // published, and the Strix Halo test machine, whose bandwidth (256 GB/s) is derived from the
  // LPDDR5x-8000 bus width and data rate while its dense BF16 peak is not published.
  const choices = {...defaultChoices(network1), batch: 1024};
  const byId = (id) => hardwareSettings.devices.find((device) => device.id === id);
  // When: the prediction is made on each, and for an FP8 working type through its alias.
  const rtx = devicePrediction(choices, byId('geforce-rtx-5090'), hardwareSettings.types);
  const strix = devicePrediction(choices, byId('strix-halo'), hardwareSettings.types);
  const fp8 = devicePrediction({...choices, working: 'fp8_e4m3'}, byId('strix-halo'), hardwareSettings.types);
  // Then, by hand: batch 1 moves 17,033,794 B in 9.506 us at 1.792e12 B/s, far above its
  // 16,942,080 / 2.095e14 = 0.081 us of arithmetic, so memory sets it; batch 1,024 needs
  // 105,619,456 / 1.792e12 = 58.94 us of memory but 17,348,689,920 / 2.095e14 = 82.81 us of
  // arithmetic (intensity 164.3 above the ridge 116.9), so arithmetic sets it. Strix Halo has a
  // derived 256 GB/s bandwidth and no published BF16 peak, so both batch sizes report memory_only.
  assert.equal(rtx.peak, 209500000 * 1e6);
  assert.equal(rtx.one.bound, 'memory');
  assert.ok(Math.abs(rtx.one.seconds - 17033794 / 1.792e12) < 1e-15);
  assert.equal(rtx.many.bound, 'compute');
  assert.ok(Math.abs(rtx.many.seconds - 17348689920 / 2.095e14) < 1e-15);
  assert.equal(rtx.fit, 'fits');
  assert.equal(strix.bandwidth, 256e9);
  assert.equal(strix.bandwidthFact.kind, 'derived');
  assert.equal(strix.peak, null);
  assert.equal(strix.one.status, 'memory_only');
  assert.equal(strix.one.bound, 'unknown');
  assert.ok(Math.abs(strix.one.seconds - 17033794 / 256e9) < 1e-15);
  assert.equal(strix.many.status, 'memory_only');
  assert.equal(strix.instruction.status, 'native');
  assert.equal(fp8.type, 'fp8_e4m3fn');
  assert.equal(fp8.instruction.status, 'unknown');
  // The catalogue's first comparison device is the default, and a custom device is the reader's own.
  assert.equal(chosenDevice({...choices, device: 'default'}, hardwareSettings).id, hardwareCatalog.default_compare[0]);
  assert.equal(chosenDevice({...choices, device: 'custom', bandwidth: 1e11}, hardwareSettings).memory.bandwidth_bytes_per_second.published.kind, 'input');
  assert.equal(chosenDevice({...choices, device: 'default'}, {available: false, devices: [], catalog: null}), null);
});

test('should count matrix work and the least optimizer traffic when the step is sized', () => {
  // Given: Network 1 trained with AdamW32, FP32 masters and stored BF16 working weights, batch 1,024.
  const choices = defaultChoices(network1);
  // When: the step's work is computed.
  const work = stepWork(choices);
  // Then: 3 passes x 1,024 x 16,942,080 FLOPs, and 2 x masters (33,894,400) + gradients (33,894,400)
  // + 2 x state (67,857,424) bytes for the optimizer.
  assert.equal(work.matrixFlops, 3n * 1024n * 16942080n);
  assert.equal(work.optimizerTraffic, 2n * 33894400n + 33894400n + 2n * configuredMemory(choices).parts.fixed.find((entry) => entry.id === 'optimizer_state').bytes);
  assert.equal(work.recomputeTraffic, 0n);
  assert.equal(stepWork({...choices, workingMode: 'recomputed'}).recomputeTraffic, 33894400n);
});

test('should count each tensor as the memory total does when the tensor table shows a packed type and a chosen state', () => {
  // Given: Network 1 with ternary working weights (5 values per byte), and 8-bit optimizer state.
  const ternary = {...defaultChoices(network1), working: 'ternary', optimizer_state: 'int8'};
  // When: the tensor table's rows are made for training and for inference.
  const rows = tensorRows(ternary);
  const inference = tensorRows({...ternary, task: 'inference'});
  // Then: the working bytes add up to the inference weights the total counts, which the old
  // bits-per-element sizing missed by 15,924 B; the state follows the chosen type plus the cohort
  // ages, and inference keeps none.
  const sum = (key, list) => list.reduce((total, row) => total + row[key] * row.count, 0n);
  const weights = configuredMemory({...ternary, task: 'inference'}).parts.fixed[0].bytes;
  assert.equal(sum('bytes', rows), weights);
  const bits = WEIGHT_FORMATS.find((format) => format.id === 'ternary').bitsPerElement;
  const old = storage(ternary).rows.reduce((total, row) => total + BigInt(Math.ceil((Number(row.elements) * bits) / 8)) * row.count, 0n);
  assert.equal(weights - old, 15924n);
  const state = configuredMemory(ternary).parts.fixed.find((entry) => entry.id === 'optimizer_state').bytes;
  assert.equal(sum('state', rows) + storage(ternary).cohortBytes, state);
  assert.equal(sum('state', inference), 0n);
});

test('should keep the starting choices when the address holds a broken escape', () => {
  // Given: an address fragment whose percent escape is cut short.
  const base = defaultChoices(network1);
  // When: it is read.
  const read = () => decodeChoices('#batch=%E0%A4%A&master=bf16', base);
  // Then: nothing throws and the whole fragment is ignored.
  assert.doesNotThrow(read);
  assert.deepEqual(read(), base);
});

test('should link a cited source only when its address is a real web address', () => {
  // Given: sources with no address, a script address and a real one.
  const cases = [
    [{title: 'A datasheet', url: null}, false],
    [{title: 'A datasheet', url: 'javascript:alert(1)'}, false],
    [{title: 'A <b>datasheet</b>', url: 'https://example.invalid/sheet.pdf'}, true],
  ];
  for (const [source, linked] of cases) {
    // When: the source is written into the page.
    const html = sourceLink(source);
    // Then: only the real address becomes a link, and the title is escaped.
    assert.equal(html.includes('<a '), linked, String(source.url));
    assert.ok(!html.includes('href="null"') && !html.includes('<b>'));
  }
});
