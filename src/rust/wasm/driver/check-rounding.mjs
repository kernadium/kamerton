import assert from "node:assert/strict";
import {binary32Tensor, EngineClient} from "../browser/client.mjs";

// Inspect one known rank-two FP32 record in the engine's own authenticated packs.
function matrix(bytes, name, rows, cols) {
  const pack = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const at = pack.indexOf(name);
  assert(at >= 48 && at === pack.lastIndexOf(name), "expected unique " + name);
  const header = at - 48; // 32-byte record header, then two u64 dimensions
  assert.equal(pack.readUInt16LE(header), name.length);
  assert.equal(pack[header + 2], 1);
  assert.equal(pack[header + 3], 2);
  assert.equal(pack.readBigUInt64LE(at - 16), BigInt(rows));
  assert.equal(pack.readBigUInt64LE(at - 8), BigInt(cols));
  const start = Math.ceil((at + name.length) / 64) * 64;
  return pack.subarray(start, start + 4 * rows * cols);
}

export async function checkRounding(transport) {
  // Given: one full four-lane FP32 strip plus its one-column tail.
  class FiveColumns extends EngineClient {
    configuration(training, workload) {
      const config = super.configuration(training, workload);
      config.model_configuration = {...config.model_configuration, model_width: 5};
      return config;
    }
  }
  assert.equal(transport.lanes, 4);
  const client = new FiveColumns(transport, "optimized", "fp32");
  await client.initialize();
  const parameters = client.state.get("parameters");
  const weights = matrix(parameters, "input_projection.weight", 5, 2);
  const input = [];
  for (let col = 0; col < 5; col++) {
    const u = weights.readFloatLE(col * 8), v = weights.readFloatLE(col * 8 + 4);
    // An exact product of two FP32 values fits in binary64. Ensure FMA would
    // retain a nonzero rounding residual in every tested column.
    assert.notEqual(u * v, Math.fround(u * v));
    input.push(-v, u);
  }
  // When: project five rows through the actual optimized WASM entry point.
  const cfg = client.configuration(false, true);
  cfg.workload_configuration = {batch_size: 5, loss_identity: null};
  const artifacts = await client.invoke("forward", cfg, [
    ["parameters", parameters], ["input", binary32Tensor("input", input, 5, 2)],
  ], ["output", "activation_cache"]);
  const projected = matrix(artifacts.get("activation_cache"), "input_projection", 5, 5);
  // Then: each diagonal is round32(-v*u) + round32(u*v) = +0, while
  // the off-diagonal checks that this is a real, nonzero projection.
  assert.notEqual(projected.readFloatLE(4), 0);
  assert.deepEqual(Array.from({length: 5}, (_, i) => projected.readUInt32LE(4 * (5 * i + i))),
    [0, 0, 0, 0, 0], "optimized WASM separate rounding: four physical lanes and tail");
}
