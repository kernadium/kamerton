// Browser/Node-neutral memory client. Protocol admission and every numerical operation stay in Rust.
const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true });
const magic = encoder.encode("kamerton_wasm_v1");
const protocol = "kamerton:engine_protocol:1.0";
const tensorpack = { contract_id: "kamerton:tensorpack:1.0", media_type: "application/vnd.kamerton.tensorpack.v1" };
const stateType = { contract_id: "kamerton:optimizer_state:1.0", media_type: "application/json" };
const initializationType = { contract_id: "kamerton:initialization:1.0", media_type: "application/json" };
const jsonType = { contract_id: protocol, media_type: "application/json" };
const model = { block_count: 2, input_width: 2, intermediate_width: 3, model_width: 2, output_bias: true, output_width: 2, rms_epsilon: 2 ** -20 };
const optimizer = { beta_one: Math.fround(0.9), beta_two: Math.fround(0.999), learning_rate: Math.fround(0.01), optimizer_epsilon: Math.fround(1e-8), optimizer_variant: "adamw32", variant_payload: {}, weight_decay: Math.fround(0.1) };
const initialRoles = ["initial_parameters", "initialization_record", "initial_optimizer_state_tensorpack", "initial_neuron_reset_ledger", "initial_optimizer_state"];
export const nextRoles = ["next_parameters", "next_optimizer_state", "next_optimizer_state_tensorpack", "next_neuron_reset_ledger"];
export const trainStepRoles = ["output", "backward_output", "gradient_snapshot", ...nextRoles];
const stateRoles = ["parameters", "optimizer_state", "optimizer_state_tensorpack", "neuron_reset_ledger", "initialization_record"];

export async function digest(bytes) {
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), value => value.toString(16).padStart(2, "0")).join("");
}

function concatenate(parts) {
  const output = new Uint8Array(parts.reduce((count, part) => count + part.length, 0));
  let offset = 0;
  for (const part of parts) { output.set(part, offset); offset += part.length; }
  return output;
}

function unsigned32(value) {
  const bytes = new Uint8Array(4);
  new DataView(bytes.buffer).setUint32(0, value, true);
  return bytes;
}

export function encodeEnvelope(request, inputs) {
  const entries = [["request", request], ...inputs];
  const parts = [magic, unsigned32(entries.length)];
  for (const [name, bytes] of entries) {
    const nameBytes = encoder.encode(name);
    parts.push(unsigned32(nameBytes.length), nameBytes, unsigned32(bytes.length), bytes);
  }
  return concatenate(parts);
}

export function decodeEnvelope(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < magic.length + 8 || !magic.every((value, index) => value === bytes[index])) throw new Error("invalid memory envelope identity");
  const exitCode = view.getInt32(magic.length, true);
  let offset = magic.length + 4;
  const count = view.getUint32(offset, true); offset += 4;
  const entries = new Map();
  function take() {
    if (offset + 4 > bytes.length) throw new Error("truncated envelope extent");
    const length = view.getUint32(offset, true); offset += 4;
    if (length > bytes.length - offset) throw new Error("truncated envelope entry");
    const value = bytes.slice(offset, offset + length); offset += length;
    return value;
  }
  for (let index = 0; index < count; index++) {
    const name = decoder.decode(take());
    if (entries.has(name)) throw new Error("duplicate envelope role");
    entries.set(name, take());
  }
  if (offset !== bytes.length) throw new Error("trailing envelope bytes");
  if (exitCode !== 0) throw new Error(`engine exit ${exitCode}: ${decoder.decode(entries.get("message") ?? new Uint8Array())}`);
  return entries;
}

export async function createTransport(bytes) {
  const module = await WebAssembly.compile(bytes);
  if (WebAssembly.Module.imports(module).length !== 0) throw new Error("module unexpectedly requires imports");
  const moduleSha256 = await digest(bytes);
  async function instantiate() {
    const { exports } = await WebAssembly.instantiate(module, {});
    function result(length) {
      const pointer = exports.kamerton_result_pointer() >>> 0;
      return new Uint8Array(exports.memory.buffer, pointer, length >>> 0).slice();
    }
    function stage(envelope) {
      const pointer = exports.kamerton_request_buffer(envelope.length) >>> 0;
      if (!pointer) throw new Error("module request allocation failed");
      new Uint8Array(exports.memory.buffer, pointer, envelope.length).set(envelope);
    }
    return {
      lanes: exports.kamerton_physical_lanes(), moduleSha256, fork: instantiate,
      exchange(envelope) { stage(envelope); return result(exports.kamerton_execute()); },
      start(envelope) { stage(envelope); return result(exports.kamerton_session_create()); },
      advance(steps) { return result(exports.kamerton_session_advance(steps)); },
      stepBatch(envelope) { stage(envelope); return result(exports.kamerton_session_step_batch()); },
      snapshot() { return result(exports.kamerton_session_snapshot()); },
      completedSteps() { return Number(exports.kamerton_session_completed_steps()); },
    };
  }
  return instantiate();
}

function roleType(name) {
  if (name === "initialization_record") return initializationType;
  if (name.includes("optimizer_state") && !name.includes("tensorpack") || name.includes("neuron_reset_ledger")) return stateType;
  if (["initialization_input", "freeze_selection"].includes(name)) return jsonType;
  return tensorpack;
}

export function binary32Tensor(name, values, rows = 2, cols = 2) {
  if (![rows, cols].every(n => Number.isSafeInteger(n) && n > 0) || rows * cols !== values.length) throw new Error("tensor dimensions differ from sample count");
  // TENSORPACK-001: 32-byte header, 32-byte record, u64 dimensions, 64-byte payload alignment.
  const nameBytes = encoder.encode(name);
  const payloadOffset = Math.ceil((32 + 32 + 16 + nameBytes.length) / 64) * 64;
  const bytes = new Uint8Array(payloadOffset + values.length * 4);
  const view = new DataView(bytes.buffer);
  bytes.set(encoder.encode("kamerton_tpk"));
  view.setUint16(16, 1, true); view.setUint32(20, 1, true); view.setUint32(24, 64, true);
  view.setUint16(32, nameBytes.length, true); view.setUint8(34, 1); view.setUint8(35, 2);
  view.setBigUint64(40, BigInt(values.length), true); view.setBigUint64(48, BigInt(values.length * 4), true);
  view.setBigUint64(64, BigInt(rows), true); view.setBigUint64(72, BigInt(cols), true); bytes.set(nameBytes, 80);
  values.forEach((value, index) => view.setFloat32(payloadOffset + index * 4, value, true));
  let checksum = 0xffffffff;
  for (const byte of bytes.subarray(payloadOffset)) {
    checksum ^= byte;
    for (let bit = 0; bit < 8; bit++) checksum = checksum >>> 1 ^ (checksum & 1 ? 0xedb88320 : 0);
  }
  view.setUint32(56, (checksum ^ 0xffffffff) >>> 0, true);
  return bytes;
}

export class EngineClient {
  constructor(transport, engine = "educational", dtype = "bf16") {
    if (!["educational", "optimized"].includes(engine) || !["bf16", "fp32"].includes(dtype)) throw new Error("unsupported engine or dtype");
    this.transport = transport; this.engine = engine; this.dtype = dtype; this.completedSteps = 0;
    this.state = new Map();
    this.input = binary32Tensor("input", [0.25, -0.5, 1.5, 0.75]);
    this.target = binary32Tensor("target", [0.125, -0.25, 0.375, 0.5]);
  }

  configuration(training, workload) {
    const optimized = this.engine === "optimized";
    const execution = { accumulation_dtype: "fp32", backend_id: optimized ? "cpu_native" : "cpu_scalar", compute_dtype: this.dtype, configuration_id: `rust_${this.engine}_cpu_${optimized ? "portable" : "scalar"}_${this.dtype}`, device_id: "host_cpu", engine_id: `rust_${this.engine}`, master_dtype: "fp32", materialization_permission: "forbid", provider_id: optimized ? "project_owned_portable" : "project_owned_scalar", storage_dtype: this.dtype, target_id: "cpu" };
    return { contract_id: "kamerton:configuration:1.0", execution_configuration: execution, model_configuration: model, optimizer_configuration: training ? optimizer : null, workload_configuration: workload ? { batch_size: 2, loss_identity: "mean_squared_error" } : null };
  }

  async envelope(verb, configuration, inputs, outputs) {
    const declarations = await Promise.all(inputs.map(async ([name, bytes]) => ({ name, ...roleType(name), path: `${name}.bin`, byte_count: String(bytes.length), sha256: await digest(bytes) })));
    const request = { contract_id: protocol, request_id: `browser-${verb}`, verb, output_directory: "outputs", requested_execution: configuration.execution_configuration, allow_substitution: false, configuration, inputs: declarations, expected_outputs: outputs.map(name => ({ name, ...roleType(name), path: `outputs/${name}.bin` })) };
    return encodeEnvelope(encoder.encode(JSON.stringify(request)), inputs);
  }

  async invoke(verb, configuration, inputs, outputs) {
    return decodeEnvelope(this.transport.exchange(await this.envelope(verb, configuration, inputs, outputs)));
  }

  async initialize() {
    const result = await this.invoke("init", this.configuration(true, false), [["initialization_input", encoder.encode('{"parameter_seed":"0x0000000000000123"}')]], initialRoles);
    this.state = new Map(stateRoles.map(name => [name, result.get(name === "parameters" ? "initial_parameters" : name === "initialization_record" ? name : `initial_${name}`)]));
    this.completedSteps = 0;
    const loss = await this.loss();
    decodeEnvelope(this.transport.start(await this.envelope("train-step", this.configuration(true, true), this.initialTrainingInputs(), trainStepRoles)));
    this.lastLoss = loss;
    this.variableBatch = false;
    return loss;
  }

  initialTrainingInputs() {
    return [...this.state, ["input", this.input], ["target", this.target], ["freeze_selection", encoder.encode('{"frozen_cohort_ordinals":[]}')]];
  }

  async loss() {
    const result = await this.invoke("forward", this.configuration(false, true), [["parameters", this.state.get("parameters")], ["input", this.input], ["target", this.target]], ["output", "loss"]);
    const bytes = result.get("loss");
    return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat32(bytes.length - 4, true);
  }

  async train(steps) {
    if (!Number.isSafeInteger(steps) || steps < 1 || steps > 64) throw new Error("train chunk must contain 1..64 steps");
    return this.readStep(() => this.transport.advance(steps));
  }

  async trainBatch(inputPack, targetPack) {
    const envelope = await this.envelope("train-step", this.configuration(true, true), [["input", inputPack], ["target", targetPack]], []);
    const loss = this.readStep(() => this.transport.stepBatch(envelope));
    this.variableBatch = true;
    return loss;
  }

  readStep(execute) {
    let result;
    try { result = decodeEnvelope(execute()); }
    finally { this.completedSteps = this.transport.completedSteps(); }
    const bytes = result.get("loss");
    this.lastLoss = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat32(0, true);
    return this.lastLoss;
  }

  snapshot() {
    if (this.completedSteps === 0) return this.state;
    const result = decodeEnvelope(this.transport.snapshot());
    return new Map(stateRoles.map(name => [name, name === "initialization_record" ? this.state.get(name) : result.get(`next_${name}`)]));
  }

  async save() {
    if (this.variableBatch) throw new Error("variable batches require their sample history for replay");
    const state = await Promise.all([...this.snapshot()].map(async ([name, bytes]) => ({ name, sha256: await digest(bytes), bytes: Array.from(bytes) })));
    return JSON.stringify({ schema: "kamerton.browser-session/v1", module_sha256: this.transport.moduleSha256, engine: this.engine, dtype: this.dtype, completed_steps: this.completedSteps, state });
  }

  async load(serialized) {
    if (serialized.length > 1024 * 1024) throw new Error("browser session exceeds the demo byte budget");
    const document = JSON.parse(serialized);
    const fields = ["schema", "module_sha256", "engine", "dtype", "completed_steps", "state"];
    if (!document || typeof document !== "object" || Object.keys(document).length !== fields.length || !fields.every(name => Object.hasOwn(document, name))) throw new Error("invalid browser session fields");
    if (document.schema !== "kamerton.browser-session/v1" || document.module_sha256 !== this.transport.moduleSha256 || document.engine !== this.engine || document.dtype !== this.dtype || !Number.isSafeInteger(document.completed_steps) || document.completed_steps < 0 || !Array.isArray(document.state) || document.state.length !== stateRoles.length) throw new Error("incompatible browser session");
    const state = new Map();
    for (const entry of document.state) {
      if (!entry || typeof entry !== "object" || Object.keys(entry).length !== 3 || !["name", "sha256", "bytes"].every(name => Object.hasOwn(entry, name))) throw new Error("invalid session artifact fields");
      if (!stateRoles.includes(entry.name) || state.has(entry.name) || !Array.isArray(entry.bytes) || !entry.bytes.every(byte => Number.isInteger(byte) && byte >= 0 && byte <= 255)) throw new Error("invalid checkpoint role or bytes");
      const bytes = Uint8Array.from(entry.bytes);
      if (await digest(bytes) !== entry.sha256) throw new Error("checkpoint digest mismatch");
      state.set(entry.name, bytes);
    }
    // Restore by replay in a NEW owned instance, never importing unproven updated state.
    // Compare every saved final artifact before replacing the live session.
    const candidate = new EngineClient(await this.transport.fork(), this.engine, this.dtype);
    let loss = await candidate.initialize();
    let remaining = document.completed_steps;
    if (remaining > 10000) throw new Error("saved replay exceeds the demo step budget");
    while (remaining > 0) { const chunk = Math.min(remaining, 64); loss = await candidate.train(chunk); remaining -= chunk; }
    for (const [name, bytes] of candidate.snapshot()) {
      if (await digest(bytes) !== await digest(state.get(name))) throw new Error("saved state does not match the replayed session");
    }
    this.transport = candidate.transport; this.state = candidate.state;
    this.variableBatch = false;
    this.completedSteps = candidate.completedSteps; this.lastLoss = loss;
    return loss;
  }
}
