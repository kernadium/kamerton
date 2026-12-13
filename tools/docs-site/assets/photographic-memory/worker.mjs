import {binary32Tensor, createTransport, EngineClient} from "./client.mjs";
import {
  MAX_GRID_PIXELS,
  MAX_GRID_SIDE,
  coordinates,
  countTensorPackElements,
  forwardPictures,
  modelParameters,
  paintPixel,
  sampleOrder,
  targets,
} from "./pixels.mjs";
import {Cadence, previewRows, trainAndDraw} from "./cadence.mjs";
import {checkSettings, optimizerConfiguration} from "./settings.mjs";

const stepLimit = 10000;
const forwardStripPixels = 4096;
let arms, predictor, nextBatch, target, settings, gridWidth, gridHeight, steps, lastBatch, pending = 0, busy = false;
let snapshotParamCounts = [0, 0], cadence = new Cadence(), fullStep = 0;
const turn = new MessageChannel();
const yieldControl = () => new Promise(resolve => {
  turn.port1.onmessage = resolve;
  turn.port2.postMessage(null);
});

class Painter extends EngineClient {
  constructor(transport, features) {
    super(transport, "optimized", settings.dtype);
    this.features = features;
  }
  configuration(training, workload) {
    const config = super.configuration(training, workload);
    config.model_configuration = {
      ...config.model_configuration,
      model_width: settings.width,
      intermediate_width: settings.expansion,
      block_count: settings.depth,
      output_bias: settings.bias,
      rms_epsilon: Math.fround(settings.rmsEpsilon),
      input_width: this.features.columns,
      output_width: settings.channels,
    };
    if (training) config.optimizer_configuration = optimizerConfiguration(settings);
    if (workload) config.workload_configuration.batch_size = settings.batch;
    return config;
  }
  invoke(verb, config, inputs, outputs) {
    if (verb === "init") {
      const seed = "0x" + BigInt(settings.initSeed).toString(16).padStart(16, "0");
      inputs = inputs.map(([name, bytes]) => [
        name,
        name === "initialization_input"
          ? new TextEncoder().encode(JSON.stringify({parameter_seed: seed}))
          : bytes,
      ]);
    }
    return super.invoke(verb, config, inputs, outputs);
  }
}

function sample(name, values, columns, indices) {
  const selected = new Float32Array(indices.length * columns);
  indices.forEach((pixel, i) => selected.set(values.subarray(pixel * columns, (pixel + 1) * columns), i * columns));
  return binary32Tensor(name, selected, indices.length, columns);
}

function validate(s, rgba, width, height) {
  if (!Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width > MAX_GRID_SIDE || height > MAX_GRID_SIDE ||
      width * height > MAX_GRID_PIXELS) {
    throw Error("Invalid grid dimensions.");
  }
  checkSettings(s, width * height);
  if (!(rgba instanceof Uint8ClampedArray) || rgba.length !== width * height * 4) {
    throw Error("Invalid picture or model settings.");
  }
}

async function initialize({config, rgba, width = config.size, height = config.size, bytes}) {
  validate(config, rgba, width, height);
  settings = config;
  gridWidth = width;
  gridHeight = height;
  const pixelCount = width * height;
  const {batch, channels, scale} = settings;
  const transport = await createTransport(bytes);
  // Both pictures reuse one prediction heap. Training owners keep their small batch workspaces.
  predictor = new EngineClient(await transport.fork(), "optimized", settings.dtype);
  target = targets(rgba, channels);
  nextBatch = sampleOrder(pixelCount, batch, settings.sampleSeed);
  const first = Uint32Array.from({length: batch}, (_, i) => i);
  arms = [];
  snapshotParamCounts = [];
  for (const frequency of [0, scale]) {
    const grid = coordinates(width, height, frequency);
    const arm = new Painter(arms.length ? await transport.fork() : transport, grid);
    arm.input = sample("input", grid.values, grid.columns, first);
    arm.target = sample("target", target, channels, first);
    await arm.initialize();
    const expectedParams = modelParameters(settings, grid.columns);
    const snapshotBytes = arm.snapshot().get("parameters");
    const observedParams = countTensorPackElements(snapshotBytes).totalElements;
    if (observedParams !== expectedParams) {
      throw Error("Parameter count mismatch: page formula gave " + expectedParams +
        " but engine snapshot TensorPack holds " + observedParams + ".");
    }
    snapshotParamCounts.push(observedParams);
    arms.push(arm);
  }
  steps = 0;
  lastBatch = new Uint32Array();
  cadence = new Cadence();
  await timedFrame();
}

function cachedStrips(arm, pixelCount) {
  if (!arm.gridStrips) {
    const {values, columns} = arm.features;
    const strips = [];
    for (let start = 0; start < pixelCount; start += forwardStripPixels) {
      const rows = Math.min(forwardStripPixels, pixelCount - start);
      const slice = values.subarray(start * columns, (start + rows) * columns);
      strips.push({start, rows, input: binary32Tensor("input", slice, rows, columns)});
    }
    arm.gridStrips = strips;
  }
  return arm.gridStrips;
}

// Predicts one strip of input rows and returns the engine's output TensorPack.
function forwardStrip(arm) {
  const parameters = arm.snapshot().get("parameters");
  return async ({rows, input}) => {
    const config = arm.configuration(false, true);
    config.workload_configuration = {batch_size: rows, loss_identity: null};
    const result = await predictor.invoke("forward", config, [["parameters", parameters], ["input", input]], ["output"]);
    return result.get("output");
  };
}

// A full picture: every pixel, and the error of the raw colours against the target.
async function predict(arm) {
  const {channels} = settings;
  const pixelCount = gridWidth * gridHeight;
  const pixels = new Uint8ClampedArray(pixelCount * 4);
  let sum = 0;
  await forwardPictures(cachedStrips(arm, pixelCount), channels, settings.dtype, forwardStrip(arm), yieldControl,
    (index, colours) => {
      for (let c = 0; c < channels; c++) sum += (colours[c] - target[index * channels + c]) ** 2;
      paintPixel(pixels, index, colours);
    });
  return {pixels, mse: sum / (pixelCount * channels)};
}

// A preview predicts every stride-th row of the picture's own inputs, so it shows the same
// function the networks learn. It reports no error: scores come only from full pictures.
function cachedPreview(arm, stride) {
  if (arm.preview?.stride !== stride) {
    const {values, columns} = arm.features;
    const {rows, width, height} = previewRows(gridWidth, gridHeight, stride);
    const strips = [];
    for (let start = 0; start < rows.length; start += forwardStripPixels) {
      const count = Math.min(forwardStripPixels, rows.length - start);
      const slice = new Float32Array(count * columns);
      for (let i = 0; i < count; i++) {
        const row = rows[start + i];
        slice.set(values.subarray(row * columns, (row + 1) * columns), i * columns);
      }
      strips.push({start, rows: count, input: binary32Tensor("input", slice, count, columns)});
    }
    arm.preview = {stride, width, height, strips};
  }
  return arm.preview;
}

async function previewPicture(arm, stride) {
  const {width, height, strips} = cachedPreview(arm, stride);
  const pixels = new Uint8ClampedArray(width * height * 4);
  await forwardPictures(strips, settings.channels, settings.dtype, forwardStrip(arm), yieldControl,
    (index, colours) => paintPixel(pixels, index, colours));
  return {pixels, width, height};
}

async function preview(stride) {
  const pictures = [];
  for (const arm of arms) {
    if (pictures.length) await yieldControl();
    pictures.push(await previewPicture(arm, stride));
  }
  postMessage({type: "preview", steps, fullStep, stride, lastBatch, pictures}, pictures.map(p => p.pixels.buffer));
}

async function frame() {
  const pictures = [];
  for (const arm of arms) {
    if (pictures.length) await yieldControl();
    pictures.push(await predict(arm));
  }
  fullStep = steps;
  postMessage(
    {
      type: "frame",
      steps,
      pictures,
      lastBatch,
      width: gridWidth,
      height: gridHeight,
      axes: arms[1].features.axes,
      parameterCounts: [...snapshotParamCounts],
    },
    pictures.map(p => p.pixels.buffer),
  );
}

async function timedFrame() {
  const start = performance.now();
  await frame();
  cadence.drew("full", performance.now() - start);
}

async function trainOne() {
  const indices = nextBatch(), truth = sample("target", target, settings.channels, indices);
  for (const arm of arms) {
    await arm.trainBatch(sample("input", arm.features.values, arm.features.columns, indices), truth);
  }
  steps++;
  pending = Math.max(0, pending - 1);
  lastBatch = indices;
}

async function run() {
  await trainAndDraw({
    cadence,
    clock: () => performance.now(),
    more: () => pending > 0 && steps < stepLimit,
    trainOne,
    full: frame,
    preview,
    yieldControl,
  });
  pending = 0;
  // A run always ends on a full picture: when it completes, reaches the limit or is paused.
  if (fullStep !== steps) await timedFrame();
}

self.onmessage = async ({data}) => {
  if (data.type === "pause") { pending = 0; return; }
  if (busy) return;
  try {
    busy = true;
    if (data.type === "init") await initialize(data);
    else if (data.type === "run" && Number.isInteger(data.count) && data.count >= 1 && data.count <= 2000) {
      pending = Math.min(data.count, stepLimit - steps);
      await run();
    } else throw Error("Unknown training command.");
    postMessage({type: "idle", steps});
  } catch (error) {
    postMessage({type: "error", message: String(error.message || error)});
  } finally {
    busy = false;
  }
};
