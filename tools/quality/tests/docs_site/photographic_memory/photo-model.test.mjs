import assert from "node:assert/strict";
import test from "node:test";
import {createHash} from "node:crypto";
import {
  MAX_GRID_PIXELS,
  coordinates,
  countTensorPackElements,
  distinctBf16Coordinates,
  fitGridDimensions,
  forwardPictures,
  modelParameters,
  paintPixel,
  sampleOrder,
  shapes,
  starter,
  targets,
} from "../../../../docs-site/assets/photographic-memory/pixels.mjs";
import {readRun, writeRun} from "../../../../docs-site/assets/photographic-memory/saved.mjs";
import {defaults, checkSettings, optimizerConfiguration} from "../../../../docs-site/assets/photographic-memory/settings.mjs";
import {
  buildSizeComparison,
  closestJpegMatch,
  displayedRgbPsnr,
  rawRgbBytes,
  weightPayloadBytes,
} from "../../../../docs-site/assets/photographic-memory/size-readout.mjs";

function makeTensorPack(tensors) {
  const encoder = new TextEncoder();
  const parts = [];
  const header = new Uint8Array(32);
  const hview = new DataView(header.buffer);
  header.set(encoder.encode("kamerton_tpk"));
  hview.setUint16(16, 1, true);
  hview.setUint32(20, tensors.length, true);
  hview.setUint32(24, 64, true);
  parts.push(header);
  let total = 32;
  for (const {name, shape, dtype = 1} of tensors) {
    const nameBytes = encoder.encode(name);
    const elements = shape.reduce((a, b) => a * b, 1);
    const payloadBytes = elements * (dtype === 4 ? 2 : 4);
    const rec = new Uint8Array(32 + shape.length * 8 + nameBytes.length);
    const rview = new DataView(rec.buffer);
    rview.setUint16(0, nameBytes.length, true);
    rview.setUint8(2, dtype);
    rview.setUint8(3, shape.length);
    rview.setBigUint64(8, BigInt(elements), true);
    rview.setBigUint64(16, BigInt(payloadBytes), true);
    shape.forEach((dim, i) => rview.setBigUint64(32 + i * 8, BigInt(dim), true));
    rec.set(nameBytes, 32 + shape.length * 8);
    parts.push(rec);
    total += rec.length;
    const pad = Math.ceil(total / 64) * 64 - total;
    if (pad) { parts.push(new Uint8Array(pad)); total += pad; }
    parts.push(new Uint8Array(payloadBytes));
    total += payloadBytes;
  }
  const out = new Uint8Array(total);
  let at = 0;
  for (const part of parts) { out.set(part, at); at += part.length; }
  return out;
}

test("should preserve pixel-centre ordering and independently clamp frequencies on rectangular grids", () => {
  const plain = coordinates(2, 4, 0);
  assert.deepEqual([...plain.values.slice(0, 9)], [-.5, -.75, 1, .5, -.75, 1, -.5, -.25, 1]);
  const wave = coordinates(4, 10, 1);
  assert.deepEqual(wave.axes, [[1], [1, 2, 4]]);
  assert.equal(wave.columns, 11);
  const x = -.75, y = -.9;
  const features = [x, y, 1, Math.sin(Math.PI * x), Math.cos(Math.PI * x)];
  for (const f of [1, 2, 4]) features.push(Math.sin(Math.PI * f * y), Math.cos(Math.PI * f * y));
  assert.deepEqual(wave.values.slice(0, 11), Float32Array.from(features));
  assert.throws(() => coordinates(1025, 96, 0), /Grid dimension/);
  assert.throws(() => coordinates(513, 513, 0), /Grid dimension/);
  assert.deepEqual(coordinates(48, 48, 3).axes, [[3, 6, 12], [3, 6, 12]]);
  assert.throws(() => coordinates(48, 48, 17), /frequency scale/);
});

test("should fit native photo dimensions inside the memory cap without cropping or upscaling", () => {
  assert.deepEqual(fitGridDimensions(320, 240), {
    width: 320, height: 240, originalWidth: 320, originalHeight: 240, reduced: false, reason: null,
  });
  const hd = fitGridDimensions(1920, 1080);
  assert.equal(hd.reduced, true);
  assert.ok(hd.width * hd.height <= MAX_GRID_PIXELS);
  assert.ok(Math.abs((hd.width / hd.height) - (1920 / 1080)) < 0.01);
  assert.match(hd.reason, /Reduced from 1920 × 1080/);
  const pano = fitGridDimensions(2048, 100);
  assert.equal(pano.reduced, true);
  assert.equal(pano.width, 1024);
  assert.equal(pano.height, 50);
  assert.match(pano.reason, /1,024-pixel per-side limit/);
  assert.equal(distinctBf16Coordinates(96), 96);
  assert.ok(distinctBf16Coordinates(512) < 512);
});

test("should count multi-tensor TensorPack elements and match model parameter accounting", () => {
  for (const [name, spec] of Object.entries(shapes)) {
    for (const bias of [true, false]) {
      const cfg = {...defaults, shape: name, width: spec.model_width, expansion: spec.intermediate_width, depth: spec.block_count, bias};
      const tensors = [
        {name: "input_projection.weight", shape: [cfg.width, 15]},
        ...Array.from({length: cfg.depth}, (_, b) => [
          {name: `blocks.${b}.normalization_scale`, shape: [cfg.width]},
          {name: `blocks.${b}.up_projection.weight`, shape: [cfg.expansion, cfg.width]},
          {name: `blocks.${b}.gate_projection.weight`, shape: [cfg.expansion, cfg.width]},
          {name: `blocks.${b}.down_projection.weight`, shape: [cfg.width, cfg.expansion]},
        ]).flat(),
        {name: "final_normalization.normalization_scale", shape: [cfg.width]},
        {name: "output_projection.weight", shape: [cfg.channels, cfg.width]},
        ...(bias ? [{name: "output_projection.bias", shape: [cfg.channels]}] : []),
      ];
      const pack = makeTensorPack(tensors);
      const parsed = countTensorPackElements(pack);
      assert.equal(parsed.totalElements, modelParameters(cfg, 15));
    }
  }
  assert.throws(() => countTensorPackElements(new Uint8Array(10)), /TensorPack header/);
  assert.throws(() => countTensorPackElements(new Uint8Array(64)), /TensorPack magic/);
});

test("should compute raw, PNG, closest JPEG PSNR, and honest weight payload comparisons", () => {
  assert.equal(rawRgbBytes(96, 96), 27_648);
  assert.equal(weightPayloadBytes(1000, "fp32"), 4000);
  assert.equal(weightPayloadBytes(1000, "bf16"), 2000);
  const a = Uint8ClampedArray.of(0, 128, 255, 255, 10, 20, 30, 255);
  const b = Uint8ClampedArray.of(0, 128, 255, 255, 10, 20, 30, 255);
  assert.equal(displayedRgbPsnr(a, b).psnrDb, Infinity);
  const c = Uint8ClampedArray.of(10, 128, 255, 255, 10, 20, 30, 255);
  const {mse255, psnrDb} = displayedRgbPsnr(a, c);
  assert.equal(mse255, 100 / 6);
  assert.ok(Math.abs(psnrDb - 10 * Math.log10((255 * 255) / (100 / 6))) < 1e-9);
  const ladder = [
    {quality: 0.2, bytes: 1200, psnrDb: 22.0},
    {quality: 0.6, bytes: 2400, psnrDb: 29.5},
  ];
  const matched = closestJpegMatch(29.1, ladder);
  assert.equal(matched.unmatched, false);
  assert.equal(matched.entry.bytes, 2400);
  const unmatched = closestJpegMatch(16.0, ladder);
  assert.equal(unmatched.unmatched, true);
  assert.match(unmatched.note, /6\.00 dB higher/);
  const comp = buildSizeComparison({
    width: 2, height: 1, dtype: "bf16", optimizer: "hybrid_blockwise_adamw8bit",
    plainParams: 100, wavesParams: 200, targetRgba: a, plainRgba: c, wavesRgba: b,
    encodings: {pngBytes: 90, jpegs: ladder},
  });
  assert.equal(comp.rawBytes, 6);
  assert.equal(comp.plainBytes, 200);
  assert.equal(comp.wavesBytes, 400);
  assert.match(comp.rows[2].note, /8-bit optimizer state excluded/);
});

test("should match the procedural reference starter and normalise its colours", () => {
  const rgba = starter(96, 96);
  const rgb = rgba.filter((_, i) => i % 4 !== 3);
  // Independent byte hash from the full reference pilot target.
  assert.equal(createHash("sha256").update(rgb).digest("hex"), "6c36c2821d248782686c429c82f7caba3b59b6a96f103a947c1daaada9307675");
  const values = targets(Uint8ClampedArray.of(0, 255, 0, 255), 3);
  assert.deepEqual([...values], [-1, 1, -1]);
  assert.throws(() => targets(rgba, 2), /Invalid target pixels/);
});

test("should shuffle each complete grid once per epoch including grids above 65,536 pixels", () => {
  const a = sampleOrder(8, 3, 271828), b = sampleOrder(8, 3, 271828);
  const draws = Array.from({length: 8}, () => [...a()]).flat();
  for (let i = 0; i < 3; i++) assert.deepEqual(draws.slice(i * 8, i * 8 + 8).sort(), [0, 1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual(Array.from({length: 8}, () => [...b()]).flat(), draws);
  assert.notDeepEqual([...sampleOrder(8, 3, 271829)()], draws.slice(0, 3));
  assert.throws(() => sampleOrder(8, 9, 0), /Invalid sample size/);
  const big = sampleOrder(70_000, 16, 42)();
  assert.ok(big instanceof Uint32Array);
  assert.equal(big.length, 16);
});

const settings = {...defaults, size: 32};
const rectGrid = {width: 40, height: 24};
const makePreview = (grid, fill) => {
  const out = new Uint8ClampedArray(grid.width * grid.height * 4).fill(fill);
  for (let i = 3; i < out.length; i += 4) out[i] = 255;
  return out;
};
const pictures = [makePreview(rectGrid, 7), makePreview(rectGrid, 8)];

test("should round trip rectangular grid settings, previews and whole-image errors", () => {
  const history = [[0, .8, 1], [10, .4, .2]];
  assert.deepEqual(readRun(writeRun(settings, history, pictures, rectGrid)), {
    config: settings, grid: rectGrid, history, pictures,
  });
});

test("should refuse unknown settings, bad preview extents, and unordered or non-finite scores", () => {
  const doc = JSON.parse(writeRun(settings, [[0, 1, .2]], pictures, rectGrid));
  for (const [change, message] of [
    [{config: {...settings, size: 4096}}, /size/],
    [{grid: {width: 1025, height: 10}}, /grid dimensions/],
    [{extensions: true}, /comparison/],
    [{previews: ["", ""]}, /previews/],
    [{history: [[0, 1, 1], [0, .2, .2]]}, /curve/],
    [{history: [[0, null, .2]]}, /curve/],
  ]) {
    assert.throws(() => readRun(JSON.stringify({...doc, ...change})), message);
  }
});

test("should preserve the optimizer payload and reject inadmissible settings before allocating a session", () => {
  const hybrid = {...settings, shape: "custom", width: 64, expansion: 64, depth: 1, bias: false,
    optimizer: "hybrid_blockwise_adamw8bit", beta1: .3, beta2: .7, rate: .02, decay: 1, epsilon: 1e-6,
    initSeed: "18446744073709551615", sampleSeed: 4294967295};
  checkSettings(hybrid);
  assert.deepEqual(optimizerConfiguration(hybrid), {
    optimizer_variant: "hybrid_blockwise_adamw8bit", variant_payload: {},
    learning_rate: Math.fround(.02), weight_decay: 1, beta_one: Math.fround(.3),
    beta_two: Math.fround(.7), optimizer_epsilon: Math.fround(1e-6),
  });
  for (const [key, v] of [
    ["beta1", 1 - 1e-9], ["beta2", 1], ["epsilon", 0], ["rmsEpsilon", Infinity],
    ["initSeed", "18446744073709551616"], ["sampleSeed", -1], ["rate", NaN], ["shape", "wide"],
    ["depth", 5], ["width", 65], ["expansion", 129], ["bias", 1], ["scale", 17],
    ["optimizer", "muon_hybrid32"], ["batch", 257], ["decay", -0],
  ]) {
    assert.throws(() => checkSettings({...hybrid, [key]: v}), new RegExp(key));
  }
  assert.throws(() => checkSettings({...hybrid, unused: true}), /settings fields/);
});

// An output TensorPack as the engine returns it: a 128-byte header naming the type and the
// [rows, channels] shape, then the payload.
function outputPack(values, rows, channels, dtype) {
  const width = dtype === "bf16" ? 2 : 4;
  const bytes = new Uint8Array(128 + values.length * width);
  const view = new DataView(bytes.buffer);
  view.setUint8(34, dtype === "bf16" ? 4 : 1);
  view.setBigUint64(64, BigInt(rows), true);
  view.setBigUint64(72, BigInt(channels), true);
  values.forEach((value, i) => {
    if (dtype === "bf16") {
      const word = new DataView(new ArrayBuffer(4));
      word.setFloat32(0, value);
      view.setUint16(128 + i * 2, word.getUint32(0) >>> 16, true);
    } else view.setFloat32(128 + i * 4, value, true);
  });
  return bytes;
}

test("should refuse a non-finite colour on the shared path before any mode paints it", async () => {
  const channels = 3, strips = [{start: 0, rows: 2}, {start: 2, rows: 2}];
  for (const dtype of ["fp32", "bf16"]) {
    for (const planted of [NaN, Infinity, -Infinity]) {
      // The fourth pixel's green colour is not a number the screen can show.
      const values = [0, 0.5, -0.5, 1, -1, 0, 0.25, 0.25, 0.25, -0.75, planted, 0.75];
      const forward = async ({start, rows}) => outputPack(values.slice(start * channels, (start + rows) * channels), rows, channels, dtype);
      const full = {pixels: new Uint8ClampedArray(4 * 4), error: 0};
      const preview = {pixels: new Uint8ClampedArray(4 * 4)};
      const modes = [
        (index, colours) => {
          for (const colour of colours) full.error += colour ** 2;
          paintPixel(full.pixels, index, colours);
        },
        (index, colours) => paintPixel(preview.pixels, index, colours),
      ];
      for (const visit of modes) {
        await assert.rejects(forwardPictures(strips, channels, dtype, forward, async () => {}, visit), /non-finite colour/);
      }
      for (const pixels of [full.pixels, preview.pixels]) {
        assert.deepEqual([...pixels.subarray(8, 12)].at(-1), 255, "rows before it are painted");
        assert.deepEqual([...pixels.subarray(12, 16)], [0, 0, 0, 0], dtype + " " + planted + " left unpainted");
      }
      assert.ok(Number.isFinite(full.error));
    }
  }
  // A finite picture passes, with the raw colours seen before display rounding.
  const seen = [];
  await forwardPictures([{start: 0, rows: 1}], 1, "fp32", async () => outputPack([0.1], 1, 1, "fp32"), async () => {},
    (index, colours) => seen.push(index, Math.fround(colours[0])));
  assert.deepEqual(seen, [0, Math.fround(0.1)]);
});
