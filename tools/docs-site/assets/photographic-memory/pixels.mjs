// Coordinates, colour, native grid fitting, parameter accounting, and sample order.
export const MAX_GRID_PIXELS = 262_144; // Measured browser memory ceiling (512 x 512 pixels).
export const MAX_GRID_SIDE = 1024;
const TPK_MAGIC = [107, 97, 109, 101, 114, 116, 111, 110, 95, 116, 112, 107, 0, 0, 0, 0];
const DTYPE_BYTES = {1: 4, 2: 2, 3: 4, 4: 2, 5: 8, 6: 8};

export const shapes = {
  small: {model_width: 16, intermediate_width: 16, block_count: 2},
  wide: {model_width: 32, intermediate_width: 65, block_count: 1},
  deep: {model_width: 32, intermediate_width: 16, block_count: 4},
  // The intermediate width is about eight thirds of the model width.
  standard: {model_width: 32, intermediate_width: 85, block_count: 4},
};

function checkGrid(width, height) {
  if (!Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width > MAX_GRID_SIDE || height > MAX_GRID_SIDE ||
      width * height > MAX_GRID_PIXELS) {
    throw Error("Grid dimension must be 1–" + MAX_GRID_SIDE + " pixels per side and at most " +
      MAX_GRID_PIXELS.toLocaleString("en-US") + " pixels.");
  }
}

export function fitGridDimensions(originalWidth, originalHeight, maxPixels = MAX_GRID_PIXELS, maxSide = MAX_GRID_SIDE) {
  if (!Number.isSafeInteger(originalWidth) || !Number.isSafeInteger(originalHeight) ||
      originalWidth < 1 || originalHeight < 1) {
    throw Error("Invalid picture dimensions.");
  }
  if (!Number.isSafeInteger(maxPixels) || maxPixels < 1 || maxPixels > MAX_GRID_PIXELS ||
      !Number.isSafeInteger(maxSide) || maxSide < 1 || maxSide > MAX_GRID_SIDE) {
    throw Error("Invalid grid memory limit.");
  }
  if (originalWidth <= maxSide && originalHeight <= maxSide && originalWidth * originalHeight <= maxPixels) {
    return {
      width: originalWidth,
      height: originalHeight,
      originalWidth,
      originalHeight,
      reduced: false,
      reason: null,
    };
  }
  const pixelScale = Math.sqrt(maxPixels / (originalWidth * originalHeight));
  const sideScale = Math.min(maxSide / originalWidth, maxSide / originalHeight);
  const scale = Math.min(1, pixelScale, sideScale);
  let width = Math.max(1, Math.floor(originalWidth * scale));
  let height = Math.max(1, Math.floor(originalHeight * scale));
  while (width * height > maxPixels) {
    if (width >= height && width > 1) width--;
    else if (height > 1) height--;
    else break;
  }
  const hitSide = sideScale < pixelScale;
  const reason = hitSide
    ? "Reduced from " + originalWidth + " × " + originalHeight + " to " + width + " × " + height +
      " to preserve the picture’s aspect ratio within the " + maxSide.toLocaleString("en-US") +
      "-pixel per-side limit (no cropping)."
    : "Reduced from " + originalWidth + " × " + originalHeight + " (" +
      (originalWidth * originalHeight).toLocaleString("en-US") + " px) to " + width + " × " + height +
      " (" + (width * height).toLocaleString("en-US") + " px) to preserve aspect ratio within the " +
      maxPixels.toLocaleString("en-US") + "-pixel browser memory limit (no cropping).";
  return {width, height, originalWidth, originalHeight, reduced: true, reason};
}

function coordinate(index, size) { return (2 * index + 1) / size - 1; }

export function distinctBf16Coordinates(length) {
  if (!Number.isInteger(length) || length < 1) throw Error("Invalid axis length.");
  const seen = new Set();
  const buffer = new ArrayBuffer(4);
  const view = new DataView(buffer);
  for (let i = 0; i < length; i++) {
    view.setFloat32(0, coordinate(i, length), true);
    const bits = view.getUint32(0, true);
    // IEEE-754 round-to-nearest-even from binary32 to bfloat16.
    const rounded = ((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16) & 0xffff;
    seen.add(rounded);
  }
  return seen.size;
}

export function coordinates(width, height, scale) {
  checkGrid(width, height);
  if (!Number.isInteger(scale) || scale < 0 || scale > 16) throw Error("Invalid frequency scale.");
  const bands = n => scale ? [scale, 2 * scale, 4 * scale].filter(f => 2 * f < n) : [];
  const axes = [bands(width), bands(height)];
  const columns = 3 + 2 * (axes[0].length + axes[1].length);
  const values = new Float32Array(width * height * columns);
  let at = 0;
  for (let row = 0; row < height; row++) for (let col = 0; col < width; col++) {
    const x = coordinate(col, width), y = coordinate(row, height);
    values[at++] = x; values[at++] = y; values[at++] = 1;
    for (const [axis, value] of [[0, x], [1, y]]) for (const f of axes[axis]) {
      const phase = Math.PI * f * value;
      values[at++] = Math.sin(phase); values[at++] = Math.cos(phase);
    }
  }
  return {values, columns, axes};
}

export function modelMatrixSizes(config, inputColumns) {
  const {width: d, expansion: i, depth: l, channels: o} = config;
  return [d * inputColumns, ...Array(3 * l).fill(d * i), d * o];
}

export function modelParameters(config, inputColumns) {
  const {width: d, depth: l, channels: o, bias} = config;
  const weights = modelMatrixSizes(config, inputColumns).reduce((a, b) => a + b, 0);
  return weights + (l + 1) * d + (bias ? o : 0);
}

export function countTensorPackElements(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 32) {
    throw Error("Invalid TensorPack header.");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < 16; i++) {
    if (bytes[i] !== TPK_MAGIC[i]) throw Error("Invalid TensorPack magic.");
  }
  if (view.getUint16(16, true) !== 1 || view.getUint16(18, true) !== 0 ||
      view.getUint32(24, true) !== 64 || view.getUint32(28, true) !== 0) {
    throw Error("Unsupported TensorPack version or alignment.");
  }
  const tensorCount = view.getUint32(20, true);
  let offset = 32;
  let totalElements = 0;
  let totalPayloadBytes = 0;
  for (let t = 0; t < tensorCount; t++) {
    if (offset + 32 > bytes.byteLength) throw Error("Truncated TensorPack record header.");
    const nameLen = view.getUint16(offset, true);
    const dtype = view.getUint8(offset + 2);
    const rank = view.getUint8(offset + 3);
    const elemBytes = DTYPE_BYTES[dtype];
    if (!nameLen || !elemBytes || view.getUint32(offset + 4, true) !== 0 || view.getUint32(offset + 28, true) !== 0) {
      throw Error("Invalid TensorPack record descriptor.");
    }
    const elements = Number(view.getBigUint64(offset + 8, true));
    const payloadBytes = Number(view.getBigUint64(offset + 16, true));
    offset += 32;
    if (offset + rank * 8 + nameLen > bytes.byteLength) throw Error("Truncated TensorPack shape or name.");
    let shapeElements = 1;
    for (let r = 0; r < rank; r++) {
      const dim = Number(view.getBigUint64(offset + r * 8, true));
      if (!Number.isSafeInteger(dim) || dim < 1) throw Error("Invalid TensorPack dimension.");
      shapeElements *= dim;
    }
    if (shapeElements !== elements || payloadBytes !== elements * elemBytes) {
      throw Error("TensorPack element or payload count mismatch.");
    }
    offset += rank * 8 + nameLen;
    offset = Math.ceil(offset / 64) * 64;
    if (offset + payloadBytes > bytes.byteLength) throw Error("Truncated TensorPack payload.");
    offset += payloadBytes;
    totalElements += elements;
    totalPayloadBytes += payloadBytes;
  }
  if (offset !== bytes.byteLength) throw Error("Trailing bytes in TensorPack.");
  return {tensorCount, totalElements, totalPayloadBytes};
}

export function starter(width, height) {
  checkGrid(width, height);
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let row = 0; row < height; row++) for (let col = 0; col < width; col++) {
    const x = coordinate(col, width), y = coordinate(row, height);
    const checker = (Math.floor(8 * col / width) + Math.floor(8 * row / height)) % 2;
    const circle = (x + .18) ** 2 + (y - .12) ** 2 < .42 ** 2;
    rgba.set([circle ? 240 : 32 + 160 * checker, circle ? 80 : 190 - 135 * checker,
      128 + 60 * (x + y), 255], 4 * (row * width + col));
  }
  return rgba;
}

export function sampleOrder(length, count, seed) {
  if (!Number.isInteger(length) || length < 1 || length > MAX_GRID_PIXELS ||
      !Number.isInteger(count) || count < 1 || count > Math.min(256, length)) {
    throw Error("Invalid sample size.");
  }
  const pixels = Uint32Array.from({length}, (_, i) => i);
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw Error("Invalid sample seed.");
  let position = length, state = seed;
  return () => Uint32Array.from({length: count}, () => {
    if (position === length) {
      for (let i = length - 1; i > 0; i--) {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        const j = Math.floor((state / 2 ** 32) * (i + 1));
        [pixels[i], pixels[j]] = [pixels[j], pixels[i]];
      }
      position = 0;
    }
    return pixels[position++];
  });
}

export function targets(rgba, channels) {
  if (!(rgba instanceof Uint8ClampedArray) || rgba.length % 4 || ![1, 3].includes(channels)) {
    throw Error("Invalid target pixels.");
  }
  const values = new Float32Array(rgba.length / 4 * channels);
  for (let i = 0; i < rgba.length / 4; i++) for (let c = 0; c < channels; c++) {
    const base = 4 * i, v = channels === 3 ? rgba[base + c] :
      .2126 * rgba[base] + .7152 * rgba[base + 1] + .0722 * rgba[base + 2];
    values[i * channels + c] = 2 * v / 255 - 1;
  }
  return values;
}

// Decodes the output TensorPack of a forward pass. Rust returns one rank-two "output" TensorPack,
// with its payload aligned at byte 128.
export function outputColours(bytes, rows, channels, dtype) {
  const bf16 = dtype === "bf16", width = bf16 ? 2 : 4, count = rows * channels;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length !== 128 + count * width || view.getUint8(34) !== (bf16 ? 4 : 1) ||
      view.getBigUint64(64, true) !== BigInt(rows) || view.getBigUint64(72, true) !== BigInt(channels)) {
    throw Error("Unexpected prediction tensor shape or precision.");
  }
  if (!bf16) return i => view.getFloat32(128 + i * 4, true);
  const word = new DataView(new ArrayBuffer(4));
  return i => {
    word.setUint32(0, view.getUint16(128 + i * 2, true) << 16);
    return word.getFloat32(0);
  };
}

// The one path from forward passes to pixels, for full pictures and previews alike. `forward`
// predicts a strip and returns its output TensorPack; `between` runs between strips. Every colour
// of a row is checked before `visit(index, colours)` sees the row: a non-finite colour stops the
// picture, so it is never painted. The colours are raw, on the network's [-1, 1] scale.
export async function forwardPictures(strips, channels, dtype, forward, between, visit) {
  const colours = new Float64Array(channels);
  for (let s = 0; s < strips.length; s++) {
    if (s > 0) await between();
    const {start, rows} = strips[s];
    const colour = outputColours(await forward(strips[s]), rows, channels, dtype);
    for (let i = 0; i < rows; i++) {
      for (let c = 0; c < channels; c++) {
        colours[c] = colour(i * channels + c);
        if (!Number.isFinite(colours[c])) throw Error("The network produced a non-finite colour.");
      }
      visit(start + i, colours);
    }
  }
}

// Paints one pixel from raw colours: one channel is shown as grey.
export function paintPixel(pixels, index, colours) {
  const at = index * 4;
  for (let c = 0; c < colours.length; c++) pixels[at + c] = 127.5 * (colours[c] + 1);
  if (colours.length === 1) pixels[at + 1] = pixels[at + 2] = pixels[at];
  pixels[at + 3] = 255;
}
