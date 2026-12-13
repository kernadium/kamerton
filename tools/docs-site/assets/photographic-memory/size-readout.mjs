// Honest byte-size and displayed-RGB PSNR comparison beside raw RGB, PNG, and decoded JPEG.
const JPEG_QUALITIES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98];
export const JPEG_MATCH_TOLERANCE_DB = 1.0;

export function rawRgbBytes(width, height) {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1) {
    throw Error("Invalid image dimensions for raw byte count.");
  }
  return width * height * 3;
}

export function weightPayloadBytes(parameterCount, dtype) {
  if (!Number.isSafeInteger(parameterCount) || parameterCount < 1) {
    throw Error("Invalid parameter count.");
  }
  if (dtype !== "fp32" && dtype !== "bf16") {
    throw Error("Unsupported weight payload dtype.");
  }
  return parameterCount * (dtype === "bf16" ? 2 : 4);
}

export function displayedRgbPsnr(targetRgba, candidateRgba) {
  if (!(targetRgba instanceof Uint8ClampedArray) || !(candidateRgba instanceof Uint8ClampedArray) ||
      targetRgba.length !== candidateRgba.length || targetRgba.length === 0 || targetRgba.length % 4 !== 0) {
    throw Error("Displayed RGB buffers must have equal non-empty RGBA extents.");
  }
  const pixels = targetRgba.length / 4;
  let sumSq = 0;
  for (let i = 0; i < targetRgba.length; i += 4) {
    const dr = targetRgba[i] - candidateRgba[i];
    const dg = targetRgba[i + 1] - candidateRgba[i + 1];
    const db = targetRgba[i + 2] - candidateRgba[i + 2];
    sumSq += dr * dr + dg * dg + db * db;
  }
  const mse255 = sumSq / (pixels * 3);
  return {
    mse255,
    psnrDb: mse255 === 0 ? Infinity : 10 * Math.log10((255 * 255) / mse255),
  };
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  const exact = Math.round(bytes).toLocaleString("en-US") + " B";
  if (bytes < 1024) return exact;
  const kib = bytes / 1024;
  const human = kib < 1024 ? kib.toFixed(1) + " KiB" : (kib / 1024).toFixed(2) + " MiB";
  return human + " (" + exact + ")";
}

export function formatPsnr(psnrDb) {
  if (psnrDb === Infinity) return "∞ dB (exact)";
  if (!Number.isFinite(psnrDb)) return "—";
  return psnrDb.toFixed(2) + " dB";
}

export function closestJpegMatch(targetPsnrDb, ladder, toleranceDb = JPEG_MATCH_TOLERANCE_DB) {
  if (!Array.isArray(ladder) || ladder.length === 0) return null;
  let best = ladder[0];
  let bestGap = Math.abs(best.psnrDb - targetPsnrDb);
  for (let i = 1; i < ladder.length; i++) {
    const candidate = ladder[i];
    const gap = Math.abs(candidate.psnrDb - targetPsnrDb);
    if (gap < bestGap || (gap === bestGap && candidate.bytes < best.bytes)) {
      best = candidate;
      bestGap = gap;
    }
  }
  const signedDelta = best.psnrDb - targetPsnrDb;
  const unmatched = !Number.isFinite(bestGap) || bestGap > toleranceDb;
  let note;
  if (!unmatched) {
    note = "q=" + Math.round(best.quality * 100) + " (" + (signedDelta >= 0 ? "+" : "") +
      signedDelta.toFixed(2) + " dB vs network)";
  } else if (signedDelta > 0) {
    note = "Closest browser JPEG (q=" + Math.round(best.quality * 100) + ") is " +
      Math.abs(signedDelta).toFixed(2) + " dB higher than the network";
  } else {
    note = "Closest browser JPEG (q=" + Math.round(best.quality * 100) + ") is " +
      Math.abs(signedDelta).toFixed(2) + " dB lower than the network";
  }
  return {entry: best, deltaDb: signedDelta, unmatched, note};
}

export async function measureImageEncodings(targetRgba, width, height) {
  if (typeof OffscreenCanvas !== "function" || typeof createImageBitmap !== "function") {
    return {pngBytes: null, jpegs: []};
  }
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d", {alpha: false});
  if (!ctx) return {pngBytes: null, jpegs: []};
  ctx.putImageData(new ImageData(new Uint8ClampedArray(targetRgba), width, height), 0, 0);
  const pngBlob = await canvas.convertToBlob({type: "image/png"});
  const decodeCanvas = new OffscreenCanvas(width, height);
  const decodeCtx = decodeCanvas.getContext("2d", {alpha: false});
  const jpegs = [];
  const seen = new Set();
  for (const quality of JPEG_QUALITIES) {
    const blob = await canvas.convertToBlob({type: "image/jpeg", quality});
    if (!blob || blob.type !== "image/jpeg") continue;
    const bitmap = await createImageBitmap(blob);
    let decoded;
    try {
      decodeCtx.drawImage(bitmap, 0, 0, width, height);
      decoded = decodeCtx.getImageData(0, 0, width, height).data;
    } finally {
      bitmap.close();
    }
    const {psnrDb} = displayedRgbPsnr(targetRgba, decoded);
    const key = blob.size + ":" + (Number.isFinite(psnrDb) ? psnrDb.toFixed(3) : "inf");
    if (!seen.has(key)) {
      seen.add(key);
      jpegs.push({quality, bytes: blob.size, psnrDb});
    }
  }
  jpegs.sort((a, b) => a.psnrDb - b.psnrDb || a.bytes - b.bytes);
  return {pngBytes: pngBlob ? pngBlob.size : null, jpegs};
}

export function buildSizeComparison({
  width,
  height,
  dtype,
  optimizer,
  plainParams,
  wavesParams,
  targetRgba,
  plainRgba,
  wavesRgba,
  encodings,
}) {
  const dtypeLabel = dtype.toUpperCase();
  const bytesPerParam = dtype === "bf16" ? 2 : 4;
  const rawBytes = rawRgbBytes(width, height);
  const plainPsnr = displayedRgbPsnr(targetRgba, plainRgba).psnrDb;
  const wavesPsnr = displayedRgbPsnr(targetRgba, wavesRgba).psnrDb;
  const plainBytes = weightPayloadBytes(plainParams, dtype);
  const wavesBytes = weightPayloadBytes(wavesParams, dtype);
  const plainJpeg = closestJpegMatch(plainPsnr, encodings?.jpegs ?? []);
  const wavesJpeg = closestJpegMatch(wavesPsnr, encodings?.jpegs ?? []);
  const hybridSuffix = optimizer === "hybrid_blockwise_adamw8bit"
    ? "; 8-bit optimizer state excluded from weight payload"
    : "";

  const rows = [
    {
      label: "Raw uncompressed RGB",
      bytes: rawBytes,
      psnrDb: Infinity,
      note: width + " × " + height + " × 3 bytes (24-bit RGB)",
      unmatched: false,
    },
    {
      label: "Browser PNG (lossless)",
      bytes: encodings?.pngBytes ?? null,
      psnrDb: Infinity,
      note: encodings?.pngBytes != null ? "Measured on the resized target grid" : "PNG measurement unavailable",
      unmatched: false,
    },
    {
      label: "Plain network weights (" + dtypeLabel + ")",
      bytes: plainBytes,
      psnrDb: plainPsnr,
      note: plainParams.toLocaleString("en-US") + " params × " + bytesPerParam +
        " B payload only (excludes model/decoder)" + hybridSuffix,
      unmatched: false,
    },
    {
      label: "Closest decoded JPEG to Plain",
      bytes: plainJpeg ? plainJpeg.entry.bytes : null,
      psnrDb: plainJpeg ? plainJpeg.entry.psnrDb : NaN,
      note: plainJpeg ? plainJpeg.note : "JPEG measurement unavailable",
      unmatched: plainJpeg ? plainJpeg.unmatched : false,
    },
    {
      label: "Waves network weights (" + dtypeLabel + ")",
      bytes: wavesBytes,
      psnrDb: wavesPsnr,
      note: wavesParams.toLocaleString("en-US") + " params × " + bytesPerParam +
        " B payload only (excludes model/wave recipe/decoder)" + hybridSuffix,
      unmatched: false,
    },
    {
      label: "Closest decoded JPEG to Waves",
      bytes: wavesJpeg ? wavesJpeg.entry.bytes : null,
      psnrDb: wavesJpeg ? wavesJpeg.entry.psnrDb : NaN,
      note: wavesJpeg ? wavesJpeg.note : "JPEG measurement unavailable",
      unmatched: wavesJpeg ? wavesJpeg.unmatched : false,
    },
  ];
  return {rawBytes, plainPsnr, wavesPsnr, plainBytes, wavesBytes, plainJpeg, wavesJpeg, rows};
}
