// When the worker trains and when it draws. A full picture predicts every pixel of both networks;
// a preview predicts a regular subset of the same pixels. Scores come only from full pictures.

// Training aims for this share of the time.
export const TRAINING_SHARE = 2 / 3;
// The shortest training stretch between two pictures, in milliseconds.
export const FRAME_INTERVAL = 100;
// The longest training stretch before a full picture whose cost is small, in milliseconds.
export const LONGEST_TRAINING = 1000;
// Aim for a new picture, full or preview, about this often, in milliseconds.
export const PICTURE_INTERVAL = 1000;
// A preview aims to cost at most this share of a picture interval. The rest of each interval is
// training, and what training exceeds twice the preview pays, in time, for the next full picture.
export const PREVIEW_SHARE = 2 / 9;

// The training that keeps the training share against `drawing` milliseconds of drawing.
const trainingFor = drawing => drawing * TRAINING_SHARE / (1 - TRAINING_SHARE);

// A full picture is cheap when training twice as long as it costs fits in the longest stretch;
// cheap pictures are always drawn in full.
export function cheapFull(fullCost) {
  return trainingFor(fullCost) <= LONGEST_TRAINING;
}

// Preview every stride-th pixel across and down, so a preview costs about a stride-squared
// fraction of a full picture and stays within the preview share.
export function previewStride(fullCost) {
  return Math.max(2, Math.ceil(Math.sqrt(fullCost / (PICTURE_INTERVAL * PREVIEW_SHARE))));
}

// The picture's own pixel rows at a regular stride: rows and columns 0, stride, 2 * stride, ...
export function previewRows(width, height, stride) {
  const columns = Math.ceil(width / stride), lines = Math.ceil(height / stride);
  const rows = new Uint32Array(columns * lines);
  for (let y = 0; y < lines; y++) {
    for (let x = 0; x < columns; x++) rows[y * columns + x] = y * stride * width + x * stride;
  }
  return {rows, width: columns, height: lines};
}

export class Cadence {
  fullCost = 0;
  previewCost = 0;
  trained = 0;
  drawn = 0;

  // Milliseconds to train before the next picture.
  trainingTime() {
    if (cheapFull(this.fullCost)) {
      return Math.min(LONGEST_TRAINING, Math.max(FRAME_INTERVAL, trainingFor(this.fullCost)));
    }
    return Math.max(FRAME_INTERVAL, PICTURE_INTERVAL - this.previewCost);
  }

  // "full" once the training since the last full picture covers its share of the drawing so far
  // and of the next full picture; "preview" otherwise.
  next() {
    if (cheapFull(this.fullCost)) return "full";
    return this.trained >= trainingFor(this.drawn + this.fullCost) ? "full" : "preview";
  }

  stride() {
    return previewStride(this.fullCost);
  }

  trainedFor(milliseconds) {
    this.trained += milliseconds;
  }

  drew(kind, milliseconds) {
    if (kind === "full") {
      this.fullCost = milliseconds;
      this.trained = 0;
      this.drawn = 0;
    } else {
      this.previewCost = milliseconds;
      this.drawn += milliseconds;
    }
  }
}

// Trains one batch at a time while `more()` holds, drawing a full picture or a preview whenever
// a training stretch ends and more batches remain. The caller draws the closing full picture.
export async function trainAndDraw({cadence, clock, more, trainOne, full, preview, yieldControl}) {
  let started = clock();
  while (more()) {
    await trainOne();
    const trained = clock() - started;
    if (more() && trained >= cadence.trainingTime()) {
      cadence.trainedFor(trained);
      const kind = cadence.next(), drawing = clock();
      await (kind === "full" ? full() : preview(cadence.stride()));
      cadence.drew(kind, clock() - drawing);
      started = clock();
    }
    await yieldControl();
  }
  cadence.trainedFor(clock() - started);
}
