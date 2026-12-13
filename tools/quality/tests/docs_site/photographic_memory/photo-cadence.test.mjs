import assert from "node:assert/strict";
import test from "node:test";
import {
  Cadence,
  FRAME_INTERVAL,
  LONGEST_TRAINING,
  PICTURE_INTERVAL,
  TRAINING_SHARE,
  cheapFull,
  previewRows,
  previewStride,
  trainAndDraw,
} from "../../../../docs-site/assets/photographic-memory/cadence.mjs";

// Runs the training loop on a simulated clock: each batch costs `batchCost` milliseconds, a full
// picture `fullCost` and a preview a stride-squared fraction of it. A pause arrives at `pauseAt`.
async function simulate({fullCost, batchCost = 4, batches = Infinity, pauseAt = 120000}) {
  let now = 0, steps = 0, pending = batches, fullStep = 0, training = 0, drawing = 0;
  const cadence = new Cadence();
  cadence.drew("full", fullCost);
  const events = [], scores = [];
  const full = async () => {
    now += fullCost;
    drawing += fullCost;
    fullStep = steps;
    scores.push(steps);
    events.push({kind: "full", steps, at: now});
  };
  await trainAndDraw({
    cadence,
    clock: () => now,
    more: () => pending > 0 && now < pauseAt,
    trainOne: async () => {
      now += batchCost;
      training += batchCost;
      steps++;
      pending--;
    },
    full,
    preview: async stride => {
      const cost = fullCost / stride ** 2;
      now += cost;
      drawing += cost;
      events.push({kind: "preview", steps, at: now, stride, stamp: fullStep});
    },
    yieldControl: async () => {},
  });
  // The worker closes every run on a full picture.
  if (fullStep !== steps) await full();
  return {events, scores, steps, share: training / (training + drawing)};
}

test("should keep drawing a cheap full picture exactly as before", async () => {
  // The starter pattern: a full picture costs well under the longest training stretch.
  assert.ok(cheapFull(80));
  const cadence = new Cadence();
  for (const cost of [0, 20, 80, 400]) {
    cadence.drew("full", cost);
    assert.equal(cadence.next(), "full");
    // The stretch the worker has always used for a full picture of this cost.
    const before = Math.min(LONGEST_TRAINING, Math.max(FRAME_INTERVAL, cost * TRAINING_SHARE / (1 - TRAINING_SHARE)));
    assert.equal(cadence.trainingTime(), before);
  }
  const {events} = await simulate({fullCost: 80, pauseAt: 20000});
  assert.ok(events.length > 50);
  assert.ok(events.every(event => event.kind === "full"));
});

test("should show previews between full pictures of a large grid and keep two thirds training", async () => {
  const fullCost = 2500;
  assert.equal(cheapFull(fullCost), false);
  const {events, share} = await simulate({fullCost});
  const fulls = events.filter(event => event.kind === "full");
  const previews = events.filter(event => event.kind === "preview");
  assert.ok(fulls.length >= 3, String(fulls.length));
  assert.ok(previews.length > 5 * fulls.length, previews.length + " previews, " + fulls.length + " full");
  assert.ok(Math.abs(share - TRAINING_SHARE) < 0.04, "training share " + share.toFixed(3));
  // A picture, full or preview, appears about once a picture interval.
  const gaps = events.slice(1).map((event, index) => event.at - events[index].at).sort((a, b) => a - b);
  const median = gaps[gaps.length >> 1];
  assert.ok(median > 0.8 * PICTURE_INTERVAL && median < 1.3 * PICTURE_INTERVAL, "median gap " + median);
  assert.ok(previews.every(event => event.stride === previewStride(fullCost)));
});

test("should take scores from full pictures only and stamp previews with the last full step", async () => {
  const {events, scores} = await simulate({fullCost: 3000, pauseAt: 60000});
  const fullSteps = events.filter(event => event.kind === "full").map(event => event.steps);
  assert.deepEqual(scores, fullSteps);
  let lastFull = 0;
  for (const event of events) {
    if (event.kind === "full") lastFull = event.steps;
    else assert.equal(event.stamp, lastFull);
  }
});

test("should end on a full picture when training pauses or the run ends", async () => {
  for (const options of [{fullCost: 2500, pauseAt: 7500}, {fullCost: 2500, batches: 900}, {fullCost: 80, batches: 37}]) {
    const {events, steps} = await simulate(options);
    assert.deepEqual(events.at(-1).kind, "full");
    assert.equal(events.at(-1).steps, steps);
  }
});

test("should preview the picture's own rows at a regular stride", () => {
  const {rows, width, height} = previewRows(10, 7, 3);
  assert.deepEqual([width, height], [4, 3]);
  assert.deepEqual([...rows], [0, 3, 6, 9, 30, 33, 36, 39, 60, 63, 66, 69]);
  assert.equal(previewStride(100), 2);
  assert.equal(previewStride(2500), 4);
});
