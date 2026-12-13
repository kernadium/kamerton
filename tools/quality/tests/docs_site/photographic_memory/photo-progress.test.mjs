import assert from "node:assert/strict";
import test from "node:test";
import {
  GAIN_SPAN,
  LARGEST_PLOTTED,
  LEVEL_GAIN,
  LEVEL_WINDOW,
  RESUME_GAIN,
  SMALLEST_PLOTTED,
  errorRange,
  errorTicks,
  plotRange,
  recentGain,
  roundUp,
  stepTicks,
  trendOf,
} from "../../../../docs-site/assets/photographic-memory/progress.mjs";

// Rows of [batch, plain, waves] every `every` batches, with the error of each column from `error`.
function rows(last, error, every = 10) {
  const out = [];
  for (let step = 0; step <= last; step += every) out.push([step, error(step, 0), error(step, 1)]);
  return out;
}

// The error falls by `gain` per GAIN_SPAN batches (a negative gain makes it rise).
const falling = gain => step => (1 - gain) ** (step / GAIN_SPAN);

// Replays a history frame by frame, as the page does, and returns the last trend of a column.
function replay(history, column) {
  let trend;
  for (let end = 1; end <= history.length; end++) trend = trendOf(history.slice(0, end), column, trend);
  return trend;
}

test("should measure the recent gain per span from the logarithm of the error", () => {
  const history = rows(600, falling(0.05));
  assert.ok(Math.abs(recentGain(history, 1) - 0.05) < 1e-9);
  assert.equal(recentGain(rows(LEVEL_WINDOW - 10, falling(0.05)), 1), null);
});

test("should tell a falling, a flat and a rising error apart", () => {
  const history = rows(600, (step, arm) => arm ? falling(0.05)(step) : 0.2);
  assert.deepEqual(replay(history, 2), {state: "improving", since: null});
  assert.equal(replay(history, 1).state, "levelled");
  // An error that doubles every 50 batches is getting worse, not levelling off.
  const rising = rows(400, step => 0.01 * 2 ** (step / 50));
  assert.ok(recentGain(rising, 1) < -1);
  assert.equal(replay(rising, 1).state, "worse");
  assert.equal(trendOf(rising.slice(0, 5), 1).state, "worse");
});

test("should keep a trend until the error clearly moves the other way", () => {
  const slow = rows(600, falling((LEVEL_GAIN + RESUME_GAIN) / 2));
  // Between the two thresholds the earlier verdict stands, in either direction.
  assert.deepEqual(trendOf(slow, 1, {state: "levelled", since: 400}), {state: "levelled", since: 400});
  assert.deepEqual(trendOf(slow, 1, {state: "improving", since: null}), {state: "improving", since: null});
  const resumed = rows(900, step => step < 600 ? 0.2 : 0.2 * falling(0.1)(step - 600));
  assert.equal(trendOf(resumed, 1, {state: "levelled", since: 500}).state, "improving");
  const easing = rows(600, falling(-0.015));
  assert.equal(trendOf(easing, 1, {state: "worse", since: 300}).since, 300);
  assert.equal(trendOf(easing, 1, {state: "levelled", since: 300}).state, "levelled");
});

test("should treat noise around a plateau as levelled off", () => {
  const noisy = rows(800, step => 0.2 * (1 + 0.02 * Math.sin(step * 1.7)));
  assert.equal(replay(noisy, 1).state, "levelled");
});

// Every error a saved run may hold must give a finite axis with a short, finite list of ticks.
function assertDrawable([low, high]) {
  assert.ok(Number.isFinite(low) && Number.isFinite(high) && low > 0 && high > low, [low, high].join(" "));
  assert.ok(low >= SMALLEST_PLOTTED && high <= LARGEST_PLOTTED * 10);
  const ticks = errorTicks(low, high);
  assert.ok(ticks.length >= 1 && ticks.length <= 40, String(ticks.length));
  assert.ok(ticks.every(Number.isFinite));
}

test("should keep the error axis finite for every error a saved run accepts", () => {
  for (const history of [
    [[0, 0, 0], [10, 0, 0]],
    [[0, Number.MIN_VALUE, Number.MIN_VALUE]],
    [[0, Number.MAX_VALUE, Number.MAX_VALUE]],
    [[0, 0, Number.MIN_VALUE], [10, 1, Number.MAX_VALUE], [20, 0.25, 3e-7]],
  ]) assertDrawable(plotRange(history));
  assertDrawable(errorRange(Number.MIN_VALUE, Number.MAX_VALUE));
  assert.deepEqual(errorTicks(0, 1), []);
  assert.deepEqual(errorTicks(1, Infinity), []);
});

test("should end the batch axis for any last batch", () => {
  for (const last of [0, 1, 7, 10000, Number.MAX_VALUE, Infinity]) {
    const ticks = stepTicks(last);
    assert.ok(ticks.length >= 1 && ticks.length <= 40 && ticks.every(Number.isFinite), String(last));
  }
});

test("should round batch counts up to 1, 2 or 5 times a power of ten", () => {
  assert.deepEqual([1, 3, 120, 201, 999, 5000].map(roundUp), [1, 5, 200, 500, 1000, 5000]);
});
