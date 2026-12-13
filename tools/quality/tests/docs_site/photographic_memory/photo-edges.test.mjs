import assert from "node:assert/strict";
import test from "node:test";
import {edgesRecovered, errorMap} from "../../../../docs-site/assets/photographic-memory/edges.mjs";
import {fitGridDimensions} from "../../../../docs-site/assets/photographic-memory/pixels.mjs";

const rgba = values => Uint8ClampedArray.from(values);

// A 3 x 3 known answer. At the one interior pixel the target's Sobel components, divided by 8,
// are (10, 0, 0, 20, 5, 10), of length 25; the difference is (-2, 3, 0, -4, 0, -3), of length
// sqrt(38). So the picture recovers 1 - sqrt(38) / 25 of the target's edges.
const target = rgba([
  20, 30, 100, 255, 30, 30, 105, 255, 40, 30, 110, 255,
  20, 50, 110, 255, 30, 50, 115, 255, 40, 50, 120, 255,
  20, 70, 120, 255, 30, 70, 125, 255, 40, 70, 130, 255,
]);
const picture = rgba([
  20, 30, 100, 255, 28, 30, 105, 255, 36, 30, 110, 255,
  23, 46, 107, 255, 31, 46, 112, 255, 39, 46, 117, 255,
  26, 62, 114, 255, 34, 62, 119, 255, 42, 62, 124, 255,
]);

test("should recover the known share of a target's edges", () => {
  assert.ok(Math.abs(edgesRecovered(target, picture, 3, 3) - (1 - Math.sqrt(38) / 25)) < 1e-12);
  assert.equal(edgesRecovered(target, target, 3, 3), 1);
});

test("should give no score for an edgeless target and never go below zero", () => {
  const flat = new Uint8ClampedArray(4 * 16).fill(128);
  const ramp = Uint8ClampedArray.from({length: 64}, (_, i) => i * 4);
  assert.equal(edgesRecovered(flat, ramp, 4, 4), null);
  // A picture with far stronger edges than the target misses by more than the target holds.
  const harsh = Uint8ClampedArray.from({length: 36}, (_, i) => (i % 4 === 3 ? 255 : (i >> 2) % 2 ? 255 : 0));
  assert.equal(edgesRecovered(target, harsh, 3, 3), 0);
});

test("should score one grey channel as its three equal colour channels", () => {
  const grey = values => values.map((value, i) => (i % 4 === 3 ? 255 : values[i - i % 4]));
  const greyTarget = grey(target), greyPicture = grey(picture);
  assert.ok(Math.abs(edgesRecovered(greyTarget, greyPicture, 3, 3, 1) - edgesRecovered(greyTarget, greyPicture, 3, 3, 3)) < 1e-12);
});

test("should refuse pictures of different sizes", () => {
  assert.throws(() => edgesRecovered(target, picture.slice(0, 32), 3, 3), /same size/);
  assert.throws(() => errorMap(target, picture, 3, 4, 3, new Uint8ClampedArray(768)), /same size/);
});

test("should map no error to the dark end of the scale and the largest error to the bright end", () => {
  const scale = Uint8ClampedArray.from({length: 768}, (_, i) => Math.floor(i / 3));
  const black = rgba([0, 0, 0, 255]), white = rgba([255, 255, 255, 255]);
  assert.deepEqual([...errorMap(black, black, 1, 1, 3, scale)], [0, 0, 0, 255]);
  assert.deepEqual([...errorMap(black, white, 1, 1, 3, scale)], [255, 255, 255, 255]);
  const half = errorMap(black, rgba([64, 64, 64, 255]), 1, 1, 3, scale)[0];
  assert.ok(half > 64 && half < 255, "small errors are lifted: " + half);
});

test("should shrink a photo to about the grid side squared and keep its shape", () => {
  for (const [width, height, expected] of [[500, 500, [96, 96]], [500, 348, [115, 80]], [960, 623, [119, 77]]]) {
    const fitted = fitGridDimensions(width, height, 96 ** 2);
    assert.deepEqual([fitted.width, fitted.height], expected);
  }
  const wide = fitGridDimensions(960, 320, 96 ** 2);
  assert.ok(wide.width * wide.height <= 96 ** 2 && Math.abs(wide.width / wide.height - 3) < 0.05);
  assert.deepEqual([fitGridDimensions(80, 60, 96 ** 2).width, fitGridDimensions(80, 60, 96 ** 2).reduced], [80, false]);
  assert.equal(fitGridDimensions(2000, 2000, 512 ** 2).width, 512);
});
