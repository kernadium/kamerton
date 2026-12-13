// How well a network's full picture keeps the target's edges, and a map of where it misses.
// Both compare two RGBA grids of the same training size and read only the colour channels.

function checkGrids(target, picture, width, height, channels) {
  if (![width, height].every(n => Number.isSafeInteger(n) && n > 0) || ![1, 3].includes(channels) ||
      ![target, picture].every(p => p instanceof Uint8ClampedArray && p.length === 4 * width * height)) {
    throw Error("Expected two RGBA pictures of the same size.");
  }
}

// The share of the target's edge strength a picture reproduces. At each interior pixel, the Sobel
// gradients across and down of every colour channel form one vector; the distance between the
// picture's and the target's vectors, summed over the picture and divided by the summed length of
// the target's vectors, is the edge error. The result is 1 minus that error, never below 0, or
// null when the target has no edges to recover.
export function edgesRecovered(target, picture, width, height, channels = 3) {
  checkGrids(target, picture, width, height, channels);
  const row = 4 * width;
  let error = 0, strength = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      let missed = 0, edge = 0;
      for (let c = 0; c < channels; c++) {
        const i = y * row + 4 * x + c;
        const tx = target[i - row + 4] - target[i - row - 4] + 2 * (target[i + 4] - target[i - 4]) +
          target[i + row + 4] - target[i + row - 4];
        const ty = target[i + row - 4] - target[i - row - 4] + 2 * (target[i + row] - target[i - row]) +
          target[i + row + 4] - target[i - row + 4];
        const px = picture[i - row + 4] - picture[i - row - 4] + 2 * (picture[i + 4] - picture[i - 4]) +
          picture[i + row + 4] - picture[i + row - 4];
        const py = picture[i + row - 4] - picture[i - row - 4] + 2 * (picture[i + row] - picture[i - row]) +
          picture[i + row + 4] - picture[i - row + 4];
        missed += (px - tx) ** 2 + (py - ty) ** 2;
        edge += tx * tx + ty * ty;
      }
      error += Math.sqrt(missed);
      strength += Math.sqrt(edge);
    }
  }
  return strength > 0 ? Math.max(0, 1 - error / strength) : null;
}

// Each pixel's colour distance to the target as a share of the largest possible distance, shown
// through `scale` (256 RGB triples from dark to bright). The square root lifts small errors so
// they stay visible; the same scale serves both networks, so their maps compare directly.
export function errorMap(target, picture, width, height, channels, scale) {
  checkGrids(target, picture, width, height, channels);
  const map = new Uint8ClampedArray(4 * width * height);
  for (let i = 0; i < width * height; i++) {
    let squared = 0;
    for (let c = 0; c < channels; c++) squared += ((picture[4 * i + c] - target[4 * i + c]) / 255) ** 2;
    const level = Math.round(255 * Math.sqrt(Math.sqrt(squared / channels)));
    map.set(scale.subarray(3 * level, 3 * level + 3), 4 * i);
    map[4 * i + 3] = 255;
  }
  return map;
}
