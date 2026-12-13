// A comparison holds display data, never weights or executable image content.
import {MAX_GRID_PIXELS, MAX_GRID_SIDE} from "./pixels.mjs";
import {checkSettings} from "./settings.mjs";

export const maximumFileBytes = 4_000_000;

function checkGridObject(grid) {
  if (!grid || typeof grid !== "object" || Array.isArray(grid) ||
      Object.keys(grid).length !== 2 || !Object.hasOwn(grid, "width") || !Object.hasOwn(grid, "height")) {
    throw Error("Invalid saved grid dimensions.");
  }
  const {width, height} = grid;
  if (!Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width > MAX_GRID_SIDE || height > MAX_GRID_SIDE ||
      width * height > MAX_GRID_PIXELS) {
    throw Error("Invalid saved grid dimensions.");
  }
  return {width, height};
}

function encodeRgb(rgba) {
  const rgbLength = (rgba.length / 4) * 3;
  const parts = [];
  const chunk = 24_576; // divisible by 3
  for (let i = 0; i < rgba.length; i += chunk * 4) {
    let text = "";
    const end = Math.min(rgba.length, i + chunk * 4);
    for (let j = i; j < end; j += 4) {
      text += String.fromCharCode(rgba[j], rgba[j + 1], rgba[j + 2]);
    }
    parts.push(text);
  }
  const joined = parts.join("");
  if (joined.length !== rgbLength) throw Error("Invalid preview buffer.");
  return btoa(joined);
}

function decodeRgb(encoded, expectedRgbLength) {
  if (typeof encoded !== "string" || encoded.length !== 4 * Math.ceil(expectedRgbLength / 3)) {
    throw Error("Invalid saved previews.");
  }
  const raw = atob(encoded);
  if (raw.length !== expectedRgbLength) throw Error("Invalid saved preview size.");
  const pixels = expectedRgbLength / 3;
  const rgba = new Uint8ClampedArray(pixels * 4);
  for (let i = 0; i < pixels; i++) {
    rgba[4 * i] = raw.charCodeAt(3 * i);
    rgba[4 * i + 1] = raw.charCodeAt(3 * i + 1);
    rgba[4 * i + 2] = raw.charCodeAt(3 * i + 2);
    rgba[4 * i + 3] = 255;
  }
  return rgba;
}

export function writeRun(config, history, pictures, grid = {width: config.size, height: config.size}) {
  const checkedGrid = checkGridObject(grid);
  checkSettings(config, checkedGrid.width * checkedGrid.height);
  const expectedRgba = checkedGrid.width * checkedGrid.height * 4;
  if (!Array.isArray(pictures) || pictures.length !== 2 ||
      !pictures.every(p => p instanceof Uint8ClampedArray && p.length === expectedRgba)) {
    throw Error("Invalid previews for grid dimensions.");
  }
  return JSON.stringify({
    format: "photographic-memory/3",
    config,
    grid: checkedGrid,
    history,
    previews: pictures.map(encodeRgb),
  });
}

export function readRun(text) {
  if (typeof text !== "string" || text.length > maximumFileBytes) throw Error("Saved comparison is too large.");
  const doc = JSON.parse(text);
  if (!doc || doc.format !== "photographic-memory/3" ||
      Object.keys(doc).length !== 5) throw Error("Unknown saved comparison.");
  const grid = checkGridObject(doc.grid);
  checkSettings(doc.config, grid.width * grid.height);
  let last = -1;
  if (!Array.isArray(doc.history) || !doc.history.length || doc.history.length > 10001 || !doc.history.every(row => {
    if (!Array.isArray(row) || row.length !== 3 || !Number.isInteger(row[0]) || row[0] <= last || row[0] > 10000 ||
        !row.slice(1).every(x => typeof x === "number" && Number.isFinite(x) && x >= 0)) return false;
    last = row[0];
    return true;
  })) throw Error("Invalid saved error curve.");
  const rgbLength = grid.width * grid.height * 3;
  if (!Array.isArray(doc.previews) || doc.previews.length !== 2) throw Error("Invalid saved previews.");
  const pictures = doc.previews.map(s => decodeRgb(s, rgbLength));
  return {config: doc.config, grid, history: doc.history, pictures};
}
