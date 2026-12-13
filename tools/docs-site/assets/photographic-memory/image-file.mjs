// Inspect local compressed bytes before letting the browser allocate a decoded bitmap.
import {MAX_GRID_PIXELS, MAX_GRID_SIDE, fitGridDimensions} from "./pixels.mjs";

export const maxFileBytes = 25_000_000;
const maxSide = 8192;
const maxPixels = 16_777_216;
const pngSignature = [137, 80, 78, 71, 13, 10, 26, 10];

function pngDimensions(view) {
  let offset = 8;
  let dimensions;
  while (offset + 12 <= view.byteLength) {
    const size = view.getUint32(offset);
    const name = view.getUint32(offset + 4);
    if (size > view.byteLength - offset - 12) break;
    if (name === 0x49484452) { // IHDR
      if (offset !== 8 || size !== 13) break;
      dimensions = [view.getUint32(offset + 8), view.getUint32(offset + 12)];
    } else if (!dimensions) break;
    else if ([0x6163544c, 0x6663544c, 0x66644154].includes(name)) {
      throw new Error('Choose a still PNG, not an animated PNG.');
    } else if (name === 0x49454e44 && size === 0 && offset + 12 === view.byteLength) {
      return dimensions;
    }
    offset += 12 + size;
  }
  throw new Error('The PNG has an invalid or incomplete chunk header.');
}

function jpegDimensions(view) {
  let offset = 2;
  while (offset + 4 <= view.byteLength && view.getUint8(offset++) === 0xff) {
    while (offset < view.byteLength && view.getUint8(offset) === 0xff) offset++;
    if (offset + 3 > view.byteLength) break;
    const marker = view.getUint8(offset++);
    const size = view.getUint16(offset);
    if (size < 2 || size > view.byteLength - offset || marker === 0xda || marker === 0xd9) break;
    if ([0xc0, 0xc1, 0xc2].includes(marker)) {
      if (size < 11 || size !== 8 + 3 * view.getUint8(offset + 7)) break;
      return [view.getUint16(offset + 5), view.getUint16(offset + 3)];
    }
    offset += size;
  }
  throw new Error('The JPEG is missing a supported frame header.');
}

function checkDimensions(width, height) {
  if (!width || !height || width > maxSide || height > maxSide || width * height > maxPixels) {
    throw new Error('Choose a photo up to 8192 pixels per side and 16,777,216 pixels in total.');
  }
}

export async function readPhoto(file, maxGridPixels = MAX_GRID_PIXELS, maxGridSide = MAX_GRID_SIDE) {
  if (!Number.isSafeInteger(maxGridPixels) || maxGridPixels < 1 || maxGridPixels > MAX_GRID_PIXELS ||
      !Number.isSafeInteger(maxGridSide) || maxGridSide < 1 || maxGridSide > MAX_GRID_SIDE) {
    throw new Error('The output grid limit must stay within 1,024 pixels per side and 262,144 pixels.');
  }
  if (!(file instanceof Blob) || !file.size || file.size > maxFileBytes) {
    throw new Error('Choose a nonempty local PNG or JPEG file no larger than 25 MB.');
  }
  const view = new DataView(await file.arrayBuffer());
  const isPng = view.byteLength >= 8 && pngSignature.every((byte, i) => view.getUint8(i) === byte);
  const isJpeg = view.byteLength >= 2 && view.getUint16(0) === 0xffd8;
  if (!isPng && !isJpeg) throw new Error('Choose a still PNG or JPEG photo.');
  const dimensions = isPng ? pngDimensions(view) : jpegDimensions(view);
  checkDimensions(...dimensions);
  const picture = await createImageBitmap(new Blob([view], {type: isPng ? 'image/png' : 'image/jpeg'}));
  try {
    // EXIF orientation can swap the two axes; preserve the decoded native orientation and aspect ratio.
    const [w, h] = dimensions;
    if (!(picture.width === w && picture.height === h || picture.width === h && picture.height === w)) {
      throw new Error('The decoded photo dimensions differ from its header.');
    }
    const fitted = fitGridDimensions(picture.width, picture.height, maxGridPixels, maxGridSide);
    const context = new OffscreenCanvas(fitted.width, fitted.height).getContext('2d', {alpha: false});
    if (!context) throw new Error('This browser cannot draw the selected photo.');
    context.fillStyle = '#fff';
    context.fillRect(0, 0, fitted.width, fitted.height);
    context.drawImage(picture, 0, 0, picture.width, picture.height, 0, 0, fitted.width, fitted.height);
    const rgba = context.getImageData(0, 0, fitted.width, fitted.height).data;
    return {...fitted, rgba};
  } finally {
    picture.close();
  }
}
