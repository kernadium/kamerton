import assert from 'node:assert/strict';
import test from 'node:test';
import {readPhoto} from '../../../../docs-site/assets/photographic-memory/image-file.mjs';
import {commons, patterns, patternPixels, thumbnailBlob, wirePicker} from '../../../../docs-site/assets/photographic-memory/picture-sources.mjs';

test('should offer attributed fixed-width Commons thumbnails and distinct offline patterns', () => {
  const ids = [...patterns, ...commons].map(item => item.id);
  assert.equal(new Set(ids).size, ids.length);
  for (const group of ['Portrait', 'Cityscape', 'Mountain vista', 'Painting', 'Modern art']) {
    assert.ok(commons.some(item => item.group === group), group);
  }
  for (const item of commons) {
    assert.ok(item.title && item.author);
    assert.match(item.licenceLine, /^\{\{[^{}]+\}\}$/, item.id + ' records its licence template');
    assert.match(item.licence, /^(Public domain|CC0|CC BY(?:-SA)? [\d.]+)$/);
    const thumbnail = new URL(item.thumbnail), file = new URL(item.filePage);
    assert.equal(thumbnail.origin, 'https://upload.wikimedia.org');
    assert.match(thumbnail.pathname, /^\/wikipedia\/commons\/thumb\/.*\/\d+px-.+\.(jpe?g|png)$/i);
    assert.equal(file.origin, 'https://commons.wikimedia.org');
    assert.match(file.pathname, /^\/wiki\/File:/);
  }
});

test('should request every Commons thumbnail at 500 or 960 pixels wide, of its own file page', () => {
  for (const item of commons) {
    const thumbnail = decodeURIComponent(new URL(item.thumbnail).pathname);
    const name = decodeURIComponent(new URL(item.filePage).pathname).replace('/wiki/File:', '');
    const found = thumbnail.match(/\/(\d+)px-([^/]+)$/);
    assert.ok(found, item.id);
    assert.ok(['500', '960'].includes(found[1]), item.id + ' requests ' + found[1] + ' px');
    assert.equal(found[2], name, item.id);
    assert.equal(thumbnail.split('/').at(-2), name, item.id);
  }
  const signatures = patterns.map(({id, note}) => {
    assert.ok(note.length);
    return Buffer.from(patternPixels(id, 32, 32)).toString('base64');
  });
  assert.equal(new Set(signatures).size, patterns.length);
});

test('should start no network worker until a Commons choice is explicitly loaded', t => {
  t.mock.method(globalThis, 'fetch', () => assert.fail('unexpected fetch'));
  t.after(() => { delete globalThis.document; });
  globalThis.document = {createElement: () => ({})};
  const button = {}, select = {append() {}, value: 'rings'}, requested = [], chosen = [];
  wirePicker(select, button, item => chosen.push(item.id), assert.fail, assert.fail,
    () => ({postMessage(id) { requested.push(id); }, terminate() {}}));
  button.onclick();
  select.value = commons[0].id;
  assert.deepEqual(chosen, ['rings']);
  assert.deepEqual(requested, []);
  button.onclick();
  assert.deepEqual(requested, [commons[0].id]);
});

test('should reject an unlisted source before fetching and remote malformed bytes before decoding', async () => {
  await assert.rejects(thumbnailBlob('https://not-in-the-catalogue.invalid', assert.fail), /Unknown/);
  const blob = await thumbnailBlob(commons[0].id, async (url, options) => {
    assert.equal(url, commons[0].thumbnail);
    assert.equal(options.redirect, 'error');
    assert.equal(options.credentials, 'omit');
    assert.equal(options.referrerPolicy, 'no-referrer');
    return new Response('not a picture', {headers: {'Content-Type': 'image/jpeg'}});
  });
  await assert.rejects(readPhoto(blob), /still PNG or JPEG/);
});

function chunk(name, data) {
  const bytes = Buffer.alloc(data.length + 12);
  bytes.writeUInt32BE(data.length);
  bytes.write(name, 4);
  data.copy(bytes, 8);
  return bytes;
}

// Only the header is relevant to these pre-decode checks; the decoder is not invoked.
function png(width, height, extras = []) {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width);
  header.writeUInt32BE(height, 4);
  return new Blob([Buffer.from('89504e470d0a1a0a', 'hex'), chunk('IHDR', header),
    ...extras, chunk('IEND', Buffer.alloc(0))]);
}

function jpeg(width, height, frame = 0xc2) {
  return new Blob([Uint8Array.from([255,216,255,224,0,4,1,2,255,frame,0,11,8,
    height >> 8,height & 255,width >> 8,width & 255,1,1,17,0,255,217])]);
}

test('should refuse bytes outside the decoder budget before opening any bitmap', async () => {
  for (const bytes of [null, new Blob(), new Blob([new Uint8Array(25_000_001)])]) {
    await assert.rejects(readPhoto(bytes), /nonempty local PNG or JPEG file no larger than 25 MB/);
  }
  for (const [maxPx, maxSide] of [[0, 1024], [262_145, 1024], [100, 1025], [12.5, 64]]) {
    await assert.rejects(readPhoto(png(1, 1), maxPx, maxSide), /1,024 pixels per side and 262,144 pixels/);
  }
  await assert.rejects(readPhoto(new Blob(['not a picture'], {type:'image/png'})), /still PNG or JPEG/);
  for (const file of [png(1, 8193), png(4097, 4096), jpeg(8193, 1), jpeg(0, 20)]) {
    await assert.rejects(readPhoto(file), /8192 pixels per side and 16,777,216 pixels/);
  }
});

test('should refuse incomplete and animated headers before opening any bitmap', async () => {
  const still = png(16, 16);
  await assert.rejects(readPhoto(still.slice(0, still.size - 1)), /incomplete chunk header/);
  await assert.rejects(readPhoto(png(16, 16, [chunk('acTL', Buffer.alloc(8))])), /not an animated PNG/);
  await assert.rejects(readPhoto(jpeg(16, 16).slice(0, 18)), /supported frame header/);
  await assert.rejects(readPhoto(jpeg(16, 16, 0xda)), /supported frame header/);
});

test('should keep native orientation and aspect ratio without cropping and close the bitmap', async t => {
  let capture;
  let canvasExtents;
  let closed = 0;
  const bitmap = {width:20, height:40, close() { closed++; }};
  t.after(() => {
    delete globalThis.createImageBitmap;
    delete globalThis.OffscreenCanvas;
  });
  globalThis.createImageBitmap = async blob => {
    assert.equal(blob.type, 'image/jpeg');
    return bitmap;
  };
  globalThis.OffscreenCanvas = class {
    constructor(w, h) {
      canvasExtents = [w, h];
      this.pixels = new Uint8ClampedArray(w * h * 4);
    }
    getContext() {
      return {
        fillRect() {},
        drawImage(...args) { capture = args; },
        getImageData: () => ({data: this.pixels}),
      };
    }
  };
  const native = await readPhoto(jpeg(40, 20));
  assert.deepEqual(canvasExtents, [20, 40]);
  assert.deepEqual(capture, [bitmap, 0, 0, 20, 40, 0, 0, 20, 40]);
  assert.equal(native.width, 20);
  assert.equal(native.height, 40);
  assert.equal(native.reduced, false);
  assert.equal(native.reason, null);

  const reduced = await readPhoto(jpeg(40, 20), 200, 1024);
  assert.deepEqual([reduced.width, reduced.height], [10, 20]);
  assert.equal(reduced.reduced, true);
  assert.match(reduced.reason, /Reduced from 20 × 40.*to 10 × 20/);

  bitmap.height = 41;
  await assert.rejects(readPhoto(jpeg(40, 20)), /decoded photo dimensions differ/);
  assert.equal(closed, 3);
});
