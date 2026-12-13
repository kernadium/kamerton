// Offline targets and the only external pictures offered by the experiment.
import {starter} from "./pixels.mjs";
import {maxFileBytes} from "./image-file.mjs";

export const patterns = [
  {id: "starter", title: "Checkerboard and circle", note: "Compare the repeating checks with the single curved edge: waves help with repeats."},
  {id: "stripes", title: "Stripes", note: "Watch which network separates the repeating bands first."},
  {id: "rings", title: "Rings", note: "The rings repeat, but bend: can waves along horizontal and vertical axes capture them?"},
  {id: "grid", title: "Colour-block grid", note: "Compare the large flat fields, then look at how sharply each network draws the dark dividers."},
];

// `licence` is what the page shows. `licenceLine` records the licence template exactly as the
// file page's Licensing section gives it; the page never shows it. For Composition 8 that template
// names a life-plus-100-years term, which does not fit Kandinsky (died 1944): the painting (1923)
// is public domain in the United States by publication date and in life-plus-70 countries.
export const commons = [
  {id: "aldrin", group: "Portrait", title: "Buzz Aldrin on the Moon (Apollo 11)", author: "Neil A. Armstrong / NASA",
    licence: "Public domain", licenceLine: "{{PD-USGov-NASA}}", filePage: "https://commons.wikimedia.org/wiki/File:Aldrin_Apollo_11.jpg",
    thumbnail: "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9c/Aldrin_Apollo_11.jpg/500px-Aldrin_Apollo_11.jpg"},
  {id: "vermeer", group: "Painting", title: "Girl with a Pearl Earring", author: "Johannes Vermeer",
    licence: "Public domain", licenceLine: "{{PD-Art|1=PD-old-100-expired}}",
    filePage: "https://commons.wikimedia.org/wiki/File:Girl_with_a_Pearl_Earring.jpg",
    thumbnail: "https://upload.wikimedia.org/wikipedia/commons/thumb/c/ce/Girl_with_a_Pearl_Earring.jpg/500px-Girl_with_a_Pearl_Earring.jpg"},
  {id: "harbour", group: "Cityscape", title: "Sydney Opera House from the Harbour Bridge",
    author: "Christian Mehlführer (Chmehl)", licence: "CC BY 2.5", licenceUrl: "https://creativecommons.org/licenses/by/2.5/", licenceLine: "{{self|cc-by-2.5}}",
    filePage: "https://commons.wikimedia.org/wiki/File:MC_Sydney_Opera_House.jpg",
    thumbnail: "https://upload.wikimedia.org/wikipedia/commons/thumb/4/45/MC_Sydney_Opera_House.jpg/960px-MC_Sydney_Opera_House.jpg"},
  {id: "mountain", group: "Mountain vista", title: "Milford Sound, New Zealand", author: "Bernard Spragg",
    licence: "CC0", licenceUrl: "https://creativecommons.org/publicdomain/zero/1.0/", licenceLine: "{{cc-zero}}",
    filePage: "https://commons.wikimedia.org/wiki/File:Milford_Sound_New_Zealand._(16508409635).jpg",
    thumbnail: "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6e/Milford_Sound_New_Zealand._%2816508409635%29.jpg/960px-Milford_Sound_New_Zealand._%2816508409635%29.jpg"},
  {id: "composition-8", group: "Modern art", title: "Composition 8 (1923)", author: "Wassily Kandinsky",
    licence: "Public domain", licenceLine: "{{PD-art|PD-old-100-1923}}",
    filePage: "https://commons.wikimedia.org/wiki/File:Kandinsky_-_Composition_8,_1923.jpg",
    thumbnail: "https://upload.wikimedia.org/wikipedia/commons/thumb/0/02/Kandinsky_-_Composition_8%2C_1923.jpg/500px-Kandinsky_-_Composition_8%2C_1923.jpg"},
];

// Populate from text only. Merely opening the page or changing the selection
// never constructs a worker; only pressing the button can start a download.
export function wirePicker(select, button, choosePattern, receiveBlob, reportError,
    startWorker = () => new Worker(new URL("./picture-sources.mjs", import.meta.url), {type: "module"})) {
  let active;
  function cancel() { active?.terminate(); active = null; }
  for (const item of [...patterns, ...commons]) {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.group ? item.group + " · " + item.title : item.title + " (offline)";
    select.append(option);
  }
  button.onclick = () => {
    cancel();
    const pattern = patterns.find(item => item.id === select.value);
    if (pattern) { choosePattern(pattern); return; }
    const item = commons.find(item => item.id === select.value);
    if (!item) return;
    const pending = active = startWorker();
    pending.onmessage = ({data}) => {
      if (active !== pending) return;
      cancel();
      if (data.error) reportError(data.error);
      else receiveBlob(data.blob, item);
    };
    pending.onerror = () => {
      if (active !== pending) return;
      cancel();
      reportError("Could not load that picture. Try an offline pattern.");
    };
    pending.postMessage(item.id);
  };
  return cancel;
}

export function patternPixels(id, width, height) {
  if (id === "starter") return starter(width, height);
  if (!patterns.some(pattern => pattern.id === id)) throw Error("Unknown offline pattern.");
  const bytes = new Uint8ClampedArray(width * height * 4);
  for (let row = 0; row < height; row++) for (let column = 0; column < width; column++) {
    const x = (column + 0.5) / width, y = (row + 0.5) / height;
    let colour;
    if (id === "grid") {
      const divider = Math.abs(x - .31) < .018 || Math.abs(x - .74) < .018 || Math.abs(y - .62) < .018;
      colour = divider ? [24, 24, 24] : x < .31 ? [195, 52, 42] : y < .62 ?
        [246, 238, 215] : x > .74 ? [241, 187, 50] : [49, 95, 157];
    } else {
      const distance = id === "rings" ? Math.hypot(x - .5, y - .5) : x;
      colour = Math.floor(10 * distance) % 2 ? [40, 77, 102] : [241, 201, 142];
    }
    bytes.set([...colour, 255], 4 * (row * width + column));
  }
  return bytes;
}

// A separate worker receives only a catalogue ID, never a local picture, model or URL.
// This keeps the page and its training worker under connect-src 'none' on static hosts.
export async function thumbnailBlob(id, request = fetch) {
  const item = commons.find(candidate => candidate.id === id);
  if (!item) throw Error("Unknown Commons picture.");
  const response = await request(item.thumbnail, {
    credentials: "omit", redirect: "error", referrerPolicy: "no-referrer", mode: "cors",
  });
  if (!response.ok || !response.body) throw Error("Could not download the Commons thumbnail.");
  const chunks = [];
  let total = 0;
  for await (const chunk of response.body) {
    total += chunk.byteLength;
    if (total > maxFileBytes) throw Error("The thumbnail is too large.");
    chunks.push(chunk);
  }
  return new Blob(chunks);
}

if (typeof DedicatedWorkerGlobalScope !== "undefined" && self instanceof DedicatedWorkerGlobalScope) {
  self.onmessage = async ({data}) => {
    try { self.postMessage({blob: await thumbnailBlob(data)}); }
    catch (error) { self.postMessage({error: error.message}); }
    finally { self.close(); }
  };
}
