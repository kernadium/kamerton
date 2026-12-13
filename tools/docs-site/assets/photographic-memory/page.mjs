import {
  distinctBf16Coordinates,
  modelMatrixSizes,
  modelParameters,
  shapes,
  targets,
} from "./pixels.mjs";
import {readPhoto} from "./image-file.mjs";
import {commons, patterns, patternPixels, wirePicker} from "./picture-sources.mjs";
import {maximumFileBytes, readRun, writeRun} from "./saved.mjs";
import {defaults, checkSettings} from "./settings.mjs";
import {drawChart, node, roundUp, trendOf} from "./progress.mjs";
import {edgesRecovered, errorMap} from "./edges.mjs";
import {
  buildSizeComparison,
  formatBytes,
  formatPsnr,
  measureImageEncodings,
} from "./size-readout.mjs";

const root = document.documentElement;
const el = id => document.getElementById(id);
const buttons = [...document.querySelectorAll("[data-count]")];
const lightQuery = matchMedia("(prefers-color-scheme: light)");

const lab = document.querySelector(".photo-lab");
// The training session in the worker stops for good after this many batches.
const stepLimit = 10000;
// "Keep training" asks the worker for the largest run it accepts, again and again.
const longestRun = 2000;

// The header in start.js owns the theme; only the target overlay is drawn in a theme colour.
function watchTheme() {
  new MutationObserver(() => { if (picture) drawTarget(); })
    .observe(root, {attributes: true, attributeFilter: ["data-theme"]});
  lightQuery.addEventListener("change", () => { if (picture) drawTarget(); });
}

function cssVar(name, fallback) {
  return getComputedStyle(root).getPropertyValue(name).trim() || fallback;
}

const engineBytes = new Promise((resolve, reject) => {
  const loader = new Worker(new URL("./engine-loader.mjs", import.meta.url), {type: "module"});
  loader.onmessage = ({data}) => data.bytes ? resolve(data.bytes) : reject(Error(data.message));
  loader.onerror = () => reject(Error("Could not load the local browser engine."));
});
// A blob worker inherits this page's connect-src 'none', even on a static host
// without worker response headers. Its module URL is fixed, never taken from a file.
const trainingUrl = URL.createObjectURL(new Blob([
  "import " + JSON.stringify(new URL("./worker.mjs", import.meta.url).href) + ";",
], {type: "text/javascript"}));

let worker, generation = 0, picture, gridWidth = defaults.size, gridHeight = defaults.size;
let chosenFile, config = {...defaults}, history = [], pictures, indices, idle = false, flash = false;
let currentEncodings = null, gridMeta = null, chartWidth = 0;
const steady = () => [{state: "improving", since: null}, {state: "improving", since: null}];
let keepTraining = false, runEnd = null, trends = steady();
const chartHover = {step: null};
let source = patterns[0];

function showSettings(values) {
  for (const [key, value] of Object.entries(values)) {
    const input = el(key);
    if (input.type === "checkbox") input.checked = value;
    else input.value = String(value);
  }
  el("settings-error").textContent = "";
}

function readSettings() {
  const values = {};
  for (const [key, original] of Object.entries(defaults)) {
    const input = el(key);
    if (!input.reportValidity()) {
      throw Error("Check the " + input.closest("label").firstChild.textContent.trim() + " field.");
    }
    if (input.type === "checkbox") values[key] = input.checked;
    else if (input.type === "number") values[key] = input.valueAsNumber;
    else values[key] = typeof original === "number" ? Number(input.value) : input.value;
  }
  checkSettings(values, chosenFile ? gridWidth * gridHeight : values.size ** 2);
  return values;
}

function optimizerLabel(value) {
  return [...el("optimizer").options].find(option => option.value === value).textContent;
}

function formatBands(axes) {
  const [bx, by] = axes;
  if (!bx.length && !by.length) {
    return "none below the grid cutoff; Waves has no extra features at these settings";
  }
  if (bx.length === by.length && bx.every((v, idx) => v === by[idx])) return bx.join(", ");
  return "X [" + (bx.join(", ") || "none") + "] · Y [" + (by.join(", ") || "none") + "]";
}

function modelSummary(c, axes) {
  const {width: d, expansion: i, depth: l} = c;
  const waveCols = 3 + 2 * (axes[0].length + axes[1].length);
  const plainParams = modelParameters(c, 3);
  const wavesParams = modelParameters(c, waveCols);
  const counts = [modelMatrixSizes(c, 3), modelMatrixSizes(c, waveCols)];
  const optimizer = optimizerLabel(c.optimizer);
  const eligible = counts.map(sizes => sizes.filter(n => n >= 4096).length);
  const hybrid = c.optimizer === "hybrid_blockwise_adamw8bit"
    ? (eligible.some(Boolean)
      ? " Matrices using 8-bit moment state: " + eligible[0] + " plain; " + eligible[1] + " waves."
      : " No matrix reaches 4,096 weights in this shape; the hybrid keeps its moment state in full precision.")
    : "";
  return {
    plainParams,
    wavesParams,
    text: c.shape + " · width " + d + ", intermediate " + i + ", " + l + (l === 1 ? " block" : " blocks") +
      ". Parameters: " + plainParams + " plain; " + wavesParams + " waves. Effective wave cycles: " +
      formatBands(axes) + ". " + optimizer + " · rate " + c.rate + " · decay " + c.decay + "." + hybrid,
  };
}

function status(message) { el("status").textContent = message; }

function draw(canvas, rgba, width, height) {
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").putImageData(new ImageData(rgba, width, height), 0, 0);
}

function drawTarget() {
  if (!picture) return;
  draw(el("target"), picture, gridWidth, gridHeight);
  if ((el("overlay").checked || flash) && indices) {
    const ctx = el("target").getContext("2d");
    ctx.fillStyle = cssVar("--viz-5", "currentColor");
    for (const i of indices) ctx.fillRect(i % gridWidth, Math.floor(i / gridWidth), 1, 1);
  }
}

function showReading(row) {
  el("curve-plain").textContent = row[1].toFixed(5);
  el("curve-waves").textContent = row[2].toFixed(5);
  el("curve-step").textContent = "Batch " + row[0].toLocaleString("en-US");
}

// Redraws the error chart at most CHART_INTERVAL milliseconds apart, so the curves grow
// smoothly while training without redrawing on every frame.
const CHART_INTERVAL = 100;
let chartQueued = false, chartDrawn = 0;
function drawCurve() {
  chartQueued = false;
  chartDrawn = performance.now();
  const latest = history.at(-1)?.[0] ?? 0;
  const end = keepTraining ? Math.min(stepLimit, roundUp(latest * 1.2)) : Math.max(latest, runEnd ?? 0);
  drawChart(el("curve"), history, {end, trends, hover: chartHover, onRead: showReading});
}
function scheduleCurve() {
  if (chartQueued) return;
  chartQueued = true;
  setTimeout(() => requestAnimationFrame(drawCurve), Math.max(0, CHART_INTERVAL - (performance.now() - chartDrawn)));
}

// Guided reading of a score: the error in plain words, a bar of the error left since the start,
// and the change since the start, all from the same whole-picture error as the Expert score.
function showProgress(id, first, current, steps, trend) {
  el(id + "-error").textContent = "Error " + current.toPrecision(2) + ", lower is better";
  el(id + "-bar").style.setProperty("--left", String(first > 0 ? Math.min(1, current / first) : 1));
  // Rounded towards no change, so a small error left never reads as "down 100%".
  const change = first > 0 ? Math.trunc(100 * (1 - current / first)) : 0;
  el(id + "-change").textContent = steps === 0 ? "Not trained yet"
    : change >= 0 ? "Down " + change + "% since the start" : "Up " + -change + "% since the start";
  const chip = el(id + "-trend"), since = trend.since?.toLocaleString("en-US");
  chip.textContent = steps === 0 ? "" : trend.state === "levelled" ? "Levelled off at batch " + since
    : trend.state === "worse" ? "Getting worse since batch " + since : "Improving";
  chip.classList.toggle("is-level", trend.state === "levelled");
  chip.classList.toggle("is-worse", trend.state === "worse");
}

function showStall() {
  const [plain, waves] = trends.map(trend => trend.state);
  let text;
  if (plain === "levelled" && waves === "levelled") {
    text = "Both networks have stopped improving for now. Keep training to see whether either one starts improving again, or try other settings.";
  } else if (plain === "levelled" && waves === "improving") {
    text = "Plain has stopped improving for now, while Waves keeps getting better: plain addresses struggle with sharp edges, and the ripples give Waves the fine detail it needs.";
  } else if (waves === "levelled" && plain === "improving") {
    text = "Waves has stopped improving for now, while Plain keeps getting better. Keep training to see whether Waves starts improving again.";
  } else {
    const parts = trends.map((trend, index) => {
      const name = index ? "Waves" : "Plain";
      if (trend.state === "worse") return name + " is getting worse for now: its error has been rising since batch " + trend.since.toLocaleString("en-US") + ".";
      return trend.state === "levelled" ? name + " has stopped improving for now." : "";
    }).filter(Boolean);
    if (trends.some(trend => trend.state === "worse")) parts.push("Keep training to see whether that changes, or try other settings.");
    text = parts.join(" ");
  }
  const note = el("stall-note");
  note.textContent = text;
  note.hidden = !text;
}

function updateGridNotices() {
  const infoWrap = el("grid-info-wrap");
  const infoEl = el("grid-info");
  const original = gridMeta ? " (original " + gridMeta.originalWidth + " × " + gridMeta.originalHeight + ")" : "";
  el("target-size").textContent = "Trained at " + gridWidth + " × " + gridHeight + " pixels" + original;
  if (gridMeta?.reduced) {
    infoEl.textContent = "Shrunk from " + gridMeta.originalWidth + " × " + gridMeta.originalHeight + " to " +
      gridWidth + " × " + gridHeight + " pixels, about the grid side squared, keeping its shape (no cropping). " +
      "Both networks learn and draw at this size.";
    infoWrap.hidden = false;
  } else if (chosenFile && gridMeta) {
    infoEl.textContent = "Native size: " + gridWidth + " × " + gridHeight + " pixels (" +
      (gridWidth * gridHeight).toLocaleString("en-US") + " px) — exact picture aspect ratio, no reduction needed.";
    infoWrap.hidden = false;
  } else {
    infoEl.textContent = "";
    infoWrap.hidden = true;
  }

  const warnWrap = el("bf16-warning-wrap");
  const warnEl = el("bf16-warning");
  const longest = Math.max(gridWidth, gridHeight);
  if (config.dtype === "bf16" && longest > 128) {
    const distinct = distinctBf16Coordinates(longest);
    if (distinct < longest) {
      warnEl.textContent = "BF16 coordinate precision: only " + distinct + " of " + longest +
        " positions along the longer axis have distinct BF16 values, so neighbouring pixels share the same plain input.";
      warnWrap.hidden = false;
      return;
    }
  }
  warnEl.textContent = "";
  warnWrap.hidden = true;
}

function renderSizeReadout(plainParams, wavesParams) {
  const body = el("size-rows");
  if (!picture || !pictures) {
    body.replaceChildren();
    return;
  }
  const comparison = buildSizeComparison({
    width: gridWidth,
    height: gridHeight,
    dtype: config.dtype,
    optimizer: config.optimizer,
    plainParams,
    wavesParams,
    targetRgba: picture,
    plainRgba: pictures[0],
    wavesRgba: pictures[1],
    encodings: currentEncodings,
  });
  const frag = document.createDocumentFragment();
  for (const row of comparison.rows) {
    const tr = document.createElement("tr");
    const tdLabel = document.createElement("td");
    tdLabel.textContent = row.label;
    const tdBytes = document.createElement("td");
    tdBytes.className = "num";
    tdBytes.textContent = row.bytes == null ? "—" : formatBytes(row.bytes);
    const tdPsnr = document.createElement("td");
    tdPsnr.className = "num";
    tdPsnr.textContent = formatPsnr(row.psnrDb);
    const tdNote = document.createElement("td");
    if (row.unmatched) {
      const badge = document.createElement("span");
      badge.className = "photo-flag";
      badge.textContent = "Unmatched quality";
      tdNote.append(badge, " ", row.note);
    } else {
      tdNote.textContent = row.note;
    }
    tr.append(tdLabel, tdBytes, tdPsnr, tdNote);
    frag.append(tr);
  }
  body.replaceChildren(frag);
}

function setState(state) { lab.dataset.state = state; }

function controls(ready) {
  idle = ready;
  if (ready) setState("idle");
  const limited = (history.at(-1)?.[0] ?? 0) >= stepLimit;
  for (const b of [...buttons, el("run-count")]) b.disabled = !ready || limited;
  el("train-on").disabled = limited || !pictures || (!ready && !keepTraining);
  el("train-on").setAttribute("aria-pressed", String(keepTraining));
  el("train-on").querySelector(".photo-train-on-label").textContent = keepTraining ? "Training until paused" : "Keep training";
  el("pause").disabled = ready || !pictures;
  el("save").disabled = !ready || !pictures;
  el("limit-note").hidden = !(ready && limited);
}

function stopKeepTraining() {
  keepTraining = false;
  runEnd = null;
}

function frame(data) {
  pictures = data.pictures.map(p => p.pixels);
  indices = data.lastBatch;
  gridWidth = data.width;
  gridHeight = data.height;
  drawTarget();
  const row = [data.steps, ...data.pictures.map(p => p.mse)];
  if (history.at(-1)?.[0] === row[0]) history.pop();
  history.push(row);
  drawArms();
  for (const [j, id] of ["plain", "waves"].entries()) {
    showEdges(id, edgesRecovered(picture, pictures[j], gridWidth, gridHeight, config.channels));
    const mse = row[j + 1], db = mse === 0 ? "∞" : (10 * Math.log10(4 / mse)).toFixed(2);
    el(id + "-score").textContent = "MSE " + mse.toFixed(5) + " · " + db + " dB";
    trends[j] = trendOf(history, j + 1, trends[j]);
    showProgress(id, history[0][j + 1], mse, data.steps, trends[j]);
  }
  showStall();
  scheduleCurve();
  const summary = modelSummary(config, data.axes);
  const infoEl = el("model-info");
  infoEl.textContent = summary.text;
  infoEl.dataset.plainParams = String(summary.plainParams);
  infoEl.dataset.wavesParams = String(summary.wavesParams);
  infoEl.dataset.snapshotPlainParams = String(data.parameterCounts[0]);
  infoEl.dataset.snapshotWavesParams = String(data.parameterCounts[1]);
  renderSizeReadout(summary.plainParams, summary.wavesParams);
  const passes = ((data.steps * config.batch) / (gridWidth * gridHeight)).toFixed(2);
  status("Completed " + data.steps + (data.steps === 1 ? " batch" : " batches") +
    " (" + passes + " passes) · " + gridWidth + " × " + gridHeight + " pixels · " + config.dtype.toUpperCase());
}

// Between full pictures of a large grid, the worker sends a preview of every stride-th pixel. It is
// drawn scaled up over the last full picture and changes no score, chart, saved picture or readout.
const previewCanvas = document.createElement("canvas");
function preview(data) {
  indices = data.lastBatch;
  drawTarget();
  for (const [j, id] of ["plain", "waves"].entries()) {
    if (showingErrors()) break;
    const {pixels, width, height} = data.pictures[j];
    previewCanvas.width = width;
    previewCanvas.height = height;
    previewCanvas.getContext("2d").putImageData(new ImageData(pixels, width, height), 0, 0);
    const context = el(id).getContext("2d");
    context.imageSmoothingEnabled = false;
    context.drawImage(previewCanvas, 0, 0, width * data.stride, height * data.stride);
  }
  status("Completed " + data.steps + " batches · quick preview · scores and chart from batch " + data.fullStep);
}

// Each network panel shows its last full picture, or that picture's error map. Switching
// redraws from the stored full pictures and never asks the worker for anything.
const showingErrors = () => el("error-map").checked;
let errorScale = null;
function errorColours() {
  if (!errorScale) {
    const strip = document.createElement("canvas");
    strip.width = 256;
    strip.height = 1;
    const context = strip.getContext("2d");
    const gradient = context.createLinearGradient(0, 0, 256, 0);
    ["--gray-13", "--blue-6", "--amber-5", "--gray-0"].forEach((token, i, all) =>
      gradient.addColorStop(i / (all.length - 1), cssVar(token, "black")));
    context.fillStyle = gradient;
    context.fillRect(0, 0, 256, 1);
    const rgba = context.getImageData(0, 0, 256, 1).data;
    errorScale = Uint8ClampedArray.from({length: 768}, (_, i) => rgba[4 * Math.floor(i / 3) + i % 3]);
  }
  return errorScale;
}

function drawArms() {
  if (!pictures || !picture) return;
  for (const [j, id] of ["plain", "waves"].entries()) {
    draw(el(id), showingErrors()
      ? errorMap(picture, pictures[j], gridWidth, gridHeight, config.channels, errorColours())
      : pictures[j], gridWidth, gridHeight);
  }
  el("error-legend").hidden = !showingErrors();
}

function showEdges(id, recovered) {
  el(id + "-edges").textContent = recovered === null
    ? "No edges to recover in this picture"
    : "Edges recovered " + Math.round(100 * recovered) + "%";
}

function failed(message) {
  stopKeepTraining();
  worker?.terminate();
  worker = null;
  controls(false);
  setState("error");
  el("pause").disabled = true;
  status(message);
  el("availability").textContent = message + " The reference pictures above remain available.";
}

async function reset() {
  const gen = ++generation;
  worker?.terminate();
  worker = null;
  pictures = null;
  indices = null;
  flash = false;
  history = [];
  trends = steady();
  stopKeepTraining();
  chartHover.step = null;
  showStall();
  currentEncodings = null;
  controls(false);
  setState("loading");
  showGlance(config);
  markPicked(chosenFile ? source?.id ?? "upload" : source.id);
  status("Preparing the picture and engine…");
  try {
    let rgba;
    if (chosenFile) {
      // A photo keeps its shape and is shrunk to about the same number of pixels as a pattern.
      const loaded = await readPhoto(chosenFile, config.size ** 2);
      if (gen !== generation) return;
      rgba = loaded.rgba;
      gridWidth = loaded.width;
      gridHeight = loaded.height;
      gridMeta = loaded;
    } else {
      gridWidth = config.size;
      gridHeight = config.size;
      gridMeta = null;
      rgba = patternPixels(source.id, gridWidth, gridHeight);
    }
    if (config.batch > gridWidth * gridHeight) {
      config = {...config, batch: gridWidth * gridHeight};
      showSettings(config);
    }
    if (config.channels === 1) {
      const grey = targets(rgba, 1);
      for (let i = 0; i < grey.length; i++) rgba.fill((grey[i] + 1) * 127.5, 4 * i, 4 * i + 3);
    }
    picture = rgba;
    drawTarget();
    const credit = el("source-credit");
    credit.replaceChildren();
    if (source?.filePage) {
      const link = document.createElement("a");
      link.href = source.filePage;
      link.textContent = source.title;
      credit.append(link, " — " + source.author + " · ");
      if (source.licenceUrl) {
        const licence = document.createElement("a");
        licence.href = source.licenceUrl;
        licence.textContent = source.licence;
        credit.append(licence);
      } else credit.append(source.licence);
      credit.append(" · Wikimedia Commons thumbnail, fitted to the grid" +
        (config.channels === 1 ? " and converted to greyscale." : "."));
    } else credit.textContent = source?.note || "Your local picture.";
    updateGridNotices();
    const [bytes, encodings] = await Promise.all([
      engineBytes,
      measureImageEncodings(rgba, gridWidth, gridHeight),
    ]);
    if (gen !== generation) return;
    currentEncodings = encodings;
    worker = new Worker(trainingUrl, {type: "module"});
    worker.onerror = e => { if (gen === generation) failed(e.message || "The browser engine is unavailable."); };
    worker.onmessage = ({data}) => {
      if (gen !== generation) return;
      if (data.type === "frame") {
        el("experiment").hidden = false;
        el("static").hidden = true;
        frame(data);
      } else if (data.type === "preview") preview(data);
      else if (data.type === "idle") {
        if (keepTraining && data.steps < stepLimit) {
          idle = true;
          train(longestRun);
        } else {
          if (data.steps >= stepLimit) status("Completed " + data.steps.toLocaleString("en-US") + " batches: this run has reached its limit.");
          stopKeepTraining();
          controls(true);
          scheduleCurve();
        }
      }
      else if (data.type === "error") failed(data.message);
    };
    worker.postMessage({type: "init", config, rgba, width: gridWidth, height: gridHeight, bytes});
  } catch (e) {
    if (gen === generation) failed(e.message);
  }
}

function train(count) {
  if (!idle) return;
  if (!Number.isInteger(count) || count < 1 || count > 2000) {
    status("Choose a whole number from 1 to 2,000 batches.");
    return;
  }
  const remaining = stepLimit - history.at(-1)[0];
  flash = count === 1;
  if (!keepTraining) runEnd = history.at(-1)[0] + Math.min(remaining, count);
  controls(false);
  setState("training");
  worker.postMessage({type: "run", count: Math.min(remaining, count)});
}

for (const btn of buttons) btn.onclick = () => train(Number(btn.dataset.count));
el("run-count").onclick = () => train(el("count").valueAsNumber);
el("train-on").onclick = () => {
  if (keepTraining) {
    el("pause").click();
    return;
  }
  if (!idle) return;
  keepTraining = true;
  train(longestRun);
};
el("limit-reset").onclick = () => el("reset").click();
el("pause").onclick = () => {
  stopKeepTraining();
  if (!worker || idle) return;
  status("Pause requested.");
  el("pause").disabled = true;
  worker.postMessage({type: "pause"});
};
document.addEventListener("visibilitychange", () => { if (document.hidden) el("pause").click(); });
el("reset").onclick = () => { showSettings(config); reset(); };
el("overlay").onchange = () => { flash = false; drawTarget(); };
el("error-map").onchange = drawArms;
el("shape").onchange = () => {
  const preset = shapes[el("shape").value];
  if (preset) {
    el("width").value = preset.model_width;
    el("expansion").value = preset.intermediate_width;
    el("depth").value = preset.block_count;
  }
};
for (const key of ["width", "expansion", "depth"]) el(key).oninput = () => { el("shape").value = "custom"; };
el("defaults").onclick = () => {
  showSettings(defaults);
  el("settings-error").textContent = "Defaults restored in the form. Apply settings to start a new run.";
};
el("apply").onclick = () => {
  try {
    const next = readSettings();
    config = next;
    el("settings-error").textContent = "";
    reset();
  } catch (error) {
    el("settings-error").textContent = error.message;
  }
};
// Line icons for the Commons cards; no picture is fetched until its download button is pressed.
const groupIcons = {
  "Portrait": "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8ZM4 21a8 8 0 0 1 16 0",
  "Painting": "M4 5h16v14H4zM4 15l5-5 4 4 2-2 5 5M15.5 8.5h.01",
  "Cityscape": "M3 21h18M5 21V10l5-3v14M10 21V4l6 3v14M16 21v-9l4 2v7",
  "Mountain vista": "M2 20 9 8l4 6 3-4 6 10ZM16 6a2 2 0 1 0 0-.01",
  "Modern art": "M4 4h16v16H4zM4 11h9M13 4v16M13 15h7M8 11v9",
};

function pickCard(item, kind) {
  const card = document.createElement("button");
  card.type = "button";
  card.className = "photo-pick";
  card.dataset.pick = item.id;
  card.setAttribute("aria-pressed", "false");
  const thumb = document.createElement("span");
  thumb.className = "photo-pick-thumb";
  if (kind === "pattern") {
    const canvas = document.createElement("canvas");
    draw(canvas, patternPixels(item.id, 64, 64), 64, 64);
    thumb.append(canvas);
  } else {
    thumb.classList.add("photo-pick-art");
    const icon = node("svg", {class: "icon", viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
      "stroke-width": 1.5, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true"}, thumb);
    node("path", {d: groupIcons[item.group] || groupIcons.Painting}, icon);
  }
  const title = document.createElement("span");
  title.className = "photo-pick-title";
  title.textContent = item.title;
  card.append(thumb, title);
  if (kind === "commons") {
    const meta = document.createElement("span");
    meta.className = "photo-pick-meta";
    meta.textContent = item.group + " · " + item.licence;
    card.append(meta);
  }
  return card;
}

function markPicked(id) {
  for (const card of document.querySelectorAll(".photo-pick")) {
    card.setAttribute("aria-pressed", String(card.dataset.pick === id));
  }
  if (id === "upload") el("upload-card").setAttribute("aria-current", "true");
  else el("upload-card").removeAttribute("aria-current");
  if (!commons.some(item => item.id === id) || source?.id === id) el("commons-confirm").hidden = true;
}

function buildGallery() {
  const choice = el("picture-choice"), starter = el("starter");
  patterns.forEach(item => el("pattern-cards").append(pickCard(item, "pattern")));
  commons.forEach((item, index) => {
    const card = pickCard(item, "commons");
    card.style.setProperty("--c", "var(--viz-" + (index % 5 + 1) + ")");
    el("commons-cards").append(card);
  });
  document.querySelector(".photo-picker").addEventListener("click", event => {
    const card = event.target.closest(".photo-pick");
    if (!card) return;
    choice.value = card.dataset.pick;
    const item = commons.find(entry => entry.id === card.dataset.pick);
    if (!item) {
      starter.click();
      return;
    }
    markPicked(item.id);
    el("commons-choice").textContent = "“" + item.title + "” · " + item.author + " · " + item.licence;
    el("commons-confirm").hidden = false;
  });
  starter.textContent = "Download from Wikimedia Commons";
  starter.addEventListener("click", () => {
    if (commons.some(item => item.id === choice.value)) status("Downloading the thumbnail from Wikimedia Commons…");
  });
}

function showGlance(c) {
  const chips = [el("shape").querySelector('option[value="' + c.shape + '"]').textContent,
    "width " + c.width, c.depth + (c.depth === 1 ? " block" : " blocks"), optimizerLabel(c.optimizer), c.dtype.toUpperCase()];
  el("settings-glance").replaceChildren(...chips.map(text => {
    const chip = document.createElement("span");
    chip.textContent = text;
    return chip;
  }));
}

function changeFile(file, credit = null) {
  if (!file) return;
  cancelDownload();
  source = credit;
  chosenFile = file;
  reset();
}
const cancelDownload = wirePicker(el("picture-choice"), el("starter"), pattern => {
  source = pattern;
  chosenFile = null;
  el("photo").value = "";
  reset();
}, (blob, credit) => {
  el("photo").value = "";
  changeFile(blob, credit);
}, status);
el("photo").onchange = e => changeFile(e.target.files[0]);
for (const zone of [el("target"), el("upload-card")]) {
  zone.addEventListener("dragover", event => { event.preventDefault(); zone.classList.add("is-over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("is-over"));
  zone.addEventListener("drop", event => {
    event.preventDefault();
    zone.classList.remove("is-over");
    el("photo").value = "";
    changeFile(event.dataTransfer.files[0]);
  });
}
buildGallery();

el("save").onclick = () => {
  if (!idle || !pictures) return;
  const payload = writeRun(config, history, pictures, {width: gridWidth, height: gridHeight});
  const url = URL.createObjectURL(new Blob([payload], {type: "application/json"}));
  const a = document.createElement("a");
  a.href = url;
  a.download = "photographic-memory.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

el("compare").onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  const host = el("saved");
  try {
    if (file.size > maximumFileBytes) throw Error("Saved comparison is too large.");
    const saved = readRun(await file.text());
    const group = document.createElement("div");
    group.className = "photo-saved-previews";
    const last = saved.history.at(-1);
    for (const [i, p] of saved.pictures.entries()) {
      const figure = document.createElement("figure"), canvas = document.createElement("canvas"),
        caption = document.createElement("figcaption");
      figure.dataset.arm = i ? "waves" : "plain";
      draw(canvas, p, saved.grid.width, saved.grid.height);
      caption.textContent = (i ? "Waves" : "Plain") + " · MSE " + last[i + 1].toFixed(5);
      figure.append(canvas, caption);
      group.append(figure);
    }
    const label = document.createElement("p");
    label.textContent = "Saved: " + saved.config.shape + " · " + optimizerLabel(saved.config.optimizer) +
      " · " + saved.config.width + " / " + saved.config.expansion + " / " + saved.config.depth +
      " (width / intermediate / blocks) · " + saved.grid.width + " × " + saved.grid.height + " px · " +
      saved.config.dtype + " · " + last[0] + " batches · scale " + saved.config.scale + " · " +
      saved.config.batch + " pixels/batch · rate " + saved.config.rate + " · decay " + saved.config.decay;
    const details = document.createElement("details"), summary = document.createElement("summary"),
      list = document.createElement("dl");
    details.className = "maths-disclosure";
    list.className = "photo-saved-dl";
    summary.textContent = "All saved settings";
    for (const [key, value] of Object.entries(saved.config)) {
      const input = el(key), term = document.createElement("dt"), definition = document.createElement("dd");
      term.textContent = [...input.labels[0].childNodes]
        .filter(node => node.nodeType === Node.TEXT_NODE)
        .map(node => node.textContent).join("").trim();
      definition.textContent = key === "optimizer" ? optimizerLabel(value) : String(value);
      list.append(term, definition);
    }
    details.append(summary, list);
    const curve = document.createElement("div");
    curve.className = "photo-curve";
    host.replaceChildren(label, details, group, curve);
    drawChart(curve, saved.history, {compact: true});
  } catch (error) {
    host.textContent = "Cannot open comparison: " + error.message;
  }
};

watchTheme();
new ResizeObserver(() => {
  const width = el("curve").clientWidth;
  if (history.length && width !== chartWidth) {
    chartWidth = width;
    drawCurve();
  }
}).observe(el("curve"));
showSettings(defaults);
reset();
