// The error history of the two networks: when each one stops improving, and the chart of it.
// A history row is [batch, plain error, waves error], one row per displayed frame.

// The verdict looks back over 200 batches: long enough to average out the frame-to-frame noise
// of the whole-picture error (a few per cent on the starter picture), short enough to notice a
// plateau within one press of "Train 500 batches".
export const LEVEL_WINDOW = 200;
// Gains are stated per 100 batches, so the two thresholds below read as "per cent per 100 batches".
export const GAIN_SPAN = 100;
// Improving by less than this counts as levelled off ...
export const LEVEL_GAIN = 0.01;
// ... and only improving by more than this counts as improving again, so noise near the
// threshold cannot make the sign flicker on and off.
export const RESUME_GAIN = 0.02;
// An error rising by more than this counts as getting worse, and it stops counting as getting
// worse once it rises by less than LEVEL_GAIN, again so that noise cannot flicker the sign.
export const WORSE_GAIN = -0.02;
// Fewer measured points than this in the window give no verdict.
export const LEVEL_POINTS = 4;

// The chart's error axis spans at most these bounds, whatever errors a saved run holds.
export const SMALLEST_PLOTTED = 1e-12;
export const LARGEST_PLOTTED = 1e12;
// No axis gets more tick marks than this.
const MOST_TICKS = 40;

// Relative improvement of one network's error per GAIN_SPAN batches, from a least-squares fit of
// the logarithm of its error over the last LEVEL_WINDOW batches; null until the window is full.
export function recentGain(rows, column) {
  const last = rows.at(-1)?.[0];
  if (last === undefined || last < LEVEL_WINDOW) return null;
  const recent = rows.filter(row => row[0] >= last - LEVEL_WINDOW);
  if (recent.length < LEVEL_POINTS) return null;
  const xs = recent.map(row => row[0]);
  const ys = recent.map(row => Math.log(Math.max(row[column], SMALLEST_PLOTTED)));
  const meanX = xs.reduce((sum, x) => sum + x, 0) / xs.length;
  const meanY = ys.reduce((sum, y) => sum + y, 0) / ys.length;
  let covariance = 0, variance = 0;
  xs.forEach((x, index) => {
    covariance += (x - meanX) * (ys[index] - meanY);
    variance += (x - meanX) ** 2;
  });
  return variance ? 1 - Math.exp(covariance / variance * GAIN_SPAN) : null;
}

// The trend of one network's error: "improving", "levelled" (it moves by less than LEVEL_GAIN per
// GAIN_SPAN batches) or "worse" (it rises), with the batch at which the current trend began.
// `previous` is the last answer: each trend stands until the error clearly moves the other way.
// Before LEVEL_WINDOW batches, the error counts as improving while it is below where it started.
export function trendOf(rows, column, previous = {state: "improving", since: null}) {
  const latest = rows.at(-1);
  if (!latest) return {state: "improving", since: null};
  const gain = recentGain(rows, column);
  let state;
  if (gain === null) state = latest[column] <= rows[0][column] ? "improving" : "worse";
  else if (gain < WORSE_GAIN || (previous.state === "worse" && gain < -LEVEL_GAIN)) state = "worse";
  else if (gain < LEVEL_GAIN || (previous.state !== "improving" && gain <= RESUME_GAIN)) state = "levelled";
  else state = "improving";
  if (state === "improving") return {state, since: null};
  return {state, since: state === previous.state && previous.since !== null ? previous.since : latest[0]};
}

// The next round batch count (1, 2 or 5 times a power of ten) at or above `value`.
export function roundUp(value) {
  const power = 10 ** Math.floor(Math.log10(Math.max(1, value)));
  return [1, 2, 5, 10].map(mark => mark * power).find(bound => bound >= value);
}

const svgSpace = "http://www.w3.org/2000/svg";

export function node(tag, attributes, parent) {
  const element = document.createElementNS(svgSpace, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, String(value));
  parent?.append(element);
  return element;
}

// Round steps for the batch axis: 1, 2 or 5 times a power of ten, at most six ticks.
export function stepTicks(last) {
  if (!Number.isFinite(last) || last <= 0) return [0];
  const base = 10 ** Math.floor(Math.log10(Math.max(1, last / 5)));
  const step = [1, 2, 5, 10].map(mark => mark * base).find(size => last / size <= 6);
  const ticks = [];
  for (let tick = 0; tick <= last + 1e-9 && ticks.length < MOST_TICKS; tick += step) ticks.push(tick);
  return ticks;
}

const plotted = value => Math.min(LARGEST_PLOTTED, Math.max(SMALLEST_PLOTTED, value));

// The error axis of a history: the bounds of its positive errors, held within the plotted limits;
// a history without a positive error gets the axis from 0.001 to 1.
export function plotRange(rows) {
  const positive = rows.flatMap(row => [row[1], row[2]]).filter(value => value > 0 && Number.isFinite(value));
  return positive.length ? errorRange(Math.min(...positive), Math.max(...positive)) : errorRange(1e-3, 1);
}

// Bounds on the 1, 2, 5 sequence that just enclose the given errors, held within the plotted limits.
export function errorRange(smallest, largest) {
  smallest = plotted(Number.isFinite(smallest) ? smallest : SMALLEST_PLOTTED);
  largest = plotted(Number.isFinite(largest) ? Math.max(largest, smallest) : LARGEST_PLOTTED);
  const below = value => {
    const power = 10 ** Math.floor(Math.log10(value));
    return [5, 2, 1].map(mark => mark * power).find(bound => bound <= value * 1.0001);
  };
  const above = value => {
    const power = 10 ** Math.floor(Math.log10(value));
    return [1, 2, 5, 10].map(mark => mark * power).find(bound => bound >= value * 0.9999);
  };
  const low = Math.max(SMALLEST_PLOTTED, below(smallest)), high = Math.min(LARGEST_PLOTTED, above(largest));
  return [low, high > low ? high : low * 2];
}

// Error ticks on a logarithmic axis: 1, 2 and 5 per decade, or whole decades on a wide range.
export function errorTicks(low, high) {
  if (!(Number.isFinite(low) && Number.isFinite(high) && low > 0 && high > low)) return [];
  const decades = Math.log10(high / low);
  const marks = decades > 2.5 ? [1] : [1, 2, 5];
  const every = Math.max(1, Math.ceil(decades / (MOST_TICKS / 2)));
  const ticks = [];
  const first = Math.floor(Math.log10(low)), last = Math.ceil(Math.log10(high));
  for (let power = first; power <= last && ticks.length < MOST_TICKS; power += every) {
    for (const mark of marks) {
      const value = Number((mark * 10 ** power).toPrecision(1));
      if (value >= low * 0.999 && value <= high * 1.001) ticks.push(value);
    }
  }
  return ticks;
}

// At most about one point per pixel column, always keeping the first and the latest row.
function thin(rows, columns) {
  if (rows.length <= columns) return rows;
  const every = Math.ceil(rows.length / columns);
  return rows.filter((row, index) => index % every === 0 || index === rows.length - 1);
}

const arms = ["plain", "waves"];
const names = {plain: "Plain", waves: "Waves"};

// Draws the whole-picture error of both networks against batches in the docs' figure style.
// `end` is the batch the axis runs to (at least the latest row), `levelled` the batch at which
// each network levelled off (or null), `hover` keeps the reader's pointer across redraws, and
// `onRead` receives the row under the pointer, or the latest row.
export function drawChart(host, rows, {compact = false, end = 0, trends = [], hover = null, onRead = null} = {}) {
  host.replaceChildren();
  if (!rows.length) return;
  const width = Math.max(260, Math.round(host.clientWidth || 640));
  const height = compact ? 150 : Math.round(Math.min(280, Math.max(180, width * 0.3)));
  const margin = {left: 58, right: 14, top: 22, bottom: 36};
  const last = Math.max(1, end, rows.at(-1)[0]);
  const [low, high] = plotRange(rows);
  const x = step => margin.left + (width - margin.left - margin.right) * step / last;
  const y = value => margin.top + (height - margin.top - margin.bottom) *
    (1 - (Math.log10(Math.min(high, Math.max(value, low))) - Math.log10(low)) / (Math.log10(high) - Math.log10(low)));
  const plot = node("svg", {viewBox: "0 0 " + width + " " + height, width, height, "aria-hidden": "true"});
  const grid = node("g", {class: "pc-grid"}, plot), axis = node("g", {class: "pc-axis"}, plot);
  for (const value of errorTicks(low, high)) {
    node("line", {x1: margin.left, x2: width - margin.right, y1: y(value), y2: y(value)}, grid);
    node("text", {x: margin.left - 8, y: y(value) + 4, "text-anchor": "end"}, axis)
      .textContent = value < 0.001 ? value.toExponential(0) : String(value);
  }
  for (const tick of stepTicks(last)) {
    node("line", {x1: x(tick), x2: x(tick), y1: height - margin.bottom, y2: height - margin.bottom + 4}, axis);
    node("text", {x: x(tick), y: height - margin.bottom + 17, "text-anchor": "middle"}, axis)
      .textContent = tick.toLocaleString("en-US");
  }
  node("path", {d: "M" + margin.left + " " + margin.top + "V" + (height - margin.bottom) + "H" + (width - margin.right)}, axis);
  node("text", {class: "pc-title", x: width - margin.right, y: height - 2, "text-anchor": "end"}, plot).textContent = "Batches";
  node("text", {class: "pc-title", x: 0, y: 0, "text-anchor": "middle",
    transform: "translate(12 " + ((height - margin.bottom + margin.top) / 2) + ") rotate(-90)"}, plot).textContent = "Error";
  trends.forEach((trend, index) => {
    if (!trend || trend.since === null) return;
    const arm = arms[index], at = x(trend.since), right = at > width - 140;
    node("line", {class: "pc-level", "data-arm": arm, x1: at, x2: at, y1: margin.top - 4, y2: height - margin.bottom}, plot);
    node("text", {class: "pc-level-label", "data-arm": arm, x: right ? at - 6 : at + 6, y: margin.top + 8 + index * 14,
      "text-anchor": right ? "end" : "start"}, plot).textContent = names[arm] + (trend.state === "worse" ? " getting worse" : " levelled off");
  });
  const shown = thin(rows, width - margin.left - margin.right);
  const dots = arms.map((arm, index) => {
    const d = shown.map(([step, ...scores], i) => (i ? "L" : "M") + x(step).toFixed(1) + " " + y(scores[index]).toFixed(1)).join("");
    node("path", {class: "pc-line", "data-arm": arm, d}, plot);
    const latest = rows.at(-1);
    node("circle", {class: "pc-halo", "data-arm": arm, r: 4, cx: x(latest[0]), cy: y(latest[index + 1])}, plot);
    return node("circle", {class: "pc-dot", "data-arm": arm, r: 4}, plot);
  });
  const guide = node("line", {class: "pc-guide", y1: margin.top, y2: height - margin.bottom, visibility: "hidden"}, plot);
  const nearest = step => rows.reduce((best, row) => Math.abs(row[0] - step) < Math.abs(best[0] - step) ? row : best, rows[0]);
  function mark() {
    const row = hover?.step == null ? rows.at(-1) : nearest(hover.step);
    guide.setAttribute("visibility", hover?.step == null ? "hidden" : "visible");
    guide.setAttribute("x1", x(row[0]));
    guide.setAttribute("x2", x(row[0]));
    dots.forEach((dot, index) => {
      dot.setAttribute("cx", x(row[0]));
      dot.setAttribute("cy", y(row[index + 1]));
    });
    onRead?.(row);
  }
  if (hover) {
    plot.addEventListener("pointermove", event => {
      const box = plot.getBoundingClientRect();
      hover.step = ((event.clientX - box.left) / box.width * width - margin.left) / (width - margin.left - margin.right) * last;
      mark();
    });
    plot.addEventListener("pointerleave", () => {
      hover.step = null;
      mark();
    });
  }
  mark();
  host.append(plot);
}
