// Shared drawing for the optimizer page: error colours, the top view, the 3D surface, the error chart and the
// log-scaled step control. Colours come from CSS custom properties on the figure (op-common.css), so both themes
// draw from their own validated steps.
import { el, esc, lv, uid } from './kit.js';

// Error levels for the bands (non-uniform, so the low valley keeps its detail).
export const LEVELS = [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 2.4, 3, 3.5];
export const levelOf = (v) => { let i = 0; while (i < LEVELS.length && v >= LEVELS[i]) i += 1; return i; };
const fmtSteps = (n) => n.toLocaleString('en-US');
export const steps = fmtSteps;
export const err = (v) => (v >= 1 ? v.toFixed(2) : v >= 0.1 ? v.toFixed(3) : v.toFixed(4));
// a coordinate with a true minus sign and no "−0.00"
export const coord = (v, d = 2) => { const t = Math.abs(v).toFixed(d); return (v < 0 && Number(t) !== 0 ? '−' : '') + t; };

export function palette(node) {
  const cs = getComputedStyle(node);
  const v = (n) => cs.getPropertyValue(n).trim();
  const ramp = [];
  for (let i = 0; i <= LEVELS.length; i += 1) ramp.push(v(`--op-band-${i}`));
  return { ramp, ink: v('--fg'), muted: v('--fg-muted'), grid: v('--op-grid'), surface: v('--surface'),
    method: { gd: v('--op-gd'), momentum: v('--op-momentum'), adamw: v('--op-adamw'), muon: v('--op-muon') },
    line: v('--op-mesh'), dip: v('--op-dip') };
}

// Parse any CSS colour once through a 1x1 canvas, so canvas shading can mix it.
const rgbCache = new Map();
export function rgb(color) {
  if (rgbCache.has(color)) return rgbCache.get(color);
  const c = document.createElement('canvas');
  c.width = c.height = 1;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#000';
  g.fillStyle = color;
  g.fillRect(0, 0, 1, 1);
  const d = g.getImageData(0, 0, 1, 1).data;
  const out = [d[0], d[1], d[2]];
  rgbCache.set(color, out);
  return out;
}

// A smooth colour for an error value: mixes the two neighbouring band colours (used for the 3D shading).
export function rampRgb(pal, v) {
  const i = levelOf(v);
  const lo = i === 0 ? 0 : LEVELS[i - 1];
  const hi = i === LEVELS.length ? lo + 0.5 : LEVELS[i];
  const f = Math.max(0, Math.min(1, (v - lo) / (hi - lo))) - 0.5;
  const a = rgb(pal.ramp[i]);
  const b = rgb(pal.ramp[Math.max(0, Math.min(LEVELS.length, i + (f >= 0 ? 1 : -1)))]);
  const t = Math.abs(f);
  return a.map((x, k) => x + (b[k] - x) * t);
}

export function sizeCanvas(canvas, w, h) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return g;
}

// ---- top view: banded error map with contour edges; returns the mapping from weights to pixels ----
export function topView(canvas, z, n, box, pal, size) {
  // Every device pixel reads the error interpolated between its four grid neighbours, then takes its band colour, so
  // band edges are smooth curves rather than the grid's staircase.
  const g = sizeCanvas(canvas, size, size);
  const [x0, x1, y0, y1] = box;
  const wide = canvas.width;
  const high = canvas.height;
  const colours = pal.ramp.map(rgb);
  const image = g.createImageData(wide, high);
  const data = image.data;
  for (let row = 0; row < high; row += 1) {
    const fy = (1 - (row + 0.5) / high) * (n - 1);
    const j = Math.min(n - 2, Math.floor(fy));
    const ty = fy - j;
    for (let col = 0; col < wide; col += 1) {
      const fx = (col + 0.5) / wide * (n - 1);
      const i = Math.min(n - 2, Math.floor(fx));
      const tx = fx - i;
      const lower = z[j * n + i] * (1 - tx) + z[j * n + i + 1] * tx;
      const upper = z[(j + 1) * n + i] * (1 - tx) + z[(j + 1) * n + i + 1] * tx;
      const colour = colours[levelOf(lower * (1 - ty) + upper * ty)];
      const at = (row * wide + col) * 4;
      data[at] = colour[0]; data[at + 1] = colour[1]; data[at + 2] = colour[2]; data[at + 3] = 255;
    }
  }
  g.putImageData(image, 0, 0);
  const px = (w1, w2) => [(w1 - x0) / (x1 - x0) * size, size - (w2 - y0) / (y1 - y0) * size];
  return { g, px };
}

// ---- 3D surface: orthographic view, painter's order, banded colours shaded by slope ----
// The camera stands south-east of the top view (film to the right, rain going back), so the low valley is in front.
export function surface3d(canvas, z, n, box, pal, { width, height, azimuth = 0.6, elevation = 0.55, zmax = 4.2 }) {
  const g = sizeCanvas(canvas, width, height);
  const [x0, x1, y0, y1] = box;
  const ca = Math.cos(azimuth);
  const sa = Math.sin(azimuth);
  const ce = Math.cos(elevation);
  const se = Math.sin(elevation);
  const scale = Math.min(width / 1.2, height / 1.05);
  const hScale = 0.42;
  const cx = width / 2;
  const cy = height * 0.56;
  const proj = (w1, w2, e) => {
    const u = (w1 - x0) / (x1 - x0) - 0.5;
    const v = (w2 - y0) / (y1 - y0) - 0.5;
    const h = Math.min(e, zmax) / zmax * hScale;
    const a = u * ca + v * sa;
    const c = u * sa - v * ca;
    return [cx + a * scale, cy + (c * se - h * ce) * scale, c];  // painter's order: ground distance, back to front
  };
  const P = new Array(n * n);
  for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) {
    P[j * n + i] = proj(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * j / (n - 1), z[j * n + i]);
  }
  const quads = [];
  for (let j = 0; j < n - 1; j += 1) for (let i = 0; i < n - 1; i += 1) {
    const k = [j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i];
    const depth = (P[k[0]][2] + P[k[1]][2] + P[k[2]][2] + P[k[3]][2]) / 4;
    const v = (z[k[0]] + z[k[1]] + z[k[2]] + z[k[3]]) / 4;
    const slope = Math.abs(z[k[1]] - z[k[0]]) + Math.abs(z[k[3]] - z[k[0]]);
    quads.push([depth, k, v, slope, i, j]);
  }
  quads.sort((p, q) => p[0] - q[0]);
  g.lineJoin = 'round';
  const every = Math.max(1, Math.round((n - 1) / 12));
  for (const [, k, v, slope, i, j] of quads) {
    const base = rampRgb(pal, v);
    const shade = Math.max(0.78, 1 - slope * 0.35);
    g.fillStyle = `rgb(${base.map((c) => Math.round(c * shade)).join(',')})`;
    g.beginPath();
    g.moveTo(P[k[0]][0], P[k[0]][1]);
    for (let m = 1; m < 4; m += 1) g.lineTo(P[k[m]][0], P[k[m]][1]);
    g.closePath();
    g.fill();
    g.strokeStyle = g.fillStyle;
    g.lineWidth = 0.6;
    g.stroke();
    // a light mesh every few cells, drawn with its quad so nearer ground hides it
    if (i % every === 0 || j % every === 0) {
      g.strokeStyle = pal.line;
      g.lineWidth = 0.6;
      g.beginPath();
      if (i % every === 0) { g.moveTo(P[k[0]][0], P[k[0]][1]); g.lineTo(P[k[3]][0], P[k[3]][1]); }
      if (j % every === 0) { g.moveTo(P[k[0]][0], P[k[0]][1]); g.lineTo(P[k[1]][0], P[k[1]][1]); }
      g.stroke();
    }
  }
  return { g, proj };
}

// ---- marks shared by both views ----
export function ball(g, x, y, color, ring, r = 6) {
  g.beginPath();
  g.arc(x, y, r + 2, 0, Math.PI * 2);
  g.fillStyle = ring;
  g.fill();
  g.beginPath();
  g.arc(x, y, r, 0, Math.PI * 2);
  g.fillStyle = color;
  g.fill();
}

export function polyline(g, pts, color, { width = 2, dash = null, alpha = 1 } = {}) {
  if (pts.length < 2) return;
  g.save();
  g.globalAlpha = alpha;
  g.strokeStyle = color;
  g.lineWidth = width;
  g.lineJoin = 'round';
  g.lineCap = 'round';
  if (dash) g.setLineDash(dash);
  g.beginPath();
  g.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i += 1) g.lineTo(pts[i][0], pts[i][1]);
  g.stroke();
  g.restore();
}

// Indices of a path worth drawing up to step t: every step early on, then thinner (log spacing).
export function pathSteps(t) {
  const out = [];
  let s = 0;
  while (s <= t) { out.push(s); s = s < 200 ? s + 1 : Math.ceil(s * 1.01); }
  if (out[out.length - 1] !== t) out.push(t);
  return out;
}

// ---- log-scaled step axis ----
export const toAxis = (t, max) => Math.log1p(t) / Math.log1p(max);
export const fromAxis = (u, max) => Math.round(Math.expm1(u * Math.log1p(max)));
export function stepTicks(max) {
  const out = [0];
  for (let p = 1; p <= max; p *= 10) out.push(p);
  return out;
}

// ---- the error chart: one line per method over steps (log), a crosshair with values, direct labels ----
export function errorChart(host, { series, max, ymax, names, title }) {
  const W = Math.max(300, Math.min(1400, Math.round(host.clientWidth || 640)));
  const H = W < 480 ? 210 : 240;
  const narrow = W < 480;  // phones: the legend above names the lines, no end labels
  const m = { l: 40, r: narrow ? 14 : 122, t: 12, b: 34 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const X = (t) => m.l + toAxis(t, max) * iw;
  const Y = (v) => m.t + (1 - Math.min(v, ymax) / ymax) * ih;
  const yt = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5].filter((v) => v <= ymax + 1e-9);
  const id = uid('opc');
  let svg = `<svg class="op-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="${id}"><title id="${id}">${esc(title)}</title>`;
  for (const v of yt) svg += `<line class="op-grid" x1="${m.l}" x2="${m.l + iw}" y1="${Y(v)}" y2="${Y(v)}"/><text class="op-tick" x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  for (const t of stepTicks(max)) svg += `<line class="op-grid op-grid-x" x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${m.t + ih}"/><text class="op-tick" x="${X(t)}" y="${m.t + ih + 16}" text-anchor="middle">${fmtSteps(t)}</text>`;
  svg += `<text class="op-axis" x="${m.l + iw / 2}" y="${H - 2}" text-anchor="middle">steps (spaced by powers of ten)</text>`;
  svg += `<text class="op-axis" x="10" y="${m.t + ih / 2}" text-anchor="middle" transform="rotate(-90 10 ${m.t + ih / 2})">error</text>`;
  svg += `<line class="op-target" x1="${m.l}" x2="${m.l + iw}" y1="${Y(0.1)}" y2="${Y(0.1)}"/>`;
  // lines, sampled on the log axis
  const ends = [];
  for (const s of series) {
    const n = s.losses.length - 1;
    const pts = [];
    let last = -1;
    for (let k = 0; k <= 400; k += 1) {
      const t = Math.min(n, fromAxis(k / 400, max));
      if (t === last) continue;
      last = t;
      pts.push(`${X(t).toFixed(1)},${Y(s.losses[t]).toFixed(1)}`);
      if (t >= n) break;
    }
    svg += `<polyline class="op-line" data-m="${s.key}" points="${pts.join(' ')}"${s.dash ? ' stroke-dasharray="6 4"' : ''}/>`;
    ends.push({ key: s.key, x: X(n), y: Y(s.losses[n]) });
  }
  // direct labels at the right, nudged apart
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i += 1) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
  if (!narrow) for (const e of ends) svg += `<text class="op-endlabel" x="${m.l + iw + 8}" y="${e.y + 4}"><tspan class="op-swatch-t" data-m="${e.key}">●</tspan> ${esc(names[e.key])}</text>`;
  svg += `<g class="op-scrub"><line class="op-scrub-line" y1="${m.t}" y2="${m.t + ih}"/>${series.map((s) => `<circle class="op-scrub-dot" data-m="${s.key}" r="4"/>`).join('')}</g>`;
  svg += `<rect class="op-hit" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}"/></svg>`;
  host.innerHTML = `<div class="op-chart-box">${svg}<div class="op-tip" hidden></div></div>`;
  const root = host.querySelector('svg');
  const tip = host.querySelector('.op-tip');
  const scrub = root.querySelector('.op-scrub');
  const place = (t) => {
    scrub.querySelector('line').setAttribute('x1', X(t));
    scrub.querySelector('line').setAttribute('x2', X(t));
    series.forEach((s, i) => {
      const dot = scrub.querySelectorAll('circle')[i];
      const tt = Math.min(t, s.losses.length - 1);
      dot.setAttribute('cx', X(tt));
      dot.setAttribute('cy', Y(s.losses[tt]));
    });
  };
  const hit = root.querySelector('.op-hit');
  const show = (ev) => {
    const r = root.getBoundingClientRect();
    const x = (ev.clientX - r.left) / r.width * W;
    const t = fromAxis(Math.max(0, Math.min(1, (x - m.l) / iw)), max);
    place(t);
    tip.hidden = false;
    tip.innerHTML = `<strong>step ${fmtSteps(t)}</strong>${series.map((s) => `<span><i data-m="${s.key}"></i>${esc(names[s.key])}: ${err(s.losses[Math.min(t, s.losses.length - 1)])}</span>`).join('')}`;
    const left = Math.min(r.width - 190, Math.max(0, (X(t) / W) * r.width + 12));
    tip.style.left = `${left}px`;
  };
  hit.addEventListener('pointermove', show);
  hit.addEventListener('pointerdown', show);
  hit.addEventListener('pointerleave', () => { tip.hidden = true; if (current !== null) place(current); });
  let current = null;
  return { at(t) { current = t; place(t); } };
}

// ---- play button and log-scaled step slider ----
export function stepControl({ max, onChange, label = 'Step' }) {
  const wrap = el('div', { class: 'op-steps' });
  const play = el('button', { type: 'button', class: 'op-play', 'aria-label': 'Play' });
  const id = uid('ops');
  const lab = el('label', { for: id, class: 'op-steps-label' }, label);
  const input = el('input', { id, type: 'range', min: '0', max: '1000', value: '0', class: 'op-range' });
  const out = el('output', { class: 'op-steps-out', for: id });
  wrap.append(play, lab, input, out);
  let t = 0;
  let timer = null;
  const set = (v, from) => {
    t = Math.max(0, Math.min(max, v));
    if (from !== 'input') input.value = String(Math.round(toAxis(t, max) * 1000));
    out.textContent = `${fmtSteps(t)} of ${fmtSteps(max)}`;
    input.setAttribute('aria-valuetext', `step ${fmtSteps(t)}`);
    onChange(t);
  };
  input.addEventListener('input', () => set(fromAxis(Number(input.value) / 1000, max), 'input'));
  const stop = () => { if (timer) cancelAnimationFrame(timer); timer = null; play.dataset.state = 'paused'; play.setAttribute('aria-label', 'Play'); };
  play.addEventListener('click', () => {
    if (timer) { stop(); return; }
    let u = t >= max ? 0 : toAxis(t, max);
    play.dataset.state = 'playing';
    play.setAttribute('aria-label', 'Pause');
    const tick = () => {
      u = Math.min(1, u + 0.0045);
      set(fromAxis(u, max));
      if (u >= 1) { stop(); return; }
      timer = requestAnimationFrame(tick);
    };
    timer = requestAnimationFrame(tick);
  });
  play.dataset.state = 'paused';
  return { wrap, set, get: () => t, stop };
}

export const legend = (keys, names) => `<ul class="op-legend">${keys.map((k) => `<li><i data-m="${k}"></i>${esc(names[k])}</li>`).join('')}</ul>`;
export const bandLegend = (pal) => `<div class="op-bands" aria-hidden="true"><span>${lv('low error', 'error')}</span>${pal.ramp.map((c, i) => `<i style="background:${c}" title="${i === 0 ? `below ${LEVELS[0]}` : i === LEVELS.length ? `${LEVELS[i - 1]} and up` : `${LEVELS[i - 1]} to ${LEVELS[i]}`}"></i>`).join('')}<span>${lv('high', `${LEVELS[LEVELS.length - 1]}+`)}</span></div>`;
