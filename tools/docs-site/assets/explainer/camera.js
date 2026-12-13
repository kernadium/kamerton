// Follow camera for narrow stages.
//
// On a phone the whole 16:9 scene shrinks until its labels are 4 to 5 px. Below FOLLOW_BELOW px of stage width
// the player instead keeps the scene at a readable scale and moves a window over it (the stage becomes 4:3,
// phones have height to spare). For every step the window frames that step's focus (the step's own focus
// metadata, or else the values its narration says, in the order it says them, and what the step changes) at
// the smallest zoom where every text in view renders at FLOOR_PX or more and scene titles at TITLE_PX or more.
// It is placed so that no label is cut by the window's edge or hidden under an overlay such as the
// you-are-here panel, and, where it can be, no box that holds a label is sliced either.
//
// Everything here is a pure function of the scene measurements, so the cameras, and with them every frame, are
// a pure function of the playhead.
export const FOLLOW_BELOW = 600;   // px of stage width; wider stages keep the desktop composition
export const PHONE_ASPECT = 3 / 4; // stage height / width on narrow stages
export const FLOOR_PX = 11.5;      // the 11 px floor with a margin for rounding and hinting
export const TITLE_PX = 14.5;      // the 14 px floor for scene titles, with the same margin

/** A world rect {x0, y0, x1, y1}. */
export const rectOf = (c) => ({ x0: c.x, y0: c.y, x1: c.x + c.w, y1: c.y + c.h });
export const camOf = (r) => ({ x: r.x0, y: r.y0, w: r.x1 - r.x0, h: r.y1 - r.y0 });
export const union = (a, b) => (!a ? b : !b ? a : { x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0), x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1) });
export const intersect = (a, b) => {
  const r = { x0: Math.max(a.x0, b.x0), y0: Math.max(a.y0, b.y0), x1: Math.min(a.x1, b.x1), y1: Math.min(a.y1, b.y1) };
  return r.x1 > r.x0 && r.y1 > r.y0 ? r : null;
};
const area = (r) => (r ? (r.x1 - r.x0) * (r.y1 - r.y0) : 0);
const overlaps = (a, b) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

/** A camera {x, y, w, h} grown around its centre to aspect h/w = asp (never smaller). */
export function toAspect(c, asp) {
  let w = c.w, h = c.h;
  if (h / w < asp) h = w * asp; else w = h / asp;
  return { x: c.x + (c.w - w) / 2, y: c.y + (c.h - h) / 2, w, h };
}

/**
 * Where a w x h window may sit: inside `bounds`, or centred on it in an axis where it is the larger.
 * Returns the [min, max] ranges for the window's top-left corner.
 */
function ranges(bounds, w, h) {
  const rx = bounds.x1 - bounds.x0 >= w ? [bounds.x0, bounds.x1 - w] : [(bounds.x0 + bounds.x1 - w) / 2, (bounds.x0 + bounds.x1 - w) / 2];
  const ry = bounds.y1 - bounds.y0 >= h ? [bounds.y0, bounds.y1 - h] : [(bounds.y0 + bounds.y1 - h) / 2, (bounds.y0 + bounds.y1 - h) / 2];
  return { rx, ry };
}
const clampTo = (v, [a, b]) => Math.max(a, Math.min(b, v));

/**
 * How a window at (x, y), w x h, treats the texts: `cut` counts texts it crosses (partly in view: a label is
 * shown whole or not at all, so a title too wide for the window is framed out rather than sliced); `covered`
 * counts texts in view that an overlay hides (blocks are fractions of the stage); `inView` lists the texts it
 * shows.
 */
export function judge(texts, x, y, w, h, blocks, px) {
  // Clean means at least 1 px inside the window, or at least 1.5 px clear of it; anything between (a label
  // touching an edge, even by a fraction of a pixel) counts as cut. Stricter than the label lint either way.
  const inM = px, outM = 1.5 * px;
  const win = { x0: x, y0: y, x1: x + w, y1: y + h };
  const over = blocks.map((b) => ({ x0: x + b.x0 * w, y0: y + b.y0 * h, x1: x + b.x1 * w, y1: y + b.y1 * h }));
  let cut = 0, covered = 0;
  const inView = [];
  for (const t of texts) {
    if (!(t.x0 < win.x1 + outM && t.x1 > win.x0 - outM && t.y0 < win.y1 + outM && t.y1 > win.y0 - outM)) continue;
    inView.push(t);
    const inside = t.x0 >= win.x0 + inM && t.x1 <= win.x1 - inM && t.y0 >= win.y0 + inM && t.y1 <= win.y1 - inM;
    if (!inside) cut++;
    if (over.some((o) => overlaps(t, o))) covered++;
  }
  return { cut, covered, inView };
}

/** Candidate positions for one axis: the wanted one, the range ends, and every position that puts a text or
 *  target edge just inside or just outside a window edge (so nothing is cut there). */
function candidates(want, range, size, items, lo, hi, gap) {
  const out = new Set([clampTo(want, range), range[0], range[1]]);
  for (const t of items) {
    for (const v of [t[lo] - gap, t[hi] + gap, t[hi] + gap - size, t[lo] - gap - size]) {
      if (v >= range[0] - 1e-9 && v <= range[1] + 1e-9) out.add(v);
    }
  }
  return [...out];
}

/** The weighted centre of the targets. */
function centre(targets) {
  let sx = 0, sy = 0, sw = 0;
  for (const t of targets) { const w = t.w ?? 1; sx += w * (t.x0 + t.x1) / 2; sy += w * (t.y0 + t.y1) / 2; sw += w; }
  return sw ? { x: sx / sw, y: sy / sw } : null;
}

/**
 * Best top-left corner for a w x h window: the values the narration says shown whole above all (their weight
 * outranks a cut label: `frame` then moves closer until nothing is cut), no label cut, none under an overlay,
 * then as much other target weight shown whole as fits (what the step changes), then closest to the
 * targets' weighted centre.
 */
function place(targets, bounds, texts, w, h, blocks, s, cards = []) {
  const tol = 1 / s;                // one screen pixel
  const gap = 3 / s;                // three screen pixels between a label and the window edge
  const { rx, ry } = ranges(bounds, w, h);
  const c = centre(targets) || { x: (bounds.x0 + bounds.x1) / 2, y: (bounds.y0 + bounds.y1) / 2 };
  const wantX = clampTo(c.x - w / 2, rx), wantY = clampTo(c.y - h / 2, ry);
  const reach = (t) => t.x1 > rx[0] - w && t.x0 < rx[1] + 2 * w && t.y1 > ry[0] - h && t.y0 < ry[1] + 2 * h;
  const near = texts.filter(reach), nearCards = cards.filter(reach);
  const score = (x, y) => {
    const j = judge(near, x, y, w, h, blocks, tol);
    let shown = 0, sliced = 0;
    for (const t of targets) if (t.x0 >= x - tol && t.x1 <= x + w + tol && t.y0 >= y - tol && t.y1 <= y + h + tol) shown += t.w ?? 1;
    // A box that holds a label (a cell, a chip) is shown whole, clear of the overlays, or left out where it can
    // be: no slivers at the edge, no box half under the you-are-here panel.
    const over = blocks.map((o) => ({ x0: x + o.x0 * w, y0: y + o.y0 * h, x1: x + o.x1 * w, y1: y + o.y1 * h }));
    for (const c of nearCards) {
      if (!(c.x0 < x + w && c.x1 > x && c.y0 < y + h && c.y1 > y)) continue;
      if (!(c.x0 >= x - tol && c.x1 <= x + w + tol && c.y0 >= y - tol && c.y1 <= y + h + tol) || over.some((o) => overlaps(c, o))) sliced++;
    }
    return { j, v: j.cut * 1000 + j.covered * 1000 - shown * 40 + sliced * 30 + (Math.abs(x - wantX) / w + Math.abs(y - wantY) / h) * 6 };
  };
  const items = [...near, ...targets, ...nearCards];
  // Separable search: the best x positions at the wanted y, then every y for those, then x again for the best.
  const xs = candidates(wantX, rx, w, items, 'x0', 'x1', gap).map((x) => ({ x, v: score(x, wantY).v })).sort((a, b) => a.v - b.v).slice(0, 12);
  const ys = candidates(wantY, ry, h, items, 'y0', 'y1', gap);
  let best = null;
  for (const { x } of xs) for (const y of ys) { const r = score(x, y); if (!best || r.v < best.v) best = { x, y, ...r }; }
  for (const x of candidates(wantX, rx, w, items, 'x0', 'x1', gap)) { const r = score(x, best.y); if (r.v < best.v) best = { x, y: best.y, ...r }; }
  return best;
}

/**
 * Frame one step.
 *   targets what the step is about: world rects with a weight w (what it changes; the values its narration says)
 *   bounds  world rect the window should stay in (the step's desktop frame, with a little overhang)
 *   texts   visible texts near the frame: {x0, y0, x1, y1, f (smallest font size, world units), title}
 *   cards   boxes that hold a label (cells, chips): kept whole or out of view where possible
 *   stage   {w, h} in px;  blocks: overlay rects as fractions of the stage
 *   s0      starting scale, px per world unit (the desktop frame's);  sMax: the largest zoom allowed
 * Returns the camera {x, y, w, h} with s (px per unit), and how many labels it cuts or hides (normally 0).
 */
export function frame({ targets, bounds, texts, cards = [], stage, blocks = [], s0, sMax = Infinity }) {
  let s = s0;
  let best = null;
  for (let iter = 0; iter < 12; iter++) {
    const w = stage.w / s, h = stage.h / s;
    best = place(targets, bounds, texts, w, h, blocks, s, cards);
    // The smallest text in view sets the zoom; titles have their own floor.
    let need = s;
    for (const t of best.j.inView) need = Math.max(need, (t.title ? TITLE_PX : FLOOR_PX) / t.f);
    if (need <= s * 1.0005 || s >= sMax) break;
    s = Math.min(sMax, need * 1.0005);
  }
  // Still a label cut or hidden at this zoom: closer in, step by step, adopting a closer framing only when it
  // cuts or hides fewer labels (closer only makes text larger, so the floor still holds).
  let bestS = s;
  for (let k = 1, s2 = s; (best.j.cut || best.j.covered) && k <= 12; k++) {
    s2 *= 1.07;
    if (s2 > sMax) break;
    const b2 = place(targets, bounds, texts, stage.w / s2, stage.h / s2, blocks, s2, cards);
    if (b2.j.cut + b2.j.covered < best.j.cut + best.j.covered) { best = b2; bestS = s2; }
  }
  return { x: best.x, y: best.y, w: stage.w / bestS, h: stage.h / bestS, s: bestS, cuts: best.j.cut, covered: best.j.covered };
}

/** A camera moved by (dx, dy) world units, kept inside `bounds` as `frame` keeps it. */
export function panned(cam, dx, dy, bounds) {
  const { rx, ry } = ranges(bounds, cam.w, cam.h);
  return { ...cam, x: clampTo(cam.x + dx, rx), y: clampTo(cam.y + dy, ry) };
}
