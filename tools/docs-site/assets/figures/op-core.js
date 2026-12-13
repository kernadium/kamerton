// The family toy and the project's FP32 optimizer formulas, in the browser. Twin of gen/optimizer_toy.py: the same
// operations in the same order (binary64 forward and backward pass; every optimizer primitive rounded to binary32 with
// Math.fround, round to nearest, ties to even). tests/optimizer compares the two and checks the Newton-Schulz step and
// the Muon update against the project's canonical reference.
const R = Math.fround;
const fromBits = (b) => new Float32Array(new Uint32Array([b]).buffer)[0];

export const HABITS = ['cinema', 'hike', 'board games'];
export const MEMBERS = ['Dad', 'Son'];
// [film, rain, habit]: film and rain are +1 (yes) or -1 (no); habit 0 cinema, 1 hike, 2 board games
export const EVENINGS = [[1, 1, 0], [1, -1, 0], [-1, -1, 1], [-1, 1, 2]];
export const EVENING_NAMES = ['new film, raining', 'new film, dry', 'no new film, dry', 'no new film, raining'];
const C = 2;
export const HABIT_WEIGHTS = [[2 * C, 1 * C], [2 * C, -1 * C], [-2 * C, 0]];

export const NS = { a: fromBits(0x405C72B0), b: fromBits(0xC098CCCD), c: fromBits(0x40020419), floor: fromBits(0x33D6BF95), steps: 5 };
const MATCH_RMS = fromBits(0x3E4CCCCD);
export const BETA_ONE = R(0.9);
export const BETA_TWO = R(0.99);
export const EPSILON = R(1e-8);
export const MOMENTUM = R(0.9);
export const METHODS = ['gd', 'momentum', 'adamw', 'muon'];
export const METHOD_NAMES = { gd: 'Gradient descent', momentum: 'Gradient descent with momentum', adamw: 'AdamW', muon: 'Muon' };
export const METHOD_SHORT = { gd: 'Gradient descent', momentum: 'With momentum', adamw: 'AdamW', muon: 'Muon' };

// ---- forward and backward (binary64) ----
export function forward(W, b, film, rain) {
  const z = [W[0][0] * film + W[0][1] * rain + b[0], W[1][0] * film + W[1][1] * rain + b[1]];
  const o = [Math.tanh(z[0]), Math.tanh(z[1])];
  const s = HABIT_WEIGHTS.map((h) => h[0] * o[0] + h[1] * o[1]);
  const top = Math.max(s[0], s[1], s[2]);
  const e = s.map((v) => Math.exp(v - top));
  const total = e[0] + e[1] + e[2];
  return { z, o, s, p: e.map((v) => v / total), lse: top + Math.log(total) };
}

export function eveningTerms(W, b) {
  return EVENINGS.map(([film, rain, target]) => {
    const { o, s, p, lse } = forward(W, b, film, rain);
    const ds = p.map((v, j) => v - (j === target ? 1 : 0));
    const dz = [0, 1].map((k) => (HABIT_WEIGHTS[0][k] * ds[0] + HABIT_WEIGHTS[1][k] * ds[1] + HABIT_WEIGHTS[2][k] * ds[2]) * (1 - o[k] * o[k]));
    return { loss: lse - s[target], gW: [[dz[0] * film, dz[0] * rain], [dz[1] * film, dz[1] * rain]], gb: [dz[0], dz[1]], p, o };
  });
}

// A made-up dip in Dad's error (not part of the toy): -depth * (1 - d^2 / width^2)^2 within `width` of (cx, cy) and
// exactly nothing farther away.
export function dipTerms(W, dip) {
  if (!dip) return [0, 0, 0];
  const dx = W[0][0] - dip.cx;
  const dy = W[0][1] - dip.cy;
  const s = (dx * dx + dy * dy) / (dip.width * dip.width);
  if (s >= 1) return [0, 0, 0];
  const k = 4 * dip.depth * (1 - s) / (dip.width * dip.width);
  return [-dip.depth * (1 - s) * (1 - s), k * dx, k * dy];
}

export function lossAndGradient(W, b, dip) {
  const rows = eveningTerms(W, b);
  const n = rows.length;
  let loss = (rows[0].loss + rows[1].loss + rows[2].loss + rows[3].loss) / n;
  const gW = [0, 1].map((k) => [0, 1].map((i) => (rows[0].gW[k][i] + rows[1].gW[k][i] + rows[2].gW[k][i] + rows[3].gW[k][i]) / n));
  const gb = [0, 1].map((k) => (rows[0].gb[k] + rows[1].gb[k] + rows[2].gb[k] + rows[3].gb[k]) / n);
  if (dip) {
    const [dl, dx, dy] = dipTerms(W, dip);
    loss += dl;
    gW[0][0] += dx;
    gW[0][1] += dy;
  }
  return { loss, gW, gb };
}

// ---- Newton-Schulz, as the canonical reference's optimizer/muon/newton_schulz.py ----
function matmul(a, b) {
  return a.map((row) => b[0].map((_, c) => {
    let acc = 0;
    for (let s = 0; s < b.length; s += 1) acc = R(acc + R(row[s] * b[s][c]));
    return acc;
  }));
}
const transpose = (a) => a[0].map((_, c) => a.map((row) => row[c]));

export function newtonSchulz(d) {
  if (!d.some((row) => row.some((v) => v !== 0))) return d.map((row) => row.map(() => 0));
  const transposed = d.length > d[0].length;
  let x = transposed ? transpose(d) : d.map((row) => row.slice());
  let normSq = 0;
  for (const row of x) for (const v of row) normSq = R(normSq + R(v * v));
  const divisor = Math.max(R(Math.sqrt(normSq)), NS.floor);
  x = x.map((row) => row.map((v) => R(v / divisor)));
  for (let it = 0; it < NS.steps; it += 1) {
    const gram = matmul(x, transpose(x));
    const gram2 = matmul(gram, gram);
    const poly = gram.map((row, r) => row.map((v, c) => R(R(NS.b * v) + R(NS.c * gram2[r][c]))));
    const proj = matmul(poly, x);
    x = x.map((row, r) => row.map((v, c) => R(R(NS.a * v) + proj[r][c])));
  }
  return transposed ? transpose(x) : x;
}

// ---- one optimizer step; state values are binary32 numbers ----
export const newState = () => ({ m: [[0, 0], [0, 0]], v: [[0, 0], [0, 0]], mb: [0, 0], vb: [0, 0], p1: 1, p2: 1, t: 0 });

function adamwScalar(w, g, m, v, c1, c2, lr, mult) {
  const m2 = R(R(BETA_ONE * m) + R(R(1 - BETA_ONE) * g));
  const v2 = R(R(BETA_TWO * v) + R(R(1 - BETA_TWO) * R(g * g)));
  const dir = R(R(m2 / c1) / R(R(Math.sqrt(R(v2 / c2))) + EPSILON));
  return [R(R(w * mult) - R(lr * dir)), m2, v2];
}

function momentumScalar(g, m, beta) {
  const innovation = R(R(1 - beta) * g);
  const updated = R(R(beta * m) + innovation);
  return [updated, R(innovation + R(beta * updated))];
}

// Apply one update in place. gW and gb are binary64 raw gradients, rounded to binary32 first. Decay acts on the
// weights only. info.q receives Muon's Newton-Schulz output.
export function step(method, W, b, gW, gb, state, lr, wd, learnW, learnB, info) {
  const g = gW.map((row) => row.map(R));
  const gm = gb.map(R);
  const mult = R(1 - R(lr * wd));
  state.t += 1;
  if (method === 'adamw' || method === 'muon') { state.p1 = R(state.p1 * BETA_ONE); state.p2 = R(state.p2 * BETA_TWO); }
  const c1 = R(1 - state.p1);
  const c2 = R(1 - state.p2);
  if (method === 'muon') {
    const d = [[0, 0], [0, 0]];
    for (let k = 0; k < 2; k += 1) for (let i = 0; i < 2; i += 1) {
      if (learnW[k][i]) [state.m[k][i], d[k][i]] = momentumScalar(g[k][i], state.m[k][i], MOMENTUM);
    }
    const q = newtonSchulz(d);
    const rate = R(lr * R(MATCH_RMS * R(Math.sqrt(R(2)))));
    for (let k = 0; k < 2; k += 1) for (let i = 0; i < 2; i += 1) {
      if (learnW[k][i]) W[k][i] = R(R(W[k][i] * mult) - R(rate * q[k][i]));
    }
    if (info) info.q = q;
  }
  for (let k = 0; k < 2; k += 1) for (let i = 0; i < 2; i += 1) {
    if (!learnW[k][i] || method === 'muon') continue;
    if (method === 'gd') W[k][i] = R(R(W[k][i] * mult) - R(lr * g[k][i]));
    else if (method === 'momentum') {
      let d;
      [state.m[k][i], d] = momentumScalar(g[k][i], state.m[k][i], MOMENTUM);
      W[k][i] = R(R(W[k][i] * mult) - R(lr * d));
    } else [W[k][i], state.m[k][i], state.v[k][i]] = adamwScalar(W[k][i], g[k][i], state.m[k][i], state.v[k][i], c1, c2, lr, mult);
  }
  for (let k = 0; k < 2; k += 1) {
    if (!learnB[k]) continue;
    if (method === 'gd') b[k] = R(b[k] - R(lr * gm[k]));
    else if (method === 'momentum') {
      let d;
      [state.mb[k], d] = momentumScalar(gm[k], state.mb[k], MOMENTUM);
      b[k] = R(b[k] - R(lr * d));
    } else [b[k], state.mb[k], state.vb[k]] = adamwScalar(b[k], gm[k], state.mb[k], state.vb[k], c1, c2, lr, 1);
  }
}

export const MUON_SHAPE_FACTOR = R(MATCH_RMS * R(Math.sqrt(R(2))));

// ---- scenes (the stored facts carry the same starts; the tests compare them) ----
export const ONE = { learnW: [[true, true], [false, false]], learnB: [false, false] };
export const TWO = { learnW: [[true, true], [true, true]], learnB: [true, true] };

export function sceneStart(toy, scene) {
  const s = toy.starts[scene];
  return { W: s.W.map((row) => row.map(R)), b: s.b.map(R), ...(scene === 'family' ? TWO : ONE) };
}

// Train from a start. Returns the toy's own error before each step (a made-up dip only shapes the steps), the first step below target, the path of all six values,
// and for Muon the measured row lengths and angle of each Newton-Schulz output (approximate, never exact).
export function run(start, method, lr, steps, { wd = 0, dip = null, target = 0.1, rows = false } = {}) {
  const W = start.W.map((r) => r.slice());
  const b = start.b.slice();
  const state = newState();
  const rate = R(lr);
  const decay = R(wd);
  const losses = new Float64Array(steps + 1);
  const path = new Float32Array((steps + 1) * 6);
  const muon = rows && method === 'muon' ? new Float64Array((steps + 1) * 3).fill(NaN) : null;
  let below = null;
  for (let t = 0; t <= steps; t += 1) {
    const { loss, gW, gb } = lossAndGradient(W, b, dip);
    losses[t] = dip ? loss - dipTerms(W, dip)[0] : loss;
    path.set([W[0][0], W[0][1], W[1][0], W[1][1], b[0], b[1]], t * 6);
    if (below === null && losses[t] < target) below = t;
    if (t === steps) break;
    const info = muon ? {} : null;
    step(method, W, b, gW, gb, state, rate, decay, start.learnW, start.learnB, info);
    if (info?.q) {
      const q = info.q;
      const n0 = Math.hypot(q[0][0], q[0][1]);
      const n1 = Math.hypot(q[1][0], q[1][1]);
      const cos = (q[0][0] * q[1][0] + q[0][1] * q[1][1]) / (n0 * n1);
      muon.set([n0, n1, Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI], t * 3);
    }
  }
  return { losses, below, path, muon, W, b };
}

// Gradient descent's rate: its first step from the slope start is as long as AdamW's first step there.
export function rateForDescent(toy, lrAdaptive) {
  const s = sceneStart(toy, 'slope');
  const W = s.W.map((r) => r.slice());
  const b = s.b.slice();
  const { gW, gb } = lossAndGradient(W, b);
  const before = [W[0][0], W[0][1]];
  step('adamw', W, b, gW, gb, newState(), R(lrAdaptive), 0, s.learnW, s.learnB);
  const len = Math.hypot(W[0][0] - before[0], W[0][1] - before[1]);
  return R(len / Math.hypot(R(gW[0][0]), R(gW[0][1])));
}

// Dad's error over his two weights, everything else held: a grid for the surface and the top view.
export function surface(start, box, n, { dip = null, others } = {}) {
  const W = (others || start).W.map((r) => r.slice());
  const b = (others || start).b.slice();
  const [x0, x1, y0, y1] = box;
  const z = new Float64Array(n * n);
  for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) {
    W[0][0] = x0 + (x1 - x0) * i / (n - 1);
    W[0][1] = y0 + (y1 - y0) * j / (n - 1);
    z[j * n + i] = lossAndGradient(W, b, dip).loss;
  }
  return z;
}

// The error over one member's two weights with everything else where it is now (a current slice).
export function slice(values, member, box, n) {
  const W = [[values[0], values[1]], [values[2], values[3]]];
  const b = [values[4], values[5]];
  const [x0, x1, y0, y1] = box;
  const z = new Float64Array(n * n);
  for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) {
    W[member][0] = x0 + (x1 - x0) * i / (n - 1);
    W[member][1] = y0 + (y1 - y0) * j / (n - 1);
    z[j * n + i] = lossAndGradient(W, b).loss;
  }
  return z;
}
