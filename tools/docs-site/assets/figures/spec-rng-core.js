// The project's random-number generator, implemented exactly as specified, for the docs figures.
// Philox4x32-10 counter-based permutation, the "full24" bits-to-uniform conversion, the bounded
// indexed Marsaglia polar normal sampler with correctly rounded binary32 log, division and square
// root, and the fan-in starting-weight scales. Pure functions: no DOM, no hidden state.
// Proven bit-exact against the specification's known-answer vectors by tests/prng/check_kat.mjs.

const fr = Math.fround;
const TWO32 = 4294967296;
const M0 = 0xd2511f53, M1 = 0xcd9e8d57;          // Philox multipliers
const W0 = 0x9e3779b9, W1 = 0xbb67ae85;          // key increments ("Weyl" constants)
export const CONSTANTS = { multipliers: [M0, M1], keyIncrements: [W0, W1], rounds: 10 };
export const NORMAL_STREAM_BASE = 0x1800000000000000n;
export const STREAMS_PER_MATRIX = 128;
export const MAX_ATTEMPTS = 256;
export const MAX_ORDINAL = 300000001;
const MASK64 = 0xffffffffffffffffn;

// ---------- exact 32-bit word arithmetic ----------
// Unsigned 32 x 32 -> 64-bit product, returned as high and low words. Exact: 16-bit halves keep
// every partial product and sum below 2^53.
function mulhilo(a, b, out, i) {
  const ah = a >>> 16, al = a & 0xffff, bh = b >>> 16, bl = b & 0xffff;
  const m1 = ah * bl, m2 = al * bh;
  const t = al * bl + ((m1 & 0xffff) + (m2 & 0xffff)) * 65536;
  out[i] = (ah * bh + Math.floor(m1 / 65536) + Math.floor(m2 / 65536) + Math.floor(t / TWO32)) >>> 0;
  out[i + 1] = t >>> 0;
}
const prod = new Uint32Array(4);

/** Philox4x32-10: counter words (c0..c3) and key words (k0, k1) -> four 32-bit output words. */
export function philox4x32_10(c0, c1, c2, c3, k0, k1, out = new Uint32Array(4)) {
  c0 >>>= 0; c1 >>>= 0; c2 >>>= 0; c3 >>>= 0; k0 >>>= 0; k1 >>>= 0;
  for (let round = 0; round < 10; round++) {
    mulhilo(M0, c0, prod, 0);                    // (product_zero_high, product_zero_low)
    mulhilo(M1, c2, prod, 2);                    // (product_one_high, product_one_low)
    const n0 = (prod[2] ^ c1 ^ k0) >>> 0;
    const n2 = (prod[0] ^ c3 ^ k1) >>> 0;
    c1 = prod[3]; c3 = prod[1]; c0 = n0; c2 = n2;
    if (round < 9) { k0 = (k0 + W0) >>> 0; k1 = (k1 + W1) >>> 0; }
  }
  out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
  return out;
}

/** Split an unsigned 64-bit value (BigInt or safe integer) into [low word, high word]. */
export function words64(v) {
  const b = BigInt(v);
  if (b < 0n || b > MASK64) throw new RangeError('value must be an unsigned 64-bit integer');
  return [Number(b & 0xffffffffn), Number(b >> 32n)];
}

/** One word by random access: (key, stream, block counter, lane). */
export function wordAt(key, stream, blockCounter, lane) {
  const [k0, k1] = words64(key), [s0, s1] = words64(stream), [b0, b1] = words64(blockCounter);
  return philox4x32_10(b0, b1, s0, s1, k0, k1)[lane];
}

// ---------- full24: bits to a uniform number in [0, 1) ----------
/** round32((word >> 8) * 2^-24): one of 2^24 exact binary32 values; the low 8 bits are dropped. */
export const uniform24 = (word) => fr((word >>> 8) * 5.9604644775390625e-8);

// ---------- binary32 helpers ----------
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function bits32(x) { f32[0] = x; return u32[0]; }
export function fromBits32(b) { u32[0] = b >>> 0; return f32[0]; }
export const hex32 = (x) => bits32(x).toString(16).padStart(8, '0');
function nextUp32(x) { if (x === 0) return fromBits32(1); const b = bits32(x); return x > 0 ? fromBits32(b + 1) : fromBits32(b - 1); }
function nextDown32(x) { return -nextUp32(-x); }

// Exact dyadic form of a finite double: [numerator, power-of-two denominator] as BigInts.
function dyadic(x) {
  let k = 0n;
  while (!Number.isInteger(x)) { x *= 2; k++; }
  return [BigInt(x), 1n << k];
}

// ---------- correctly rounded binary32 log, division and square root ----------
// Division and square root: one binary64 operation then one rounding to binary32 is correctly
// rounded, because binary64 has more than 2 * 24 + 2 bits (double rounding is innocuous).
export const div32 = (a, b) => fr(a / b);
export const sqrt32 = (a) => fr(Math.sqrt(a));

// log: a fast binary64 path, accepted only when it lies far (2^-40 relative) from every binary32
// rounding boundary; otherwise an exact fixed-point evaluation (256 fraction bits, error below
// 2^-240) decides the rounding against the exact midpoint.
const P = 256n, ERR = 1n << 16n;                 // ERR = 2^-240 in units of 2^-256
function atanhFixed(num, den) {                  // atanh(num/den) * 2^P for 0 <= num/den < 1/2
  const T = (num << P) / den, T2 = (T * T) >> P;
  let term = T, sum = 0n;
  for (let k = 1n; term !== 0n; k += 2n) { sum += term / k; term = (term * T2) >> P; }
  return sum;
}
let LN2 = 0n;
function lnFixed(x) {                            // ln(x) * 2^P for a positive finite binary32 x
  if (!LN2) LN2 = 2n * atanhFixed(1n, 3n);
  const b = bits32(x), ef = (b >>> 23) & 0xff;
  let M = BigInt(ef ? (b & 0x7fffff) | 0x800000 : b & 0x7fffff);
  let e = (ef ? ef : 1) - 150;                   // x = M * 2^e
  const k = BigInt(M.toString(2).length - 1);
  e += Number(k);                                // x = (M / 2^k) * 2^e, M / 2^k in [1, 2)
  let D = 1n << k;
  if (M * M > (D * D) << 1n) { D <<= 1n; e += 1; } // fold into [sqrt(1/2), sqrt(2))
  const neg = M < D;
  const series = 2n * atanhFixed(neg ? D - M : M - D, M + D);
  return BigInt(e) * LN2 + (neg ? -series : series);
}
/** Round the exact value L * 2^-P to binary32, deciding against the exact midpoints. */
function roundFixed32(L) {
  const f = fr(Number(L) * 2 ** -256);
  const hi = nextUp32(f), lo = nextDown32(f);
  const toFixed = (m) => { const [n, d] = dyadic(Math.abs(m)); const v = (n << P) / d; return m < 0 ? -v : v; };
  const mHi = toFixed((f + hi) / 2), mLo = toFixed((f + lo) / 2);
  if (L > mHi + ERR) return hi;
  if (L < mLo - ERR) return lo;
  if ((L - mHi < ERR && mHi - L < ERR) || (L - mLo < ERR && mLo - L < ERR)) throw new Error('log32: rounding undecided');
  return f;
}
let exactCalls = 0, fallbacks = 0;
export const exactLogCalls = () => exactCalls;
export const fastPathFallbacks = () => fallbacks;
/** Correctly rounded binary32 natural logarithm of a positive finite binary32 value. */
export function log32Exact(x) {
  if (!(x > 0) || !Number.isFinite(x) || fr(x) !== x) throw new RangeError('log32 needs a positive finite binary32 value');
  if (x === 1) return 0;
  exactCalls++;
  return roundFixed32(lnFixed(x));
}
export function log32(x) {
  if (!(x > 0) || !Number.isFinite(x) || fr(x) !== x) throw new RangeError('log32 needs a positive finite binary32 value');
  if (x === 1) return 0;
  const y = Math.log(x), f = fr(y);
  const lo = (f + nextDown32(f)) / 2, hi = (f + nextUp32(f)) / 2;
  const margin = Math.abs(y) * 9.094947017729282e-13;    // 2^-40, thousands of binary64 ulps
  if (y - lo > margin && hi - y > margin) return f;
  fallbacks++;
  return log32Exact(x);
}

// ---------- the bounded indexed Marsaglia polar normal sampler ----------
/** Stream id for a matrix's normal draws: 0x1800000000000000 + ordinal * 128 + floor(attempt / 2). */
export function normalStream(ordinal, attempt) {
  return NORMAL_STREAM_BASE + BigInt(ordinal) * 128n + BigInt(attempt >> 1);
}
const block = new Uint32Array(4);
/**
 * Standard normal sample for (seed, random-matrix ordinal, element index), exactly as specified.
 * With trace = true it also returns every intermediate value of every attempt.
 */
export function normalAt(seed, ordinal, element, trace = false) {
  if (!Number.isInteger(ordinal) || ordinal < 0 || ordinal > MAX_ORDINAL) throw new RangeError('ordinal out of range');
  const [k0, k1] = words64(seed), [e0, e1] = words64(element);
  const attempts = trace ? [] : null;
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    if ((attempt & 1) === 0) {                   // attempts 2j and 2j+1 share one Philox block
      const off = ordinal * 128 + (attempt >> 1);   // < 2^36, exact
      philox4x32_10(e0, e1, off % TWO32, 0x18000000 + Math.floor(off / TWO32), k0, k1, block);
    }
    const lane = 2 * (attempt & 1);
    const w1 = block[lane], w2 = block[lane + 1];
    const first = uniform24(w1), second = uniform24(w2);
    const v1 = fr(fr(2 * first) - 1), v2 = fr(fr(2 * second) - 1);
    const s = fr(fr(v1 * v1) + fr(v2 * v2));
    const ok = s > 0 && s < 1;
    let z = null, logS, numerator, quotient, multiplier;
    if (ok) {
      logS = log32(s);
      numerator = fr(-2 * logS);
      quotient = div32(numerator, s);
      multiplier = sqrt32(quotient);
      z = fr(v1 * multiplier);
    }
    if (trace) attempts.push({ attempt, stream: normalStream(ordinal, attempt), lane, w1, w2, first, second, v1, v2, s, ok, logS, numerator, quotient, multiplier, z });
    if (ok) return trace ? { z, attempts } : z;
  }
  const err = new Error('normal_sampler_window_exhausted');
  err.attempts = attempts;
  throw err;
}

// ---------- starting-weight scales ----------
// Exact binary32 round-to-nearest-even of 1 / sqrt(n) for a positive integer n.
function invSqrtAbove(m, N) {                    // is 1/sqrt(N) above the positive double m?
  const [n, d] = dyadic(m);
  return n * n * N < d * d;
}
export function invSqrt32(n) {
  const N = BigInt(n);
  if (N < 1n) throw new RangeError('n must be a positive integer');
  let f = fr(1 / Math.sqrt(Number(N)));
  const up = nextUp32(f), dn = nextDown32(f);
  if (invSqrtAbove((f + up) / 2, N)) f = up;
  else if (!invSqrtAbove((f + dn) / 2, N)) f = dn;
  return f;
}

/** Parameter registry of the network: name, role, shape (rows = outputs), fan-in and random-matrix ordinal. */
export function parameterRegistry({ inputWidth, modelWidth, intermediateWidth, blockCount, outputWidth, outputBias = true }) {
  const p = [];
  p.push({ name: 'input_projection.weight', role: 'input_projection', kind: 'matrix', shape: [modelWidth, inputWidth], fanIn: inputWidth, ordinal: 0 });
  for (let b = 0; b < blockCount; b++) {
    const pre = `blocks.${String(b).padStart(8, '0')}`;
    p.push({ name: `${pre}.normalization_scale`, role: 'normalization_scale', kind: 'one', shape: [modelWidth] });
    p.push({ name: `${pre}.up_projection.weight`, role: 'up_projection', kind: 'matrix', shape: [intermediateWidth, modelWidth], fanIn: modelWidth, ordinal: 1 + 3 * b });
    p.push({ name: `${pre}.gate_projection.weight`, role: 'gate_projection', kind: 'matrix', shape: [intermediateWidth, modelWidth], fanIn: modelWidth, ordinal: 2 + 3 * b });
    p.push({ name: `${pre}.down_projection.weight`, role: 'down_projection', kind: 'matrix', shape: [modelWidth, intermediateWidth], fanIn: intermediateWidth, ordinal: 3 + 3 * b, depth: blockCount });
  }
  p.push({ name: 'final_normalization.normalization_scale', role: 'final_normalization', kind: 'one', shape: [modelWidth] });
  p.push({ name: 'output_projection.weight', role: 'output_projection', kind: 'matrix', shape: [outputWidth, modelWidth], fanIn: modelWidth, ordinal: 1 + 3 * blockCount });
  if (outputBias) p.push({ name: 'output_projection.bias', role: 'output_bias', kind: 'zero', shape: [outputWidth] });
  for (const q of p) {
    if (q.kind !== 'matrix') continue;
    q.baseScale = invSqrt32(q.fanIn);
    q.depthScale = q.depth ? invSqrt32(q.depth) : 1;
    q.scale = q.depth ? fr(q.baseScale * q.depthScale) : q.baseScale;
  }
  return p;
}

/** Starting value of one element: round32(normal * scale), or the fixed 1 / 0 of the deterministic roles. */
export function startingValue(seed, param, element) {
  if (param.kind === 'one') return 1;
  if (param.kind === 'zero') return 0;
  return fr(normalAt(seed, param.ordinal, element) * param.scale);
}

/** The tiny network of the documentation (the teaching run of the reference implementation). */
export const TINY = { inputWidth: 2, modelWidth: 2, intermediateWidth: 2, blockCount: 1, outputWidth: 2, outputBias: true };

/** Parse a seed typed as hexadecimal (0x...) or decimal; returns a BigInt or null. */
export function parseSeed(text) {
  const t = String(text).trim().replace(/[_\s]/g, '').toLowerCase();
  if (!/^(0x[0-9a-f]{1,16}|[0-9]{1,20})$/.test(t)) return null;
  const v = BigInt(t);
  return v <= MASK64 ? v : null;
}
export const hex64 = (v) => '0x' + BigInt(v).toString(16).padStart(16, '0');
