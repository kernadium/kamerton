// Number-format definitions and exact rounding, the browser twin of gen/number_formats.py.
// Pure functions, no DOM. tests/numbers/test_number_formats.py runs this file under node and requires the
// same counts, steps and range ends as the Python generator, and checks the rounding against NumPy.

// fraction bits m, exponent bits e, bias, rule for the all-ones exponent:
// 'ieee' infinity and NaN; 'fn' no infinity, NaN only at S.1111.111; 'fnuz' no infinity, no -0, NaN at 1000 0000.
export const FORMATS = {
  fp32: { key: 'fp32', name: 'FP32', e: 8, m: 23, bias: 127, rule: 'ieee', role: 'computes' },
  bf16: { key: 'bf16', name: 'BF16', e: 8, m: 7, bias: 127, rule: 'ieee', role: 'computes' },
  fp16: { key: 'fp16', name: 'FP16', e: 5, m: 10, bias: 15, rule: 'ieee', role: 'context' },
  e4m3fn: { key: 'e4m3fn', name: 'FP8 E4M3FN', short: 'FP8 E4M3FN', e: 4, m: 3, bias: 7, rule: 'fn', role: 'context' },
  e5m2: { key: 'e5m2', name: 'FP8 E5M2', short: 'FP8 E5M2', e: 5, m: 2, bias: 15, rule: 'ieee', role: 'context' },
  e4m3fnuz: { key: 'e4m3fnuz', name: 'FP8 E4M3FNUZ', e: 4, m: 3, bias: 8, rule: 'fnuz', role: 'context' },
  e5m2fnuz: { key: 'e5m2fnuz', name: 'FP8 E5M2FNUZ', e: 5, m: 2, bias: 16, rule: 'fnuz', role: 'context' },
  tf32: { key: 'tf32', name: 'TF32', e: 8, m: 10, bias: 127, rule: 'ieee', role: 'grid' },
  int8: { key: 'int8', name: 'INT8', int: true, bits: 8, role: 'context' },
  int4: { key: 'int4', name: 'INT4', int: true, bits: 4, role: 'context' },
};
export const MAIN = ['fp32', 'bf16', 'fp16', 'e4m3fn', 'e5m2', 'int8', 'int4'];
export const bitsOf = (f) => (f.int ? f.bits : 1 + f.e + f.m);

const p2 = (k) => 2 ** k; // exact for the exponents used here (-1074 .. 1023)

// ---- counts and range from the decode rule ----
export function specials(f) {
  if (f.rule === 'ieee') return { nan: 2 * (p2(f.m) - 1), inf: 2, zeros: 2 };
  if (f.rule === 'fn') return { nan: 2, inf: 0, zeros: 2 };
  return { nan: 1, inf: 0, zeros: 1 };
}
export function distinctFinite(f) {
  if (f.int) return p2(f.bits);
  const s = specials(f);
  return p2(bitsOf(f)) - s.nan - s.inf - (s.zeros - 1);
}
export const valuesOneToTwo = (f) => (f.int ? 1 : p2(f.m));
export function largest(f) {
  if (f.int) return p2(f.bits - 1) - 1;
  if (f.rule === 'ieee') return (2 - p2(-f.m)) * p2(p2(f.e) - 2 - f.bias);
  if (f.rule === 'fn') return (2 - 2 * p2(-f.m)) * p2(p2(f.e) - 1 - f.bias); // all-ones exponent, fraction one below all ones
  return (2 - p2(-f.m)) * p2(p2(f.e) - 1 - f.bias);                        // fnuz: every exponent field is finite
}
// Exponent of the top binade: the all-ones field is finite for 'fn' and 'fnuz', reserved for 'ieee'.
const topExponent = (f) => p2(f.e) - (f.rule === 'ieee' ? 2 : 1) - f.bias;
// The value just below the largest one (same binade, one step down) and the gap between them; exact in doubles.
export const predecessorOfLargest = (f) => (f.int ? largest(f) - 1 : largest(f) - p2(topExponent(f) - f.m));
export const gapAtTop = (f) => largest(f) - predecessorOfLargest(f);
// Where +1 stops: every whole number up to 2^(m+1) is stored; there, adding 1 is a tie that rounds back down.
export const integerLimit = (f) => (f.int ? null : p2(f.m + 1));
export const smallestNormal = (f) => p2(1 - f.bias);
export const smallestSubnormal = (f) => p2(1 - f.bias - f.m);
export const nextAfterOne = (f) => (f.int ? 2 : 1 + p2(-f.m));

// ---- exact decimal text of a double (every double is a dyadic rational) ----
const F64 = new Float64Array(1);
const U32 = new Uint32Array(F64.buffer);
export function exactDecimal(x) {
  if (!Number.isFinite(x)) return String(x);
  if (x === 0) return Object.is(x, -0) ? '-0' : '0';
  const neg = x < 0;
  F64[0] = Math.abs(x);
  const hi = U32[1], lo = U32[0];
  const expField = (hi >>> 20) & 0x7ff;
  let mant = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo);
  let e2;
  if (expField === 0) e2 = -1074; else { mant |= 1n << 52n; e2 = expField - 1075; }
  let text;
  if (e2 >= 0) text = (mant << BigInt(e2)).toString();
  else {
    const k = -e2; // value = mant / 2^k = mant * 5^k / 10^k
    const digits = (mant * 5n ** BigInt(k)).toString().padStart(k + 1, '0');
    text = `${digits.slice(0, -k)}.${digits.slice(-k)}`.replace(/0+$/, '').replace(/\.$/, '');
  }
  return (neg ? '-' : '') + text;
}

// Group the integer part with commas: 340282346638528859811704183484516925440 -> 340,282,346,...
export function groupDigits(text) {
  const neg = text.startsWith('-');
  const [ip, fp] = (neg ? text.slice(1) : text).split('.');
  const g = ip.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return (neg ? '−' : '') + g + (fp ? `.${fp}` : '');
}

// Plain digits, never e-notation. Big numbers are written out in full; tiny ones show the run of
// zeros after the point as a count: { text, zeros } where zeros > 0 means "0.<zeros zeros><digits>".
export function plain(x, sig = 8) {
  if (Number.isNaN(x)) return { text: 'not a number', zeros: 0 };
  if (!Number.isFinite(x)) return { text: x > 0 ? 'infinity' : '−infinity', zeros: 0 };
  if (x === 0) return { text: '0', zeros: 0 };
  const neg = x < 0;
  const sgn = neg ? '−' : '';
  let [ip, fp = ''] = exactDecimal(Math.abs(x)).split('.');
  if (ip !== '0') { // all integer digits stay; the fraction is cut to `sig` significant digits in total
    const keep = Math.max(0, sig - ip.length);
    if (fp.length > keep) {
      const up = Number(fp[keep]) >= 5 ? 1n : 0n; // half up on the exact digits
      const s = (BigInt(ip + fp.slice(0, keep)) + up).toString();
      ip = s.slice(0, s.length - keep);
      fp = keep ? s.slice(s.length - keep) : '';
    }
    fp = fp.replace(/0+$/, '');
    return { text: sgn + groupDigits(ip) + (fp ? `.${fp}` : ''), zeros: 0 };
  }
  let zeros = fp.length - fp.replace(/^0+/, '').length;
  let digits = fp.slice(zeros);
  if (digits.length > sig) {
    let s = (BigInt(digits.slice(0, sig)) + (Number(digits[sig]) >= 5 ? 1n : 0n)).toString();
    if (s.length > sig) { zeros -= 1; s = s.slice(0, sig); } // 0.0999.. rounds to 0.1: one zero fewer
    digits = s;
  }
  digits = digits.replace(/0+$/, '');
  if (zeros < 0) return { text: `${sgn}1`, zeros: 0 };
  return { text: `${sgn}0.${'0'.repeat(zeros)}${digits}`, zeros, digits, neg };
}

// ---- rounding a double to a format (round to nearest, ties to even) ----
function floorLog2(a) { // exact floor(log2(a)) for a finite positive double
  F64[0] = a;
  const f = (U32[1] >>> 20) & 0x7ff;
  if (f !== 0) return f - 1023;
  F64[0] = a * p2(64);
  return ((U32[1] >>> 20) & 0x7ff) - 1023 - 64;
}
function rne(t) {
  const fl = Math.floor(t);
  const r = t - fl;
  if (r > 0.5) return fl + 1;
  if (r < 0.5) return fl;
  return fl % 2 === 0 ? fl : fl + 1;
}

// Returns { value, bits, status } where status is one of
// 'exact', 'rounded', 'subnormal' (rounded into the tiny range), 'zero' (a nonzero input became zero),
// 'overflow' (too big: infinity, or NaN for formats without infinity), 'nan'.
export function roundTo(x, f) {
  if (f.int) return roundInt(x, f);
  const fnuz = f.rule === 'fnuz';
  const nanBits = f.rule === 'ieee' ? ((p2(f.e) - 1) * p2(f.m) + p2(f.m - 1)) : (f.rule === 'fn' ? p2(bitsOf(f) - 1) - 1 : p2(bitsOf(f) - 1));
  if (Number.isNaN(x)) return { value: NaN, bits: nanBits, status: 'nan' };
  const neg = x < 0 || Object.is(x, -0);
  const signBit = neg ? p2(f.e + f.m) : 0;
  const a = Math.abs(x);
  const max = largest(f);
  const overflow = () => (f.rule === 'ieee'
    ? { value: neg ? -Infinity : Infinity, bits: signBit + (p2(f.e) - 1) * p2(f.m), status: 'overflow' }
    : { value: NaN, bits: nanBits, status: 'overflow' });
  if (a === Infinity) return overflow();
  if (a === 0) return { value: fnuz ? 0 : x, bits: fnuz ? 0 : signBit, status: 'exact' };
  const emin = 1 - f.bias;
  const q = p2(Math.max(floorLog2(a), emin) - f.m);
  const v = rne(a / q) * q;
  if (v > max) return overflow();
  if (v === 0) return { value: fnuz ? 0 : (neg ? -0 : 0), bits: fnuz ? 0 : signBit, status: 'zero' };
  let bits;
  if (v < p2(emin)) bits = v / p2(emin - f.m);
  else { const ev = floorLog2(v); bits = (ev + f.bias) * p2(f.m) + (v / p2(ev - f.m) - p2(f.m)); }
  const status = v === a ? 'exact' : (v < p2(emin) ? 'subnormal' : 'rounded');
  return { value: neg ? -v : v, bits: bits + signBit, status };
}

function roundInt(x, f) {
  const lo = -p2(f.bits - 1), hi = p2(f.bits - 1) - 1;
  if (Number.isNaN(x)) return { value: NaN, bits: 0, status: 'nan' };
  if (!Number.isFinite(x)) return { value: x > 0 ? hi : lo, bits: 0, status: 'overflow', clamped: true };
  const n = rne(x);
  if (n > hi || n < lo) return { value: n > hi ? hi : lo, bits: ((n > hi ? hi : lo) + p2(f.bits)) % p2(f.bits), status: 'overflow', clamped: true };
  const z = Object.is(n, -0) ? 0 : n;
  return { value: z, bits: (z + p2(f.bits)) % p2(f.bits), status: z === x ? 'exact' : (z === 0 && x !== 0 ? 'zero' : 'rounded') };
}

// Every value a format can store between 1 and 2 (1 included, 2 excluded).
export function valuesBetweenOneAndTwo(f, limit = 4096) {
  const n = valuesOneToTwo(f);
  if (n > limit) return null;
  return Array.from({ length: n }, (_, k) => 1 + k * p2(-f.m));
}
