// Number and byte formatting shared by the figures (model size calculator now; route map and number formats
// next). Pure functions, no DOM; the Python twin is gen/site_facts.py, and tests/model_size checks the two
// print the same text. Rules (DESIGN-NOTES.md, "Numbers"):
// - Bytes use decimal units by place value (1 kB = 1,000 B), three significant digits in Simple, five in
//   the Expert detail, rounded half up with exact integer arithmetic; the unit follows the rounded value.
// - Experts also get binary units (1 KiB = 1,024 B); an exact binary value drops its zeros: 32 GiB, 1 TiB.
// - Exact counts are grouped in threes with commas; never e-notation.
export const DEC_UNITS = ['B', 'kB', 'MB', 'GB', 'TB', 'PB', 'EB', 'ZB', 'YB'];
export const BIN_UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB', 'EiB', 'ZiB', 'YiB'];
export const DEC_WORDS = ['bytes', 'kilobytes', 'megabytes', 'gigabytes', 'terabytes', 'petabytes', 'exabytes', 'zettabytes', 'yottabytes'];
export const BIN_WORDS = ['bytes', 'kibibytes', 'mebibytes', 'gibibytes', 'tebibytes', 'pebibytes', 'exbibytes', 'zebibytes', 'yobibytes'];
// The place value of each group of three digits, for counts that are not bytes: English short scale (billion = 10^9,
// trillion = 10^12), and SI prefixes for the Expert tables (1.38 T, with the word on hover).
export const COUNT_GROUPS = ['', 'thousand', 'million', 'billion', 'trillion', 'quadrillion', 'quintillion', 'sextillion', 'septillion'];
export const COUNT_SI = ['', 'k', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y'];
export const MINUS = '−';

const P10 = (k) => 10n ** BigInt(k);
// Accept a safe-integer Number, a BigInt or a string of digits.
export function toBig(v) {
  if (typeof v === 'bigint') return v;
  if (typeof v === 'string') return BigInt(v.replace(/[,\s_]/g, ''));
  if (!Number.isFinite(v)) throw new RangeError(`not a finite number: ${v}`);
  // Beyond 2^53 a Number is no longer an exact count: the digits are the double's own value (callers say so).
  return BigInt(Math.round(v));
}
export const group = (digits) => String(digits).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
export const grouped = (v) => {
  const n = toBig(v);
  return (n < 0n ? MINUS : '') + group((n < 0n ? -n : n).toString());
};
export const digitGroups = (v) => group(toBig(v).toString()).split(',');

// [number text, unit index, exact]: the nearest decimal unit, `sig` significant digits, half up.
export function decimalParts(value, sig = 3) {
  const n = toBig(value);
  if (n < 1000n) return [n.toString(), 0, true];
  const k = n.toString().length;
  const rounded = k > sig ? ((n + 5n * P10(k - sig - 1)) / P10(k - sig)) * P10(k - sig) : n;
  const big = rounded.toString().length;
  const u = Math.min(Math.floor((big - 1) / 3), DEC_UNITS.length - 1);
  const whole = big - 3 * u;
  if (whole > sig) return [group((rounded / P10(3 * u)).toString()), u, rounded === n];
  const digits = big > sig ? (rounded / P10(big - sig)).toString() : rounded.toString() + '0'.repeat(sig - big);
  return [group(digits.slice(0, whole)) + (sig > whole ? `.${digits.slice(whole)}` : ''), u, rounded === n];
}

// [number text, unit index, exact]: the nearest binary unit; exact values drop trailing zeros.
export function binaryParts(value, sig = 3) {
  const n = toBig(value);
  if (n < 1024n) return [group(n.toString()), 0, true];
  let u = Math.min(Math.floor((n.toString(2).length - 1) / 10), BIN_UNITS.length - 1);
  let base;
  let dec;
  let scaled;
  for (;;) {
    base = 1n << BigInt(10 * u);
    dec = Math.max(0, sig - (n / base).toString().length);
    scaled = (2n * n * P10(dec) + base) / (2n * base);
    if (scaled >= 1024n * P10(dec) && u + 1 < BIN_UNITS.length) { u += 1; continue; }
    break;
  }
  const exact = (n * P10(dec)) % base === 0n;
  const text = scaled.toString().padStart(dec + 1, '0');
  const whole = dec ? text.slice(0, -dec) : text;
  let frac = dec ? text.slice(-dec) : '';
  if (exact) frac = frac.replace(/0+$/, '');
  return [group(BigInt(whole).toString()) + (frac ? `.${frac}` : ''), u, exact];
}

export function size(v, sig = 3) {
  const [t, u] = decimalParts(v, sig);
  return `${t} ${DEC_UNITS[u]}`;
}
export function binary(v, sig = 3) {
  const [t, u] = binaryParts(v, sig);
  return `${t} ${BIN_UNITS[u]}`;
}
// A signed change in decimal units, for configurator deltas: +1.20 GB, −340 MB, or "same".
export function signedSize(delta, sig = 3) {
  const d = toBig(delta);
  if (d === 0n) return 'same';
  return `${d > 0n ? '+' : MINUS}${size(d > 0n ? d : -d, sig)}`;
}

// Three significant digits, grouped, never in e-notation (half up, as toPrecision rounds the exact value).
export function sig3(x) {
  if (x === 0) return '0';
  const r = Number(x.toPrecision(3));
  const digits = Math.max(0, 2 - Math.floor(Math.log10(Math.abs(r))));
  return r.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
// A count rounded half up to `sig` significant digits with the name of its group of three digits, in exact integer
// arithmetic, so it always agrees with the exact digits printed beside it: 1.38 trillion ('words') or 1.38 T ('si').
export function readableCount(v, style = 'words', sig = 3) {
  const n = toBig(v);
  if (n < 0n) return MINUS + readableCount(-n, style, sig);
  const [t, u] = decimalParts(n, sig);
  return u === 0 ? t : `${t} ${(style === 'words' ? COUNT_GROUPS : COUNT_SI)[u]}`;
}
// A ratio to three significant digits without trailing zeros, as the build's |sig3 format prints it: 632, 95, 1.5.
export const ratio3 = (x) => sig3(x).replace(/\.0+$/, '').replace(/(\.\d*?)0+$/, '$1');
// A count in words, three significant digits: 75.5 million, 4.83 billion; below a million, every digit.
export function words(v) {
  const n = toBig(v);
  return (n < 0n ? -n : n) < 1000000n ? grouped(n) : readableCount(n, 'words');
}
// Small counts in words (two to four devices); larger ones as digits. Twin of site_facts.SMALL_WORDS.
const SMALL_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];
export const smallWord = (n) => (Number.isInteger(Number(n)) && Number(n) >= 0 && Number(n) < SMALL_WORDS.length ? SMALL_WORDS[Number(n)] : grouped(n));
// Memory as makers sell it: binary units under decimal names, so 32 GiB is sold as "32 GB".
export function soldAs(v) {
  const [t, u] = binaryParts(v, 3);
  return `${t} ${DEC_UNITS[u]}`;
}

// Durations (idealized estimates only): 3 significant digits in the largest unit that keeps a whole part.
const TIME_UNITS = [[1, 's', 'seconds'], [1e-3, 'ms', 'thousandths of a second'], [1e-6, 'µs', 'millionths of a second'], [1e-9, 'ns', 'billionths of a second']];
export function durationParts(seconds) {
  if (!(seconds > 0)) return ['0', 's', 'seconds'];
  if (seconds >= 3600) return [sig3(seconds / 3600), 'h', 'hours'];
  if (seconds >= 60) return [sig3(seconds / 60), 'min', 'minutes'];
  for (const [scale, unit, name] of TIME_UNITS) if (seconds >= scale) return [sig3(seconds / scale), unit, name];
  return [sig3(seconds / 1e-9), 'ns', 'billionths of a second'];
}
export const duration = (s) => { const [t, u] = durationParts(s); return `${t} ${u}`; };
export const rate = (bytesPerSecond) => `${sig3(bytesPerSecond / 1e9)} GB/s`;
export const tflops = (perSecond) => `${sig3(perSecond / 1e12)} teraFLOPS`;

// Parse what a reader types into a number field: digits with optional separators (1,024 or 1 024 or 1_024),
// a decimal point, and the suffixes k, m, b (thousand, million, billion). Returns NaN when it is not a number.
export function parseAmount(text) {
  const t = String(text).trim().toLowerCase().replace(/[,\s_]/g, '');
  const m = t.match(/^(\d+(?:\.\d*)?|\.\d+)(k|m|b|thousand|million|billion)?$/);
  if (!m) return NaN;
  const mult = { k: 1e3, thousand: 1e3, m: 1e6, million: 1e6, b: 1e9, billion: 1e9 }[m[2]] || 1;
  return Number(m[1]) * mult;
}
// Parse a byte amount with an optional decimal or binary unit: 500 MB, 1.5 GB, 32 GiB, 0, none.
export function parseBytes(text) {
  const t = String(text).trim().replace(/[,\s_]/g, '');
  if (/^(none|0|notincluded)$/i.test(t)) return 0;
  const m = t.match(/^(\d+(?:\.\d*)?|\.\d+)(b|kb|mb|gb|tb|kib|mib|gib|tib)?$/i);
  if (!m) return NaN;
  const unit = (m[2] || 'mb').toLowerCase();
  const scale = { b: 1, kb: 1e3, mb: 1e6, gb: 1e9, tb: 1e12, kib: 2 ** 10, mib: 2 ** 20, gib: 2 ** 30, tib: 2 ** 40 }[unit];
  return Math.round(Number(m[1]) * scale);
}
